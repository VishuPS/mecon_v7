"""
tsv7.env — TN/NTN traffic-steering environment (V7 design).

Key differences vs the legacy MECON simulators:

1. TN carries a *background cell load* driven by a Gilbert-Elliott
   (two-state Markov) congestion process. During congestion episodes the
   per-UE PRB share shrinks and queueing latency explodes, so NTN becomes
   *objectively* better on outcomes — no artificial NTN bonus needed.
2. TN has *outage* episodes (blockage / cell-edge dropout) -> tn_avail = 0.
3. NTN has *pass-based availability windows* with gaps (ntn_avail = 0
   between passes), elevation-dependent quality, and occasional rain fade.
4. Per-RE link budget (NR-style RSRP/SINR), as introduced in simulator V5.
5. Latency jitter uses the scenario RNG (the legacy fixed-seed bug is gone),
   and small-scale fading is generated as a genuinely time-correlated
   AR(1) process on the fading power in dB (the legacy phase-rotation
   "correlation" was a no-op on |h|^2).
6. The emitted columns include everything the v6-style optimizer hooks
   expect: tn_avail, ntn_avail, tn_u_cong, ntn_u_cov, ntn_u_elev,
   ntn_u_dwell.

The module emits ONE long-format DataFrame per scenario (one UE, one
traffic class, aligned TN/NTN sample streams).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd

C_LIGHT = 299_792_458.0


# ----------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------
def db_to_lin(x_db):
    return 10.0 ** (np.asarray(x_db, dtype=float) / 10.0)


def lin_to_db(x_lin):
    return 10.0 * np.log10(np.maximum(np.asarray(x_lin, dtype=float), 1e-30))


def fspl_db(range_m, fc_hz):
    lam = C_LIGHT / fc_hz
    return 20.0 * np.log10(4.0 * np.pi * np.asarray(range_m, dtype=float) / lam)


class AR1:
    """Time-correlated Gaussian process: x[n] = a x[n-1] + sqrt(1-a^2) w."""

    def __init__(self, sigma: float, dt: float, corr_s: float, rng: np.random.Generator):
        self.sigma = float(sigma)
        self.a = float(np.exp(-dt / max(corr_s, 1e-6)))
        self.rng = rng
        self.x = 0.0

    def step(self) -> float:
        w = self.rng.normal(0.0, self.sigma)
        self.x = self.a * self.x + np.sqrt(1.0 - self.a ** 2) * w
        return self.x


class GilbertElliott:
    """Two-state Markov chain (GOOD / BAD) with mean sojourn times in seconds."""

    def __init__(self, mean_good_s: float, mean_bad_s: float, dt: float,
                 rng: np.random.Generator, start_bad_prob: float | None = None):
        self.p_gb = min(1.0, dt / max(mean_good_s, dt))   # good -> bad per step
        self.p_bg = min(1.0, dt / max(mean_bad_s, dt))    # bad  -> good per step
        self.rng = rng
        if start_bad_prob is None:
            # stationary probability of BAD
            start_bad_prob = self.p_gb / max(self.p_gb + self.p_bg, 1e-12)
        self.bad = bool(rng.random() < start_bad_prob)

    def step(self) -> bool:
        if self.bad:
            if self.rng.random() < self.p_bg:
                self.bad = False
        else:
            if self.rng.random() < self.p_gb:
                self.bad = True
        return self.bad


# ----------------------------------------------------------------------
# Traffic classes (delay-tolerance is FIRST-CLASS, per the flow-steering
# paper: delay-sensitive flows anchor to TN, delay-tolerant flows are the
# offload candidates).
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class TrafficClass:
    """Service classes per MECON D3.4 Section 5.5/5.6:
    data/video (eMBB), voice & real-time (URLLC), IoT/telemetry (mMTC)."""
    name: str
    demand_mbps: float
    sla_lat_ms: float            # latency SLA (p95 target)
    sla_bler: float              # mean BLER cap
    delay_sensitive: bool        # True -> anchored to TN unless TN broken (D3.4 4.1
                                 # "Service Requirements": latency-sensitive prefer TN)


DATA_VIDEO = TrafficClass("data_video", demand_mbps=8.0, sla_lat_ms=100.0,
                          sla_bler=0.10, delay_sensitive=False)
VOICE_RT   = TrafficClass("voice_rt",   demand_mbps=0.2, sla_lat_ms=80.0,
                          sla_bler=0.02, delay_sensitive=True)
IOT        = TrafficClass("iot",        demand_mbps=0.1, sla_lat_ms=500.0,
                          sla_bler=0.10, delay_sensitive=False)

TRAFFIC_CLASSES = {t.name: t for t in (DATA_VIDEO, VOICE_RT, IOT)}


# ----------------------------------------------------------------------
# Link configs
# ----------------------------------------------------------------------
@dataclass
class TNConfig:
    fc_hz: float = 3.5e9          # D3.4 Sec. 5.5
    bw_hz: float = 100e6          # D3.4 Sec. 5.5
    scs_hz: float = 30e3
    nf_db: float = 5.0
    bs_eirp_dbm: float = 53.0
    ue_gain_db: float = 0.0
    misc_losses_db: float = 2.5
    interference_dbm: float = -100.0          # full-band; scaled per-RE

    dist_min_m: float = 100.0
    dist_max_m: float = 1800.0                # spawn inside coverage
    usable_range_m: float = 2100.0            # holes only via mobility drift

    pl_A_db: float = 32.4 + 20 * np.log10(3.5)
    pl_n: float = 2.9
    shadow_sigma_db: float = 4.0
    shadow_corr_s: float = 8.0
    fading_sigma_db: float = 2.5              # AR(1) on fading power (dB)
    fading_corr_s: float = 0.5

    # --- background cell load (Gilbert-Elliott congestion) ---
    base_load_mean: float = 0.40              # mean background PRB load, GOOD state
    base_load_sigma: float = 0.06
    base_load_corr_s: float = 20.0
    cong_load_mean: float = 0.93              # background PRB load, BAD (congested)
    cong_load_sigma: float = 0.03
    cong_mean_good_s: float = 360.0           # mean time between congestion episodes
    cong_mean_bad_s: float = 50.0             # mean congestion episode length

    # --- outage (blockage / cell-edge dropout) ---
    outage_mean_good_s: float = 600.0
    outage_mean_bad_s: float = 20.0

    # KPI models
    shannon_alpha: float = 0.8
    se_cap_bphz: float = 7.5
    bler_mid_sinr_db: float = -1.0
    bler_slope: float = -1.0
    base_latency_ms: float = 10.0
    queue_max_ms: float = 80.0
    lat_jitter_ms: float = 1.5


@dataclass
class NTNConfig:
    fc_hz: float = 18.0e9         # D3.4 Sec. 5.5: Ka-band NTN
    bw_hz: float = 50e6           # D3.4 Sec. 5.5
    scs_hz: float = 30e3
    nf_db: float = 2.0
    tx_eirp_dbm: float = 65.0     # higher EIRP to close the Ka link budget
    rx_gain_db: float = 25.0      # directional CPE/VSAT antenna at Ka
    misc_losses_db: float = 4.0
    interference_dbm: float = -106.0

    # pass geometry (half-sine elevation profile per pass)
    pass_min_s: float = 100.0
    pass_max_s: float = 200.0
    gap_min_s: float = 30.0                   # constellation revisit gap
    gap_max_s: float = 120.0
    el_min_deg: float = 10.0
    el_peak_min_deg: float = 30.0
    el_peak_max_deg: float = 85.0
    sat_alt_km: float = 600.0

    shadow_sigma_db: float = 1.5
    shadow_corr_s: float = 5.0
    fading_sigma_db: float = 1.5
    fading_corr_s: float = 0.5

    # rain fade episodes (extra attenuation while active)
    rain_mean_good_s: float = 900.0
    rain_mean_bad_s: float = 90.0
    rain_atten_db_mean: float = 10.0
    rain_atten_db_sigma: float = 3.0

    # background satellite-beam load (shared capacity, mildly bursty)
    base_load_mean: float = 0.35
    base_load_sigma: float = 0.08
    base_load_corr_s: float = 30.0

    # KPI models
    shannon_alpha: float = 0.75
    se_cap_bphz: float = 6.5
    bler_mid_sinr_db: float = 3.0
    bler_slope: float = -0.85
    base_latency_ms: float = 25.0
    queue_max_ms: float = 120.0
    lat_jitter_ms: float = 2.0


@dataclass
class MobilityConfig:
    mode: str = "static"                      # static | moving_30kmh | moving_90kmh
    heading_change_std_deg: float = 10.0

    def speed_m_s(self) -> float:
        return {"static": 0.0, "moving_30kmh": 30e3 / 3600, "moving_90kmh": 90e3 / 3600}[self.mode]


@dataclass
class ScenarioConfig:
    duration_s: float = 600.0
    sample_rate_hz: float = 5.0
    traffic: TrafficClass = VOICE_RT
    mobility: MobilityConfig = field(default_factory=MobilityConfig)
    tn: TNConfig = field(default_factory=TNConfig)
    ntn: NTNConfig = field(default_factory=NTNConfig)
    seed: int = 0


# ----------------------------------------------------------------------
# KPI models
# ----------------------------------------------------------------------
def bler_from_sinr(sinr_db, mid_db, slope):
    return np.clip(1.0 / (1.0 + np.exp(-(slope * (sinr_db - mid_db)))), 1e-4, 0.9999)


def spectral_efficiency(sinr_db, alpha, cap):
    return np.clip(alpha * np.log2(1.0 + db_to_lin(sinr_db)), 0.0, cap)


def n_prbs(bw_hz, scs_hz) -> int:
    return int(np.floor(bw_hz / (12.0 * scs_hz)))


def per_re_link(rx_total_dbm, bw_hz, nf_db, interference_dbm):
    """NR-style per-RE RSRP and SINR from total wideband received power."""
    n_sc = bw_hz / 15e3
    rsrp_dbm = rx_total_dbm - 10.0 * np.log10(n_sc)
    noise_re_dbm = -174.0 + 10.0 * np.log10(15e3) + nf_db
    interf_re_dbm = interference_dbm - 10.0 * np.log10(n_sc)
    sinr_db = lin_to_db(
        db_to_lin(rsrp_dbm - 30.0)
        / (db_to_lin(noise_re_dbm - 30.0) + db_to_lin(interf_re_dbm - 30.0))
    )
    return rsrp_dbm, sinr_db


def queueing_latency_ms(total_rho, qmax_ms):
    """M/M/1-shaped queueing delay driven by TOTAL cell utilisation
    (background load + this UE). Scale q0 = qmax/10 keeps the uncongested
    operating point comfortably inside SLA while congestion still produces
    clear violations: rho=0.5 -> ~q0, rho=0.9 -> ~9*q0, rho=0.97 -> ~32*q0."""
    rho = np.clip(total_rho, 0.0, 0.97)
    q0 = qmax_ms / 10.0
    return q0 * rho / np.maximum(1.0 - rho, 0.03)


# ----------------------------------------------------------------------
# Scenario synthesis
# ----------------------------------------------------------------------
def synth_scenario(cfg: ScenarioConfig, scenario_id: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.seed)
    dt = 1.0 / cfg.sample_rate_hz
    n = int(round(cfg.duration_s * cfg.sample_rate_hz))
    t = np.arange(n) * dt
    tr = cfg.traffic

    # ---------------- TN side ----------------
    tn = cfg.tn
    d = rng.uniform(tn.dist_min_m, tn.dist_max_m)
    heading = rng.uniform(-np.pi, np.pi)
    speed = cfg.mobility.speed_m_s()

    tn_shadow = AR1(tn.shadow_sigma_db, dt, tn.shadow_corr_s, rng)
    tn_fade = AR1(tn.fading_sigma_db, dt, tn.fading_corr_s, rng)
    tn_load_ar = AR1(1.0, dt, tn.base_load_corr_s, rng)
    tn_cong = GilbertElliott(tn.cong_mean_good_s, tn.cong_mean_bad_s, dt, rng)
    tn_out = GilbertElliott(tn.outage_mean_good_s, tn.outage_mean_bad_s, dt, rng,
                            start_bad_prob=0.0)

    tn_dist = np.empty(n); tn_rsrp = np.empty(n); tn_sinr = np.empty(n)
    tn_cell_load = np.empty(n); tn_congested = np.zeros(n, dtype=int)
    tn_avail = np.ones(n, dtype=int)

    for k in range(n):
        if speed > 0:
            heading += np.deg2rad(rng.normal(0.0, cfg.mobility.heading_change_std_deg))
            d = float(np.clip(d + speed * dt * np.cos(heading),
                              tn.dist_min_m * 0.5, tn.dist_max_m * 1.35))
        tn_dist[k] = d

        congested = tn_cong.step()
        tn_congested[k] = int(congested)
        if congested:
            load = tn.cong_load_mean + tn.cong_load_sigma * tn_load_ar.step()
        else:
            load = tn.base_load_mean + tn.base_load_sigma * tn_load_ar.step()
        tn_cell_load[k] = float(np.clip(load, 0.02, 0.99))

        blocked = tn_out.step()
        coverage_hole = d > tn.usable_range_m
        tn_avail[k] = 0 if (blocked or coverage_hole) else 1

        pl = tn.pl_A_db + 10.0 * tn.pl_n * np.log10(max(d, 1.0)) \
             + tn_shadow.step() + tn.misc_losses_db
        rx_dbm = tn.bs_eirp_dbm + tn.ue_gain_db - pl + tn_fade.step()
        tn_rsrp[k], tn_sinr[k] = per_re_link(rx_dbm, tn.bw_hz, tn.nf_db, tn.interference_dbm)

    # ---------------- NTN side ----------------
    nt = cfg.ntn
    nt_shadow = AR1(nt.shadow_sigma_db, dt, nt.shadow_corr_s, rng)
    nt_fade = AR1(nt.fading_sigma_db, dt, nt.fading_corr_s, rng)
    nt_load_ar = AR1(1.0, dt, nt.base_load_corr_s, rng)
    rain = GilbertElliott(nt.rain_mean_good_s, nt.rain_mean_bad_s, dt, rng,
                          start_bad_prob=0.05)

    # Build pass schedule: alternating (gap, pass) intervals over the horizon
    events = []  # (start_idx, end_idx, peak_el) for passes
    cursor = rng.uniform(0.0, nt.gap_max_s * 0.5)   # initial offset
    while cursor < cfg.duration_s:
        pass_len = rng.uniform(nt.pass_min_s, nt.pass_max_s)
        peak_el = rng.uniform(nt.el_peak_min_deg, nt.el_peak_max_deg)
        i0 = int(cursor / dt)
        i1 = min(int((cursor + pass_len) / dt), n)
        if i1 > i0:
            events.append((i0, i1, peak_el))
        cursor += pass_len + rng.uniform(nt.gap_min_s, nt.gap_max_s)

    Re = 6_378_137.0
    Rs = Re + nt.sat_alt_km * 1000.0

    ntn_el = np.full(n, np.nan); ntn_range = np.full(n, np.nan)
    ntn_avail = np.zeros(n, dtype=int)
    ntn_dwell = np.zeros(n)                  # remaining pass time fraction
    rain_atten = np.zeros(n)
    ntn_load = np.empty(n)
    raining = np.zeros(n, dtype=int)

    atten_now = 0.0
    for k in range(n):
        is_raining = rain.step()
        raining[k] = int(is_raining)
        if is_raining and atten_now == 0.0:
            atten_now = max(0.5, rng.normal(nt.rain_atten_db_mean, nt.rain_atten_db_sigma))
        if not is_raining:
            atten_now = 0.0
        rain_atten[k] = atten_now
        ntn_load[k] = float(np.clip(nt.base_load_mean + nt.base_load_sigma * nt_load_ar.step(),
                                    0.02, 0.95))

    for (i0, i1, peak_el) in events:
        m = i1 - i0
        u = np.linspace(0.0, 1.0, m, endpoint=False)
        el = nt.el_min_deg + (peak_el - nt.el_min_deg) * np.sin(np.pi * u)
        el = np.clip(el, nt.el_min_deg, 89.9)
        el_rad = np.deg2rad(el)
        rng_m = -Re * np.sin(el_rad) + np.sqrt(np.maximum(Rs ** 2 - (Re * np.cos(el_rad)) ** 2, 0.0))
        ntn_el[i0:i1] = el
        ntn_range[i0:i1] = rng_m
        ntn_avail[i0:i1] = 1
        ntn_dwell[i0:i1] = 1.0 - u           # 1 at AOS -> 0 at LOS

    ntn_rsrp = np.full(n, -160.0); ntn_sinr = np.full(n, -30.0)
    for k in range(n):
        if ntn_avail[k]:
            excess = 0.8 / np.sin(np.deg2rad(max(ntn_el[k], 1.0)))
            pl = fspl_db(ntn_range[k], nt.fc_hz) + excess + nt_shadow.step() \
                 + nt.misc_losses_db + rain_atten[k]
            rx_dbm = nt.tx_eirp_dbm + nt.rx_gain_db - pl + nt_fade.step()
            ntn_rsrp[k], ntn_sinr[k] = per_re_link(rx_dbm, nt.bw_hz, nt.nf_db,
                                                   nt.interference_dbm)
        else:
            nt_shadow.step(); nt_fade.step()     # keep processes ticking

    # ---------------- KPI derivation (capacity-aware) ----------------
    def derive(prefix, sinr_db, cell_load, avail, cfg_link, extra_lat_ms):
        bler = bler_from_sinr(sinr_db, cfg_link.bler_mid_sinr_db, cfg_link.bler_slope)
        se = spectral_efficiency(sinr_db, cfg_link.shannon_alpha, cfg_link.se_cap_bphz)
        total_prb = n_prbs(cfg_link.bw_hz, cfg_link.scs_hz)
        prb_bw = 12.0 * cfg_link.scs_hz

        # PRBs left for THIS UE after background load
        free_prb = np.maximum((1.0 - cell_load) * total_prb, 0.5)
        per_prb_mbps = se * prb_bw * (1.0 - bler) / 1e6
        cap_mbps = free_prb * per_prb_mbps                     # what the UE could get
        thr_mbps = np.minimum(tr.demand_mbps, cap_mbps)        # what it actually gets
        prb_needed = np.where(per_prb_mbps > 1e-9,
                              tr.demand_mbps / np.maximum(per_prb_mbps, 1e-9),
                              total_prb * 2.0)
        ue_rho = np.clip(prb_needed / total_prb, 0.0, 1.0)
        total_rho = np.clip(cell_load + ue_rho, 0.0, 0.99)

        lat = (cfg_link.base_latency_ms
               + extra_lat_ms
               + queueing_latency_ms(total_rho, cfg_link.queue_max_ms)
               + rng.normal(0.0, cfg_link.lat_jitter_ms, size=n))
        lat = np.maximum(lat, 0.5)
        # unavailable -> nothing is served
        thr_mbps = np.where(avail == 1, thr_mbps, 0.0)
        lat = np.where(avail == 1, lat, 10_000.0)
        bler = np.where(avail == 1, bler, 1.0)
        return bler, thr_mbps, np.clip(total_rho, 0.0, 1.0), lat

    tn_prop_ms = tn_dist / C_LIGHT * 1e3
    ntn_prop_ms = np.where(ntn_avail == 1, 2.0 * ntn_range / C_LIGHT * 1e3, 0.0)

    tn_bler, tn_thr, tn_rho, tn_lat = derive("tn", tn_sinr, tn_cell_load, tn_avail,
                                             tn, tn_prop_ms)
    ntn_bler, ntn_thr, ntn_rho, ntn_lat = derive("ntn", ntn_sinr, ntn_load, ntn_avail,
                                                 nt, ntn_prop_ms)

    df = pd.DataFrame({
        "scenario_id": scenario_id,
        "t_s": t,
        "traffic_type": tr.name,
        "traffic_demand_mbps": tr.demand_mbps,
        "delay_sensitive": int(tr.delay_sensitive),
        "mobility_mode": cfg.mobility.mode,
        # TN
        "tn_dist_m": tn_dist, "tn_rsrp_dbm": tn_rsrp, "tn_sinr_db": tn_sinr,
        "tn_bler": tn_bler, "tn_thr_mbps": tn_thr, "tn_prb_util": tn_rho,
        "tn_latency_ms": tn_lat, "tn_cell_load": tn_cell_load,
        "tn_congested": tn_congested, "tn_avail": tn_avail,
        # NTN
        "ntn_el_deg": np.nan_to_num(ntn_el, nan=0.0),
        "ntn_range_m": np.nan_to_num(ntn_range, nan=0.0),
        "ntn_rsrp_dbm": ntn_rsrp, "ntn_sinr_db": ntn_sinr,
        "ntn_bler": ntn_bler, "ntn_thr_mbps": ntn_thr, "ntn_prb_util": ntn_rho,
        "ntn_latency_ms": ntn_lat, "ntn_cell_load": ntn_load,
        "ntn_raining": raining, "ntn_avail": ntn_avail, "ntn_dwell": ntn_dwell,
    })

    # v6-compatible network-specific utility columns
    df["tn_u_cong"] = 1.0 - df["tn_cell_load"]                      # headroom
    df["ntn_u_cov"] = df["ntn_avail"].astype(float)
    df["ntn_u_elev"] = np.clip(df["ntn_el_deg"] / 90.0, 0.0, 1.0)
    df["ntn_u_dwell"] = df["ntn_dwell"]
    return df


def generate_dataset(n_scenarios: int = 24,
                     duration_s: float = 600.0,
                     seed: int = 7,
                     traffic_mix=("data_video", "voice_rt", "iot"),
                     mobility_mix=("static", "moving_30kmh", "moving_90kmh"),
                     ) -> pd.DataFrame:
    """Generate a mixed dataset of independent scenarios."""
    master = np.random.default_rng(seed)
    frames = []
    for sid in range(n_scenarios):
        cfg = ScenarioConfig(
            duration_s=duration_s,
            traffic=TRAFFIC_CLASSES[str(master.choice(list(traffic_mix)))],
            mobility=MobilityConfig(mode=str(master.choice(list(mobility_mix)))),
            seed=int(master.integers(0, 2 ** 31 - 1)),
        )
        frames.append(synth_scenario(cfg, scenario_id=sid))
    return pd.concat(frames, ignore_index=True)
