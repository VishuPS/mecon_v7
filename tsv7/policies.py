"""
tsv7.policies — steering policies.

All policies share the same contract:

    serving, ho = policy.run(scenario_df, dt)

where serving is an int array (0 = TN, 1 = NTN) and ho marks handovers.
Availability gating is universal: if the serving link is down and the other
is up, the switch is forced (counted as a HO, timers reset); if both are
down, the UE stays where it is (and the evaluator records the starvation).

Policies provided
-----------------
TNOnlyPolicy      : never leaves TN (lower-bound baseline).
ScorePolicy       : legacy MECON-style weighted-score + symmetric
                    hysteresis/TTT (for comparison with the old approach).
DelayClassPolicy  : the paper-inspired policy, made proper:
                    * delay-SENSITIVE traffic anchors to TN and only leaves
                      when TN is unavailable or persistently violating its
                      latency SLA;
                    * delay-TOLERANT traffic offloads to NTN when the
                      *predicted* TN cell load crosses theta_off (and NTN is
                      available, healthy, and not about to set), and returns
                      when predicted load drops below theta_ret;
                    * asymmetric TTT up/down; EWMA + slope load predictor.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

TN, NTN = 0, 1


# ----------------------------------------------------------------------
def _availability_gate(state: int, ta: bool, na: bool):
    """Returns (new_state, forced_ho, gated) — gated=True means skip scoring."""
    if state == TN and not ta:
        return (NTN, True, True) if na else (TN, False, True)
    if state == NTN and not na:
        return (TN, True, True) if ta else (NTN, False, True)
    return state, False, False


# ----------------------------------------------------------------------
class TNOnlyPolicy:
    name = "tn_only"

    def run(self, d: pd.DataFrame, dt: float):
        n = len(d)
        ta = d["tn_avail"].to_numpy() == 1
        na = d["ntn_avail"].to_numpy() == 1
        serving = np.zeros(n, dtype=int)
        ho = np.zeros(n)
        state = TN
        for k in range(n):
            new_state, forced, _ = _availability_gate(state, ta[k], na[k])
            if forced:
                ho[k] = 1.0
            state = new_state
            serving[k] = state
            # return to TN as soon as it is back
            if state == NTN and ta[k]:
                state = TN
                # not a scored decision; the switch lands on the next sample
        return serving, ho


# ----------------------------------------------------------------------
@dataclass
class ScorePolicy:
    """Legacy-style single weighted score (uses precomputed utilities)."""
    weights: dict          # keys: rsrp,sinr,thr,prb,bler,lat (sum ~ 1)
    hysteresis: float = 0.05
    ttt_s: float = 2.0
    name: str = "score"

    def _score(self, d, prefix):
        w = self.weights
        return (w["rsrp"] * d[f"{prefix}_u_rsrp"].to_numpy()
                + w["sinr"] * d[f"{prefix}_u_sinr"].to_numpy()
                + w["thr"] * d[f"{prefix}_u_thr"].to_numpy()
                + w["prb"] * d[f"{prefix}_u_prb"].to_numpy()
                + w["bler"] * d[f"{prefix}_u_bler"].to_numpy()
                + w["lat"] * d[f"{prefix}_u_lat"].to_numpy())

    def run(self, d: pd.DataFrame, dt: float):
        n = len(d)
        s_tn, s_ntn = self._score(d, "tn"), self._score(d, "ntn")
        ta = d["tn_avail"].to_numpy() == 1
        na = d["ntn_avail"].to_numpy() == 1
        serving = np.zeros(n, dtype=int)
        ho = np.zeros(n)
        state, timer = TN, 0.0
        for k in range(n):
            new_state, forced, gated = _availability_gate(state, ta[k], na[k])
            if forced:
                ho[k], timer = 1.0, 0.0
            state = new_state
            if not gated:
                if state == TN:
                    cond = na[k] and (s_ntn[k] >= s_tn[k] + self.hysteresis)
                else:
                    cond = ta[k] and (s_tn[k] >= s_ntn[k] + self.hysteresis)
                timer = timer + dt if cond else 0.0
                if timer >= self.ttt_s:
                    state, ho[k], timer = 1 - state, 1.0, 0.0
            serving[k] = state
        return serving, ho


# ----------------------------------------------------------------------
class EWMALoadPredictor:
    """Predicts TN cell load `horizon_s` ahead: EWMA level + EWMA slope."""

    def __init__(self, dt: float, level_tau_s: float = 5.0,
                 slope_tau_s: float = 10.0, horizon_s: float = 3.0):
        self.a_lvl = float(np.exp(-dt / max(level_tau_s, dt)))
        self.a_slp = float(np.exp(-dt / max(slope_tau_s, dt)))
        self.h = horizon_s
        self.dt = dt
        self.level = None
        self.slope = 0.0

    def update(self, x: float) -> float:
        if self.level is None:
            self.level = x
            return x
        prev = self.level
        self.level = self.a_lvl * self.level + (1 - self.a_lvl) * x
        inst_slope = (self.level - prev) / self.dt
        self.slope = self.a_slp * self.slope + (1 - self.a_slp) * inst_slope
        return float(np.clip(self.level + self.slope * self.h, 0.0, 1.0))


@dataclass
class DelayClassPolicy:
    """Congestion-triggered, delay-class-aware steering (paper-style, proper)."""
    theta_off: float = 0.80        # predicted TN load to trigger offload
    theta_ret: float = 0.60        # predicted TN load to return (theta_ret < theta_off)
    ttt_up_s: float = 1.0          # dwell before TN->NTN
    ttt_dn_s: float = 3.0          # dwell before NTN->TN (avoid ping-pong back)
    sens_lat_margin: float = 1.0   # delay-sensitive leaves TN if lat > margin*SLA
    min_dwell_frac: float = 0.15   # don't offload onto a pass about to set
    pred_horizon_s: float = 3.0
    name: str = "delay_class"

    def run(self, d: pd.DataFrame, dt: float):
        n = len(d)
        ta = d["tn_avail"].to_numpy() == 1
        na = d["ntn_avail"].to_numpy() == 1
        load = d["tn_cell_load"].to_numpy(dtype=float)
        dwell = d["ntn_dwell"].to_numpy(dtype=float)
        tn_lat = d["tn_latency_ms"].to_numpy(dtype=float)
        ntn_lat = d["ntn_latency_ms"].to_numpy(dtype=float)
        from .env import TRAFFIC_CLASSES
        sla_lat = float(TRAFFIC_CLASSES[str(d["traffic_type"].iloc[0])].sla_lat_ms)
        sensitive = bool(d["delay_sensitive"].iloc[0])

        pred = EWMALoadPredictor(dt, horizon_s=self.pred_horizon_s)

        serving = np.zeros(n, dtype=int)
        ho = np.zeros(n)
        state, timer = TN, 0.0

        for k in range(n):
            new_state, forced, gated = _availability_gate(state, ta[k], na[k])
            if forced:
                ho[k], timer = 1.0, 0.0
            state = new_state
            p_load = pred.update(load[k])

            if not gated:
                ntn_ok = na[k] and (dwell[k] >= self.min_dwell_frac) \
                         and (ntn_lat[k] <= sla_lat)
                if sensitive:
                    # anchored to TN; leave only on persistent SLA violation
                    if state == TN:
                        cond = ntn_ok and (tn_lat[k] > self.sens_lat_margin * sla_lat)
                    else:
                        cond = ta[k] and (tn_lat[k] <= 0.8 * sla_lat)
                else:
                    # delay-tolerant: congestion-triggered offload
                    if state == TN:
                        cond = ntn_ok and (p_load >= self.theta_off)
                    else:
                        cond = ta[k] and (p_load <= self.theta_ret)

                timer = timer + dt if cond else 0.0
                ttt = self.ttt_up_s if state == TN else self.ttt_dn_s
                if timer >= ttt:
                    state, ho[k], timer = 1 - state, 1.0, 0.0

            serving[k] = state
        return serving, ho


# ----------------------------------------------------------------------
# D3.4-compliant NSS mode (Sections 5.3.1-5.3.2, Tables 1-3)
# ----------------------------------------------------------------------
# Per-service KPI weights exactly as published (normalized at use).
D34_WEIGHTS = {
    "data_video": {"rsrp": .15, "sinr": .19, "thr": .31, "prb": .12, "bler": .08, "lat": .15},
    "voice_rt":   {"rsrp": .12, "sinr": .12, "thr": .08, "prb": .08, "bler": .14, "lat": .45},
    "iot":        {"rsrp": .24, "sinr": .14, "thr": .29, "prb": .10, "bler": .10, "lat": .14},
}

# Per-service, per-network normalization ranges from D3.4 Tables 1-3.
# Units adapted to this environment: PRB % -> fraction, BLER % -> fraction.
# Throughput in the tables is per-CELL (Gbps); here per-UE served throughput
# is normalized to [0, 1.2 x demand] instead (documented deviation).
D34_RANGES = {
    "data_video": {
        "tn":  {"rsrp": (-105, -70), "sinr": (0, 30),  "prb": (.10, .90),
                "bler": (0, .10), "lat": (15, 50)},
        "ntn": {"rsrp": (-130, -80), "sinr": (-5, 20), "prb": (.05, .80),
                "bler": (0, .10), "lat": (20, 200)},
    },
    "voice_rt": {
        "tn":  {"rsrp": (-95, -65),  "sinr": (5, 30),  "prb": (.01, .60),
                "bler": (0, .01), "lat": (0.5, 10)},
        "ntn": {"rsrp": (-120, -80), "sinr": (-2, 20), "prb": (.01, .50),
                "bler": (0, .02), "lat": (20, 200)},
    },
    "iot": {
        "tn":  {"rsrp": (-115, -85),  "sinr": (-5, 10),  "prb": (.01, .50),
                "bler": (0, .10), "lat": (50, 500)},
        "ntn": {"rsrp": (-135, -100), "sinr": (-10, 10), "prb": (.01, .40),
                "bler": (0, .10), "lat": (100, 600)},
    },
}


def _mm(x, lo, hi, lower_better=False):
    u = (np.asarray(x, dtype=float) - lo) / (hi - lo)
    u = np.clip(u, 0.0, 1.0)
    return 1.0 - u if lower_better else u


@dataclass
class D34NSSPolicy:
    """The documented D3.4 decision logic, verbatim:

    NSS_path = sum_i w_i * KPI_i,norm        (Sec. 5.3.1, min-max per Tables 1-3)
    Switch when NSS_cand >= (1 + offset) * NSS_serving   (Sec. 5.3.2/5.3.4a,
    MULTIPLICATIVE handover offset, e.g. 0.10 = "NTN score >= 1.10 x TN score")
    ... and the condition persists for time_offset_s     (Sec. 5.3.2/5.3.4b).
    Availability gating per Sec. 4.1 Fallback/Resilience.
    """
    handover_offset: float = 0.10
    time_offset_s: float = 2.0
    name: str = "d34_nss"

    def _nss(self, d: pd.DataFrame, net: str, tt: str) -> np.ndarray:
        w = D34_WEIGHTS[tt]
        r = D34_RANGES[tt][net]
        demand = float(d["traffic_demand_mbps"].iloc[0])
        u = {
            "rsrp": _mm(d[f"{net}_rsrp_dbm"], *r["rsrp"]),
            "sinr": _mm(d[f"{net}_sinr_db"], *r["sinr"]),
            "thr":  np.clip(d[f"{net}_thr_mbps"].to_numpy() / max(1.2 * demand, 1e-6), 0, 1),
            "prb":  _mm(d[f"{net}_prb_util"], *r["prb"], lower_better=True),
            "bler": _mm(d[f"{net}_bler"], *r["bler"], lower_better=True),
            "lat":  _mm(d[f"{net}_latency_ms"], *r["lat"], lower_better=True),
        }
        wsum = sum(w.values())
        return sum(w[k] * u[k] for k in w) / wsum

    def run(self, d: pd.DataFrame, dt: float):
        tt = str(d["traffic_type"].iloc[0])
        nss_tn = self._nss(d, "tn", tt)
        nss_ntn = self._nss(d, "ntn", tt)
        ta = d["tn_avail"].to_numpy() == 1
        na = d["ntn_avail"].to_numpy() == 1
        n = len(d)
        serving = np.zeros(n, dtype=int)
        ho = np.zeros(n)
        state, timer = TN, 0.0
        for k in range(n):
            new_state, forced, gated = _availability_gate(state, ta[k], na[k])
            if forced:
                ho[k], timer = 1.0, 0.0
            state = new_state
            if not gated:
                if state == TN:
                    cond = na[k] and (nss_ntn[k] >= (1.0 + self.handover_offset) * nss_tn[k])
                else:
                    cond = ta[k] and (nss_tn[k] >= (1.0 + self.handover_offset) * nss_ntn[k])
                timer = timer + dt if cond else 0.0
                if timer >= self.time_offset_s:
                    state, ho[k], timer = 1 - state, 1.0, 0.0
            serving[k] = state
        return serving, ho


# Kept for comparison with the legacy repo behaviour (additive hysteresis on
# frozen-bounds utilities); not part of the D3.4 spec.
LEGACY_WEIGHTS = {
    "data_video": {"rsrp": .15, "sinr": .19, "thr": .31, "prb": .12, "bler": .08, "lat": .15},
    "voice_rt":   {"rsrp": .12, "sinr": .12, "thr": .08, "prb": .09, "bler": .14, "lat": .45},
    "iot":        {"rsrp": .24, "sinr": .14, "thr": .29, "prb": .10, "bler": .10, "lat": .14},
}
