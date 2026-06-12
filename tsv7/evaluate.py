"""
tsv7.evaluate — OUTCOME-based evaluation.

The objective is defined exclusively on fixed outcome KPIs (latency vs SLA,
served throughput vs demand, BLER, handovers, starvation). It contains no
tunable weights shared with any policy, so it cannot be inflated by weight
choice — the failure mode of the legacy optimizers.

Also provides:
  * pooled (not averaged-per-scenario) p95/p99 latency,
  * Jain's fairness across link loads (system-level, from the backhaul paper),
  * the congestion-NTN lift: P(on NTN | TN congested) / P(on NTN) —
    the signature that offload is happening for the right reason.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from .env import TRAFFIC_CLASSES

SLA_LAT_MS = {n: t.sla_lat_ms for n, t in TRAFFIC_CLASSES.items()}
SLA_BLER = {n: t.sla_bler for n, t in TRAFFIC_CLASSES.items()}


# ----------------------------------------------------------------------
def outcome_utility(d: pd.DataFrame, prefix: str) -> np.ndarray:
    """Per-sample SLA-anchored utility of being served by `prefix`.

    Components (each in [0,1]):
      latency : 1 while under SLA, smooth penalty past it
      thr     : served / demand (capped at 1)
      bler    : 1 - bler/cap, clipped
    Weighted by delay class: sensitive traffic weighs latency more.
    """
    tt = str(d["traffic_type"].iloc[0])
    sla_lat = SLA_LAT_MS[tt]
    sla_bler = SLA_BLER[tt]
    demand = float(d["traffic_demand_mbps"].iloc[0])
    sensitive = bool(d["delay_sensitive"].iloc[0])

    lat = d[f"{prefix}_latency_ms"].to_numpy(dtype=float)
    thr = d[f"{prefix}_thr_mbps"].to_numpy(dtype=float)
    bler = d[f"{prefix}_bler"].to_numpy(dtype=float)

    u_lat = np.clip((2.0 * sla_lat - lat) / sla_lat, 0.0, 1.0)
    u_lat = np.where(lat <= sla_lat, 1.0, u_lat)          # flat 1 inside SLA
    u_thr = np.clip(thr / max(demand, 1e-6), 0.0, 1.0)
    u_bler = np.clip(1.0 - bler / max(sla_bler * 4.0, 1e-6), 0.0, 1.0)

    if sensitive:
        w_lat, w_thr, w_bler = 0.6, 0.2, 0.2
    else:
        w_lat, w_thr, w_bler = 0.25, 0.55, 0.20
    return w_lat * u_lat + w_thr * u_thr + w_bler * u_bler


# ----------------------------------------------------------------------
@dataclass
class Outcome:
    mean_utility: float
    sla_violation_rate: float      # fraction of samples breaching latency SLA
    starvation_rate: float         # served by an unavailable link (both down)
    p95_lat_ms: float              # POOLED across all samples
    p99_lat_ms: float
    mean_thr_frac: float           # served / demand
    mean_bler: float
    ho_per_min: float
    ho_tn2ntn: int               # directional counts, as reported in D3.4 Tables 4-6
    ho_ntn2tn: int
    time_on_ntn: float
    cong_ntn_lift: float           # P(NTN | congested) / P(NTN)
    jain_fairness: float
    objective: float


def served_series(d: pd.DataFrame, serving: np.ndarray, col_suffix: str) -> np.ndarray:
    tn = d[f"tn_{col_suffix}"].to_numpy(dtype=float)
    ntn = d[f"ntn_{col_suffix}"].to_numpy(dtype=float)
    return np.where(serving == 0, tn, ntn)


def evaluate_policy(df: pd.DataFrame, policy, dt: float,
                    switch_cost: float = 0.05,
                    lam_ho: float = 0.02, lam_viol: float = 1.0,
                    lam_starve: float = 2.0) -> Outcome:
    """Run `policy` on every scenario in df and aggregate outcomes."""
    util_all, lat_all, viol_all, starve_all = [], [], [], []
    thr_frac_all, bler_all = [], []
    ho_total, n_total, ntn_samples = 0.0, 0, 0
    n_tn2ntn = n_ntn2tn = 0
    ntn_and_cong, cong_samples = 0, 0
    tn_load_acc, ntn_load_acc = [], []
    minutes = 0.0

    for sid, d in df.groupby("scenario_id"):
        d = d.sort_values("t_s").reset_index(drop=True)
        serving, ho = policy.run(d, dt) if not callable(policy) else policy(d)
        tt = str(d["traffic_type"].iloc[0])
        sla = SLA_LAT_MS[tt]
        demand = float(d["traffic_demand_mbps"].iloc[0])

        u_tn = outcome_utility(d, "tn")
        u_ntn = outcome_utility(d, "ntn")
        u = np.where(serving == 0, u_tn, u_ntn) - switch_cost * ho

        lat = served_series(d, serving, "latency_ms")
        thr = served_series(d, serving, "thr_mbps")
        bler = served_series(d, serving, "bler")
        avail = np.where(serving == 0,
                         d["tn_avail"].to_numpy(), d["ntn_avail"].to_numpy())

        util_all.append(u)
        lat_all.append(lat[avail == 1])               # tails over served samples
        viol_all.append(((lat > sla) | (avail == 0)).astype(float))
        starve_all.append((avail == 0).astype(float))
        thr_frac_all.append(np.clip(thr / max(demand, 1e-6), 0, 1))
        bler_all.append(np.where(avail == 1, bler, np.nan))

        ho_total += float(np.sum(ho))
        ho_idx = np.where(ho > 0.5)[0]
        for i in ho_idx:
            if serving[i] == 1:
                n_tn2ntn += 1
            else:
                n_ntn2tn += 1
        n_total += len(d)
        ntn_samples += int(np.sum(serving == 1))
        cong = d["tn_congested"].to_numpy() == 1
        cong_samples += int(np.sum(cong))
        ntn_and_cong += int(np.sum((serving == 1) & cong))
        minutes += len(d) * dt / 60.0

        # link loads for Jain fairness (background + this UE where serving)
        tn_load_acc.append(np.mean(d["tn_prb_util"].to_numpy()[serving == 0])
                           if np.any(serving == 0) else np.mean(d["tn_cell_load"]))
        ntn_load_acc.append(np.mean(d["ntn_prb_util"].to_numpy()[serving == 1])
                            if np.any(serving == 1) else np.mean(d["ntn_cell_load"]))

    util = np.concatenate(util_all)
    lat = np.concatenate(lat_all) if lat_all else np.array([np.nan])
    viol = float(np.mean(np.concatenate(viol_all)))
    starve = float(np.mean(np.concatenate(starve_all)))
    thr_frac = float(np.mean(np.concatenate(thr_frac_all)))
    bler = float(np.nanmean(np.concatenate(bler_all)))

    p_ntn = ntn_samples / max(n_total, 1)
    p_ntn_given_cong = ntn_and_cong / max(cong_samples, 1)
    lift = p_ntn_given_cong / p_ntn if p_ntn > 1e-9 else 0.0

    loads = np.array([np.mean(tn_load_acc), np.mean(ntn_load_acc)])
    jain = float((loads.sum() ** 2) / (2.0 * np.sum(loads ** 2))) if np.all(loads > 0) else 0.0

    ho_per_min = ho_total / max(minutes, 1e-9)
    objective = (float(np.mean(util))
                 - lam_viol * viol
                 - lam_starve * starve
                 - lam_ho * ho_per_min)

    return Outcome(
        mean_utility=float(np.mean(util)),
        sla_violation_rate=viol,
        starvation_rate=starve,
        p95_lat_ms=float(np.percentile(lat, 95)),
        p99_lat_ms=float(np.percentile(lat, 99)),
        mean_thr_frac=thr_frac,
        mean_bler=bler,
        ho_per_min=ho_per_min,
        ho_tn2ntn=n_tn2ntn,
        ho_ntn2tn=n_ntn2tn,
        time_on_ntn=p_ntn,
        cong_ntn_lift=lift,
        jain_fairness=jain,
        objective=objective,
    )


def outcome_row(name: str, o: Outcome) -> dict:
    return {"policy": name, **{k: getattr(o, k) for k in (
        "objective", "mean_utility", "sla_violation_rate", "starvation_rate",
        "p95_lat_ms", "p99_lat_ms", "mean_thr_frac", "mean_bler",
        "ho_per_min", "ho_tn2ntn", "ho_ntn2tn", "time_on_ntn",
        "cong_ntn_lift", "jain_fairness")}}
