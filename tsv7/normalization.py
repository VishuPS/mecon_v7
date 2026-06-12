"""
tsv7.normalization — FROZEN KPI normalization.

Replaces the legacy per-episode MinMaxScaler (which destroyed cross-network
and cross-episode comparability). Bounds are either:

  * engineering defaults (3GPP-informed fixed ranges), or
  * 5th/95th quantiles fitted ONCE on a pooled training split, then frozen.

`Bounds.transform(df)` adds {tn,ntn}_u_{kpi} columns. Identical bounds are
used for TN and NTN wherever the KPI is physically comparable (latency,
throughput vs demand, BLER); radio KPIs keep per-network bounds because
the operating ranges genuinely differ.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd

# (column suffix, direction) — direction "higher" means higher raw is better
KPI_SPECS = [
    ("rsrp_dbm", "higher"),
    ("sinr_db", "higher"),
    ("thr_mbps", "higher"),
    ("prb_util", "lower"),
    ("bler", "lower"),
    ("latency_ms", "lower"),
]

ENGINEERING_DEFAULTS = {
    # per-network radio bounds; shared outcome bounds
    "tn_rsrp_dbm": (-120.0, -65.0), "ntn_rsrp_dbm": (-130.0, -75.0),
    "tn_sinr_db": (-5.0, 30.0),     "ntn_sinr_db": (-5.0, 25.0),
    "tn_thr_mbps": (0.0, 10.0),     "ntn_thr_mbps": (0.0, 10.0),
    "tn_prb_util": (0.0, 1.0),      "ntn_prb_util": (0.0, 1.0),
    "tn_bler": (0.0, 0.5),          "ntn_bler": (0.0, 0.5),
    "tn_latency_ms": (5.0, 300.0),  "ntn_latency_ms": (5.0, 300.0),
}


@dataclass
class Bounds:
    table: dict  # column -> (lo, hi)

    # ----- construction -----
    @classmethod
    def engineering(cls) -> "Bounds":
        return cls(dict(ENGINEERING_DEFAULTS))

    @classmethod
    def fit_quantiles(cls, df_train: pd.DataFrame, q_lo: float = 0.05,
                      q_hi: float = 0.95, shared_outcomes: bool = True) -> "Bounds":
        """Fit once on pooled training data; only AVAILABLE samples count."""
        table = {}
        for suffix, _direction in KPI_SPECS:
            for net in ("tn", "ntn"):
                col = f"{net}_{suffix}"
                mask = df_train[f"{net}_avail"] == 1
                x = df_train.loc[mask, col].to_numpy(dtype=float)
                lo, hi = float(np.quantile(x, q_lo)), float(np.quantile(x, q_hi))
                if hi - lo < 1e-9:
                    hi = lo + 1e-6
                table[col] = (lo, hi)
        if shared_outcomes:
            # outcome KPIs get ONE shared scale so cross-network comparison
            # is meaningful (this is the fairness fix done correctly)
            for suffix in ("thr_mbps", "latency_ms", "bler", "prb_util"):
                lo = min(table[f"tn_{suffix}"][0], table[f"ntn_{suffix}"][0])
                hi = max(table[f"tn_{suffix}"][1], table[f"ntn_{suffix}"][1])
                table[f"tn_{suffix}"] = (lo, hi)
                table[f"ntn_{suffix}"] = (lo, hi)
        return cls(table)

    # ----- application -----
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for suffix, direction in KPI_SPECS:
            for net in ("tn", "ntn"):
                col = f"{net}_{suffix}"
                lo, hi = self.table[col]
                x = out[col].to_numpy(dtype=float)
                u = (x - lo) / (hi - lo)
                if direction == "lower":
                    u = 1.0 - u
                # unavailable -> utility 0 regardless
                u = np.where(out[f"{net}_avail"].to_numpy() == 1,
                             np.clip(u, 0.0, 1.0), 0.0)
                key = suffix.split("_")[0] if suffix != "latency_ms" else "lat"
                out[f"{net}_u_{key}"] = u
        return out

    # ----- persistence -----
    def save(self, path: str):
        with open(path, "w") as f:
            json.dump(self.table, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "Bounds":
        with open(path) as f:
            return cls({k: tuple(v) for k, v in json.load(f).items()})
