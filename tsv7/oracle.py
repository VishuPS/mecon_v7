"""
tsv7.oracle — clairvoyant upper-bound policy via dynamic programming.

For each scenario, computes the serving sequence that maximises the summed
per-sample OUTCOME utility minus a switching cost, with full knowledge of
the future. This is the diagnostic that separates "the environment is
broken" from "the policy is weak":

    * oracle time_on_ntn ~ 0  -> NTN never helps; fix the environment.
    * oracle >> policy        -> the policy is leaving value on the table.

The per-sample outcome utility is SLA-anchored (see evaluate.outcome_utility)
and is NOT the tunable weighted score, so it cannot be gamed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluate import outcome_utility

TN, NTN = 0, 1
NEG = -1e9


def oracle_policy(d: pd.DataFrame, switch_cost: float = 0.05):
    """Viterbi-style DP over the 2-state serving sequence."""
    n = len(d)
    u = np.stack([outcome_utility(d, "tn"), outcome_utility(d, "ntn")], axis=0)  # [2,n]
    avail = np.stack([d["tn_avail"].to_numpy() == 1,
                      d["ntn_avail"].to_numpy() == 1], axis=0)
    u = np.where(avail, u, NEG)

    # forward pass
    V = np.full((2, n), NEG)
    bp = np.zeros((2, n), dtype=int)
    V[:, 0] = u[:, 0]
    # start on TN by convention if TN is up
    if avail[TN, 0]:
        V[NTN, 0] = u[NTN, 0] - switch_cost
    for k in range(1, n):
        for s in (TN, NTN):
            stay = V[s, k - 1]
            move = V[1 - s, k - 1] - switch_cost
            if stay >= move:
                V[s, k], bp[s, k] = stay + u[s, k], s
            else:
                V[s, k], bp[s, k] = move + u[s, k], 1 - s

    # backtrack
    serving = np.zeros(n, dtype=int)
    serving[-1] = int(np.argmax(V[:, -1]))
    for k in range(n - 1, 0, -1):
        serving[k - 1] = bp[serving[k], k]

    ho = np.zeros(n)
    ho[1:] = (serving[1:] != serving[:-1]).astype(float)
    return serving, ho
