"""
tsv7.optimize — cross-entropy method (CEM) over the DelayClassPolicy
parameters, scored on the FIXED outcome objective with absolute SLA
guardrails.

Why this replaces Dirichlet weight search:
  * the tuned quantities (thresholds, TTTs, margins) parameterise a policy,
    not the objective — so the search cannot game its own score;
  * CEM exploits structure (elite refitting) instead of i.i.d. sampling;
  * guardrails are absolute (SLA-anchored), never baseline-relative, so a
    TN-favouring baseline cannot re-lock the search onto TN.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

from .policies import DelayClassPolicy
from .evaluate import evaluate_policy, Outcome

# parameter vector: [theta_off, theta_ret_frac, ttt_up, ttt_dn,
#                    sens_lat_margin, min_dwell_frac]
# theta_ret is parameterised as a FRACTION of theta_off, guaranteeing
# theta_ret < theta_off (hysteresis) by construction.
P_LO = np.array([0.55, 0.40, 0.2, 0.5, 0.6, 0.00])
P_HI = np.array([0.97, 0.95, 5.0, 8.0, 1.5, 0.40])


def params_to_policy(p: np.ndarray) -> DelayClassPolicy:
    theta_off = float(p[0])
    return DelayClassPolicy(
        theta_off=theta_off,
        theta_ret=float(p[1]) * theta_off,
        ttt_up_s=float(p[2]),
        ttt_dn_s=float(p[3]),
        sens_lat_margin=float(p[4]),
        min_dwell_frac=float(p[5]),
        name="delay_class_opt",
    )


@dataclass
class Guardrails:
    """Absolute SLA guardrails — candidates breaching them are rejected."""
    max_sla_violation_rate: float = 0.25
    max_ho_per_min: float = 3.0
    max_starvation_rate: float = 0.08

    def ok(self, o: Outcome) -> bool:
        return (o.sla_violation_rate <= self.max_sla_violation_rate
                and o.ho_per_min <= self.max_ho_per_min
                and o.starvation_rate <= self.max_starvation_rate)


def cem_optimize(df_train: pd.DataFrame, dt: float,
                 n_iter: int = 8, pop: int = 24, elite_frac: float = 0.25,
                 guardrails: Guardrails | None = None,
                 seed: int = 0, verbose: bool = True):
    """Returns (best_policy, best_outcome, history_df)."""
    rng = np.random.default_rng(seed)
    guardrails = guardrails or Guardrails()
    n_elite = max(2, int(pop * elite_frac))

    mu = 0.5 * (P_LO + P_HI)
    sigma = 0.5 * (P_HI - P_LO)

    best = None        # (objective, params, outcome)
    history = []

    for it in range(n_iter):
        cand = rng.normal(mu, sigma, size=(pop, len(mu)))
        cand = np.clip(cand, P_LO, P_HI)
        scored = []
        for p in cand:
            pol = params_to_policy(p)
            o = evaluate_policy(df_train, pol, dt)
            feasible = guardrails.ok(o)
            # infeasible candidates get a large penalty but still rank,
            # so the search can climb back into the feasible region
            score = o.objective - (0.0 if feasible else 5.0)
            scored.append((score, p, o, feasible))
            if feasible and (best is None or o.objective > best[0]):
                best = (o.objective, p.copy(), o)

        scored.sort(key=lambda x: -x[0])
        elites = np.stack([s[1] for s in scored[:n_elite]])
        mu = elites.mean(axis=0)
        sigma = elites.std(axis=0) + 1e-3
        pass_rate = np.mean([s[3] for s in scored])
        history.append({"iter": it, "best_obj": scored[0][0],
                        "mean_obj": np.mean([s[0] for s in scored]),
                        "pass_rate": pass_rate, **{f"mu_{i}": mu[i] for i in range(len(mu))}})
        if verbose:
            print(f"  CEM iter {it}: best={scored[0][0]:+.4f} "
                  f"mean={np.mean([s[0] for s in scored]):+.4f} pass={pass_rate:.0%}")

    if best is None:                       # nothing feasible — return best raw
        score, p, o, _ = max(scored, key=lambda x: x[0])
        best = (o.objective, p, o)

    return params_to_policy(best[1]), best[2], pd.DataFrame(history)
