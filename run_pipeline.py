"""
run_pipeline.py — end-to-end V7 pipeline.

  1. Generate train/test scenario sets (TN congestion + outages,
     NTN pass windows + rain fade).
  2. Fit FROZEN quantile normalization bounds on the train split only.
  3. Evaluate baselines on the test split:
        tn_only        — lower bound
        score (legacy) — old MECON weighted-score policy
        delay_class    — paper-style policy, default parameters
  4. CEM-optimize the delay-class policy on train (outcome objective +
     absolute SLA guardrails), evaluate on test.
  5. Compute the ORACLE upper bound on test.
  6. Print the comparison table + the two health diagnostics:
        - oracle time_on_ntn > 0  (environment sanity)
        - cong_ntn_lift >> 1      (offload happens for the right reason)

Usage:
    python run_pipeline.py [--scenarios 24] [--duration 600] [--quick]
"""

from __future__ import annotations

import argparse
import os
import numpy as np
import pandas as pd

from tsv7.env import generate_dataset
from tsv7.normalization import Bounds
from tsv7.policies import (TNOnlyPolicy, ScorePolicy, DelayClassPolicy,
                           D34NSSPolicy, LEGACY_WEIGHTS)
from tsv7.evaluate import evaluate_policy, outcome_row
from tsv7.oracle import oracle_policy
from tsv7.optimize import cem_optimize, Guardrails

DT = 0.2  # 5 Hz


def per_traffic_score_policy(df):
    """Wrap the legacy score policy so each scenario uses its class weights."""
    class _Wrapper:
        name = "score_legacy"

        def run(self, d, dt):
            tt = str(d["traffic_type"].iloc[0])
            return ScorePolicy(LEGACY_WEIGHTS[tt]).run(d, dt)
    return _Wrapper()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", type=int, default=24)
    ap.add_argument("--duration", type=float, default=600.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--outdir", default="out")
    ap.add_argument("--quick", action="store_true", help="small/fast run")
    ap.add_argument("--sweep", action="store_true",
                    help="reproduce the D3.4 Tables 4-6 offset/time-offset sweep")
    args = ap.parse_args()
    if args.quick:
        args.scenarios, args.duration = 12, 300.0

    os.makedirs(args.outdir, exist_ok=True)

    # ---------------- 1. data ----------------
    print(f"Generating {args.scenarios} train + {args.scenarios // 2} test "
          f"scenarios of {args.duration:.0f}s ...")
    df_train = generate_dataset(args.scenarios, args.duration, seed=args.seed)
    df_test = generate_dataset(max(args.scenarios // 2, 4), args.duration,
                               seed=args.seed + 1000)

    # quick environment sanity print
    for name, df in (("train", df_train), ("test", df_test)):
        print(f"  [{name}] congested: {df['tn_congested'].mean():.1%}  "
              f"tn_avail: {df['tn_avail'].mean():.1%}  "
              f"ntn_avail: {df['ntn_avail'].mean():.1%}")

    # ---------------- 2. frozen normalization ----------------
    bounds = Bounds.fit_quantiles(df_train)
    bounds.save(os.path.join(args.outdir, "normalization_bounds.json"))
    df_train = bounds.transform(df_train)
    df_test = bounds.transform(df_test)
    df_train.to_csv(os.path.join(args.outdir, "train_dataset.csv"), index=False)
    df_test.to_csv(os.path.join(args.outdir, "test_dataset.csv"), index=False)

    # ---------------- 2b. optional D3.4 Tables 4-6 sweep ----------------
    if args.sweep:
        print("\nD3.4 offset/time-offset sweep (steering counts per service) ...")
        sweep_rows = []
        for tt, dft in df_test.groupby("traffic_type"):
            for off in (0.10, 0.15, 0.20):
                for toff in (1.0, 2.0, 3.0, 4.0):
                    o = evaluate_policy(dft, D34NSSPolicy(off, toff), DT)
                    sweep_rows.append({"service": tt, "handover_offset_pct": int(off * 100),
                                       "time_offset_s": toff,
                                       "TN->NTN": o.ho_tn2ntn, "NTN->TN": o.ho_ntn2tn,
                                       "sla_violation_rate": round(o.sla_violation_rate, 4),
                                       "time_on_ntn": round(o.time_on_ntn, 4)})
        sweep = pd.DataFrame(sweep_rows)
        sweep.to_csv(os.path.join(args.outdir, "d34_offset_sweep.csv"), index=False)
        print(sweep.to_string(index=False))

    # ---------------- 3. baselines ----------------
    rows = []
    print("\nEvaluating baselines on TEST ...")
    for name, pol in [
        ("tn_only", TNOnlyPolicy()),
        ("score_legacy", per_traffic_score_policy(df_test)),
        ("d34_nss", D34NSSPolicy(handover_offset=0.10, time_offset_s=2.0)),
        ("delay_class_default", DelayClassPolicy()),
    ]:
        o = evaluate_policy(df_test, pol, DT)
        rows.append(outcome_row(name, o))
        print(f"  {name:22s} obj={o.objective:+.4f} viol={o.sla_violation_rate:.1%} "
              f"ntn={o.time_on_ntn:.1%} lift={o.cong_ntn_lift:.1f}x")

    # ---------------- 4. CEM optimization ----------------
    print("\nCEM-optimizing delay-class policy on TRAIN ...")
    best_pol, train_outcome, hist = cem_optimize(
        df_train, DT,
        n_iter=4 if args.quick else 8,
        pop=12 if args.quick else 24,
        guardrails=Guardrails(),
        seed=args.seed,
    )
    hist.to_csv(os.path.join(args.outdir, "cem_history.csv"), index=False)
    print(f"  best params: theta_off={best_pol.theta_off:.3f} "
          f"theta_ret={best_pol.theta_ret:.3f} ttt_up={best_pol.ttt_up_s:.2f}s "
          f"ttt_dn={best_pol.ttt_dn_s:.2f}s margin={best_pol.sens_lat_margin:.2f} "
          f"min_dwell={best_pol.min_dwell_frac:.2f}")

    o = evaluate_policy(df_test, best_pol, DT)
    rows.append(outcome_row("delay_class_optimized", o))
    print(f"  TEST: obj={o.objective:+.4f} viol={o.sla_violation_rate:.1%} "
          f"ntn={o.time_on_ntn:.1%} lift={o.cong_ntn_lift:.1f}x")

    # ---------------- 5. oracle ----------------
    print("\nComputing ORACLE upper bound on TEST ...")
    o_oracle = evaluate_policy(df_test, oracle_policy, DT)
    rows.append(outcome_row("oracle", o_oracle))

    # ---------------- 6. report ----------------
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(args.outdir, "results.csv"), index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda v: f"{v:.4f}")
    print("\n" + "=" * 100)
    print(table.to_string(index=False))
    print("=" * 100)

    # diagnostics
    print("\nDiagnostics:")
    if o_oracle.time_on_ntn < 0.01:
        print("  [FAIL] Oracle never uses NTN -> the environment gives NTN no "
              "role; revisit congestion/outage settings.")
    else:
        print(f"  [OK]   Oracle uses NTN {o_oracle.time_on_ntn:.1%} of the time "
              f"-> NTN has genuine value in this environment.")
    util_gap = o_oracle.mean_utility - o.mean_utility
    print(f"  [INFO] Oracle bounds mean utility: {o_oracle.mean_utility:.4f} vs "
          f"optimized {o.mean_utility:.4f} (gap {util_gap:+.4f}); oracle/policy "
          f"NTN usage: {o_oracle.time_on_ntn:.1%} / {o.time_on_ntn:.1%}.")
    if o.cong_ntn_lift > 1.5:
        print(f"  [OK]   NTN usage is {o.cong_ntn_lift:.1f}x more likely during TN "
              f"congestion -> offload is happening for the right reason.")
    else:
        print(f"  [WARN] cong_ntn_lift={o.cong_ntn_lift:.1f} -> NTN usage is not "
              f"congestion-driven; inspect policy/objective.")


if __name__ == "__main__":
    main()
