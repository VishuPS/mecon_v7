# tsv7 — TN/NTN Traffic Steering, V7 redesign

A clean-room replacement for the MECON traffic-steering pipeline. It is built
around one diagnosis: in the legacy simulators, **TN was strictly better than
NTN at every sample**, so "all traffic ends up on TN" was the *correct* answer
to a broken question. V7 fixes the environment first, then the policy, then
the objective — and ships a diagnostic that tells you which of the three is at
fault if NTN usage ever collapses again.

## Layout

```
tsv7/
  env.py            # V7 environment: TN congestion + outages, NTN pass windows + rain fade
  normalization.py  # FROZEN bounds (engineering or train-quantile), never per-episode
  policies.py       # tn_only / legacy score / delay-class congestion-triggered policy
  oracle.py         # clairvoyant DP upper bound (the environment-sanity diagnostic)
  evaluate.py       # outcome-only objective, pooled tails, Jain fairness, congestion lift
  optimize.py       # CEM over policy parameters with absolute SLA guardrails
run_pipeline.py     # end-to-end: generate -> normalize -> baselines -> CEM -> oracle -> report
```

Run: `python run_pipeline.py` (or `--quick` for a fast smoke test). Outputs
land in `out/`: train/test CSVs, frozen bounds JSON, CEM history, results table.

## How each legacy problem is addressed

| Legacy problem | V7 mechanism |
|---|---|
| TN always wins → NTN never used | TN carries a Gilbert-Elliott **background cell load**; during congestion episodes per-UE capacity collapses and queueing latency breaches SLA, so NTN wins on *real outcomes*. TN also has outage/coverage-hole intervals (`tn_avail=0`). |
| Optimizer games its own score (PRB weight → 0.9) | The objective lives in `evaluate.py` and is defined **only on fixed outcome KPIs** (SLA violations, served throughput, BLER, HOs, starvation). The tuned quantities are *policy parameters* (thresholds, TTTs), which cannot inflate the objective by construction. |
| Per-episode MinMaxScaler destroys comparability | `Bounds.fit_quantiles` fits 5/95% bounds **once on the train split, then freezes them**; outcome KPIs share one scale across TN/NTN. Engineering defaults available as an alternative. |
| Baseline-relative guardrails re-lock TN | Guardrails in `optimize.py` are **absolute SLA caps** (violation rate, HO/min, starvation), never "don't regress vs the TN baseline". |
| β (NTN premium) as a patch | Deleted. With congestion in the data, NTN usage emerges because it minimizes violations — no bribe needed. |
| Single shared weight vector can't express asymmetry | The **delay-class policy** (from the hybrid-backhaul flow-steering paper, ICCA'22) is asymmetric by design: delay-sensitive traffic anchors to TN and leaves only on persistent SLA violation; delay-tolerant traffic offloads when **predicted** TN load crosses θ_off and returns below θ_ret, with asymmetric TTT up/down and a min-dwell gate so it never lands on a setting satellite. |
| Mean-of-p95s is not a p95 | Latency tails are **pooled across all served samples** before taking percentiles. |
| Fixed-seed latency jitter; fake fading correlation | Jitter uses the scenario RNG; fading is a genuine AR(1) process on fading power in dB. |
| Naive i.i.d. Dirichlet search | **Cross-entropy method** (elite refitting) over the 6 policy parameters, ~8 iterations of 24 candidates. |
| No way to tell environment-broken from policy-weak | **Oracle** (`oracle.py`): clairvoyant DP with switch cost on the outcome utility. If the oracle's time-on-NTN ≈ 0, the environment gives NTN no role — no optimizer can help. Plus the **congestion lift** P(NTN | TN congested)/P(NTN): the signature that offload happens for the right reason. |

## Representative full-run results (24 train / 12 test scenarios, 600 s)

| policy | objective | SLA viol. | time on NTN | congestion lift |
|---|---|---|---|---|
| tn_only | 0.804 | 10.0% | 5.0% (forced only) | 0.9× |
| score_legacy (old MECON weights) | 0.784 | 8.3% | 34.6% | 1.2× |
| delay_class default | 0.815 | 7.3% | 13.7% | 4.2× |
| **delay_class CEM-optimized** | **0.819** | **7.3%** | 12.2% | **4.4×** |
| oracle (upper bound on utility) | — | 7.1% | 9.3% | 2.9× |

Read-out: the legacy score policy drags a third of traffic onto NTN with no
congestion correlation (lift 1.2×) and the *worst* objective — the old failure
mode, reproduced as a baseline. The delay-class policy cuts SLA violations by
~27% vs TN-only while using NTN sparingly and almost exclusively during
congestion (lift 4.4×), approaching the oracle's utility.


## D3.4 compliance mapping (MECON deliverable "Intelligent Traffic Steering over TN and NTN", Dec 2025)

tsv7 implements the algorithmic content of D3.4 and extends it with outcome-based
evaluation. The mapping, section by section:

| D3.4 element | tsv7 implementation |
|---|---|
| Sec. 5.3.1 weight-based NSS, min-max per-service per-network ranges | `policies.D34NSSPolicy` with `D34_RANGES` / `D34_WEIGHTS` taken verbatim from Tables 1-3 (units adapted: PRB and BLER as fractions; per-UE throughput normalized to 1.2x demand since the tables quote per-cell Gbps — documented deviation) |
| Sec. 5.3.2 / 5.3.4 handover offset (multiplicative, e.g. 1.10x) + time offset (1-4 s) | `D34NSSPolicy.handover_offset`, `.time_offset_s`; switch requires NSS_cand >= (1+offset) * NSS_serving persisting for the full time offset |
| Sec. 5.5 simulation environment: TN 3.5 GHz / 100 MHz, NTN 18 GHz Ka / 50 MHz | `env.TNConfig` / `env.NTNConfig` defaults; Ka-band rain fade per the ITU-R P.618 regime D3.4 cites |
| Sec. 5.5/5.6 three services: data/video (eMBB), voice & real-time (URLLC), IoT/telemetry (mMTC) | `env.DATA_VIDEO`, `env.VOICE_RT`, `env.IOT` traffic classes |
| Sec. 5.9 Tables 4-6: steering counts vs (offset, time offset) | `python run_pipeline.py --sweep` regenerates the same table format (out/d34_offset_sweep.csv), per service, offsets {10,15,20}% x time offsets {1-4} s, with directional TN->NTN / NTN->TN counts — plus the outcome KPIs the deliverable's tables omit (SLA violation rate, time on NTN) |
| Sec. 4.1 "If TN load > 80% ..." / "If TN congestion level > threshold for T seconds ..." / "if latency-sensitive, prefer TN unless TN is unavailable" | These rule examples are exactly the `DelayClassPolicy`: theta_off on predicted load, TTT as the T-seconds persistence, delay-class anchoring, availability fallback |
| Sec. 3.3.3 ML role: NON-INTRUSIVE ADVISORY — suggests rule/threshold refinements, never makes runtime decisions; replay comparison (no rules / manual rules / suggested rules) | The CEM optimizer tunes only rule parameters offline; the replay triad maps to `tn_only` / `delay_class_default` / `delay_class_optimized` in the results table |
| Sec. 4.2 evaluation KPIs (latency RTT, throughput, packet loss, resource utilization/load balancing, continuity) | `evaluate.Outcome`: pooled p95/p99 latency, throughput fraction, BLER, Jain fairness over link loads, HO rates, starvation |

What tsv7 adds beyond D3.4: the congestion-driven environment (so NTN has
genuine value to detect), the frozen normalization discipline, the outcome-based
objective that cannot be gamed by weight choice, the oracle upper bound, and the
congestion-lift diagnostic. In the reference run the verbatim D3.4 NSS policy
cuts SLA violations vs TN-only (11.6% -> 8.6%) but shows congestion lift of only
~1.6x at 26% NTN time, while the delay-class policy reaches a similar violation
rate (8.4-9.3%) using half the NTN time at ~4x lift — a result you can feed back
to the consortium as a candidate refinement for the next iteration of the xApp
rule table, delivered through exactly the advisory channel D3.4 specifies.

## Extending

* Real datasets: anything with the column contract of `env.synth_scenario`
  (incl. `tn_avail`, `ntn_avail`, `tn_cell_load`, `tn_congested`) drops in.
* ML load prediction: replace `EWMALoadPredictor` in `policies.py` with a
  learned forecaster — the policy interface doesn't change.
* The emitted `tn_u_cong`, `ntn_u_cov/elev/dwell` columns are compatible with
  the v6 dual-weight optimizer if you want to benchmark it against the
  delay-class policy on this environment.
