# SLME / Predictive Double Oracle: retained December 7, 2026 experiment

> **Historical results before v1.1.** This archive retains the pre-fix T05 and T08 results.
> See the [corrected evaluation](../../library_results/v1.1/README.md). Use commit `bb0c46c` for the original code.

**Neither experimental policy established an improvement after the twelve planned paired tests were corrected. S55 remains the default.** The learned finite-game admission solver was slower than classical DO. These are our independent local results, not the authors’ reported benchmarks.

[Algorithms, primary sources, limitations and reproduction](../../../research/OPPONENT_POPULATION.md) · [LaTeX report](../../../research/opponent_population_report.tex) · [PDF](../../../research/opponent_population_report.pdf)

## Scored Hold’em results

48,000 hands: four frozen candidates × three fields × 2,000 independent deals × two seats. Heads-up no-limit cash, 100 BB, reset stacks, no rake. Each seat pair is one statistical unit. Same physical deals and seat RNG streams across candidates. Units are BB/100; brackets are marginal Student-t 95% confidence intervals.

| Opponent field | S55 | T05 existing ranges | T08 SLME | T09 population |
|---|---:|---:|---:|---:|
| S55 opponent | +0.00 [+0.00, +0.00] | -3.04 [-17.69, +11.61] | +9.11 [-6.75, +24.98] | -14.28 [-28.61, +0.05] |
| Four-style population | +31.67 [+8.03, +55.30] | +32.17 [+10.88, +53.46] | +39.76 [+17.80, +61.72] | +2.74 [-20.10, +25.58] |
| Novel parameter style | +8.42 [-16.66, +33.51] | +9.42 [-12.15, +30.99] | +1.84 [-20.91, +24.59] | -1.57 [-31.09, +27.94] |

The four-style field uses S08/S18/S23/S33, as in calibration, on entirely new deals. The novel field is a single fixed heuristic parameter configuration absent from the original eighty, not a certified unrepresentable strategy. S55 self-play cancels exactly in this duplicate protocol.

## Paired differences

Each contrast subtracts baseline and candidate results on the same independent deal pair. The adjusted p-values apply Holm’s procedure to all twelve planned contrasts. Individual intervals are not simultaneous confidence intervals.

| Field | Candidate − baseline | Difference, BB/100 [95% CI] | Holm p |
|---|---|---:|---:|
| S55 opponent | T08 − S55 | +9.11 [-6.75, +24.98] | 1.0000 |
| S55 opponent | T08 − T05 | +12.15 [+0.53, +23.78] | 0.4049 |
| S55 opponent | T09 − S55 | -14.28 [-28.61, +0.05] | 0.4570 |
| S55 opponent | T09 − T05 | -11.24 [-34.02, +11.54] | 1.0000 |
| Four-style population | T08 − S55 | +8.09 [-18.41, +34.59] | 1.0000 |
| Four-style population | T08 − T05 | +7.59 [-3.09, +18.27] | 1.0000 |
| Four-style population | T09 − S55 | -28.93 [-49.67, -8.18] | 0.0755 |
| Four-style population | T09 − T05 | -29.43 [-54.71, -4.15] | 0.2478 |
| Novel parameter style | T08 − S55 | -6.58 [-33.07, +19.91] | 1.0000 |
| Novel parameter style | T08 − T05 | -7.58 [-19.23, +4.08] | 1.0000 |
| Novel parameter style | T09 − S55 | -10.00 [-39.02, +19.02] | 1.0000 |
| Novel parameter style | T09 − T05 | -10.99 [-43.90, +21.92] | 1.0000 |

## Finite-game solver results

The 96 held-out games are separate from PPO training and validation. Three additional exact Kuhn subset tests are in the raw solver records. Every exported solution is audited against its retained matrix; the 64×64 Kuhn normal form also independently recovers value −1/18.

| Method | Mean admissions, 96 fresh games | Mean solver time (ms) | Admissions, 80-policy matrix | Solver time there (ms) |
|---|---:|---:|---:|---:|
| Classical DO | 4.02 | 8.60 | 49 | 210.61 |
| Local learned PDO | 5.58 | 14.37 | 58 | 356.79 |
| Random candidate admission | 7.95 | 18.66 | 85 | 630.12 |

The PPO training cost was 53.32 seconds on this CPU, separate from solver timings. The empirical population needed 151,680 simulation hands before any solver ran. Matrix-entry accesses therefore do not measure saved simulation queries. A near-zero gap certifies only this noisy finite payoff matrix, not full Hold’em or unknown true payoffs.

## Inference and latency

SLME’s held-out public-action log score gains 0.003183 nats/hand over a uniform style prior on 500 new partial histories. This is predictive evidence, not a win-rate claim. A controlled representable mixture recovers 0.75/0.25 weights.

| Field | Policy | Decisions | p50 (ms) | p95 (ms) |
|---|---|---:|---:|---:|
| S55 opponent | S55 | 4727 | 0.009 | 0.180 |
| S55 opponent | T05 | 4776 | 0.872 | 2.369 |
| S55 opponent | T08 | 4713 | 7.757 | 17.790 |
| S55 opponent | T09 | 4599 | 0.579 | 0.945 |
| Four-style population | S55 | 4629 | 0.011 | 0.247 |
| Four-style population | T05 | 4626 | 0.881 | 3.133 |
| Four-style population | T08 | 4577 | 8.154 | 21.020 |
| Four-style population | T09 | 4537 | 0.698 | 0.957 |
| Novel parameter style | S55 | 5183 | 0.010 | 0.223 |
| Novel parameter style | T05 | 5182 | 1.126 | 3.193 |
| Novel parameter style | T08 | 5139 | 9.135 | 22.200 |
| Novel parameter style | T09 | 5049 | 0.552 | 0.918 |

Policy-call timings were collected under four-worker load on the recorded Linux host. They exclude capture, OCR, UI, cold start and networking; they are not end-to-end response guarantees. T08 is materially slower than T05 in these calls. T09’s first call includes constructing its selected heuristic.

## Evidence and audit

- `hands.csv.gz`: all scored raw chip results, field/candidate/deal/seat and seed; deterministic gzip.
- `benchmark.json`: all intervals, paired tests, policy paths, timings, environment and asset/data hashes.
- `source_snapshot.zip`: source files and the pre-existing preflop/range assets needed to reproduce this dated experiment.
- `population.npz` / `population_meta.json`: all 151,680 raw training outcomes and the reconstructed antisymmetric payoff matrix.
- `calibration.json`: only learner cards and public observations; opponent hole cards are absent. `calibration_likelihoods.npz` permits independent EM replay.
- `solver_test.json`: full held-out matrices, solution distributions, gaps, traces and timings for all three solvers.
- `range_test.npz` / `range_test.json`: new partial-history likelihoods and predictive scores.
- Frozen style tables, profile, PPO actor/critic checkpoint, training log and population mixture ship under `poker_lab/pokerlab/research/`.

The read-only audit reconstructs the population matrix, recomputes every scored confidence interval and adjusted comparison, replays EM, checks all solver gaps, and verifies retained hashes. No online game was accessed. Other historical experiment outputs remain unchanged.
