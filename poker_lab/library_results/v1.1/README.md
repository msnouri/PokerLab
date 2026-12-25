# PokerLab v1.1 · weighted river equity and paired benchmarks

S55 remains the default. This release corrects how the agent applies its
opponent model. No policy was retuned. All results use offline simulations
against internal opponents. Replaying historical seeds measures how the
software changed on known deals. Generalization needs fresh opponents and deals.

## What changed on the river

With one opponent left, the previous evaluator counted each retained holding
equally. The new calculation removes blocked cards and sums the probability
mass of winning hands plus half the mass of ties, divided by total legal mass.
It keeps all positive weights, including small ones. This is exact for the
supplied range. The range itself is estimated. Earlier streets and pots with
multiple opponents still use sampling.

In [calibration hand 99](../../research_results/opponent_population_2026_12/calibration.json),
A♠ 4♠ faced 150 into a pot already containing 382 on 9♦ A♦ K♦ T♥ Q♣.
The price was 28.20%. The old estimate was 63.54%. The weighted result is
24.45%, changing T05's call to a fold. The [regression test](../../tests/test_ranges.py)
uses only the observation before that decision.

## Cash results

Each entry is the paired difference from S55 in big blinds per 100 hands,
plus or minus the marginal 95% interval half-width. The six-player table
uses five fixed mixed-field opponents. Heads-up play is against S55.
Stacks reset every hand and there is no rake.

| Policy | Six players, 100 BB | Six players, 15 BB | Heads-up, 100 BB | Heads-up, 12 BB |
|---|---:|---:|---:|---:|
| T01 | +0.00 ± 0.00 | +0.06 ± 0.04 | +0.00 ± 0.00 | +2.27 ± 3.90 |
| T02 | -6.90 ± 6.04 | -1.25 ± 2.26 | +5.51 ± 5.00 | +2.48 ± 1.14 |
| T03 | -98.28 ± 21.18 | -12.17 ± 3.81 | -4.76 ± 13.11 | -1.40 ± 3.48 |
| T04 | -76.40 ± 19.29 | -6.56 ± 4.00 | +0.79 ± 13.45 | +0.74 ± 4.73 |
| T05 | +29.26 ± 13.63 | +4.10 ± 2.94 | +14.20 ± 10.53 | +2.07 ± 2.77 |
| T07 | +58.47 ± 18.79 | +0.77 ± 4.96 | +37.40 ± 14.47 | +15.83 ± 4.10 |

Each of seven policies played 64,000 hands across four formats. For each
format, 4,000 deals were replayed from every seat. We subtract the S55
outcome for the same seat and deal, average the seat differences within each
deal, then apply a two-sided Student t interval with 3,999 degrees of freedom.
This allows seat outcomes to be correlated. The number of independent units
is 4,000 per format. The intervals are descriptive and do not account for
selecting the best of many policies. T07 was tuned on the six-player 100 BB
opponent population before the fix.

[Summary](benchmark.json) · [Seat outcomes](chips.npz) · [Historical summary](../benchmark.json)

The NPZ archive uses integer chip matrices indexed by deal and seat, one
per format and policy. The big blind is 20 chips. The summary records the
seed rule and raw file digest. The historical summary has no per-deal data,
so its point estimates can be compared but a paired interval for the change
cannot be recovered from that summary alone.

## Heads-up research replay

We reran T05 and T08 for 24,000 hands in total and reused 24,000 unchanged
S55 and T09 control hands from the [December study](../../research_results/opponent_population_2026_12/README.md).
Every comparison uses 2,000 duplicate deals per field and 100 BB stacks.

| Opponent | T05 change from old T05 | T08 change from old T08 |
|---|---:|---:|
| S55 | +2.38 [−6.29, +11.05] | +4.77 [−2.78, +12.33] |
| Four training styles | +4.98 [−3.33, +13.29] | +4.25 [−3.54, +12.04] |
| One unfamiliar style | +1.43 [−3.29, +6.14] | +5.12 [−2.80, +13.04] |

All six exploratory 95% paired intervals in BB/100 include zero. In the
original family of twelve comparisons, neither T08 nor T09 demonstrated an
improvement after Holm correction. The [statistics](river_replay.json)
and [new hand records](river_replay.csv.gz) are available for audit.

## Range validation and tournament pilot

[Range validation](validation.json) reused the 20,000-hand validation protocol.
Across 2,450 heads-up decisions facing a bet, mean absolute equity error was
0.1249 using the fitted ranges and 0.2260 using random hands. Against actual
opponent cards, preflop reference values use sampling and postflop values
enumerate runouts. The validation file's decision-level intervals are
descriptive because decisions can share a hand. The model was fitted to
the same population of simulated opponents.

The [tournament pilot](sng_benchmark.json) used 100 matched six-player turbo
tournament seeds per policy. Mean prize shares were 23.70% for S55, 24.55%
for T01, 30.00% for T05 and 32.10% for T06. No run hit the hand cap.
This small check covers the T06 fallback. The [older 2,000-tournament
study](../README.md) used the previous equity calculation.

## Reproduce

Use Python 3.12 and the root requirements. Run from the repository root.
The range check sets the hash seed for the sampled preflop reference.
Timings depend on the host.

```bash
export PYTHONPATH=poker_lab
out=$(mktemp -d)
python -m pokerlab.library.benchmark --deals 4000 --workers 8 --output "$out"
python -m pokerlab.research.river_replay --workers 2 --output "$out"
PYTHONHASHSEED=0 python -m pokerlab.range_fit validate --hands 20000 --workers 3 --output "$out"
python -m pokerlab.library.sng_benchmark --tournaments 100 --workers 2 --output "$out/sng_benchmark.json"
```

To verify the two retained cash studies without playing hands, run
`python scripts/verify_repository.py`. The range and tournament files
contain summaries only.
