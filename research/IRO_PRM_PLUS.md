# IRO-PRM+: an offline latest-strategy experiment

[Li and Huang, *Linear Last-Iterate Convergence of Single-Call Scale-Invariant
Regret Matching*, arXiv:2611.36410v1](https://arxiv.org/abs/2611.36410v1),
November 26, 2026. **Preprint, not verified as peer-reviewed.** The formal
analysis is for two-player zero-sum matrix games; the poker experiments are
heads-up fixed-bet Kuhn and Leduc. They do not establish full no-limit hold'em
or multiplayer performance.

## Paper evidence and availability

The authors report 240 random matrix games, with all 163 rank-unique mixed
equilibrium cases certified below their stability threshold. Their appendix
reports Kuhn NashConv below 1e-8 in 114 iterations; alternating IRO-PRM+ stays
below that threshold after 52,978 Leduc iterations. Leduc oscillates early, and
the extensive-form theoretical extension remains open. These are **author
results, not independently reproduced results from this project**. Comparisons
with RM+ final iterates must not be presented as comparisons with averaged CFR+.

The paper refers to released code, but an official repository for this
single-call variant and a full-NLHE checkpoint were not verified as of
November 30. The related [NormCert](https://github.com/lbn187/NormCert) code is
for the earlier two-evaluation IREG-PRM+ method. No author source or policy
weights are redistributed here.

## Implementation

- [Learner](../poker_lab/pokerlab/research/iro_prm.py): previous-utility
  prediction, equal-norm shift, zero-regret initialization and equations
  (1)–(3). The accumulator uses the **unclipped** played vector.
- [Solver](../poker_lab/pokerlab/research/solver.py): one learner per private
  bucket/public-history information set. The alternating schedule has the row
  player play, then the column player observe and play, then the row observe.
  Each player evaluates its counterfactual utilities once per round.
- [Experiment](../poker_lab/pokerlab/research/last_iterate.py): sequential
  equal-wall-time training against CFR+ and PDCFR+ (the R06 method), independent
  latest and averaged snapshots, exact reduced-game best-response diagnostics,
  persistent array memory, and frozen-policy matches against heuristic S55.
- [Tests](../poker_lab/tests_research/test_last_iterate.py): independent
  numerical shift calculation, a hand-calculated update that detects premature
  clipping, scale invariance, a known matrix equilibrium, Kuhn's known value,
  game-engine legality and private-information boundaries, deal-level inference,
  and an audit of the retained experiment.

The solver name is `iro_prm_plus`; the CLI lets you select it with
`--algorithms iro_prm_plus`. It is an **offline experimental option**, not a new
GUI strategy ID. The six shipped research policies, their frozen model and
S55 default are unchanged. IRO latest means the last profile actually played;
normalizing its post-update regrets would be a different output. The CFR+
and PDCFR+ latest baselines use their native post-update policies.

## Run and inspect

Install the root pinned requirements, then run from the repository root:

```bash
PYTHONPATH=poker_lab python -m pokerlab.research.last_iterate \
  --seconds-per-context 1 --pairs 2500 --workers 1 \
  --output /tmp/pokerlab-iro-experiment

# Or only train/evaluate the new method, with both policy views:
PYTHONPATH=poker_lab python -m pokerlab.research.last_iterate \
  --algorithms iro_prm_plus --seconds-per-context 1 --pairs 2500 \
  --output /tmp/pokerlab-iro-only

make test-research
```

The default comparison trains all three methods at six stack-to-pot ratios
(.5, 1, 2, 4, 8, 16) with 12 private buckets. The budget excludes initialization
and exact diagnostic evaluation. A completed iteration can overrun the budget;
actual elapsed times and iteration counts are retained. Each method's native
average is used: uniform own-reach averaging for IRO, linear for CFR+, and the
existing discounted average for PDCFR+. This is not an averaging-schedule
ablation. Array memory includes the diagnostic average; no memory saving from
discarding that average is claimed.

[Retained results and reproduction commands](../poker_lab/research_results/iro_prm_2026_11/README.md)
include frozen policies, raw duplicate-deal hands, environment and source
hashes. Reuse the frozen policies for identical seeded outcomes; time-budgeted
retraining may stop at different iteration counts. Output directories must be
empty to retain prior evidence.

Evaluation is local, heads-up no-limit hold'em with 100 BB reset stacks and no
rake. Evaluation seeds enter neither training nor model selection. Each
shuffled deal is replayed in both seats; those repetitions are one statistical
unit. Latest-minus-average comparisons use paired deal units. Marginal 95%
Student t intervals are exploratory, and Holm p-values cover all six S55
matchups plus three latest-minus-average comparisons in the default run.

No posterior opponent ranges, future-street values or full-poker convergence
guarantees are added. All playing outcomes include the adapter's explicit S55
fallback. This experiment tests our abstraction and implementation, and does
not measure capture, OCR, GUI or online decision latency.
