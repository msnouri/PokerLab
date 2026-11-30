# IRO-PRM+ offline experiment

[Paper: Li and Huang, 2026 preprint](https://arxiv.org/abs/2611.36410v1). Independently implemented, not author code.

This is a local research-proxy experiment, not a reproduction of the paper's matrix/Kuhn/Leduc suite. No full-Hold'em equilibrium or profitability claim follows. S55 remains the GUI default.

## Held-out S55 matches: 30,000 hands

100 BB stacks reset each hand; no rake; heads-up no-limit Texas hold'em. All candidates use the same unseen deal seeds and both seats. Each seat pair is one independent observation. CIs are marginal, exploratory 95% t intervals; Holm p-values cover all 9 planned comparisons together.

| Method | Policy | bb/100 vs S55 | 95% CI | Holm p | Blueprint decisions |
|---|---|---:|---|---:|---:|
| cfr_plus | average | -16.05 | [-32.64, +0.53] | 0.2888 | 26.8% |
| cfr_plus | latest | -12.69 | [-27.87, +2.48] | 0.4046 | 26.8% |
| pdcfr_plus | average | -20.29 | [-37.41, -3.18] | 0.1208 | 26.8% |
| pdcfr_plus | latest | -11.46 | [-27.19, +4.26] | 0.4587 | 26.7% |
| iro_prm_plus | average | -24.18 | [-39.80, -8.55] | 0.022 | 26.0% |
| iro_prm_plus | latest | -17.99 | [-32.04, -3.93] | 0.09714 | 26.5% |

## Paired latest minus average

Same deal units for both policies; positive favors the latest policy.

| Method | Difference, bb/100 | 95% CI | Holm p |
|---|---:|---|---:|
| cfr_plus | +3.36 | [-2.63, +9.36] | 0.4587 |
| pdcfr_plus | +8.83 | [+1.57, +16.09] | 0.12 |
| iro_prm_plus | +6.19 | [-2.31, +14.69] | 0.4587 |

## Equal-time training in the reduced game

Sequential CPU training, same budget per method/depth; finishing one iteration may overrun it. Initialization, exact best-response diagnostics and evaluation are excluded. NashConv is exact only in this one-street, independent-uniform private-bucket game. Memory counts persistent NumPy state arrays, including the diagnostic average, not process RSS. Latest uses each solver's final stored policy; for IRO this is the last played profile, not normalized post-update regrets. CFR+/PDCFR+ use their native post-update policies.

| Method | SPR | Iterations | Seconds | Average NashConv | Latest NashConv | State KiB |
|---|---:|---:|---:|---:|---:|---:|
| cfr_plus | 0.5 | 3521 | 1.000 | 1.3858e-06 | 0.000349033 | 5.62 |
| cfr_plus | 1 | 1911 | 1.000 | 8.03879e-06 | 0.000894483 | 10.69 |
| cfr_plus | 2 | 1047 | 1.001 | 0.000241791 | 0.00210908 | 20.81 |
| cfr_plus | 4 | 737 | 1.001 | 0.00111229 | 0.0055802 | 30.94 |
| cfr_plus | 8 | 529 | 1.001 | 0.00177741 | 0.00396255 | 42.75 |
| cfr_plus | 16 | 447 | 1.001 | 0.00392242 | 0.00745383 | 49.50 |
| pdcfr_plus | 0.5 | 3108 | 1.000 | 8.68652e-12 | 5.55112e-17 | 5.62 |
| pdcfr_plus | 1 | 1737 | 1.000 | 5.99373e-06 | 7.55296e-05 | 10.69 |
| pdcfr_plus | 2 | 794 | 1.001 | 0.000477392 | 0.000824548 | 20.81 |
| pdcfr_plus | 4 | 560 | 1.001 | 0.00131988 | 0.0547379 | 30.94 |
| pdcfr_plus | 8 | 424 | 1.002 | 0.00340925 | 0.0402388 | 42.75 |
| pdcfr_plus | 16 | 393 | 1.002 | 0.0034711 | 0.0640909 | 49.50 |
| iro_prm_plus | 0.5 | 1187 | 1.000 | 0.000627003 | 2.77556e-17 | 11.25 |
| iro_prm_plus | 1 | 727 | 1.001 | 0.00250741 | 6.88878e-05 | 21.38 |
| iro_prm_plus | 2 | 388 | 1.001 | 0.00943284 | 0.0139313 | 41.62 |
| iro_prm_plus | 4 | 264 | 1.003 | 0.0246885 | 0.0256775 | 61.88 |
| iro_prm_plus | 8 | 201 | 1.001 | 0.0495892 | 0.0223582 | 85.50 |
| iro_prm_plus | 16 | 175 | 1.004 | 0.0543043 | 0.0328629 | 99.00 |

## Interpretation and reproduction

3 methods, 6 depth contexts, latest and averaged policies. IRO uses uniform own-reach averaging; CFR+ uses linear averaging and PDCFR+ its original discounted averaging. These are algorithm-native baselines, not an averaging-schedule ablation. Bet translation, no posterior opponent ranges, and no future-street values remain major limitations. Coverage and S55 fallback are included in playing outcomes. A single local training budget and one held-out sample do not establish a robust method ranking or real-world performance.

[Raw hands](hands.csv.gz) · [Frozen policies and training diagnostics](blueprints.json) · [Protocol, environment, hashes and statistics](benchmark.json).

Run from the repository root with pinned requirements installed. Use a new output directory:

```bash
PYTHONPATH=poker_lab python -m pokerlab.research.last_iterate \
  --seconds-per-context 1.0 --pairs 2500 \
  --seed-base 1661000000 --output /tmp/pokerlab-iro-rerun

# Reuse the exact frozen policies to reproduce outcomes, avoiding timing-dependent retraining:
PYTHONPATH=poker_lab python -m pokerlab.research.last_iterate \
  --blueprints poker_lab/research_results/iro_prm_2026_11/blueprints.json \
  --pairs 2500 --seed-base 1661000000 \
  --output /tmp/pokerlab-iro-frozen-rerun

PYTHONPATH=poker_lab python -m pokerlab.research.last_iterate \
  --audit poker_lab/research_results/iro_prm_2026_11
```

Wall-time retraining can change iteration counts and policies; the artifact records counts and source hashes. Frozen-policy reruns reproduce seeded outcomes. Evaluation uses local simulated hands only; no game platform, capture, GUI or online decision latency is measured.
