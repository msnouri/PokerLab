# SLME and Predictive Double Oracle experiments

> **Historical results before v1.1.** The original T05 and T08 river calculations ignored combo weights.
> See the [corrected evaluation](../poker_lab/library_results/v1.1/README.md). Use commit `bb0c46c` for the original code.

Added December 7, 2026. **T08 and T09 are selectable experiments; S55 remains
the default.** Neither new option demonstrated a reliable improvement over
S55 or the existing T05 range policy in this study after the twelve planned
paired comparisons were corrected for multiplicity. The local learned
Double Oracle needed more admissions than classical Double Oracle.

[Results and raw data](../poker_lab/research_results/opponent_population_2026_12/README.md)
and the [LaTeX](opponent_population_report.tex) / [PDF](opponent_population_report.pdf) supplement
are separate from the historical R01–R06 and IRO-PRM+ studies. Their reports
and recorded outcomes have not been replaced.

## Sources and implementation boundaries

| Primary source | Publication status | Players and betting in the paper | Available implementation | Local integration |
|---|---|---|---|---|
| Nguyen, Seo and Wang, [Scalable Opponent Strategy Estimation in Imperfect-Information Games](https://arxiv.org/abs/2611.40619v1) | Preprint, November 30, 2026; no peer-reviewed venue verified | Two-player Leduc, fixed bets; also negotiation games. No multiplayer or full no-limit Hold'em benchmark | The paper links an [anonymous author repository](https://anonymous.4open.science/r/opponent-modeling-811E/); access returned HTTP 403 here. No author code/checkpoint was used | T08: independent SLME EM optimizer, fitted full-Hold'em likelihood adapter and S55 action rules. OISR is reading only |
| Murthy, Guan, Fridovich-Keil and Topcu, [Predictive Double Oracle: Learning Strategy Admission to Accelerate Equilibrium Computation](https://arxiv.org/abs/2612.05665v1) | Preprint, December 3, 2026; no peer-reviewed venue verified | Two-player zero-sum finite games, including fixed-bet Kuhn. No multiplayer or full no-limit Hold'em benchmark | No official author code/checkpoint URL verified in the primary paper | T09: independently trained local graph actor/PPO; a frozen mixture over the 80 original heuristics, sampled once per hand |

The authors' results are distinct from ours. Nguyen et al. report very low
normalized response regret for representable library mixtures in small games,
but strong limitations when opponents fall outside the library. Murthy et al.
report 9.47 mean iterations for Kuhn-trained local Predictive-DO versus 9.97
for classical DO, with 7.70 for privileged global initialization (Table 2).
Their Kuhn improvement largely disappears at 512 strategies per player.
These results do not establish a Hold'em win rate or online profitability.

## T08: mixture estimation and ranges

For each partially observed play, let `q[n,m]` be its likelihood under library
member `m`, summing over compatible hidden hands. SLME maximizes
`sum_n log(sum_m weight[m] * q[n,m])`. Starting uniformly, the implemented EM
update averages the normalized responsibilities `weight[m] * q[n,m]`.
The latent style is fixed throughout one play. It is not resampled at each
action. The optimizer accepts only a log-likelihood table, with no card labels
or payoff argument.

The adapter fits all 80 existing heuristics using **48,000 simulated training
hands**, 600 per style. Preflop likelihoods use 13 hand-strength bands,
position, raise count and four action classes. Postflop likelihoods use the
existing 20 made-hand/draw features, street, pressure and three action
classes. Positive shrinkage handles sparse cells; basic action legality is
conditioned at inference. Bet sizing, full betting context and exact heuristic
behavior are not represented. This is a fitted approximation to the library,
not an exact behavioral-strategy implementation or a reproduction of Leduc.

Private cards are labels only when fitting the simulator's action tables.
Mixture calibration then uses **500 partial public histories** from S55
against an equal population of S08/S18/S23/S33. The calibration interface
contains only the learner's cards, the public board/actions and the opponent
seat. Opponent cards remain omitted even at showdown. EM runs for at most
2,000 iterations with a weight-change tolerance; it reaches the iteration cap
in the retained run. We do not claim the paper's optimization-gap certificate.

During a hand T08 jointly updates the style and compatible-card posterior,
then substitutes inferred range equity into S55's existing action rules.
The population prior is frozen. This version does not identify people or
refit a separate model for each opponent between hands. T05 already performs
action-conditioned range inference; its presence is why this study includes
T05 as a baseline as well as S55. Outside two-player cash play, or before any
opponent action, T08 explicitly delegates to S55.

The analytic two-style test recovers the known 0.75/0.25 mixture. On 500 new
partial histories the fitted prior improves mean action log score by about
0.00318 nats per hand over a uniform style prior. That small predictive gain
does not establish improved play or accurate recovery of individual styles.

## T09: learned finite-population admission

The implementation contains actual training, not a renamed greedy DO rule:

- A two-layer, 16-unit graph actor sees restricted strategies and candidates,
  top-three best-response rank edges, inclusion/equilibrium mass and the oracle
  gap. It does not receive full payoff values or the privileged critic inputs.
- A separate critic sees the full training matrix, payoff moments and pooled
  statistics. Conditional row/column heads permit a pass by one player while
  masking the action that would add no strategy.
- PPO uses clipped probability ratios, entropy regularization and undiscounted
  Monte Carlo returns with reward `gap reduction - 1`. Every admission makes
  progress and each solve checks the full finite-matrix best-response gap.
- Local admission starts with the same strategy pair as DO. We do not use the
  paper's globally privileged initialization.

Training uses **64 updates × 6 episodes** on newly sampled 6–12-strategy
random, cyclic/transitive and Kuhn-subset games. Twenty-four separate validation
games select the checkpoint; 96 fresh games test it. This is a small independent
training budget, different from the paper's 64-strategy training suite.
The Hold'em population matrix is never an actor-training or checkpoint-selection
input. Safe NumPy checkpoints retain the actor and critic weights; inference
parity against PyTorch and a real PPO parameter update are tested.

The Hold'em matrix separately measures all 3,160 pairs of original heuristics
with 24 duplicate deals each, both seats: **151,680 training hands**. Entries
are antisymmetrized average chip outcomes, scaled by the 100-BB stack.
This is a noisy empirical matrix, with particularly limited evidence per
matchup. The final row/column equilibrium mixtures are averaged using that
matrix's antisymmetry. T09 draws one member from the frozen mixture per hand
and keeps it for all decisions. The mixture is an equilibrium of the measured
population, not a full-Hold'em Nash policy or an estimate of true exploitability.

The engine and Agent Lab signal new hands. External state feeds may provide
an opaque public `hand_id`, or call `Agent.start_hand()` themselves. A deck
seed must never be used as that identifier. Without a reliable hand boundary,
or outside heads-up cash, T09 delegates to S55 and reports the reason.

The empirical matrix was measured up front. A smaller number of subsequent
matrix accesses would not mean fewer poker simulations. Our learned solver
was slower than DO, so there is no solver-speed advantage to advertise here.

## Use and reproduce

The Mac and Linux Agent Lab selectors expose **T08** and **T09**, with the
paper reference and scope. No model download, PyTorch install or live solver
is needed for normal GUI/bot use. T09's deployment asset is a JSON mixture;
T08's compact likelihood tables ship with the application. The registry now
has 95 options: 80 heuristics, six R-series and nine T-series policies.

From the repository root, inspect the retained evidence or rerun the frozen
policies on the same deterministic held-out protocol:

```bash
python -m pip install -r requirements.txt
PYTHONPATH=poker_lab python -m pokerlab.research.opponent_population_benchmark --audit

# Optional CPU training and experiment-generation dependency:
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
PYTHONPATH=poker_lab python -m pokerlab.research.opponent_population_benchmark \
  --pairs 2000 --workers 4 --output /tmp/pokerlab-frozen-replay
```

The replay directory must be fresh. The same seeds deliberately replay the
retained protocol; this is a reproducibility check, not a new independent test.
Ordinary audit and policy use require no torch. Generating the finite-game
test suite uses its training game generator and therefore requires torch.

To train from scratch, use a disposable checkout with the retained study
assets/results moved aside first. The training tools refuse to overwrite the
retained style assets, actor checkpoint or scored hands:

```bash
PYTHONPATH=poker_lab python -m pokerlab.research.style_train \
  --hands-per-style 600 --calibration-hands 500 --workers 4
PYTHONPATH=poker_lab python -m pokerlab.research.predictive_train --updates 64 --episodes 6
PYTHONPATH=poker_lab python -m pokerlab.research.population_matrix --pairs 24 --workers 4
PYTHONPATH=poker_lab python -m pokerlab.research.opponent_population_benchmark --pairs 2000 --workers 4
```

Exact PPO checkpoints may vary across numerical-library/platform versions;
seeds, versions, budgets and the selected checkpoint hash are retained. The
raw Hold'em outcomes are reproducible using the shipped frozen assets.

## Evaluation scope

Scored evaluation is heads-up no-limit Texas hold'em, 100-BB reset stacks,
no rake, in the local PokerKit engine. Candidates S55/T05/T08/T09 receive the
same deal seeds and seat-specific decision RNG streams. Each shuffled deal
is replayed with the candidate in both seats; this pair is one independent
statistical unit. Twelve paired contrasts compare T08/T09 with S55/T05 in
three fields. Marginal Student-t 95% intervals and Holm-adjusted two-sided
tests are reported, with no additional sampling after seeing the results.
Training, calibration, matrix construction and scored test seeds are disjoint.

The novel field uses one fixed parameter configuration absent from S01–S80;
we do not certify it as mathematically outside the convex hull of the fitted
library. This suite measures neither multiplayer strength nor long-run
opponent learning. Timings measure policy calls on this Linux CPU, excluding
capture, OCR, GUI scheduling, model cold start and network delay. No online
game was accessed. Negative outcomes remain published alongside positive ones.
