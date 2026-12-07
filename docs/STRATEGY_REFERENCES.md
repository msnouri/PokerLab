# References behind the library policies (T-series)

| Policy | Idea | Source | What is taken from it |
|---|---|---|---|
| T01 | Heads-up jam-or-fold equilibrium | Chen & Ankenman, *The Mathematics of Poker* (ConJelCo, 2006), ch. 12–13 | The game definition only. The ranges are solved here by `library/build_pushfold.py` (fictitious play on a Monte Carlo 169 × 169 equity matrix) and stored with their exploitability. At 10 bb the solution jams 58 % and calls 38 %. |
| T02 | Raise-first-in frequency by seat | Solver output for 6-max, 100 bb, no ante as published at [quintace-internals: format transitions](https://quintace-internals.pages.dev/format-transitions): UTG 17.2 %, MP 22.9 %, CO 28.1 %, BTN 43.3 % | The four frequencies. The small-blind (40 %), heads-up button (80 %) and full-ring early-seat values are this repository's assumptions. The hand ordering is this repository's, so ranges match the source in width, not hand for hand. |
| T03 | Minimum defence frequency | Chen & Ankenman 2006, ch. 11; Janda, *Applications of No-Limit Hold'em* (Two Plus Two, 2013) | Continue with pot / (pot + bet) of the range. |
| T03 | Geometric bet sizing | Chen & Ankenman 2006, ch. 14 | Equal pot fractions per street that end all-in on the river. |
| T03 | Bluff share of a betting range | Same | A river bet of b into p supports b / (p + 2b) bluffs. |
| T05 | Re-weighting an opponent's possible hands by the actions they took | Billings, Papp, Schaeffer & Szafron, "Opponent modeling in poker", AAAI 1998; Southey et al., "Bayes' bluff: opponent modelling in poker", UAI 2005 | The update rule. Each combo's weight is multiplied by the probability of each observed action given that combo. The action probabilities are fitted here to simulated play of this repository's policies (`range_fit.py`), not taken from either paper. |
| T06 | Independent chip model | Harville, "Assigning probabilities to the outcomes of multi-entry competitions", *JASA* 68 (1973); Malmuth, *Gambling Theory and Other Topics* (1987) | Finishing probabilities from stack shares, and prize equity from those. The jam and call rules that use it are this repository's. |
| T07 | Successive halving | Karnin, Koren & Somekh, "Almost optimal exploration in multi-armed bandits", ICML 2013; Jamieson & Talwalkar, "Non-stochastic best arm identification and hyperparameter optimization", AISTATS 2016 | Spend few deals on many candidates, then more deals on fewer. The mutation step, the paired scoring and the held-out check are this repository's. |
| T08 | Maximum-likelihood mixture of fitted opponent styles | Nguyen, Seo & Wang, [Scalable Opponent Strategy Estimation](https://arxiv.org/abs/2611.40619v1), 2026 preprint | Independent SLME EM optimizer and approximate HU Hold’em likelihood tables. Frozen population prior; S55 rules use inferred range equity. OISR is reading only. |
| T09 | Learned finite-population strategy admission | Murthy et al., [Predictive Double Oracle](https://arxiv.org/abs/2612.05665v1), 2026 preprint | Independent small-budget GNN/PPO; one heuristic sampled per hand from an empirical HU population mixture. No full-game equilibrium claim. |

Further reading that is not implemented yet (see [ROADMAP.md](ROADMAP.md)):

- Brown & Sandholm, "Superhuman AI for multiplayer poker", *Science* 365 (2019):
  blueprint plus depth-limited search in six-player games. Already in
  [`research/READING_LIST.md`](../research/READING_LIST.md).
- Sklansky–Chubukov rankings for open-jamming against a caller who sees your hand.

These are textbook results applied as heuristics. None of them makes a policy
"game-theory optimal" here; the measured results are in
[`poker_lab/library_results/README.md`](../poker_lab/library_results/README.md).
