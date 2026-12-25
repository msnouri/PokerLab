# Opponent range model: fit and validation

> **Historical results before v1.1.** Range estimation is unchanged. The older river equity calculation ignored combo weights.
> See the [corrected evaluation](../library_results/v1.1/README.md). Use commit `bb0c46c` for the original code.

`pokerlab/ranges.py` estimates what each opponent holds from the betting so far.
It starts every opponent on all 1,326 starting combos minus the cards the hero
can see, and multiplies each combo's weight by the probability of every action
that player took, given that combo and the situation. Those probabilities are a
table fitted to simulated play by `pokerlab/range_fit.py` and stored in
`pokerlab/range_model.json`.

```bash
cd poker_lab
python -m pokerlab.range_fit fit --hands 150000 --workers 8        # writes pokerlab/range_model.json
python -m pokerlab.range_fit validate --hands 20000 --workers 8    # writes range_results/validation.json
```

## What the model knows

Before the flop a situation is the player's position group (six groups from
early position to the big blind), how many raises they face (0 to 3 or more),
their stack depth in three buckets (up to 15 bb, up to 40 bb, deeper), and
whether calling would cost more than about a third of their stack. A combo enters as its starting-hand class
(AKs, T9o and so on). After the flop a situation is the street, whether the
player faces a bet or a raise, heads-up or multiway, and whether they made the
last preflop raise. A combo enters as its made-hand strength band on that board
(ten bands) plus a draw flag, so the same table works on every board. Sparse
situations borrow from coarser ones (hierarchical smoothing).

The fit used 150,000 hands and 970,066 decisions of the 84 heuristic and
library policies (S01 to S80, T01 to T04) at random tables of two to six
players and depths from 12 to 200 bb. That gave 111 preflop and 36 postflop
situations. These are bots, so the model describes how this repository's
policies play. It has never seen a human hand.

## Validation on 20,000 held-out hands

[`validation.json`](validation.json) uses a different seed (47,000,000) from
the fit (31,000,000). Every hero decision after someone has acted is scored
against the cards the opponents actually held.

**Information.** The log ratio of the probability the estimate puts on the
opponent's actual combo to the probability a uniform guess puts on it.

| Street | Decisions scored | Bits | Actual hand weighted |
|---|---|---|---|
| Preflop | 68,612 | 1.50 ± 0.01 | 2.8 times uniform |
| Flop | 21,328 | 2.00 ± 0.02 | 4.0 times uniform |
| Turn | 13,070 | 2.22 ± 0.03 | 4.7 times uniform |
| River | 7,863 | 2.39 ± 0.04 | 5.2 times uniform |

**Calibration.** How often the actual hand falls inside the smallest set of
combos that holds a given share of the estimate's probability.

| Street | 50 % set | 80 % set | 90 % set |
|---|---|---|---|
| Preflop | 48.8 % | 79.2 % | 89.3 % |
| Flop | 48.1 % | 79.1 % | 89.3 % |
| Turn | 46.7 % | 78.0 % | 88.5 % |
| River | 45.9 % | 76.1 % | 87.4 % |

The estimate is close to calibrated before the turn and slightly overconfident
on the river, where a few unusual lines reach showdown.

**Equity error.** In heads-up spots, the hero's equity estimate compared with
the hero's exact equity against the opponent's actual cards (4,080 decisions).
A perfect range cannot reach zero here, because the range is a spread of hands
and the truth is one hand. The useful comparison is between the two estimates.

| Spots | n | Error, random hands | Error, estimated range | Improvement | Bias, random | Bias, range |
|---|---|---|---|---|---|---|
| All | 4,080 | 0.243 | 0.171 | 0.072 ± 0.005 | +0.144 | +0.015 |
| Facing a bet | 2,450 | 0.226 | 0.137 | 0.089 ± 0.007 | +0.186 | +0.018 |
| Preflop | 1,397 | 0.136 | 0.084 | 0.053 ± 0.006 | +0.114 | +0.001 |
| After the flop | 2,683 | 0.298 | 0.216 | 0.082 ± 0.007 | +0.160 | +0.022 |

Errors are mean absolute differences in equity (0.1 is ten percentage points).
Bias is the mean signed difference. Against random hands the hero overrates
their equity by 19 points when facing a bet, because players who bet hold
stronger hands than random. The range estimate removes almost all of that
bias.

## How the policies use it

`ranges.hero_equity(observation)` returns the hero's equity against the
estimated ranges of everyone still in the hand. T05 is S55 reading that number
instead of random-hand equity with S55's own penalty for betting pressure.
T06 uses it to decide ICM calls and T07 is T05 with tuned parameters. The
Agent Lab shows the same estimate as a heat map when you click a player.

## Scope

Held-out simulated hands of the same policy population the model was fitted
to. This shows the method works when the model matches the opponents. Against
people, or against bots outside this population, the action probabilities
would have to be refitted from their hands.
