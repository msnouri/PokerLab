# Library policies against S55

> **Historical results before v1.1.** Cash intervals counted seat rotations separately, and river equity dropped range weights.
> See the [corrected evaluation](v1.1/README.md). Use commit `bb0c46c` for the original code.

## Cash games

`python -m pokerlab.library.benchmark --deals 4000 --workers 2` (seeded;
[`benchmark.json`](benchmark.json) holds the output). Every candidate plays the
same deals from every seat against the same opponents, with stacks reset each
hand. "Paired" is the candidate's result minus S55's on identical deals, in big
blinds per 100 hands, with a 95 % interval. Six-max formats use 24,000 hands
per policy against the mixed baseline field. Heads-up formats use 8,000 hands
against S55 itself.

| Policy | 6-max, 100 bb | 6-max, 15 bb | Heads-up, 100 bb | Heads-up, 12 bb |
|---|---|---|---|---|
| T01 Nash jam/fold | 0.0 (never in scope) | +0.06 ± 0.04 | 0.0 (never in scope) | +2.3 ± 3.9 |
| T02 positional opens | −6.9 ± 6.0 | −1.3 ± 2.3 | +5.5 ± 5.0 | +2.5 ± 1.1 |
| T03 MDF + geometric | **−98.3 ± 21.3** | −12.2 ± 3.9 | −4.8 ± 17.3 | −1.4 ± 3.9 |
| T04 all three | **−76.4 ± 19.8** | −6.6 ± 4.1 | +0.8 ± 17.6 | +0.7 ± 4.9 |
| T05 S55 with range equity | **+24.6 ± 14.4** | +2.3 ± 3.1 | +11.6 ± 15.0 | +1.4 ± 3.1 |
| T07 T05 with tuned parameters | **+51.9 ± 19.2** | −0.3 ± 5.0 | **+29.7 ± 19.7** | **+14.7 ± 4.5** |

T06 is a tournament policy and is measured below. In a cash game it plays
exactly as T05.

## Sit and gos

`python -m pokerlab.library.sng_benchmark --tournaments 2000 --workers 2`
([`sng_benchmark.json`](sng_benchmark.json)). Six-player turbo sit and gos:
1,500 chips, blinds up every 8 hands, 65 % and 35 % to the top two. The
candidate takes one seat against five policies of the mixed baseline field, and
every candidate plays the same 2,000 tournaments with the same seating and
deals. A fair share of the prize pool is 16.7 %.

| Policy | Share of the prize pool | Paired against S55 | In the money | Won |
|---|---|---|---|---|
| S55 | 21.1 % ± 1.2 | | 41.6 % | 22.0 % |
| T01 Nash jam/fold | 22.4 % ± 1.2 | +1.3 ± 0.7 points | 43.1 % | 24.4 % |
| T05 S55 with range equity | 23.3 % ± 1.2 | +2.2 ± 1.2 points | 47.5 % | 22.4 % |
| T06 ICM jam-or-fold | **33.2 % ± 1.3** | **+12.1 ± 1.5 points** | 57.3 % | 44.0 % |

Tournaments lasted 67 hands on average and none hit the 400-hand cap.

## Reading

- **Reading opponents beats every textbook rule here.** T05 changes one thing
  in S55: its equity is measured against the ranges `pokerlab/ranges.py`
  estimates from the betting, instead of against random hands with a penalty
  for pressure. That alone is worth 24.6 ± 14.4 bb/100 six-max. The gain is
  smaller at 15 bb, where most decisions are preflop jams and calls.
- **T07 is the tuner's result.** Its parameters were searched against the
  mixed field at six-max 100 bb ([runs](../tuning_results/README.md)), so the
  first column is the format it was tuned for, on deals it never saw. It also
  beats S55 heads-up at both depths, which the search never looked at. It
  gains nothing at six-max 15 bb. S55 stays the default coach because it is
  fast and simple to read, not because it is the strongest policy here.
- **T06 doubles a fair share in sit and gos.** Before the flop with 20 bb or
  less and nobody in yet, it jams when the jam is worth more prize money than
  folding, and otherwise folds. Facing an all-in from one player, it calls only
  when its equity against that player's estimated range beats the price under
  ICM. Everywhere else it plays T05. It wins 44 % of tournaments against 22 %
  for S55.
- **T03 loses heavily at 100 bb six-max.** The baseline opponents bluff rarely,
  and defending at the minimum defence frequency pays off their value bets.
  That is the known weakness of MDF against under-bluffing opponents. It is
  included as a reference implementation, not as a recommendation.
- **T02** gains a little heads-up and loses a little six-max. Both effects are
  near their intervals.
- **T01** only acts blind against blind at 20 bb or less, so it rarely matters
  six-max. Heads-up at 12 bb its gain is not separated from zero in 8,000 hands.

Scope: simulated chips and prize shares against this repository's own
heuristics. The range model was fitted to the same population of policies, so
these gains show what reading opponents is worth when the model fits them.
Nothing here is evidence about human opponents, solver opponents or
real-money games.
