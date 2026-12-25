# Library policies against S55

> **The results of T01 to T07 on this page are from before v1.1.** Their cash intervals counted seat rotations separately, and
> river equity dropped range weights. See the [corrected evaluation](v1.1/README.md). Use commit `bb0c46c` for the original code.
> [T10 to T12](#policies-that-learned-by-playing) came later and use the corrected statistics.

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
| T10 value network | **23.5 % ± 1.2** | **+2.4 ± 1.6 points** | 45.6 % | 25.1 % |
| T11 trained against bots | **44.3 % ± 1.3** | **+23.2 ± 1.7 points** | 69.0 % | 67.2 % |
| T12 balanced player | **23.0 % ± 1.2** | **+1.9 ± 1.7 points** | 44.1 % | 25.2 % |

Tournaments lasted 67 hands on average and none hit the 400-hand cap.

## Policies that learned by playing

T10, T11 and T12 learned from simulated hands.
[How they were trained](../pokerlab/valuenet/README.md).

**Cash games among strangers.** The same design as above, with every opponent
new in every hand. Each interval counts a deal once, averaged over the seats, as
in v1.1. The numbers are differences to S55 in bb/100. [`learned/`](learned/)
holds every seat's result, and this command plays them again:

```bash
python -m pokerlab.library.benchmark --deals 4000 --candidates T10,T11,T12 --output my_run
```

| Policy | 6-max, 100 bb | 6-max, 15 bb | Heads-up, 100 bb | Heads-up, 12 bb |
|---|---|---|---|---|
| T10 value network | −18.3 ± 18.9 | **+6.1 ± 5.1** | +3.1 ± 19.8 | **+32.6 ± 6.1** |
| T11 trained against bots | **+451.8 ± 62.0** | **+349.7 ± 10.5** | **+444.3 ± 34.5** | **+138.8 ± 5.1** |
| T12 balanced player | **−20.7 ± 19.1** | **+6.2 ± 5.2** | +4.0 ± 20.6 | **+32.6 ± 6.1** |

The rest of this section comes from `python -m pokerlab.valuenet.evaluate`
([`value_network.json`](value_network.json)). Its hands are played in the
training simulator, which the tests compare with PokerKit.

**Sessions.** 1,200 sessions of 300 hands at a six-max table, 100 big blinds
deep, against random line-ups of this repository's bots. Everybody keeps a
record of everybody. Only T10 and T11 use it. All results are in bb/100.

| Player | bb/100 over the session | Hands 1 to 50 | Hands 251 to 300 |
|---|---|---|---|
| S55 | +40.7 ± 5.0 | +45.3 | +44.1 |
| T10 without records | +41.1 ± 3.8 | +39.4 | +40.7 |
| T10 | +116.4 ± 5.4 | +68.9 | +145.7 |
| T11 | +635.4 ± 12.9 | +620.6 | +659.4 |
| T12 | +31.5 ± 3.9 | +26.8 | +34.7 |

**The same against five T12.**

| Player | bb/100 over the session | Hands 1 to 50 | Hands 251 to 300 |
|---|---|---|---|
| S55 | −17.5 ± 4.8 | −11.7 | −19.1 |
| T10 without records | +12.3 ± 4.2 | +12.1 | +16.5 |
| T10 | +25.7 ± 4.4 | +18.9 | +33.3 |
| T11 | −21.7 ± 8.8 | −74.7 | −5.9 |
| T12 | −1.7 ± 4.5 | −2.1 | +4.0 |

**Sit and gos.** 20,000 six-player turbo tournaments against random line-ups,
with records. A fair share is 16.7 %.

| Player | Share of the prize pool |
|---|---|
| S55 | 17.3 % ± 0.3 |
| T10 without records | 22.3 % ± 0.4 |
| T10 | 34.8 % ± 0.4 |
| T11 | 46.1 % ± 0.4 |
| T12 | 22.0 % ± 0.4 |

**How beatable each policy is.** Two fresh networks train heads-up against one
policy only and then play it on new deals. The table shows what the better of
them wins in bb/100. These are lower bounds: a better learner could win more,
and nothing wins anything from an equilibrium strategy in the long run.

| Policy | 100 bb | 12 bb |
|---|---|---|
| S55 | 584 ± 5 | 170 ± 1 |
| T10 | 218 ± 4 | 50 ± 1 |
| T11 | 1,650 ± 7 | 151 ± 1 |
| T12 | 480 ± 7 | 51 ± 1 |

At a full table all the other seats play the same policy, so the trained network
wins from five or four copies at once (100 bb).

| Policy | 6 players | 5 players | Heads-up |
|---|---|---|---|
| S55 | 1,005 ± 8 | 958 ± 9 | 584 ± 5 |
| T10 | 109 ± 5 | 113 ± 5 | 218 ± 4 |

**Other table sizes.** Sessions as above, with fewer players (bb/100).

| Player | 6 players | 5 | 4 | 3 | 2 |
|---|---|---|---|---|---|
| S55 | +40.7 ± 5.0 | +43.7 ± 5.2 | +34.4 ± 4.7 | +26.3 ± 4.3 | +15.4 ± 3.3 |
| T10 | +116.4 ± 5.4 | +138.1 ± 5.7 | +181.5 ± 6.1 | +158.4 ± 6.3 | +191.4 ± 6.9 |
| T12 | +31.5 ± 3.9 | +32.1 ± 4.1 | +36.7 ± 5.0 | +30.4 ± 4.5 | +19.6 ± 4.3 |

Sit and gos with fewer entrants. The top two are paid (intervals ± 0.4 points or
less).

| Player | 6 players | 5 | 4 | 3 |
|---|---|---|---|---|
| S55 | 17.3 % | 20.7 % | 26.1 % | 34.4 % |
| T10 | 34.8 % | 37.6 % | 41.1 % | 45.2 % |
| T11 | 46.1 % | 48.9 % | 52.0 % | 55.3 % |
| T12 | 22.0 % | 25.5 % | 31.3 % | 39.7 % |
| A fair share | 16.7 % | 20 % | 25 % | 33.3 % |

**How far to follow the values.** T10 drops an action of T12's mix when it is
worth clearly less than the best one. The size of "clearly", as a share of the
pot plus what the best action wins, decides how beatable the result is
(heads-up at 100 big blinds, in bb/100).

| How much worse an action of the mix may be | Loses at least |
|---|---|
| None: always the best action | 1,617 ± 10 |
| One tenth | 350 ± 5 |
| Three tenths, which is T10 among strangers | 218 ± 4 |
| T12's mix as it is | 480 ± 7 |

**Whether T10's values are true.** At a table of T12, T10 names the action it
values most and T12 plays that hand on.

| T10 says its best action wins | Decisions | It said, on average | The action won |
|---|---|---|---|
| 0 to 0.5 bb | 76,916 | 0.20 | −0.10 ± 0.10 |
| 0.5 to 2 bb | 55,544 | 1.06 | 0.74 ± 0.14 |
| 2 to 5 bb | 31,039 | 3.16 | 2.55 ± 0.24 |
| 5 to 10 bb | 13,982 | 7.08 | 6.00 ± 0.51 |
| 10 to 20 bb | 9,187 | 14.10 | 12.42 ± 0.78 |
| 20 to 200 bb | 9,324 | 43.57 | 42.50 ± 1.16 |

**Opening ranges.** Shares of all hands at 100 big blinds, six-max, when
everyone in front has folded.

| Seat | T10 raises / calls | T12 raises / calls | Published solver chart, raises |
|---|---|---|---|
| UTG | 10 / 5 % | 10 / 4 % | 17 % |
| HJ | 10 / 7 % | 10 / 7 % | 23 % |
| CO | 20 / 16 % | 21 / 16 % | 28 % |
| BTN | 44 / 11 % | 44 / 11 % | 43 % |
| SB | 10 / 36 % | 10 / 36 % |  |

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
  gains nothing at six-max 15 bb. S55 stays the default of the JSON bot because
  it is fast, simple to read and needs no history or stacks, not because it is
  the strongest policy here.
- **T06 doubles a fair share in sit and gos.** Before the flop with 20 bb or
  less and nobody in yet, it jams when the jam is worth more prize money than
  folding, and otherwise folds. Facing an all-in from one player, it calls only
  when its equity against that player's estimated range beats the price under
  ICM. Everywhere else it plays T05. It wins 44 % of tournaments against 22 %
  for S55.
- **T10 coaches in the Agent Lab because of how it plays, not because it wins
  most from these bots.** Among strangers it wins from them about what S55 does,
  and less than T05 and T07. At 100 bb the networks trained against it win less
  from it than from any other policy tested. With a record of its opponents it
  goes from +41 to +116 bb/100 in a session, and from 22 % to 35 % of the prize
  pool.
- **T11 shows how beatable these bots are, and is the easiest to beat itself.**
  They fold too much, above all to big bets. T11 learned to use that and nothing
  else. It loses 75 bb/100 to five T12 in the first fifty hands, and 1,650
  heads-up to a network trained against it.
- **T12 mixes like a balanced player and still has large holes.** At 100 bb it is
  not much harder to beat than S55. Dropping the actions that T10's values rate
  clearly lower removes more than half of what it loses.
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
