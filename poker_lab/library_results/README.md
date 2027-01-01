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
| T10 value network | **25.3 % ± 1.3** | **+4.1 ± 1.7 points** | 46.6 % | 29.8 % |
| T11 trained against bots | **44.9 % ± 1.3** | **+23.7 ± 1.7 points** | 69.9 % | 68.0 % |
| T12 balanced player | **25.3 % ± 1.3** | **+4.1 ± 1.7 points** | 46.6 % | 29.8 % |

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
| T10 value network | +2.2 ± 18.2 | +3.1 ± 4.8 | **+36.7 ± 22.6** | **+27.8 ± 5.5** |
| T11 trained against bots | **+449.2 ± 62.0** | **+349.8 ± 10.5** | **+442.8 ± 34.4** | **+138.1 ± 5.1** |
| T12 balanced player | +2.2 ± 18.2 | +3.1 ± 4.8 | **+36.7 ± 22.6** | **+27.8 ± 5.5** |

The rest of this section comes from `python -m pokerlab.valuenet.evaluate`
([`value_network.json`](value_network.json)). Its hands are played in the
training simulator, which the tests compare with PokerKit.

**Sessions.** 1,200 sessions of 300 hands at a six-max table, 100 big blinds
deep, against random line-ups of this repository's bots. Everybody keeps a
record of everybody. Only T10 and T11 use it. All results are in bb/100.

| Player | bb/100 over the session | Hands 1 to 50 | Hands 251 to 300 |
|---|---|---|---|
| S55 | +40.7 ± 5.0 | +45.3 | +44.1 |
| T10 without records | +53.5 ± 4.1 | +49.3 | +62.8 |
| T10 | +137.9 ± 6.1 | +84.7 | +162.2 |
| T11 | +635.8 ± 12.9 | +617.5 | +670.7 |
| T12 | +53.5 ± 4.1 | +49.3 | +62.8 |

**The same against five T12.**

| Player | bb/100 over the session | Hands 1 to 50 | Hands 251 to 300 |
|---|---|---|---|
| S55 | −33.3 ± 4.8 | −34.8 | −37.2 |
| T10 without records | +2.4 ± 4.3 | −4.7 | +9.5 |
| T10 | +6.1 ± 4.3 | −1.2 | +16.2 |
| T11 | −171.9 ± 10.0 | −183.0 | −149.7 |
| T12 | +2.4 ± 4.3 | −4.7 | +9.5 |

**The same against one T12.** Two players, 600 sessions.

| Player | bb/100 over the session | Hands 1 to 50 | Hands 251 to 300 |
|---|---|---|---|
| S55 | −33.4 ± 5.0 | −36.8 | −27.3 |
| T10 without records | −0.1 ± 6.4 | −0.6 | 0.0 |
| T10 | +4.9 ± 6.3 | +8.3 | +0.1 |
| T11 | −119.3 ± 8.2 | −106.9 | −126.7 |
| T12 | −0.1 ± 6.4 | −0.6 | 0.0 |

**Sit and gos.** 20,000 six-player turbo tournaments against random line-ups,
with records. A fair share is 16.7 %.

| Player | Share of the prize pool |
|---|---|
| S55 | 17.3 % ± 0.3 |
| T10 without records | 24.3 % ± 0.4 |
| T10 | 40.3 % ± 0.4 |
| T11 | 46.6 % ± 0.4 |
| T12 | 24.3 % ± 0.4 |

**How beatable each policy is.** Two fresh networks train heads-up against one
policy only and then play it on new deals. The table shows what the better of
them wins in bb/100. These are lower bounds: a better learner could win more,
and nothing wins anything from an equilibrium strategy in the long run. T10 plays
T12's mix among strangers, so the two share a row.

| Policy | 100 bb | 12 bb |
|---|---|---|
| S55 | 584 ± 5 | 170 ± 1 |
| T11 | 1,650 ± 7 | 151 ± 1 |
| T12, and T10 among strangers | 48 ± 4 | 14 ± 1 |

At a full table all the other seats play the same policy, so the trained network
wins from five or four copies at once (100 bb).

| Policy | 6 players | 5 players | Heads-up |
|---|---|---|---|
| S55 | 1,005 ± 8 | 958 ± 9 | 584 ± 5 |
| T12, and T10 among strangers | 17 ± 3 | 33 ± 5 | 48 ± 4 |

These trainees learn from single hands, played to the end. A second kind learns
what each action is worth against all the hands that the policy may hold, and it
may bet every size. It needs a policy that is a network. From the T12 before this
one it won 157 bb/100 with two players, where the first kind had found 94 (100
bb).

| Policy | 2 players | 6 players |
|---|---|---|
| T12, and T10 among strangers | 50 ± 4 | 2 ± 6 |

In a sit and go it is the share of the prizes that counts. Six players, turbo,
and a fair share is 16.7 %.

| Policy | Prizes won by the network trained against five of it |
|---|---|
| S55 | 59.1 % ± 0.2 |
| T12, and T10 among strangers | 18.3 % ± 0.3 |

**Other table sizes.** Sessions as above, with fewer players (bb/100).

| Player | 6 players | 5 | 4 | 3 | 2 |
|---|---|---|---|---|---|
| S55 | +40.7 ± 5.0 | +43.7 ± 5.2 | +34.4 ± 4.7 | +26.3 ± 4.3 | +15.4 ± 3.3 |
| T10 | +137.9 ± 6.1 | +146.6 ± 6.5 | +147.3 ± 6.3 | +160.0 ± 6.3 | +206.3 ± 7.6 |
| T12 | +53.5 ± 4.1 | +57.7 ± 4.5 | +51.0 ± 4.3 | +57.8 ± 4.6 | +52.4 ± 4.3 |

Sit and gos with fewer entrants. The top two are paid (intervals ± 0.4 points or
less).

| Player | 6 players | 5 | 4 | 3 |
|---|---|---|---|---|
| S55 | 17.3 % | 20.7 % | 26.1 % | 34.4 % |
| T10 | 40.3 % | 42.9 % | 45.7 % | 49.2 % |
| T11 | 46.6 % | 49.4 % | 52.6 % | 55.7 % |
| T12 | 24.3 % | 27.9 % | 33.1 % | 40.4 % |
| A fair share | 16.7 % | 20 % | 25 % | 33.3 % |

**How far to follow the values.** Once T10 knows its opponents it drops an action
of T12's mix when it is worth clearly less than the best one. The size of
"clearly", as a share of the pot plus what the best action wins, shrinks as the
records grow. It also decides how beatable the result is for someone who knows
how T10 plays (heads-up at 100 big blinds, in bb/100).

| How much worse an action of the mix may be | Loses at least |
|---|---|
| None: always the best action | 1,017 ± 5 |
| Seven hundredths, which is T10 after very many hands | 211 ± 4 |
| One seventh, which is T10 after 25 hands | 114 ± 3 |
| No limit: T12's mix, which is T10 among strangers | 48 ± 4 |

**Whether T10's values are true.** At a table of T12, T10 names the action it
values most and T12 plays that hand on.

| T10 says its best action wins | Decisions | It said, on average | The action won |
|---|---|---|---|
| 0 to 0.5 bb | 291,003 | 0.20 | 0.10 ± 0.05 |
| 0.5 to 2 bb | 216,313 | 1.12 | 0.97 ± 0.07 |
| 2 to 5 bb | 124,315 | 3.16 | 2.98 ± 0.11 |
| 5 to 10 bb | 53,653 | 6.97 | 6.38 ± 0.22 |
| 10 to 20 bb | 30,189 | 14.06 | 13.07 ± 0.39 |
| 20 to 200 bb | 24,145 | 41.40 | 39.00 ± 0.68 |

**Opening ranges.** Shares of all hands at 100 big blinds, six-max, when
everyone in front has folded.

| Seat | T10 raises / calls | T12 raises / calls | Published solver chart, raises |
|---|---|---|---|
| UTG | 18 / 0 % | 18 / 0 % | 17 % |
| HJ | 22 / 0 % | 22 / 0 % | 23 % |
| CO | 30 / 0 % | 30 / 0 % | 28 % |
| BTN | 45 / 0 % | 45 / 0 % | 43 % |
| SB | 21 / 37 % | 21 / 37 % |  |

## Next to Pluribus and the professionals

Everything above is measured against programs from this lab. This test is not.
In 2019 the program Pluribus played 10,000 hands of six-player poker against
thirteen professionals, 100 big blinds deep, and every card and action was
published ([Brown and Sandholm](https://doi.org/10.1126/science.aay2400)). At
each of the 91,356 decisions PokerLab asks a policy what it would do with the
same cards after the same actions. None of these hands were used for training.
[`pluribus.json`](pluribus.json) holds the result of this command.

```bash
python -m pokerlab.pluribus S55 T10 T11 T12 --workers 2 --output my_run.json
```

| Fold / call / raise in % | Professionals | Pluribus | S55 | T10 | T12 |
|---|---|---|---|---|---|
| All 91,356 decisions | 53 / 27 / 20 | 53 / 27 / 21 | 50 / 24 / 26 | 52 / 29 / 19 | 52 / 29 / 19 |
| Before the flop | 71 / 11 / 18 | 72 / 11 / 18 | 67 / 8 / 24 | 71 / 12 / 17 | 71 / 12 / 17 |
| First seat to act | 82 / 0 / 18 | 82 / 0 / 18 | 63 / 0 / 37 | 83 / 0 / 17 | 83 / 0 / 17 |
| Button, everybody folded | 57 / 0 / 43 | 58 / 0 / 42 | 53 / 0 / 47 | 56 / 0 / 44 | 56 / 0 / 44 |
| Big blind, facing a raise | 44 / 48 / 8 | 50 / 41 / 8 | 77 / 16 / 7 | 47 / 45 / 7 | 47 / 45 / 7 |
| After the flop | 14 / 60 / 25 | 13 / 60 / 27 | 14 / 58 / 29 | 14 / 62 / 24 | 14 / 62 / 24 |
| Flop, facing a bet | 47 / 44 / 9 | 45 / 45 / 10 | 53 / 36 / 10 | 45 / 45 / 10 | 45 / 45 / 10 |
| Turn, facing a bet | 52 / 42 / 5 | 49 / 45 / 6 | 53 / 31 / 15 | 51 / 35 / 13 | 51 / 35 / 13 |
| River, facing a bet | 61 / 31 / 8 | 52 / 36 / 12 | 37 / 44 / 19 | 56 / 33 / 11 | 56 / 33 / 11 |

How often each policy would have done the same as the player, or in how many of
a hundred tries when it mixes:

| The same choice as the player | S55 | T10 | T11 | T12 |
|---|---|---|---|---|
| All 91,356 decisions | 72 % | 81 % | 24 % | 81 % |
| Before the flop | 75 % | 86 % | 11 % | 86 % |
| First seat to act | 77 % | 94 % | 0 % | 94 % |
| Button, everybody folded | 81 % | 89 % | 0 % | 89 % |
| Big blind, facing a raise | 61 % | 76 % | 8 % | 76 % |
| After the flop | 66 % | 72 % | 51 % | 72 % |
| Flop, facing a bet | 67 % | 75 % | 38 % | 75 % |
| Turn, facing a bet | 63 % | 73 % | 47 % | 73 % |
| River, facing a bet | 59 % | 72 % | 63 % | 72 % |

Agreement does not measure strength. Two strong players with the same cards
often choose differently, because both of them mix. How often each action is
taken says more, and this is how the habits of earlier versions were found. The
first T10 called 17 % of the bets on the flop where the professionals called
44 %, and raised 28 % where they raised 9 %. The second called as often as they
do, but it raised 17 %, and it folded 54 % of its big blinds to a raise where they
folded 44 %. This one plays both spots much like they do. It still raises more
bets on the turn, 13 % where they raised 5 %, and when it opens from the small
blind it calls more often and raises less.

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
  and less than T05 and T07. But a network trained against it there wins 48
  bb/100 with two players, and 584 from S55. With a record of its opponents it goes
  from +54 to +138 bb/100 in a session, and from 24 % to 40 % of
  the prize pool. Against T12 a record is worth 4 ± 2 bb/100 with six players.
- **T11 shows how beatable these bots are, and is the easiest to beat itself.**
  They fold too much, above all to big bets. T11 learned to use that and nothing
  else. It loses 172 bb/100 to five T12, and 1,650 with two players to a network
  trained against it.
- **T12 mixes like a balanced player and is hard to beat.** A trained network won
  480 bb/100 from the first version with two players and 94 from the second. Now it
  wins 48, and 17 instead of 41 with six players. A perfect player would lose
  nothing with two, so there are still holes.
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
