# The networks behind T10, T11 and T12

**T12** learned poker by playing only itself. It mixes its actions, the way a
balanced player does. A second network then learned what folding, calling and
each raise size are worth in a given spot, mostly against T12. **T10** puts the
two together. Among strangers it plays T12's mix. Once it has a record of a
player it leaves out the actions that are worth clearly less than the best one
against someone like that. The Agent Lab draws those values next to the table
and uses them to price the mistakes in your saved sessions. **T11** has a network
of its own that only met this lab's bots and learned to win from them.

There are no solver outputs, human hands or expert rules in the training data.

## Step 1: a balanced player from self-play

`selfplay.py` trains three kinds of networks side by side.

- **Advantages.** Copies of the current player take every seat, but nobody holds
  one particular hand. Each has 128 hands that stand for all he could have, with
  the chance of each after what he did so far. At a decision every legal action
  is judged for sixteen of them against everything the others may hold, and
  against all the answers those hands give. Only the cards to come are drawn.
  The network learns how much better or worse each action did than the player's
  own mix.
- **A soft choice.** The next player prefers the better actions, but it does not
  switch to them completely. It takes an action that is worse by one *heat*
  about a third as often as the best one. The heat starts at a fifth of the pot
  and falls to three hundredths. After the first part of the run the choice
  starts from the player's own average mix so far, not from an even one. An
  action that stays worse then keeps getting rarer. A soft choice alone would go
  on making it at the rate that the heat sets, and since most hands should not
  raise, that came out as too many raises. Both steps follow work on larger
  games ([Sokota and others, 2023](https://arxiv.org/abs/2206.05825);
  [Perolat and others, 2022](https://arxiv.org/abs/2206.15378)).
- **The average.** The players of single rounds wander. The second network learns
  how often the players of all rounds took each action, with round t counting in
  proportion to t. That is T12. It skips anything it would do less than one time
  in twenty, which is mostly left over from hotter rounds.
- **The critic.** It says what a spot is worth to the current player. Labels stop
  at the player's next decision and count that value.

Judging whole ranges is an old idea from game solvers, where it is called public
chance sampling
([Johanson and others, 2012](https://webdocs.cs.ualberta.ca/~bowling/papers/12aamas-pcs.pdf)).
A label made this way carries two to four times less luck than one from two
single hands. With networks it only worked together with the following.

- **The latest rounds count extra.** Players who answer each other run in circles
  when they react late, and networks do. Three advantages in ten now come from
  the latest fiftieth of the rounds, a hint of where the others are going. Game
  solvers gain from such hints too
  ([Farina and others, 2021](https://arxiv.org/abs/2007.14358)).
- **A critic that cannot talk itself up.** It learns from labels that contain its
  own judgement of later spots. Each street has a network of its own, so the
  flop rests on the turn and the turn on the river, but not the other way
  around. And no spot may be worth more than can be won there.
- **Separate networks for two players.** Two players fight for almost every pot and
  six fold most of their hands. One set of networks for both did badly with two.

So each of the three has eight networks, one for every street with two players at
the table and one for every street with more.

These players fold, call, bet half the pot, the pot, two and a half times the
pot or everything. When everybody before them has folded they raise or fold, and
only the small blind may just call. Pluribus started out calling there from every
seat and stopped by itself
([Brown and Sandholm, 2019](https://doi.org/10.1126/science.aay2400)).
Opponents in training do other things now and then: a fifth of their raises get
the next smaller or larger size, and one time in twenty they call where these
players never would. So T12 also learns to answer what it does not do itself.

A run makes 51 million labelled decisions in 1,000 rounds. All of them are kept,
on disk.

**Several runs make one player.** Runs that start from other random weights end
at somewhat different players, and each can be beaten in its own way. T12 plays
like somebody who draws one of four runs before every hand and follows it to the
end of the hand. Another pass of learning puts the four into one set of networks.
Two kinds of networks were trained to beat each of the four, one that learns from
single hands and one that learns from whole ranges. With two players the first
kind won between 57 and 83 bb/100 from single runs and the second between 57 and
167. From the four together they win 48 and 50.

## Step 2: what each action is worth

`train.py` then learns values, in rounds. T10's networks are divided like T12's.
Six in ten of its decisions are judged for whole ranges, as above, with T12 in
all seats. T12 pays no attention to records. So every second of these hands is
shown to the networks as if the players had met before, each with a record of
T12's play, and they learn that someone with such a record plays like T12.

At the other tables most seats have bots, which hold one hand and have no range
to look at. There each round plays with the current networks, plays every action
of a hand out with the same cards and the same random draws, and fits the
networks to the results. A critic again takes most of the luck out of them. This
one learns what every spot is worth to T12 from what T12's hands really brought
in at the same tables.

That critic knows spots only roughly. So the last rounds play every hand to the
end. They change the networks slowly, and the result is the average of the
weights before and after them, so that it takes up the difference and not the
luck.

Who sits at the table decides what is learned.

| Network | Opponents | Who plays on after the action | What the network knows |
|---|---|---|---|
| T10, 30 decisions in 100 | T12 | T12 | Nothing |
| T10, 42 in 100 | T12 | T12 | The record of everybody in earlier hands |
| T10, 28 in 100 | This lab's heuristic bots and random variations of them | T12 | Their record in at least 15 earlier hands, never what they are |
| T11 | The same bots | T11 itself | That everybody is one of them |

All three networks learned at tables of two to six players. About half the hands
had six, a quarter had two and the rest three, four or five.

T10's values say what an action wins when the hand is then played on the way T12
does. Values from a solver are read the same way. T11's say what it wins when
T11 goes on to outplay the table.

## Step 3: when to leave the balanced mix

T10 starts from T12's mix and drops the actions that are worth clearly less than
the best one. If nothing is left it takes the best action. How clear the
difference has to be depends on how well T10 knows the players still in the
hand. The measure is the pot, after calling, plus what the best action wins.

- **Among strangers nothing is dropped.** T10 then plays exactly like T12.
- **The margin shrinks as records grow.** After 25 hands with a player it is one
  seventh of that measure, after 100 hands one eleventh, and it ends at seven
  hundredths. The values take the records as input. Someone who folds or calls too
  much makes some actions clearly better, and those are the ones T10 then takes.

The margin matters more than the values do. A player who always takes the
best-valued action never mixes and acts on every small error. A network trained only
against it won 1,017 bb/100 from it with two players, far more than from S55.
A margin of seven hundredths brought that down to 211 and one seventh to 114,
and T12's mix as it is loses 48
([results](../../library_results/README.md#policies-that-learned-by-playing)).
Someone who first builds up a false record can therefore win more from T10 than a
stranger can.

Two recent papers study the same question with other methods.
[When Not to Exploit](https://arxiv.org/abs/2612.08993) lets an agent leave its
balanced strategy only when it is confident enough in its read, and
[CS-RNR](https://arxiv.org/abs/2607.28520) limits how much it may risk by
leaving it. T10 has no such guarantee.

T10 and T12 go all-in for at most six times the pot. In training T12 could do it
for more before the flop. After a raise and a call it moved all-in for a hundred
big blinds with hands such as ace-queen, because its opponents nearly always
folded. T10's values for such bets would also come from bots that fold nearly
everything to them. T11 makes them whenever its values say so.

## Tournaments

`selfplay.py --prizes` and `tour.py` repeat both steps inside simulated sit
and gos, with sixteen more inputs that describe the prizes. T12's cash player is
where they start. A hand is scored by what the stacks it leaves are worth in
prize money, and these hands are still judged one by one. ICM gives the first
answer from the chip counts. In the second step that answer is corrected every
ten rounds by another small network, fitted to how thousands of complete
tournaments played by the current policy really ended. The correction covers
what ICM leaves out, such as the position, the blinds to come and the player's
edge over the table. The idea follows
[ICM Out!](https://arxiv.org/abs/2608.09586), which computes such values exactly
for a small game.

The published T12 for sit and gos was trained just before the critic got its last
correction (the random actions in the list below). A run with the correction was
no better. A trained opponent took 19.0 % of the prizes from it and 18.3 % from
the published one, where a fair share is 16.7 %.

## What did not work

These are worth knowing before you change the training.

- **Learning from the bots alone.** That network raised or called with nine
  hands out of ten before the flop. That is right against players who fold too
  much and poor advice anywhere else.
- **Learning values against recent copies of itself.** Always taking the best
  action made the copies chase each other. After 30 rounds aces were worth more
  than 50 big blinds before the flop, because everyone paid them off, and the
  network lost to S55 heads-up. Players that mix do not run away like that,
  which is why T12 comes first.
- **Regret matching.** The first T12 took each action in proportion to its
  positive advantage, as Deep CFR does. Near an equilibrium all advantages are
  close to zero, so small fitting errors decided which of them were positive, and
  three raise sizes had three chances against one call. It raised or folded where
  strong players call: with the hands of professional players it called 17 % of
  the bets on the flop, and they called 44 %. A network trained against it won
  480 bb/100. More rounds, more labels and a larger network did not help. The soft
  choice did. A comparison of such methods on smaller games came to a similar
  result ([Rudolph and others, 2026](https://arxiv.org/abs/2502.08938)).
- **Cooling too far.** In the small runs a final heat of three hundredths of the pot
  was best. With half of it a trained opponent won 87 bb/100 instead of 36,
  because the players started to chase each other again.
- **A longer run.** One run was four times as long as the others. A trained
  opponent won 72 bb/100 from it with two players and 36 with six, where a short
  run lost 57 and 16. An opponent who learned from whole ranges won 57 with two
  players instead of 96. That was no clear gain for four times the work, and two
  runs together were better than either.
- **Averaging only the last players.** When round t counted with its cube, a
  trained opponent won 278 bb/100 heads-up from the average, and about 100 when
  it counted in proportion to t. The last players take turns in beating each
  other, and only a long average evens that out. The player of the last round
  alone lost 258 and 466 bb/100 in two small runs whose averages lost 54 and 41.
- **No large bet of its own.** T12 used to choose between half the pot, the pot
  and all-in. It met larger bets only by chance, made with any hand, and learned
  to raise them far too often. In a short run a trained opponent won
  276 bb/100 with every size and 158 with sizes up to the pot. Now two and a
  half times the pot is one of T12's own sizes, so both sides of such a bet are
  learned.
- **An opponent who may bet any size.** In every second deal one player was free to
  choose between seven sizes, so that T12 would learn to answer all of them. It
  was no harder to beat with unusual sizes afterwards, and with the usual ones it
  lost 77 and 93 bb/100 with two players instead of 42 and 57.
- **Calling first in.** With calls allowed from every seat the network called
  with a quarter of its hands on the button and folded too many of the others.
  Without them it opens more and agrees more often with the professionals.
- **Whole ranges on their own.** The first attempts were more beatable than single
  hands, because every label then rests on what the critic says about later
  spots. With one network for all streets it talked itself into values that
  nobody can win, and a trained opponent won more than 1,000 bb/100. What
  step 1 lists under the average is what made the method work. In small runs of ten
  million decisions, all with two players and 100 big blinds, a trained opponent
  won 293 bb/100 after learning from single hands, 79 and 133 from whole ranges
  with a steady critic, and 38 and 44 once the latest rounds counted extra.
- **One set of networks for all tables.** In a run of fifty million decisions a
  trained opponent won 82 and 106 bb/100 with two players, no less than before,
  and 42 and 57 with separate networks. With six players it made no difference.
- **Learning from hands that happened to go on without a random action.** In
  training some actions are random, so that the networks see more spots. What came
  before such an action must not count for the critic. But the hands that go on
  without one are mostly short, and they are short because the others folded. The
  critics of all earlier versions therefore valued spots about a tenth too high, and
  so did T10. Now it is drawn beforehand how many of the first decisions of a hand
  may be random, and the critic learns from those after them. In a test its values
  were then right on average to one part in a hundred. The T10 before this
  one valued its best action 14 % too high on average. Now it is 7 %, because the
  highest of several uncertain values is usually one that is too high.
- **Never doing what is worth less than folding.** In an equilibrium nothing is.
  The T10 before this one did it now and then, mostly with weak calls, so it was
  made to leave out everything that its values put a tenth of the pot below
  folding. It then folded a little more, and trained opponents learned to bluff it.
  They won 108 bb/100 heads-up instead of 87, 94 instead of 48 from five copies,
  and 26 % of the prizes in a sit and go instead of 23 %.
- **Valuing actions by the network's own play.** It outplays T12 and the bots
  after the flop, so limping showed a profit with every hand, seven-deuce
  included. That is true for the network and bad advice for anyone else. T11
  still plays that way. For T10 the rest of the hand is played by T12.
- **Learning about records from single hands.** T10 met players with records only
  at tables where hands are judged one by one. Against T12 with a record it then
  played worse than T12 itself and lost 20 bb/100 with two players, while the
  same values won 6 from strangers who play like T12. Now the accurate labels are
  used for both, and T10 wins about 5.
- **More tables with bots.** With 51 instead of 28 decisions in a hundred at such
  tables T10 won 164 instead of 149 bb/100 from them with six players, no more with
  two, and it no longer won from T12 with a record.
- **Judging actions by playing hands to the end.** The luck of the cards still
  to come swamps small differences, so the average player came out loose in some
  spots and timid in others.
- **Taking the value of later spots from T10's own networks.** In step 2 each
  round's values were then built on the last round's, and errors fed on
  themselves. A separate critic that only learns from real results fixed it.
- **A few bots at the tough tables.** One seat in twenty was meant to make T10
  sturdier. The chance of a weak player at the table raised the value of strong
  hands by more than a big blind, which is wrong when nobody weak is there.
- **Going all-in for any amount.** After thirty hands with players who fold to
  anything big, the values favoured moving 128 big blinds in with king-seven
  before the flop. Once the records were long, one decision in five was an
  all-in of more than five times the pot. It won about 90 bb/100 more from the
  bots, and nobody should learn it from a coach.

## What it sees

The 242 inputs are listed at the top of `features.py`. They cover the pot, the
price, the stacks, who acted and how, the strength of the hand on this board
and eight numbers per opponent from earlier hands. Opponents' cards are not in
an `Observation`, so they cannot leak in.

## Files

| File | What it is |
|---|---|
| `weights.npz`, `tournament.npz` | T10 in cash games and in sit and gos, with their training log |
| `exploiter.npz`, `exploiter_prizes.npz` | T11 in the same two games |
| `balanced.npz`, `balanced_prizes.npz` | T12 in the same two games |
| `net.py`, `features.py` | Everything the app needs. numpy only |
| `sim.c`, `native.py` | A fast simulator in C and its Python wrapper. Used for training and checks, never by the app |
| `ranges.c` | The part that judges actions for whole ranges of hands |
| `fit.c`, `amx.h` | The fitting step in C, for processors with a matrix unit. Others use the numpy version in `learner.py` |
| `learner.py`, `selfplay.py`, `train.py`, `tour.py` | Training |
| `evaluate.py`, `respond.py` | Checks: sessions, tough tables, table sizes, exploitability, calibration and opening ranges |

T10 and T12 have eight networks for each of the two games and T11 has one. Every
network has three hidden layers and about 150,000 weights. `sim.c` repeats
PokerKit's rules, the heuristic policies and the features, so it can be wrong in
ways the app is not. `tests/test_valuenet.py` replays random hands through both
and compares pots, legal raises, final stacks, decisions and inputs.

## Train it again

```bash
cd poker_lab
for seed in 11 12 13 14; do                     # four runs of self-play
  python -m pokerlab.valuenet.selfplay --seed $seed --know 0 --out run$seed.npz
done
python -m pokerlab.valuenet.selfplay --join run11.npz run12.npz run13.npz run14.npz  # balanced.npz
python -m pokerlab.valuenet.train               # weights.npz
python -m pokerlab.valuenet.train --exploit     # exploiter.npz
python -m pokerlab.valuenet.selfplay --prizes   # balanced_prizes.npz
python -m pokerlab.valuenet.tour                # tournament.npz
python -m pokerlab.valuenet.tour --exploit      # exploiter_prizes.npz
python -m pokerlab.valuenet.evaluate            # library_results/value_network.json
```

This needs numpy, scipy, a C compiler and no graphics card. Every run of
self-play writes its labels to disk, about 8 GB (set `TMPDIR` to choose where).
With `--folder` it keeps them together with its state and goes on from there
after a stop. On two cores with a matrix unit a run took 35 minutes. Joining the
runs, T10 and the sit and go networks took an hour and a half together. The
published T12 joins the seeds 11, 12 and 13 with a run of 4,000 rounds
(`--rounds 4000`), which needs 31 GB. Other seeds give other weights. T11's
networks are older. They were trained the same way against the same bots.
