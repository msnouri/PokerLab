# The networks behind T10, T11 and T12

**T12** learned poker by playing only itself. It mixes its actions, the way a
balanced player does. A second network then learned what folding, calling and
each raise size are worth in a given spot, mostly against T12. **T10** puts the
two together. It plays T12's mix and leaves out every action that is worth
clearly less than the best one. The Agent Lab draws those values next to the
table and uses them to price the mistakes in your saved sessions. **T11** has a
network of its own that only met this lab's bots and learned to win from them.

There are no solver outputs, human hands or expert rules in the training data.

## Step 1: a balanced player from self-play

`selfplay.py` trains three networks side by side, in the manner of
[Deep CFR](https://arxiv.org/abs/1811.00164).

- **Advantages.** Copies of the current player take every seat. At each
  decision every legal action is played out with the same cards and the same
  random draws. The network learns how much better or worse each action did
  than the player's own mix, averaged over the rounds so far with recent ones
  counting much more. The next player takes each action in proportion to its
  positive advantage.
- **The critic.** Playing a hand to the end once says little about an action,
  because most of the result is the luck of the cards still to come. The critic
  learns what a spot is worth to the current player from what its hands really
  brought in. Most labels then stop at the player's next decision and count the
  critic's value. That removes about seven eighths of the variance before the
  flop.
- **The average.** Those players keep correcting each other and never settle.
  Their average does. The third network learns how often the players of all
  rounds took each action, with later rounds counting more. That is T12. It
  skips anything it would do less than one time in twenty, which is mostly left
  over from early rounds.

These players fold, call, bet half the pot, the pot or everything. Fifteen
percent of the raises they face get another size, so they also learn to answer
bets they would not make.

## Step 2: what each action is worth

`train.py` then learns values. Each round it plays with the current network,
plays every action out as above and fits the network to the results. A critic
again takes most of the luck out of them. This one learns what every spot is
worth to T12, from what T12's hands really brought in at the same tables.

The critic knows spots only roughly. With it the values came out about half a big
blind too high, mostly for small edges. So the last rounds play every hand to
the end. They change the network slowly, and the result is the average of the
weights before and after them, so that it takes up the difference and not the
luck.

Who sits at the table decides what is learned.

| Network | Opponents | Who plays on after the action | What the network knows |
|---|---|---|---|
| T10, three tables in four | T12 | T12 | Nothing |
| T10, one table in four | This lab's heuristic bots and random variations of them | T12 | Their record in at least 15 earlier hands, never what they are |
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
hand. It is measured against the pot, after calling, plus what the best action
wins:

- **three tenths of that among strangers.** T10 then plays much like T12 and
  mostly removes its mistakes.
- **falling towards one tenth as records grow.** It is two tenths after 25 hands
  with a player and an eighth after 200. The values take the records as input.
  Someone who folds or calls too much makes some actions clearly better, and
  those are the ones T10 then takes.

The margin matters more than the values do. A player who always takes the
best-valued action never mixes and acts on every small error. A network trained
only against it won 1,617 bb/100 from it heads-up, almost three times what one
won from S55. A margin of a tenth brought that down to 350 and three tenths to
218, while T12's own mix lost 480
([results](../../library_results/README.md#policies-that-learned-by-playing)).
Someone who first builds up a false record could therefore win more from T10
than a stranger can.

Two recent papers study the same question with other methods.
[When Not to Exploit](https://arxiv.org/abs/2612.08993) lets an agent leave its
balanced strategy only when it is confident enough in its read, and
[CS-RNR](https://arxiv.org/abs/2607.28520) limits how much it may risk by
leaving it. T10 has no such guarantee.

T10 keeps to raises up to the size of the pot, and goes all-in for at most six
times the pot. T12 rarely met larger bets and answers them badly, and the bots
fold nearly everything to them, so their values mean little anywhere else. T11
uses every size.

## Tournaments

`selfplay.py --prizes` and `tour.py` repeat both steps inside simulated sit
and gos, with sixteen more inputs that describe the prizes. A hand is scored by
what the stacks it leaves are worth in prize money. ICM gives the first answer
from the chip counts. In the second step that answer is corrected every ten
rounds by another small network, fitted to how thousands of complete
tournaments played by the current policy really ended. The correction covers
what ICM leaves out, such as the position, the blinds to come and the player's
edge over the table. The idea follows
[ICM Out!](https://arxiv.org/abs/2608.09586), which computes such values exactly
for a small game.

## What did not work

These are worth knowing before you change the training.

- **Learning from the bots alone.** That network raised or called with nine
  hands out of ten before the flop. That is right against players who fold too
  much and poor advice anywhere else.
- **Learning values against recent copies of itself.** Always taking the best
  action made the copies chase each other. After 30 rounds aces were worth more
  than 50 big blinds before the flop, because everyone paid them off, and the
  network lost to S55 heads-up. Regret matching does not run away like that,
  which is why T12 comes first.
- **Valuing actions by the network's own play.** It outplays T12 and the bots
  after the flop, so limping showed a profit with every hand, seven-deuce
  included. That is true for the network and bad advice for anyone else. T11
  still plays that way. For T10 the rest of the hand is played by T12.
- **Judging actions by playing hands to the end.** The luck of the cards still
  to come swamps small differences, so the average player came out loose in some
  spots and timid in others. In a shorter version of the test on the results
  page a network trained against it won 457 bb/100, and 241 with the critic.
- **Taking the value of later spots from the network in training.** Each round's
  values were then built on the last round's, and errors fed on themselves. In
  self-play it ran about 2.5 big blinds high before the flop, so calling looked
  good with every hand. In step 2 more rounds made the opening values worse. A
  separate critic that only learns from real results fixed both. A player who
  simply takes the best-valued action then won 69 bb/100 more than T12 from five
  T12, against 34 before.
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
| `learner.py`, `selfplay.py`, `train.py`, `tour.py` | Training |
| `evaluate.py`, `respond.py` | Checks: sessions, tough tables, table sizes, exploitability, calibration and opening ranges |

Every network has three hidden layers and about 150,000 weights. `sim.c`
repeats PokerKit's rules, the heuristic policies and the features, so it can be
wrong in ways the app is not. `tests/test_valuenet.py` replays random hands
through both and compares pots, legal raises, final stacks, decisions and
inputs.

## Train it again

```bash
cd poker_lab
python -m pokerlab.valuenet.selfplay            # balanced.npz
python -m pokerlab.valuenet.train               # weights.npz
python -m pokerlab.valuenet.train --exploit     # exploiter.npz
python -m pokerlab.valuenet.selfplay --prizes   # balanced_prizes.npz
python -m pokerlab.valuenet.tour                # tournament.npz
python -m pokerlab.valuenet.tour --exploit      # exploiter_prizes.npz
python -m pokerlab.valuenet.evaluate            # library_results/value_network.json
```

This needs numpy, scipy and a C compiler, and no graphics card. The networks in
this folder went through several runs while the method above took shape, each
starting from the one before. Their training log lists them. The commands above
follow the final method from nothing, and that has not been repeated in full.
