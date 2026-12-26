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

`selfplay.py` trains three networks side by side.

- **Advantages.** Copies of the current player take every seat. At each
  decision every legal action is played out with the same cards and the same
  random draws. The network learns how much better or worse each action did
  than the player's own mix, averaged over the rounds so far with recent ones
  counting much more.
- **A soft choice.** The next player prefers the better actions, but it does not
  switch to them completely. It takes an action that is worse by one *heat*
  about a third as often as the best one. The heat starts at a fifth of the pot
  and falls to three hundredths, quickly at first and slowly later. Actions of
  nearly the same value are therefore all played, whatever small errors the
  network makes. Such a player
  approaches an equilibrium of a game in which everybody makes small mistakes,
  and an ordinary one as the heat falls
  ([Sokota and others, 2023](https://arxiv.org/abs/2206.05825)).
- **The critic.** Playing a hand to the end once says little about an action,
  because most of the result is the luck of the cards still to come. The critic
  learns what a spot is worth to the current player from what its hands really
  brought in. Most labels then stop at the player's next decision and count the
  critic's value. That removes about seven eighths of the variance before the
  flop.
- **The average.** The players of single rounds still wander. The third network
  learns how often the players of all rounds took each action, with round t
  counting in proportion to t. That is T12. It skips anything it would do less
  than one time in twenty, which is mostly left over from hotter rounds.

These players fold, call, bet half the pot, the pot, two and a half times the
pot or everything. When everybody before them has folded they raise or fold, and
only the small blind may just call. Pluribus started out calling there from every
seat and stopped by itself
([Brown and Sandholm, 2019](https://doi.org/10.1126/science.aay2400)).
Opponents in training do other things now and then: a fifth of their raises get
the next smaller or larger size, and one time in twenty they call where these
players never would. So T12 also learns to answer what it does not do itself.

The luck in the labels is what limits the result. Every one of the fifty
million labelled decisions of a run is therefore kept, on disk, and used about
four times.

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

- **three tenths of that among strangers.** T10 then plays much like T12 and only
  removes its larger mistakes.
- **falling towards one tenth as records grow.** It is two tenths after 25 hands
  with a player and an eighth after 200. The values take the records as input.
  Someone who folds or calls too much makes some actions clearly better, and
  those are the ones T10 then takes.

The margin matters more than the values do. A player who always takes the
best-valued action never mixes and acts on every small error. A network trained
only against it won 655 bb/100 from it heads-up, more than one won from S55. A
margin of a tenth brought that down to 114 and three tenths to 87, about what
T12's own mix loses
([results](../../library_results/README.md#policies-that-learned-by-playing)).
Someone who first builds up a false record could therefore win more from T10
than a stranger can.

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
- **Cooling too fast.** With a final heat of a fiftieth of the pot in a run of 180
  rounds the players started to chase each other again, and a trained opponent
  won three times as much as with a final heat of a sixteenth. A thirtieth
  works after a thousand rounds.
- **Averaging only the last players.** When round t counted with its cube, a
  trained opponent won 278 bb/100 heads-up from the average and 63 from five
  copies of it. In proportion to t it won about 100 and 40 in the same run. The
  last players take turns in beating each other, and only a long average evens
  that out.
- **Using few labels often.** Earlier runs kept four million labels in memory and
  used each about sixteen times. With 2.4 million labels of one player, four
  uses led to much better actions on fresh hands than twenty, and a network
  twice as wide did worse after twenty than the player it was meant to improve.
  Twice as many labels helped again.
- **No large bet of its own.** T12 used to choose between half the pot, the pot
  and all-in. It met larger bets only by chance, made with any hand, and learned
  to raise them far too often. In a short run a trained opponent won
  276 bb/100 with every size and 158 with sizes up to the pot. Now two and a
  half times the pot is one of T12's own sizes, so both sides of such a bet are
  learned.
- **Calling first in.** With calls allowed from every seat the network called
  with a quarter of its hands on the button and folded too many of the others.
  Without them it opens more and agrees more often with the professionals.
- **Labels averaged over every hand the opponents could hold.** They have an
  eighth of the variance. But every value then rests on the critic's values of
  later spots, and errors travelled from the river to the flop. In the same time
  the result was more beatable than with single hands and a critic that only
  learns from real results.
- **Never doing what is worth less than folding.** In an equilibrium nothing is.
  T10 does it now and then, mostly with weak calls, so it was made to leave out
  everything that its values put a tenth of the pot below folding. It then
  folded a little more, and trained opponents learned to bluff it. They won 108
  bb/100 heads-up instead of 87, 94 instead of 48 from five copies, and 26 % of
  the prizes in a sit and go instead of 23 %.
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
| `fit.c` | The fitting step in C, for processors with a matrix unit. Others use the numpy version in `learner.py` |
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

This needs numpy, scipy, a C compiler and about 28 GB of free disk space for the
labels of the first command (set `TMPDIR` to choose where), and no graphics card.
On two cores the first command took 40 minutes and the second 20. T10's and
T12's networks come from one run of this method, from nothing. Another seed
gives other weights, and how beatable they are varies from run to run. T11's
networks are older. They were trained the same way against the same bots.
