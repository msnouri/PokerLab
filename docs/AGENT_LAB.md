# Agent Lab

![Agent Lab: table, coach, policy comparison, preflop range and session](media/agent-lab.png)

```bash
python -m desktop --lab            # or: bash "Launch Poker Lab.command" --lab
python -m desktop --lab --seed 120 # same deals and same random opponents every time
```

The lab opens on a hand that is already waiting for you. Everything on screen
is computed locally from the practice engine (PokerKit) and the selected
policy. It does not read the screen or talk to another program.

**Screen recording ↗** opens the separate [window-capture and recording
view](MAC_SCREEN_RECORDING.md). It can preview an authorized browser or game
window and save a local MP4. The practice coach keeps using its own engine
state, not the captured window.

For Linux installation, X11 capture and Wayland sharing, see the
[Linux guide](LINUX.md). Use `bash launch-linux.sh --lab` after setup.

## What is on screen

| Area | What it shows |
|---|---|
| Table | Named players with position badges, their policy id (or `???`), stacks and bets in big blinds, last action per seat, the board, and opponents' cards only after a showdown they reached |
| Reads | A line under each opponent with VPIP/PFR, aggression and hands seen. Hover for 3-bet, fold to a 3-bet, continuation bet, fold to a flop bet, went to showdown and won at showdown. Counted only from the hands you have played at this table |
| Coach | The selected policy's action and equity against the opponents' likely ranges and against random hands, next to the equity the price requires. T10 and T11 add a bar chart of what each action is worth in big blinds, or in prize money in a sit and go, with the actions they take in bright colours. Other policies list the facts behind the spot and their action mix |
| Same spot, other policies | What up to five pinned policies do with the same cards and the same random variate |
| Preflop range | A 13 × 13 matrix built by asking the policy about all 169 starting hands in your current spot. Split cells are mixed actions and your hand is outlined. With T10 or T11, hover over a hand to see what each action is worth |
| Session | Hands, net big blinds, bb/100, how often your action matched the coach, and a running-result line. In a sit and go it shows your stack and your share of the prize pool instead |

## Opponent ranges

![An opponent's estimated range as a heat map](media/agent-lab-range.png)

Click any player and the range panel shows the hands their betting so far
points to. Brighter cells are likelier. Below the grid are the share of hands
they still hold, how many of their actions were read, and your equity against
that range. Click them again, or press `Esc`, to go back to your own range.

The estimate comes from `poker_lab/pokerlab/ranges.py`. Every combo starts
equally likely and is re-weighted by how likely each of the player's actions
was with that combo in that spot. The action probabilities were fitted to
970,066 decisions of this repository's policies, so the estimate describes how
those bots play. On held-out hands it cut the error of the equity estimate
when facing a bet from 0.226 to 0.125 ([validation](../poker_lab/library_results/v1.1/README.md)).
Against people it is a starting point, not a read.

The coach card uses the same estimate. Once someone still in the hand has
acted, it shows "vs ranges" next to "vs random", and T05, T06 and T07 make
their decisions from the range number.

## Opponents

![Opponents dialog: a policy or Random for each seat](media/agent-lab-opponents.png)

**Opponents…** in the top bar chooses who you play against. Each seat takes any
of the 98 policies, a strategy you saved in the editor, or **Random**, which
draws one of the 92 heuristic and library policies when the table opens.
Presets fill all seats at once (mixed, all random, tight, loose-aggressive,
callers, five copies of S55, five copies of T10). The last one is the hardest
table: T10 and T12 are by far the hardest to exploit of the policies tested, and
T10 also uses its record of how you play. S55 loses 62 bb/100 there.
Untick "Show each opponent's policy" and the table shows `???` instead of the
policy id, so you have to read each player from how they play.

In a cash game opponents have names and keep their seats, the button moves one
seat each hand, stacks carry over, and anyone who busts rebuys to the chosen
depth (the log says so). Untick "stacks carry over" to restart every hand at
the chosen depth, which is the setting to use for the short-stack policies.
**My policy** is the one that coaches you. It is independent of the opponents.

## The default coach and its two relatives

The lab opens with **T10**. It knows two things, both [learned from simulated
hands](../poker_lab/pokerlab/valuenet/README.md): how a balanced player mixes
its actions, and what each action is worth. Where its mix has more than one
action and their values are close, the coach card calls it a close decision.

T10 expects capable opponents until their record at your table says otherwise.
Among strangers it plays the balanced mix as it is, even where its values prefer
something else, and the coach card then says so. As the reads under each player
fill in, it leaves out the actions that are worth less than the best one, first
only the large differences and after a hundred hands everything from about a tenth of
the pot. The values themselves take the reads into account, so its advice shifts
with the people you play. T10 and T12 go all-in for up to six times the pot. When
everybody before them has folded they raise or fold, and only in the small blind
do they sometimes just call.

- **T12** is that balanced player on its own. It learned by playing only
  itself. The bar in the coach card and the split cells in the range grid show
  how often it does what. It is pinned next to T10 when the lab opens, so you
  can see where T10 departs from it.
- **T11** has a network of its own that only met this lab's bots. It always
  takes the action it values most. Use it to beat the bots by as much as
  possible. It is also the easiest of the three to exploit, so it is no model
  for play against people.

T10's values say how an action turns out on average when you play the rest of
the hand soundly, the way T12 would. They come from simulated hands and are not a
solver's answer. T11's
assume that you go on to outplay everyone, which is why it likes to see cheap
flops with almost anything.

A policy that mixes has more than one right answer. Anything it does at least
one time in ten counts as a match in the verdict line and in the review.

## Sit and go

![A sit and go on the bubble with the ICM price on the equity bar](media/agent-lab-sng.png)

Choose **Sit and go** in the top bar instead of **Cash game**. Everyone starts
with 1,500 chips (500 in hyper), the blinds rise every 12, 8 or 5 hands
(regular, turbo, hyper), busted players leave their chair with their finishing
place, and the top two of six are paid 65 % and 35 %. Heads-up pays the winner
only. Pills at the top of the felt show the level, the next blinds and the
players left, and each stack shows its share of the prize pool under the
independent chip model.

When you face an all-in with one opponent left in the pot, the equity bar gets
a second marker in blue: the equity a call needs in prize money, next to the
gold marker for the equity it needs in chips. On the bubble the blue marker
sits to the right, because busting costs more prize money than doubling up
wins. T06 plays these spots from that number. The session ends when you bust
or win, with your place and prize on the felt, and `Space` starts the next
tournament.

## Review

![Review window: leaks by position and street, tendencies and replayable disagreements](media/agent-lab-review.png)

Every decision you make in Coach or Quiz mode is saved to a local SQLite file
in the PokerLab data folder (`~/Library/Application Support/PokerLab` on Mac,
`~/.local/share/pokerlab` on Linux). Nothing leaves the computer. **Review**
opens them.

- **Tiles:** hands, decisions, agreement, bb/100, the value your decisions gave
  up in big blinds, and sit and go results.
- **Leaks by position and street:** how often you matched the grading policy,
  with the number of decisions. Click a cell to list only those spots.
- **You versus the policy:** what you did against what it would have done,
  and a sentence on the pattern (folding where it continues, calling where it
  raises).
- **Spots you played differently:** most value lost first. Select one
  to replay it on a small table, with the policy's reasons, how it mixes in
  that spot and what other policies do.

**Grade against** re-grades every saved decision with another policy, so you
can ask how your session looks to T05 instead of T10. The value lost is always
measured by T10, whichever policy you grade against. It is the difference
between the action you took and the best one, in big blinds, and it covers
raises, bet sizes and the betting still to come. Anything T10 itself does at
least one time in ten costs nothing, and neither does a difference below about
a tenth of the pot, which is within the network's error. Decisions saved by older
versions of the lab are priced the first time you open the window. **Export
CSV** writes the decisions with their costs.

Starting with v1.1, Review recalculates heads-up river equity from the saved
observation, including spots where other players have folded. The original
SQLite record stays intact. CSV exports include both the refreshed
`range_equity` and the original `recorded_range_equity`. Exported actions and
verdicts are the ones recorded during play. Review grades use the selected policy.

## Strategy editor

![Strategy editor with T07's tuned parameters, the preview grid and a quick test](media/agent-lab-editor.png)

**Edit ✎** next to the coach's policy copies it into the editor. Fourteen
sliders cover the opening range, value and bluff thresholds, bet size,
continuation bets, check-raises and the jam-or-fold depth, and four switches
include equity against estimated ranges. The grid redraws for any of seven
preflop spots as you move a slider.

**Quick test** plays the draft against the current table on 200 paired deals,
from every seat, and reports the difference from where you started with a 95 %
interval. **Auto-tune** searches nearby settings by successive halving and
measures the winner on 300 deals no round used. **Save as new** writes it as
U01, U02 and so on. Saved strategies show up in the coach selector, the
opponents dialog and the JSON bot (`--strategy U01`). See
[Adding a strategy](ADDING_A_STRATEGY.md) for the file format.

## Modes

- **Coach** shows the policy's move before you act. `↵` plays it.
- **Quiz** hides the move, the comparison and the preflop range until you act, then
  grades the decision as the same action, the same action with a different size, or different.
- **Watch** lets the policy play your seat, hand after hand. Watched hands are
  saved but not graded.

## Keys

| Key | Action | Key | Action |
|---|---|---|---|
| `F` | Fold | `1`–`5` | Size presets |
| `C` | Check / call | `A` | Set the raise to all-in |
| `R` | Raise the shown amount | `↵` | Play the coach's move |
| `Space` | Next hand (or next tournament) | `Q` / `W` | Quiz / Watch on and off |
| `Esc` | Back to your own range | | |

## Table options

Cash game or sit and go, for six, five, four, three or two players. Smaller
tables use the first seats of the opponents dialog. Cash tables start at 12, 25,
50, 100 or 200 big blinds. **View ▾** switches the four-colour deck, the reads
under each player and whether opponents' policies are shown. The short depths
are where T01 (Nash jam-or-fold) is in scope:

![Heads-up at 12 bb with the Nash jam range](media/agent-lab-shortstack.png)

## What the numbers are not

Equity is a Monte Carlo estimate, against random hands or against ranges
estimated from a model of this repository's bots. The values T10 and T11 show
are averages over simulated hands against copies of the network and against
those bots. They are not equilibrium values, and nothing was tested against
people. "Balanced range continues about N %" is the minimum-defence-frequency formula,
shown as context. The ICM price assumes the remaining players finish in
proportion to their stacks (Malmuth–Harville) and ignores skill and blinds.
Session results are practice chips against the policies you seated.

The lab code is `desktop/lab.py` (window), `desktop/labmodel.py` (everything
it displays, no Qt), `desktop/review.py` with `desktop/sessions.py` (review and
the session store) and `desktop/editor.py`. They are tested headless in
`desktop/tests/test_lab.py` and `desktop/tests/test_sessions.py`.
