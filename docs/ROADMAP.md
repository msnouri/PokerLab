# PokerLab roadmap

## Research releases

S55 remains the reference policy. Each new candidate should be selectable and
tested on shared deals with frozen parameters and unfamiliar opponents.

| Version | Focus | Evidence to collect |
|---|---|---|
| [1.1](../poker_lab/library_results/v1.1/README.md) | Correct river equity and deal-level statistics | Regression cases, archived deal replay, raw seat outcomes |
| 1.2 · T13 Precision | Calibrate ranges with bet sizes and effective stacks | Held-out range log score, calibration and chip outcomes |
| 1.3 · T14 Adaptive | Import completed histories and learn opponent tendencies with uncertainty | Chronological splits, unseen players and style changes |
| 1.4 · T15 Sizing | Evaluate several legal bet sizes and opponent responses | Paired comparisons with single-size policies |
| 1.5 · T16 River | Solve a reduced heads-up river game and visualize action values | Exact best responses on small games, convergence and latency |
| 1.6 | Extend bounded search to turn and flop | Equal-budget comparisons with river-only search |
| 2.0 · T17 Hybrid | Combine ranges, opponent memory and search | Separate heads-up and multiplayer evaluations, component tests and response times |

Versions after 1.1 are proposed experiments. Their policy IDs are reserved for planning.

## Done

- **Opponent ranges.** `pokerlab/ranges.py` estimates each opponent's range
  from position, stack and every action they took, with a model fitted to
  970,066 simulated decisions and checked on 20,000 held-out hands
  ([results](../poker_lab/library_results/v1.1/README.md)). T05 uses these ranges. The Agent Lab draws it as a heat map when you click a player.
- **Opponent stacks in `Observation`.** Policies now see the public action
  history, every seat's stack and bet, and the prize structure.
- **Tournament maths.** Malmuth–Harville ICM, a sit and go structure with
  rising blinds and eliminations, the T06 jam-or-fold policy that uses them, a
  2,000-tournament benchmark, and a sit and go mode in the lab.
- **Session persistence and review.** The lab saves every decision to a local
  SQLite file. The review window shows agreement by position and street, your
  tendencies, and the spots you played differently, most value lost first, each
  one replayable.
- **Strategy editor.** Copy a heuristic, move its parameters, watch the range
  grid change, test it against your table and save it as U01 to U99. Saved
  strategies work in the lab, the opponents dialog and the JSON bot.
- **Parameter search.** Successive halving with the paired benchmark as the
  fitness function, a held-out check and a robustness check on other fields.
  It found T07 ([runs](../poker_lab/tuning_results/README.md)).
- **Policies that learned by playing.** T12 learned a balanced, mixed strategy
  from self-play alone. T10 follows it among strangers. Against players it knows it
  leaves it where a second network, which learned what every action and raise size
  is worth, shows a clear gain
  ([how](../poker_lab/pokerlab/valuenet/README.md)). It reads each opponent's
  record, values prize money in sit and gos, coaches in the lab by default and
  prices the mistakes in the review window.
- **A test from outside this lab.** `python -m pokerlab.pluribus` compares any
  policy with the 91,356 decisions that Pluribus and thirteen professionals made
  in their published match
  ([results](../poker_lab/library_results/README.md#next-to-pluribus-and-the-professionals)).
  Nothing is trained on those hands.
- **Linux capture.** X11 window capture and the Wayland sharing picker
  ([guide](LINUX.md)).

## Policy quality

1. **Search on top of the network.** T10 answers from one pass through the
   network. Depth-limited re-solving from the current public state (DeepStack,
   Pluribus) is the step that made research agents strong, and T10's values are
   what such a search needs at its leaves.
2. **A player that is harder to beat.** `valuenet/respond.py` measures how much
   a network trained only against T10 or T12 wins from it. The third training
   brought that from 87 to 48 bb/100 with two players and from 48 to 17 at a
   table of six. What is left is mostly in the game of two. More runs in the average,
   larger networks and more bet sizes are the next things to try. Next to strong
   players T10 still raises too often against a bet on the turn.
3. **Ranges and records for people.** The range model and the network learned
   from this repository's bots and from self-play. The hands of Pluribus show
   how close they come to strong players, but there are too few of them to learn
   from, and nothing about ordinary ones. Refitting with real hand histories
   needs the import below.

## Tooling

4. **Hand-history import.** Parse the text hand histories that poker sites
   export and feed them to the review window, so finished sessions from
   elsewhere can be graded the same way as lab sessions.
5. **Windows capture.** Vision Studio captures on macOS and Linux only.

## Distribution

6. **Signed, notarized Mac app.** `packaging/` builds an unsigned bundle; see
   [`packaging/README.md`](../packaging/README.md) for the signing step.
7. **A project licence**, then topics on the GitHub page.

## Scope note on real-money sites

PokerStars, GGPoker and partypoker prohibit bots and real-time assistance,
including charts and solvers consulted during a hand, and enforce it with
permanent bans and confiscated balances
([overview](https://www.pokernews.com/news/2020/10/what-is-meant-by-real-time-assistance-rta-38054.htm));
GGPoker additionally bans third-party poker software while its client runs
([report](https://www.pokerlistings.com/news/ggpoker-has-tightened-its-policy-on-third-party-software)).
The other players at those tables have not agreed to play against software.
PokerLab therefore stays a study tool: practice tables, benchmarks, and review
of finished hands. It does not click in, hide from, or advise during play on a
poker client, and those features are not on this roadmap.
