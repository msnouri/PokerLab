# Adding a strategy

There are two ways. Change the numbers of an existing heuristic in the Agent
Lab's strategy editor, with no code at all, or write a policy class in
`poker_lab/pokerlab/library/` when the idea needs new logic.

## Without code: the strategy editor

**Edit ✎** next to the coach's policy in the Agent Lab opens an editor seeded
with that policy's parameters (T05 and T07 open as S55 with their changes on
top). Fourteen sliders cover the opening range, value and bluffing thresholds,
bet size, continuation bets, check-raises and the jam-or-fold depth, plus four
switches, one of which turns on equity against estimated ranges. The 13 × 13
grid redraws as you move a slider, for any of seven preflop spots.
**Quick test** plays your draft against the current table on paired deals,
and **Auto-tune** searches nearby settings and checks the winner on deals it
has not seen ([how](../poker_lab/tuning_results/README.md)).

**Save as new** writes `U01.json`, `U02.json` and so on to the `strategies`
folder of the PokerLab data folder (`~/Library/Application Support/PokerLab`
on Mac, `~/.local/share/pokerlab` on Linux, or the folder named by
`POKERLAB_DATA_DIR`). Each file holds the fields of a `Strategy`
(`pokerlab/strategies.py`) and can be edited by hand or shared. Saved
strategies appear in the coach selector and the opponents dialog, and the JSON
bot plays them with `--strategy U01`.

## With code: a library policy

A policy is one class in `poker_lab/pokerlab/library/`. Once registered it
appears in the Agent Lab selector, the JSON bot (`--strategy T18`) and the
benchmarks, with no other file to edit.

```python
# poker_lab/pokerlab/library/tight_button.py
from . import Policy, register

@register('T18', 'Button-only opener', 'Your source here', 'Unopened pots on the button; otherwise S55')
class ButtonOnly(Policy):
    def decide(self, o, draw):
        first_in = not o.board and o.street_raises == 0 and o.pot <= 1.5 * o.big_blind
        if not first_in or o.min_raise_to is None:
            return self.defer(o, draw, 'not_first_in')        # S55 decides
        self.details = {'policy_path': 'button_only', 'scope': 'Open any button, fold elsewhere'}
        if o.seat == o.players - 1:
            return 'raise', max(o.min_raise_to, int(2.5 * o.big_blind))
        return 'fold', 0
```

Then add the module name to the tuple in `library/__init__.py::load`.

## The contract

- **Input:** an `Observation` (`pokerlab/agent.py`). Your cards, the board, pot,
  price, legal raise bounds, seat, table size, players still in and raises this
  street. It also carries the public record of the hand: `history` (every
  action so far as `(seat, street, action, amount, to_call, pot, raises,
  stack, active)`), `stacks` and `bets` for every seat, and `payouts`, the
  prize shares still to be paid (empty in cash games). `reads` holds one tuple
  of 14 counts per seat from earlier hands at the same table, in the order of
  `pokerlab.valuenet.features.READS`, and is empty when nobody keeps them. The
  Agent Lab does. Nothing about other players' cards or the deck.
- **`draw`:** a uniform number in [0, 1) supplied by the runner. Use it for
  mixed actions instead of creating your own random generator, so paired-deal
  benchmarks stay paired.
- **Output:** `('fold' | 'call' | 'raise', raise_to)`. `call` with nothing to
  call is a check. `raise_to` includes chips already bet this street and must lie
  in `[o.min_raise_to, o.max_raise_to]`; both are `None` when raising is unavailable.
- **`self.details`:** set `policy_path` (shown in the lab and counted by the
  engine) and a one-line `scope`. Add `distribution` (a list of
  `{action, raise_to, probability}`) to get the action-mix bar, or `values` (a
  list of `{action, raise_to, value, unit, probability}`, as T10 does) to get
  the value chart.
- **Out of scope?** `return self.defer(o, draw, 'reason')`. The fallback is S55
  unless the class sets `fallback_id` and `fallback`, as T06 does with T05.

Seat convention: with three or more players seat 0 is the small blind, seat 1
the big blind and the last seat the button; heads-up, seat 1 is the button.
`library/positions.py` turns that into names.

## Helpers you can call

```python
from pokerlab.ranges import hero_equity, ranges_for, range_width
from pokerlab.tournament import icm, call_check

eq = hero_equity(o)          # equity against the estimated ranges of everyone still in
seats, ranges = ranges_for(o.hole, o.board, o.players, o.big_blind, o.seat, o.history)
check = call_check(o)        # in a tournament, prize equity after fold, win and lose, and the equity a call needs
```

`hero_equity` falls back to random-hand equity until an opponent who is still
in has acted. The estimates come from a model of this repository's own
policies ([what it knows](../poker_lab/range_results/README.md)).

A policy that is a parameter set with logic on top (T05 and T07 wrap S55) can
set `editable_as = ('S55', {'ranges': True, ...})` on the class, and the
strategy editor will open it as that base with those changes.

## Before you open a pull request

```bash
cd poker_lab && python -m unittest discover -s tests -v                       # legality at five depths, registry
python -m pokerlab.library.benchmark --deals 4000 --workers 4 --candidates T18 --output my_run  # add your id to CANDIDATES first
python -m pokerlab.library.sng_benchmark --tournaments 2000 --workers 4         # for tournament policies
```

`--candidates` plays only your policy and S55. The cash benchmark writes the raw
result of every seat and a summary into the folder you name, and `--audit`
checks one against the other. State the source of the idea and what the
benchmark showed, including when it loses. The ids T13 to T17 are reserved in
the [roadmap](ROADMAP.md).
`poker_lab/library_results/README.md` is the format to follow.

## Per-hand state

A policy may implement `reset_hand()`; the engine calls it through
`Agent.start_hand()`. The Agent Lab also provides an opaque public `hand_id`
that changes between hands. External feeds must provide a reliable boundary
for policies such as T09, which keeps one sampled member for the entire hand.
Never expose the shuffled-deck seed as a hand identifier. Without a boundary,
T09 reports its S55 fallback.

T08/T09 are independently implemented, experimental paper adapters. See
[their scope and evaluation](../research/OPPONENT_POPULATION.md). Adding an ID
does not imply reproduction of an author’s full system.
