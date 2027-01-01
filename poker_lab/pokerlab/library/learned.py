"""T10 to T12: players that learned by simulated play, without solver outputs, human hands or expert rules.

T12 learned by playing only itself (valuenet/selfplay.py). It mixes its
actions, the way a balanced player does.

T10 adds a network that says what every action is worth (valuenet/train.py).
It was fitted to millions of simulated decisions in which each legal action
was played out. Among strangers T10 plays T12's mix. The more hands it has seen
of its opponents (`Observation.reads`), the sooner it leaves out actions that are
worth less than the best one. The values assume balanced opponents until their
record says otherwise.

T11 is a network of the same kind that only met heuristic bots like the ones
in this lab. It takes the action it values most, wins more from them and is
easier to beat.

Tournaments with two prizes use networks trained the same way to earn prize
money instead of chips (valuenet/tour.py). The values describe play against
those opponents. They are not equilibrium values and carry no guarantee.
"""
from dataclasses import replace

import numpy as np

from . import Policy, register

CASH, TOURNAMENT = 'weights.npz', 'tournament.npz'
EXPLOITER, EXPLOITER_PRIZES = 'exploiter.npz', 'exploiter_prizes.npz'
BALANCED, BALANCED_PRIZES = 'balanced.npz', 'balanced_prizes.npz'
CLOSE, ERROR = .2, .1  # shares of the pot plus the best value: closer actions are called close, and closer still they
                       # are within the network's error


def usable(o):
    """The network needs every seat's stack and bet, which older callers may leave out."""
    return len(o.stacks) == o.players and len(o.bets) == o.players


def _menu(o, soft=False):
    """The actions T11 chooses between when `soft`, and otherwise those of T10 and T12.

    T10 and T12 go all-in only for a few times the pot. When everybody before them has folded they raise or fold,
    except in the small blind. Pluribus tried calling there too and dropped it by itself (Brown and Sandholm,
    Science 2019).
    """
    from ..valuenet.features import effective, limps_in, menu
    from ..valuenet.net import DEEP
    left_out = set()
    if not soft and effective(o, {r[0] for r in o.history if r[2] == 'fold'}) > DEEP * (o.pot + o.to_call):
        left_out.add(8)
    if not soft and limps_in(o):
        left_out.add(1)
    return {k: v for k, v in menu(o).items() if k not in left_out}


def _network(o, soft):
    """(network of T10, or T11 when `soft`, chips-to-value factor, unit name). Heads-up for one prize, chips are
    prizes."""
    from ..valuenet.features import unit
    from ..valuenet.net import network
    if len(o.payouts) > 1:
        return network(EXPLOITER_PRIZES if soft else TOURNAMENT), unit(o) / (sum(o.stacks) + o.pot), 'prize'
    return network(EXPLOITER if soft else CASH), unit(o) / o.big_blind, 'bb'


def action_values(o, soft=False, every_size=False):
    """The actions the network chooses between in `o` with what each is worth compared with folding.

    `value` is in big blinds, or in shares of the prize pool when `unit` is 'prize'. `every_size` adds what T10
    values but never does, to judge someone else.
    """
    from ..valuenet.features import ACTIONS, features, menu
    legal = menu(o) if every_size else _menu(o, soft)
    net, scale, unit_name = _network(o, soft)
    x, cls = features(o, soft)
    q = net.values(x[:net.inputs], cls) * scale
    if 0 in legal:
        q = q - q[0]
    return [{'action': 'fold' if k == 0 else 'call' if k == 1 else 'raise', 'name': ACTIONS[k],
             'raise_to': legal[k] if k > 1 else None, 'value': float(q[k]), 'unit': unit_name} for k in sorted(legal)]


def choices(o, soft=False):
    """`action_values` with how often T10, or T11 when `soft`, takes each action."""
    from ..valuenet.features import ACTIONS
    rows = action_values(o, soft)
    q = np.array([[r['value'] for r in rows]])
    if soft:
        p = np.eye(len(rows))[q.argmax(1)]
    else:
        mix = {ACTIONS[k]: v for k, v in _balanced_mix(o)}
        p = _near_best(o, q, np.array([[mix.get(r['name'], 0.) for r in rows]]), rows[0]['unit'])
    return [{**r, 'probability': float(v)} for r, v in zip(rows, p[0])]


def _near_best(o, values, mix, unit_name):
    """Rows of T12's mix without the actions worth clearly less than the best one."""
    from ..valuenet.net import near_best
    return near_best(values, mix, *_scale(o, unit_name))


def _scale(o, unit_name):
    """What decides how close two values are: the pot after calling, in their unit, and how well the opponents
    are known."""
    from ..valuenet.features import familiarity, features
    chips = sum(o.stacks) + o.pot if unit_name == 'prize' else o.big_blind
    return (o.pot + o.to_call) / chips, familiarity(features(o)[0])


def value_of(o, rows, action, amount=0):
    """Value of any legal action, reading raise sizes between the listed ones by interpolation."""
    if action == 'fold':
        return next((r['value'] for r in rows if r['action'] == 'fold'), 0.)
    if action in ('call', 'check'):
        return next(r['value'] for r in rows if r['action'] == 'call')
    raises = sorted((r['raise_to'], r['value']) for r in rows if r['action'] == 'raise')
    if not raises:
        return next(r['value'] for r in rows if r['action'] == 'call')
    sizes, values = zip(*raises)
    return float(np.interp(np.log(max(1, amount)), np.log(sizes), values))


def share_of(rows, action, amount=0):
    """How often a policy does this, from its actions with probabilities. Raises within 35 % count as the same."""
    kind = 'call' if action == 'check' else action
    return sum(r['probability'] for r in rows if ('call' if r['action'] == 'check' else r['action']) == kind
               and (kind != 'raise' or .65 <= amount / r['raise_to'] <= 1.35))


def action_loss(o, action, amount=0, soft=False):
    """Big blinds given up by an action compared with the best one, or None without a public record.

    It is zero for anything the policy does at least one time in ten, and for differences within the network's
    error. In a tournament the prize share is converted at the average value of a chip.
    """
    if not usable(o):
        return None
    rows = choices(o, soft)
    best, unit_name = max(r['value'] for r in rows), rows[0]['unit']
    lost = best - value_of(o, action_values(o, soft, True), action, amount)
    if share_of(rows, action, amount) >= .1 or lost <= ERROR * (_scale(o, unit_name)[0] + max(best, 0)):
        return 0.
    return float(lost * (sum(o.stacks) + o.pot) / o.big_blind if unit_name == 'prize' else lost)


def _every_hand(o, inputs, soft=False):
    """Network inputs for this preflop spot with each of the 169 starting hands."""
    from ..ranges import class_name
    from ..valuenet.features import features, hand_numbers
    x, _ = features(o, soft)
    rivals = o.players - 1 - len({r[0] for r in o.history if r[2] == 'fold'})
    rows = np.repeat(x[None, :inputs], 169, axis=0)
    for c in range(169):
        rows[c, 180:188] = hand_numbers(class_name(c), rivals)
    return rows, np.arange(169)


def preflop_choices(o, soft=False):
    """`choices` for all 169 starting hands in this preflop spot: legal menu, 169 x 9 values, shares and the unit."""
    net, scale, unit_name = _network(o, soft)
    legal = _menu(o, soft)
    q = np.full((169, 9), -np.inf)
    q[:, list(legal)] = net.values(*_every_hand(o, net.inputs, soft))[:, list(legal)] * scale
    if 0 in legal:
        q -= q[:, :1]
    p = np.eye(9)[q.argmax(1)] if soft else _near_best(o, q, preflop_mix(o), unit_name)
    return legal, q, p, unit_name


def _balanced(o):
    from ..valuenet.net import network
    return network(BALANCED_PRIZES if len(o.payouts) > 1 else BALANCED)


def _forget(o):
    """The same spot among strangers. The balanced player learned without records of earlier hands."""
    return replace(o, reads=()) if o.reads else o


def _balanced_mix(o):
    """[(action number, share)] of the balanced player in `o`."""
    from ..valuenet.features import features
    legal, net = _menu(o), _balanced(o)
    x, cls = features(_forget(o))
    p = net.mix(x[None, :net.inputs], np.array([cls]), legal)[0]
    return [(k, float(p[k])) for k in sorted(legal)]


def action_mix(o):
    """How often the balanced player takes each action in `o`."""
    legal = _menu(o)
    return [{'action': 'fold' if k == 0 else 'call' if k == 1 else 'raise', 'raise_to': legal[k] if k > 1 else None,
             'probability': p} for k, p in _balanced_mix(o) if p > 0]


def preflop_mix(o):
    """`action_mix` for all 169 starting hands in this preflop spot, as a 169 x 9 array of probabilities."""
    net = _balanced(o)
    return net.mix(*_every_hand(_forget(o), net.inputs), _menu(o))


def _pick(rows, draw):
    """The action that a uniform `draw` selects from rows with probabilities."""
    u, chosen = min(max(draw, 0.), 1 - 1e-12), None
    for row in rows:
        if row['probability'] > 0:
            chosen = row
            u -= row['probability']
            if u < 0:
                break
    return chosen['action'], chosen['raise_to'] or 0


@register('T10', 'Value network · learned by playing',
          'Action values learned from paired rollouts of a balanced player (pokerlab/valuenet)',
          'Cash games and sit and gos whenever the stacks of all seats are known; T06 otherwise')
class ValueNetwork(Policy):
    soft = False

    def __init__(self):
        super().__init__()
        from .icmjam import IcmJamFold
        self.fallback, self.fallback_id = IcmJamFold(), 'T06'

    def decide(self, o, draw):
        if not usable(o):
            return self.defer(o, draw, 'stacks_unknown')
        rows = choices(o, self.soft)
        prizes, best = rows[0]['unit'] == 'prize', max(r['value'] for r in rows)
        slack = CLOSE * (_scale(o, rows[0]['unit'])[0] + max(best, 0))
        self.details = {'policy_path': 'value_network_prizes' if prizes else 'value_network', 'values': rows,
                        'distribution': [r for r in rows if r['probability'] > 0],
                        'close': all(best - r['value'] <= slack for r in rows if r['probability'] >= .1),
                        'scope': 'What each action wins on average if the hand is then played '
                                 + ('to outplay weak opponents' if self.soft else 'on soundly')}
        return _pick(rows, draw)


@register('T11', 'Exploiter · trained against bots',
          'Approximate policy iteration against heuristic bots (pokerlab/valuenet)',
          'Same as T10; meant for beating this lab\'s bots, not for strong opponents')
class SoftTableNetwork(ValueNetwork):
    soft = True


@register('T12', 'Balanced player · self-play',
          'Self-play with networks towards a quantal response equilibrium (pokerlab/valuenet)',
          'Cash games and sit and gos whenever the stacks of all seats are known; T06 otherwise')
class BalancedPlayer(ValueNetwork):
    def decide(self, o, draw):
        if not usable(o):
            return self.defer(o, draw, 'stacks_unknown')
        rows = action_mix(o)
        self.details = {'policy_path': 'self_play_mix', 'distribution': rows,
                        'scope': 'Learned by playing only itself; takes each action as often as shown'}
        return _pick(rows, draw)
