"""Sit and go structure, exact ICM, and payout-aware checks for all-in spots.

ICM is the Malmuth-Harville model: a player's chance of finishing first is
their share of the chips, and the remaining places follow recursively among
the others. It is exact for that model and ignores skill and position.
"""
from dataclasses import dataclass
from functools import lru_cache
import random

from .engine import play_hand

LEVELS = ((10, 20), (15, 30), (25, 50), (50, 100), (75, 150), (100, 200), (150, 300), (200, 400),
          (300, 600), (400, 800), (600, 1200), (800, 1600), (1000, 2000), (1500, 3000), (2000, 4000),
          (3000, 6000), (4000, 8000), (6000, 12000))
# Hands per blind level and starting chips. Levels change by hands, not minutes.
SPEEDS = {'regular': (12, 1500), 'turbo': (8, 1500), 'hyper': (5, 500)}
PAYOUTS = {2: (1.,), 3: (.65, .35), 4: (.65, .35), 5: (.65, .35), 6: (.65, .35)}


@dataclass(frozen=True)
class Structure:
    players: int = 6
    speed: str = 'turbo'

    def __post_init__(self):
        if self.players not in PAYOUTS or self.speed not in SPEEDS:
            raise ValueError('Sit and go needs 2 to 6 players and a known speed.')

    @property
    def hands_per_level(self):
        return SPEEDS[self.speed][0]

    @property
    def start(self):
        return SPEEDS[self.speed][1]

    @property
    def payouts(self):
        return PAYOUTS[self.players]

    def level(self, hand_no):
        """Zero-based blind level for the 1-based hand number."""
        return min((hand_no - 1) // self.hands_per_level, len(LEVELS) - 1)

    def blinds(self, hand_no):
        return LEVELS[self.level(hand_no)]

    def hands_left_in_level(self, hand_no):
        return self.hands_per_level - (hand_no - 1) % self.hands_per_level


@lru_cache(maxsize=200_000)
def _icm(stacks, payouts):
    n = len(stacks)
    if n == 1:
        return (payouts[0] if payouts else 0.,)
    if not any(payouts):
        return (0.,) * n
    total = sum(stacks)
    out = [0.] * n
    for first, stack in enumerate(stacks):
        p = stack / total
        out[first] += p * payouts[0]
        rest = _icm(stacks[:first] + stacks[first + 1:], payouts[1:])
        for j, value in enumerate(rest):
            out[j + (j >= first)] += p * value
    return tuple(out)


def icm(stacks, payouts):
    """Prize equity of every player, as shares of the prize pool.

    Players with no chips take the lowest places still open and share those
    payouts equally, as when several players bust in the same hand.
    """
    n = len(stacks)
    pay = tuple(payouts)[:n] + (0.,) * max(0, n - len(payouts))
    alive = [i for i, s in enumerate(stacks) if s > 0]
    out = [0.] * n
    busted = [i for i in range(n) if stacks[i] <= 0]
    if busted:
        share = sum(pay[len(alive):n]) / len(busted)
        for i in busted:
            out[i] = share
    if alive:
        for i, value in zip(alive, _icm(tuple(int(stacks[i]) for i in alive), pay[:len(alive)])):
            out[i] = value
    return out


def call_check(o):
    """Payout-aware price of calling an all-in, heads-up in the pot.

    Returns None unless the observation is a tournament spot where calling ends
    the betting with someone all-in and exactly one opponent is left.
    Otherwise returns the prize equity after folding, winning and losing, the
    equity a call needs under ICM, and the equity it needs in chips.
    """
    if not o.payouts or not o.stacks or not o.to_call or o.active != 2:
        return None
    folded = {r[0] for r in o.history if r[2] == 'fold'}
    others = [s for s in range(o.players) if s != o.seat and s not in folded]
    if len(others) != 1:
        return None
    v = others[0]
    stacks = list(o.stacks)
    x = min(o.to_call, o.stack)
    if not (stacks[v] == 0 or x >= o.stack):
        return None
    villain_bet = o.bets[v] if o.bets else o.bet + o.to_call
    excess = max(0, villain_bet - o.bet - x)
    contested = o.pot + x - excess
    fold = list(stacks)
    fold[v] += o.pot
    win = list(stacks)
    win[o.seat] = stacks[o.seat] - x + contested
    win[v] = stacks[v] + excess
    lose = list(stacks)
    lose[o.seat] = stacks[o.seat] - x
    lose[v] = stacks[v] + excess + contested
    ev = {k: icm(s, o.payouts)[o.seat] for k, s in (('fold', fold), ('win', win), ('lose', lose))}
    spread = ev['win'] - ev['lose']
    required = (ev['fold'] - ev['lose']) / spread if spread > 1e-12 else 1.
    return {**ev, 'required': max(0., min(1., required)), 'chip_required': x / contested, 'villain': v}


def run_sng(lineup, seed, structure=Structure(), cap=400):
    """Play one sit and go to the end. `lineup[0]` is the player whose result is reported.

    Players keep their order around the table; the button moves one seat per
    hand. The hero's starting seat is chosen by the seed so that paired runs
    with different hero policies start from the same seating and deals.
    """
    n = structure.players
    if len(lineup) != n:
        raise ValueError('Lineup size must match the structure.')
    rng = random.Random(seed)
    order = list(range(n))
    rng.shuffle(order)
    stacks = {i: structure.start for i in order}
    finish = {}
    award = {}
    hand = 0
    stats = {i: [3., 10., 2., 8.] for i in order}
    while len(order) > 1 and hand < cap:
        hand += 1
        _, bb = structure.blinds(hand)
        before = [stacks[i] for i in order]
        payouts = structure.payouts[:len(order)]
        result = play_hand([lineup[i] for i in order], before, bb, seed * 100_003 + hand * 1009,
                           stats=[stats[i] for i in order], tournament=True, payouts=payouts)
        for i, value in zip(order, result['after']):
            stacks[i] = value
        busted = [i for i in order if stacks[i] == 0]
        if busted:
            # A bigger starting stack finishes higher; equal stacks share the places.
            place = len(order) - len(busted) + 1
            for size in sorted({before[order.index(i)] for i in busted}, reverse=True):
                tied = [i for i in busted if before[order.index(i)] == size]
                places = range(place, place + len(tied))
                value = sum(structure.payouts[p - 1] if p <= len(structure.payouts) else 0. for p in places) / len(tied)
                for i in tied:
                    finish[i], award[i] = place, value
                place += len(tied)
        order = [i for i in order if stacks[i] > 0]
        if order:
            order = order[1:] + order[:1]
    shares = [0.] * n
    for i, value in award.items():
        shares[i] = value
    if len(order) == 1:
        finish[order[0]] = 1
        shares[order[0]] = structure.payouts[0]
        capped = False
    else:
        for i, value in zip(order, icm([stacks[i] for i in order], structure.payouts[:len(order)])):
            shares[i] = value
        capped = True
    return {'share': shares[0], 'place': finish.get(0), 'hands': hand, 'capped': capped, 'shares': shares}
