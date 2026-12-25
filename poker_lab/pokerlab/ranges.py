"""Opponent range estimates from public actions.

Each opponent starts with every two-card combination the hero cannot see as
equally likely. Every public action they take multiplies each combination by
the probability that a player holding it takes that action in that context:

    weight(combo) = prior(combo) x product over their actions of P(action | combo, context)

The probabilities come from `range_model.json`, fitted by `range_fit.py` to
simulated play of this repository's own policies. They describe how that
population acts. Against people who play differently, the estimate is only as
good as the resemblance.

Context, preflop: position group, raises already made on the street, stack
depth, and whether the price is a large share of the stack. Context,
postflop: street, whether the player faces a bet or a raise, heads-up or
multiway, and whether they made the last preflop raise. Within a postflop
context a combination is described by its made-hand percentile on that
street's board (10 bands) and whether it holds a flush or straight draw.

History tuples, as built by the engine and the lab table, contain
(seat, street, action, amount, to_call, pot, raises, stack, active):
action is fold, check, call, raise or allin; amount is the raise-to total or
the chips called; to_call, pot, raises (bets and raises already made on the
street), stack (chips behind) and active (players still in) are measured
just before the action.
"""
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path

import eval7
from eval7 import xorshift_rand
import numpy as np

from .agent import CARD_TEXT, ECARDS, equity

ASSET = Path(__file__).with_name('range_model.json')
RANKS = 'AKQJT98765432'
CARD_INDEX = {c: i for i, c in enumerate(CARD_TEXT)}
COMBOS = tuple(combinations(range(52), 2))
COMBO_INDEX = {pair: k for k, pair in enumerate(COMBOS)}
COMBO_CARDS = tuple((ECARDS[CARD_TEXT[a]], ECARDS[CARD_TEXT[b]]) for a, b in COMBOS)
COMBO_A = np.array([a for a, _ in COMBOS])
COMBO_B = np.array([b for _, b in COMBOS])
GROUPS = ('EP', 'MP', 'CO', 'BTN', 'SB', 'BB')
PRE_ACTIONS = ('fold', 'call', 'raise', 'allin')
POST_ACTIONS = ('fold', 'call', 'raise')
EDGES = np.array([.2, .35, .5, .6, .7, .8, .88, .94, .98])
FIELDS = ('seat', 'street', 'action', 'amount', 'to_call', 'pot', 'raises', 'stack', 'active')
BOARD_SIZE = (0, 3, 4, 5)


def class_index(c1, c2):
    """Index in the 13 x 13 grid used by the GUI: pairs on the diagonal,
    suited hands above it (row = higher rank), offsuit below it."""
    r1, r2 = RANKS.index(c1[0]), RANKS.index(c2[0])
    if r1 == r2:
        return r1 * 13 + r1
    hi, lo = min(r1, r2), max(r1, r2)
    return hi * 13 + lo if c1[1] == c2[1] else lo * 13 + hi


def class_name(index):
    i, j = divmod(index, 13)
    if i == j:
        return RANKS[i] * 2
    return RANKS[i] + RANKS[j] + 's' if i < j else RANKS[j] + RANKS[i] + 'o'


COMBO_CLASS = np.array([class_index(CARD_TEXT[a], CARD_TEXT[b]) for a, b in COMBOS])
CLASS_COMBOS = np.bincount(COMBO_CLASS, minlength=169)
# Rank slots 0..13 (ace counted low in slot 0 and high in slot 13) and suits.
_RANK_SLOT = np.array([2 + '23456789TJQKA'.index(c[0]) - 1 for c in CARD_TEXT])
_SUIT = np.array(['cdhs'.index(c[1]) for c in CARD_TEXT])


def _rank_mask(cards):
    mask = np.zeros((len(cards), 14), dtype=np.int8)
    slots = _RANK_SLOT[cards]
    mask[np.arange(len(cards)), slots] = 1
    mask[np.arange(len(cards)), 0] |= (slots == 13).astype(np.int8)
    return mask


_COMBO_RANKS = np.minimum(1, _rank_mask(COMBO_A) + _rank_mask(COMBO_B))
_COMBO_SUITS = np.zeros((1326, 4), dtype=np.int8)
np.add.at(_COMBO_SUITS, (np.arange(1326), _SUIT[COMBO_A]), 1)
np.add.at(_COMBO_SUITS, (np.arange(1326), _SUIT[COMBO_B]), 1)
_WINDOWS = np.array([[1 if lo <= k < lo + 5 else 0 for k in range(14)] for lo in range(10)], dtype=np.int8)


def group(seat, players):
    """Position group of an engine seat (0 SB, 1 BB, last seat the button)."""
    if players == 2:
        return 3 if seat == 1 else 5
    if seat == 0:
        return 4
    if seat == 1:
        return 5
    off = players - 1 - seat
    return (3, 2, 1)[off] if off < 3 else 0


def depth(stack, bb):
    x = stack / bb
    return 0 if x <= 15 else 1 if x <= 40 else 2


def pre_context(record, players, bb):
    seat, _, _, _, to_call, _, raises, stack, _ = record
    big = int(to_call > .35 * max(1, stack)) if raises else 0
    return group(seat, players), min(raises, 3), depth(stack, bb), big


def post_context(record, aggressor):
    seat, street, _, _, to_call, _, raises, _, active = record
    facing = 0 if not to_call else 1 if raises <= 1 else 2
    return street, facing, int(active > 2), int(seat == aggressor)


def action_index(action, street):
    if action == 'fold':
        return 0
    if action in ('call', 'check'):
        return 1
    return 3 if action == 'allin' and street == 0 else 2


@lru_cache(maxsize=4096)
def board_features(board):
    """Per combo: band of made-hand percentile x 2 + draw flag, and a live mask."""
    dead = [CARD_INDEX[c] for c in board]
    live = ~(np.isin(COMBO_A, dead) | np.isin(COMBO_B, dead))
    cards = [ECARDS[c] for c in board]
    values = np.zeros(1326, dtype=np.int64)
    for k in np.flatnonzero(live):
        values[k] = eval7.evaluate([*COMBO_CARDS[k], *cards])
    v = values[live]
    order = np.argsort(v, kind='stable')
    sorted_v = v[order]
    first = np.searchsorted(sorted_v, v, side='left')
    last = np.searchsorted(sorted_v, v, side='right')
    pct = np.zeros(1326)
    pct[live] = (first + last) / 2 / len(v)
    band = np.searchsorted(EDGES, pct, side='right')
    draw = np.zeros(1326, dtype=np.int64)
    if len(board) < 5:
        board_idx = np.array(dead)
        board_ranks = np.minimum(1, _rank_mask(board_idx).sum(axis=0))
        joined = np.minimum(1, _COMBO_RANKS + board_ranks)
        have = joined @ _WINDOWS.T
        added = ((_COMBO_RANKS & (1 - board_ranks)) @ _WINDOWS.T) > 0
        straight = ((have == 4) & added).any(axis=1) & ~(have == 5).any(axis=1)
        suits = _COMBO_SUITS + np.bincount(_SUIT[board_idx], minlength=4)
        flush = ((suits == 4) & (_COMBO_SUITS > 0)).any(axis=1) & ~(suits >= 5).any(axis=1)
        draw = (straight | flush).astype(np.int64)
    return band * 2 + draw, live


class RangeModel:
    """Fitted P(action | hand, context) tables; see the module docstring."""

    def __init__(self, data):
        if data.get('schema_version') != 1:
            raise RuntimeError('Range model schema 1 is required')
        self.meta = data.get('meta', {})
        self.pre = {tuple(int(x) for x in k.split('|')): np.asarray(v, dtype=float) for k, v in data['pre'].items()}
        self.post = {tuple(int(x) for x in k.split('|')): np.asarray(v, dtype=float) for k, v in data['post'].items()}
        self.pre_default = np.asarray(data['pre_default'], dtype=float)
        self.post_default = np.asarray(data['post_default'], dtype=float)

    def pre_table(self, context):
        return self.pre.get(context, self.pre_default)

    def post_table(self, context):
        return self.post.get(context, self.post_default)

    def likelihood(self, record, players, bb, board, aggressor):
        """P(this action | combo) for all 1326 combos."""
        street, action = record[1], record[2]
        act = action_index(action, street)
        if street == 0:
            return self.pre_table(pre_context(record, players, bb))[COMBO_CLASS, act]
        features, _ = board_features(tuple(board[:BOARD_SIZE[street]]))
        return self.post_table(post_context(record, aggressor))[features, act]


@lru_cache(maxsize=1)
def model():
    return RangeModel(json.loads(ASSET.read_text()))


def dead_mask(cards):
    dead = [CARD_INDEX[c] for c in cards]
    return np.isin(COMBO_A, dead) | np.isin(COMBO_B, dead)


def aggressor_of(history):
    raisers = [r[0] for r in history if r[1] == 0 and r[2] in ('raise', 'allin')]
    return raisers[-1] if raisers else None


def estimate(history, players, bb, known, board, seats=None, fitted=None):
    """Posterior weights over 1326 combos for each opponent seat.

    `known` are the cards the estimating player can see (their hole cards and
    the board). Seats that folded are dropped. Weights are normalised to sum to 1.
    """
    fitted = fitted or model()
    history = tuple(tuple(r) for r in history)
    folded = {r[0] for r in history if r[2] == 'fold'}
    if seats is None:
        seats = [s for s in range(players) if s not in folded]
    seats = [s for s in seats if s not in folded]
    prior = (~dead_mask(tuple(known))).astype(float)
    aggressor = aggressor_of(history)
    out = {}
    for seat in seats:
        w = prior.copy()
        for record in history:
            if record[0] == seat:
                w *= fitted.likelihood(record, players, bb, board, aggressor)
        total = w.sum()
        out[seat] = w / total if total > 0 else prior / prior.sum()
    return out


def observation_ranges(o):
    """Ranges of the opponents still in, as seen by the player in `o`."""
    folded = {r[0] for r in o.history if r[2] == 'fold'}
    seats = [s for s in range(o.players) if s != o.seat and s not in folded]
    return estimate(o.history, o.players, o.big_blind, tuple(o.hole) + tuple(o.board), o.board, seats)


def class_weights(weights):
    """169 grid values: the share of each class's live combos the range keeps (0..1)."""
    totals = np.bincount(COMBO_CLASS, weights=weights, minlength=169)
    peak = max(1e-12, float(weights.max()))
    live = np.bincount(COMBO_CLASS, weights=(weights > 0).astype(float), minlength=169)
    with np.errstate(invalid='ignore', divide='ignore'):
        share = np.where(live > 0, totals / np.maximum(live, 1) / peak, 0.)
    return share


def range_width(weights):
    """Effective share of all 1326 combos the range keeps, between 0 and 1."""
    peak = float(weights.max())
    return float(weights.sum() / peak / 1326) if peak > 0 else 0.


def _seed(*parts):
    value = 1469598103934665603
    for part in parts:
        for ch in repr(part):
            value = ((value ^ ord(ch)) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return value


def _river_equity(hole, board, weights):
    """Exact showdown share against one range, conditioned on all seven known cards."""
    # eval7.py_hand_vs_range_exact ignores weights. Use only its hand ranker.
    w = np.asarray(weights, dtype=float)
    if w.shape != (len(COMBOS),) or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError('Expected 1326 finite nonnegative combo weights')
    live = np.flatnonzero((w > 0) & ~dead_mask(tuple(hole) + tuple(board)))
    if not live.size:
        raise ValueError('River range has no compatible positive-weight hands')
    cards = [ECARDS[c] for c in board]
    hero = eval7.evaluate([ECARDS[c] for c in hole] + cards)
    ranks = np.fromiter((eval7.evaluate([*COMBO_CARDS[k], *cards]) for k in live),
                        dtype=np.int64, count=live.size)
    mass = w[live]
    mass /= mass.max()
    return float((mass[ranks < hero].sum() + .5 * mass[ranks == hero].sum()) / mass.sum())


def equity_vs(hole, board, ranges, iterations=1200, seed=0):
    """Hero equity against one weighted range per opponent (ties share the pot).

    Heads-up on the river sums every legal combo with its original weight.
    Before the river, eval7's fast sampler is used, but it treats every entry
    of a range as equally likely, so the weights are first turned into 1500
    combos drawn in proportion to them. Multiway uses a seeded sampler written
    here, which is slower, so it runs fewer samples. All of it is seeded, so
    the same inputs give the same answer.
    """
    if len(board) == 5 and len(ranges) == 1:
        return _river_equity(hole, board, ranges[0])
    hand = [ECARDS[c] for c in hole]
    cards = [ECARDS[c] for c in board]
    ranges = [w for w in ranges if w.sum() > 0]
    if not ranges:
        return .5
    if len(ranges) == 1:
        w = ranges[0]
        idx = np.flatnonzero(w > w.max() * 1e-4)
        rng = np.random.default_rng(seed)
        drawn = rng.choice(len(idx), size=1500, p=w[idx] / w[idx].sum())
        xorshift_rand.seed(seed % 2_000_000_000 + 1)
        return float(eval7.py_hand_vs_range_monte_carlo(hand, [(COMBO_CARDS[k], 1.) for k in idx[drawn]], cards,
                                                       iterations * 4))
    return _monte_carlo(tuple(hole), tuple(board), ranges, max(200, iterations // 2), seed)


def _monte_carlo(hole, board, ranges, iterations, seed):
    """Seeded sampler: opponents' combos from their weights, then the runout."""
    rng = np.random.default_rng(seed)
    dead = {CARD_INDEX[c] for c in hole + board}
    hand = [ECARDS[c] for c in hole]
    cards = [ECARDS[c] for c in board]
    missing = 5 - len(board)
    picks = [rng.choice(1326, size=iterations * 3, p=w / w.sum()) for w in ranges]
    pool = np.array([i for i in range(52) if i not in dead])
    runouts = rng.integers(0, len(pool), size=(iterations * 3, missing + 4)) if missing else None
    win = done = 0.
    t = 0
    while done < iterations and t < iterations * 3:
        used = set()
        combos = []
        ok = True
        for p in picks:
            a, b = COMBOS[p[t]]
            if a in used or b in used:
                ok = False
                break
            used.add(a)
            used.add(b)
            combos.append(p[t])
        if ok and missing:
            run = []
            for r in runouts[t]:
                card = int(pool[r])
                if card not in used and card not in run:
                    run.append(card)
                    if len(run) == missing:
                        break
            if len(run) < missing:
                ok = False
        t += 1
        if not ok:
            continue
        full = cards + [ECARDS[CARD_TEXT[c]] for c in (run if missing else ())]
        mine = eval7.evaluate(hand + full)
        best, ties = -1, 0
        for k in combos:
            v = eval7.evaluate([*COMBO_CARDS[k], *full])
            if v > best:
                best, ties = v, 1
            elif v == best:
                ties += 1
        if mine > best:
            win += 1
        elif mine == best:
            win += 1 / (1 + ties)
        done += 1
    return win / done if done else .5


@lru_cache(maxsize=512)
def _public_ranges(history, players, bb, board, seats):
    """Ranges given only public cards; the hero's own cards are removed afterwards."""
    return estimate(history, players, bb, board, board, list(seats))


def ranges_for(hole, board, players, bb, seat, history):
    """Opponent seats still in, and their ranges with the hero's cards removed."""
    folded = {r[0] for r in history if r[2] == 'fold'}
    seats = tuple(s for s in range(players) if s != seat and s not in folded)
    public = _public_ranges(history, players, bb, tuple(board), seats)
    blocked = ~dead_mask(tuple(hole))
    out = {}
    for s in seats:
        w = public[s] * blocked
        out[s] = w / w.sum() if w.sum() > 0 else w
    return seats, out


@lru_cache(maxsize=20000)
def _hero_equity(hole, board, players, bb, seat, history, iterations):
    seats, ranges = ranges_for(hole, board, players, bb, seat, history)
    acted = {r[0] for r in history}
    if not board and not (acted & set(seats)):
        return equity(tuple(sorted(hole)), board, max(1, len(seats)))
    return equity_vs(hole, board, [ranges[s] for s in seats], iterations, _seed(hole, board, history))


def hero_equity(o, iterations=600):
    """Equity against the estimated ranges of every opponent still in the hand."""
    history = tuple(tuple(r) for r in o.history)
    return _hero_equity(tuple(o.hole), tuple(o.board), o.players, o.big_blind, o.seat, history, iterations)
