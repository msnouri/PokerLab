"""What the value network sees, computed from a public Observation.

This is the Python twin of `features`, `menu` and `unit` in sim.c, and the
only version the app uses. tests/test_valuenet_native.py compares the two on
recorded hands. Everything here comes from the player's own cards and the
public record of the hand. Opponents' cards are not in an Observation at all.

The 242 numbers are, in order:
    0-49    street, seats, position, pot, price, stacks, betting so far
    50-159  five opponent slots of 22: stack, bet, actions this hand, reads
    160-175 the player who bet last: position, actions, reads
    176-179 average reads of the opponents still in
    180-187 starting-hand numbers
    188-223 strength of the hand on this board, draws and board texture
    224     1 when told that the field is this lab's heuristic bots (T11)
    226-241 prizes, in tournaments only
The starting hand itself (one of 169 classes) enters separately.
"""
from functools import lru_cache
import math

import eval7
import numpy as np

from ..agent import CARD_TEXT, ECARDS, hand_key, preflop_table, stable_seed
from ..ranges import COMBO_CARDS, COMBO_A, COMBO_B, class_index

CASH, DENSE, NACT, OPP = 226, 242, 9, 22
SIZES = (.33, .5, .75, 1., 1.5, 2.5)
ACTIONS = ('fold', 'call') + tuple(f'raise_{round(100 * f)}' for f in SIZES) + ('allin',)
READS = ('hands', 'vpip', 'pfr', 'three', 'three_opp', 'cbet', 'cbet_opp', 'fold_bet', 'fold_bet_opp', 'post_aggr',
         'post_call', 'post_fold', 'saw_flop', 'wtsd')
NO_READS = (0,) * len(READS)
RIVALS = 9400  # opponents' hands looked at in `strength`, spread evenly over the cards to come
_INDEX = {c: i for i, c in enumerate(CARD_TEXT)}
_BIT = [1 << k for k in range(13)]
_STRAIGHTS = [31 << k for k in range(9)] + [0x100F]


def _is_straight(mask):
    return any(mask & w == w for w in _STRAIGHTS)


@lru_cache(maxsize=4096)
def _board_values(board):
    """Value of every two-card hand on this board, and which hands the board leaves possible."""
    cards = [ECARDS[c] for c in board]
    dead = [_INDEX[c] for c in board]
    live = ~(np.isin(COMBO_A, dead) | np.isin(COMBO_B, dead))
    values = np.zeros(1326, dtype=np.int64)
    evaluate = eval7.evaluate
    for k in np.flatnonzero(live):
        a, b = COMBO_CARDS[k]
        values[k] = evaluate([a, b, *cards])
    return values, live


def _value(a, b, c, d, count):
    """Value of the best five of `count` cards, from the ranks held in each suit as bit masks (integer arrays).

    Bigger is better, and equal hands get equal numbers, as with eval7.evaluate.
    """
    number, top, five, run = _RANKS
    ranks, two = a | b | c | d, a ^ b ^ c ^ d
    two, twice = ranks ^ two, count - number[ranks]
    three, four = ((a & b) | (c & d)) & ((a & c) | (b & d)), a & b & c & d
    flush = np.where(number[a] >= 5, a, np.where(number[b] >= 5, b, np.where(number[c] >= 5, c, np.where(number[d] >= 5, d, 0))))
    out = five[ranks]
    out = np.where(twice == 1, 1 << 24 | top[two] << 16 | (five[ranks ^ two] >> 4 & 0xFFF0), out)
    high = top[two]
    low = top[two & ~(1 << high)]
    out = np.where((twice >= 2) & (two > 0),
                   2 << 24 | high << 16 | low << 12 | top[ranks & ~(1 << high) & ~(1 << low)] << 8, out)
    out = np.where((twice == 2) & (two == 0), 3 << 24 | top[three] << 16 | (five[ranks ^ three] >> 4 & 0xFF00), out)
    out = np.where(run[ranks] > 0, np.maximum(out, 4 << 24 | run[ranks] << 16), out)
    out = np.where(flush > 0, np.maximum(out, 5 << 24 | five[flush]), out)
    rest = (two | three) & ~(1 << top[three])
    out = np.where((twice >= 3) & (three > 0) & (rest > 0), np.maximum(out, 6 << 24 | top[three] << 16 | top[rest] << 12), out)
    out = np.where(four > 0, 7 << 24 | top[four] << 16 | top[ranks & ~(1 << top[four])] << 12, out)
    return np.where((flush > 0) & (run[flush] > 0), 8 << 24 | run[flush] << 16, out)


def _rank_tables():
    """For every set of ranks: how many, the highest, the best five packed into a number, and the top of a straight."""
    number, top, five, run = (np.zeros(8192, dtype=np.int64) for _ in range(4))
    for m in range(1, 8192):
        ranks = [r for r in range(12, -1, -1) if m >> r & 1]
        number[m], top[m] = len(ranks), ranks[0]
        five[m] = sum(r << 16 - 4 * k for k, r in enumerate(ranks[:5]))
        run[m] = next((r for r in range(12, 3, -1) if m >> r - 4 & 31 == 31), 3 if m & 0x100F == 0x100F else 0)
    return number, top, five, run


_RANKS = _rank_tables()
_SUITS = np.array([[1 << (c >> 2) if c & 3 == s else 0 for c in range(52)] for s in range(4)], dtype=np.int64)
_PAIRS = _SUITS[:, COMBO_A] | _SUITS[:, COMBO_B]


@lru_cache(maxsize=60_000)
def strength(hole, board):
    """Percentile now, share of hands that beat us, equity against one random
    hand, and the chances of overtaking and of being overtaken by the river."""
    values, live = _board_values(board)
    a, b = _INDEX[hole[0]], _INDEX[hole[1]]
    mine = eval7.evaluate([ECARDS[hole[0]], ECARDS[hole[1]], *(ECARDS[c] for c in board)])
    open_ = live & (COMBO_A != a) & (COMBO_B != a) & (COMBO_A != b) & (COMBO_B != b)
    v = values[open_]
    less, same, total = int((v < mine).sum()), int((v == mine).sum()), len(v)
    now = (less + .5 * same) / total
    beat = (total - less - same) / total
    if len(board) == 5:
        return now, beat, now, 0., 0.
    known = {*hole, *board}
    deck = np.array([_INDEX[c] for c in CARD_TEXT if c not in known])
    rng = np.random.default_rng(stable_seed(hole, board, 1))
    if len(board) == 4:
        runs = deck[:, None]
    else:  # every card comes on the turn and on the river equally often
        runs = np.concatenate([np.stack([deck, np.roll(deck, -k)], 1) for k in (1, 6, 11, 16, 21)])
    each = RIVALS // len(runs)
    rivals = np.flatnonzero(open_)[rng.integers(0, total, (len(runs), each))]
    clash = ((COMBO_A[rivals][:, :, None] == runs[:, None]) | (COMBO_B[rivals][:, :, None] == runs[:, None])).any(2)
    table = [_INDEX[c] for c in board]
    ends = _SUITS[:, table].sum(1)[:, None] + _SUITS[:, runs].sum(2)
    me = _value(*(ends + _SUITS[:, [a, b]].sum(1)[:, None]), 7)[:, None]
    them = _value(*(ends[:, :, None] | _PAIRS[:, rivals]).reshape(4, -1), 7).reshape(rivals.shape)
    fair, before = ~clash, values[rivals]
    count = fair.sum()
    return (now, beat, float((((me > them) + .5 * (me == them)) * fair).sum() / count),
            float(((before > mine) & (me > them) & fair).sum() / count),
            float(((before < mine) & (me < them) & fair).sum() / count))


def _shrink(made, chances, mean, strength_):
    return (made + mean * strength_) / (chances + strength_)


def read_features(c):
    """Eight numbers from a player's counters, pulled toward the average when few hands were seen."""
    r = dict(zip(READS, c or NO_READS))
    return (r['hands'] / (r['hands'] + 25.),
            _shrink(r['vpip'], r['hands'], .30, 8),
            _shrink(r['pfr'], r['hands'], .22, 8),
            _shrink(r['post_aggr'], r['post_aggr'] + r['post_call'], .45, 6),
            _shrink(r['post_fold'], r['post_fold'] + r['post_call'], .50, 6),
            _shrink(r['wtsd'], r['saw_flop'], .35, 6),
            _shrink(r['three'], r['three_opp'], .10, 8),
            _shrink(r['cbet'], r['cbet_opp'], .45, 5))


def familiarity(x):
    """How well the opponents still in the hand are known, from 0 for strangers towards 1, given the inputs `x`."""
    slots = x[50:50 + 5 * OPP].reshape(5, OPP)
    here = slots[:, 0] > 0
    return float(slots[here, 14].mean()) if here.any() else 0.


def _replay(o):
    """Per-player and per-street counts from the public history."""
    n = o.players
    pre_r, pre_c, post_r, post_c = [0] * n, [0] * n, [0] * n, [0] * n
    folded, checked, last = set(), set(), {}
    raises, aggr = [0, 0, 0, 0], [-1, -1, -1, -1]
    last_aggr, callers, check_raise, size = -1, 0, 0, 0.
    street = (0, 3, 4, 5).index(len(o.board))
    small, big = (0, 1) if n > 2 else (1, 0)
    put_in = {small: o.big_blind // 2, big: o.big_blind}
    at = 0
    for seat, st, kind, amount, to_call, pot, *_ in o.history:
        if st != at:
            at, put_in, last, checked, callers, check_raise, size = st, {}, {}, set(), 0, 0, 0.
        if kind == 'fold':
            folded.add(seat)
        elif kind == 'check':
            last[seat] = 1
            checked.add(seat)
        elif kind == 'call':
            (post_c if st else pre_c)[seat] += 1
            put_in[seat] = put_in.get(seat, 0) + amount
            last[seat] = 2
            callers += 1
        else:
            size = (amount - put_in.get(seat, 0) - to_call) / (pot + to_call)
            put_in[seat] = amount
            raises[st] += 1
            (post_r if st else pre_r)[seat] += 1
            check_raise = int(seat in checked)
            last[seat] = 3
            callers = 0
            aggr[st] = last_aggr = seat
    if at != street:
        last, checked, callers, check_raise, size = {}, set(), 0, 0, 0.
    return dict(pre_r=pre_r, pre_c=pre_c, post_r=post_r, post_c=post_c, folded=folded, raises=raises, street=street,
                last=last, checked=checked, last_aggr=last_aggr, aggr=aggr, callers=callers, check_raise=check_raise,
                size=size)


def menu(o):
    """The nine actions the network chooses between, as {index: raise_to} for the legal ones."""
    legal = {1: 0}
    if o.to_call > 0:
        legal[0] = 0
    if o.min_raise_to is None or o.max_raise_to is None:
        return legal
    base = float(o.pot + o.to_call)
    last = None
    for k, share in enumerate(SIZES):
        amount = max(o.min_raise_to, o.bet + o.to_call + int(share * base))
        if amount >= o.max_raise_to or amount == last:
            continue
        legal[2 + k] = last = amount
    if o.max_raise_to - o.bet - o.to_call <= (6 if o.board else 16) * base:
        legal[8] = o.max_raise_to
    return legal


def limps_in(o):
    """Whether calling in `o` means limping in first, which T10 and T12 leave to the small blind."""
    return o.players > 2 and o.seat > 1 and not o.board and o.min_raise_to is not None and all(r[2] == 'fold' for r in o.history)


def effective(o, folded):
    """Chips that can still go in after calling, against the deepest opponent left."""
    best = max((o.stacks[j] + o.bets[j] for j in range(o.players) if j != o.seat and j not in folded), default=0)
    return max(0, min(o.stack + o.bet, best) - o.bet - o.to_call)


def unit(o):
    """Network outputs are multiples of this many chips."""
    folded = {r[0] for r in o.history if r[2] == 'fold'}
    pot = o.pot + o.to_call
    return math.sqrt(pot * (pot + effective(o, folded)))


def _lg(x, scale):
    return math.log1p(x) / scale


def features(o, soft=False):
    """(numbers, starting-hand class) for the decision in `o`. Needs history, stacks and bets."""
    x = np.zeros(DENSE, dtype=np.float32)
    n, i, bb = o.players, o.seat, float(o.big_blind)
    h = _replay(o)
    st, folded = h['street'], h['folded']
    stacks, bets = o.stacks, o.bets
    pot, call = o.pot, o.to_call
    top = max(bets)
    rivals = [j for j in range(n) if j != i and j not in folded]
    need = {j: stacks[j] > 0 and (bets[j] < top or j not in h['last']) for j in rivals}
    # Chips that nobody else can match are out of play, so the biggest stack counts only as much as the next one.
    second = sorted(stacks[j] + bets[j] for j in rivals + [i])[-2]
    in_play = [min(s, max(0, second - b)) for s, b in zip(stacks, bets)]
    behind = effective(o, folded)

    x[st] = 1
    x[4 + n - 2] = 1
    x[9 + len(rivals) - 1] = 1
    if n == 2:
        position = 0 if i == 1 else 5
    else:
        position = 4 if i == 0 else 5 if i == 1 else min(3, n - 1 - i)
    x[14 + position] = 1
    x[20] = sum(need.values()) / 5
    x[21] = not any(j > i for j in rivals)
    x[22], x[23] = _lg(pot / bb, 5), _lg(call / bb, 5)
    x[24] = call / (pot + call)
    x[25], x[26] = _lg(in_play[i] / bb, 5.5), _lg(behind / bb, 5.5)
    x[27] = _lg(behind / (pot + call), 3)
    x[28] = call / max(1, in_play[i])
    x[29] = min(2., 10 * bb / (in_play[i] + o.bet))
    x[30 + min(3, h['raises'][st])] = 1
    x[34 + min(3, h['raises'][0])] = 1
    x[38], x[39] = h['pre_r'][i] / 2, h['pre_c'][i] / 2
    x[40], x[41] = h['post_r'][i] / 2, h['post_c'][i] / 2
    x[42] = h['last_aggr'] == i
    x[43] = i in h['checked']
    x[44] = st > 0 and h['aggr'][st - 1] == i
    x[45] = st > 0 and h['raises'][st - 1] == 0
    x[46] = min(3., h['size']) / 3
    x[47], x[48] = h['callers'] / 3, h['check_raise']
    current = h['aggr'][st]
    x[49] = current >= 0 and stacks[current] == 0

    key = current if current >= 0 and current != i else h['last_aggr']
    if key == i or key in folded:
        key = -1
    totals = np.zeros(4)
    for k in range(1, n):
        j = (i + k) % n
        if j in folded:
            continue
        p = 50 + (k - 1) * OPP
        last = h['last'].get(j, 0)
        reads = read_features(o.reads[j] if o.reads else None)
        x[p:p + 14] = (1, stacks[j] == 0, need[j], j > i, _lg(in_play[j] / bb, 5.5), bets[j] / pot,
                       h['pre_r'][j] / 2, h['pre_c'][j] / 2, h['post_r'][j] / 2, h['post_c'][j] / 2,
                       last == 3, last == 2, last == 1, h['last_aggr'] == j)
        x[p + 14:p + 22] = reads
        totals += (reads[1], reads[4], reads[3], reads[5])
        if j == key:
            x[160:168] = (1, x[p + 3], x[p + 1], x[p + 4], x[p + 6], x[p + 7], x[p + 8], x[p + 9])
            x[168:176] = reads
    x[176:180] = totals / max(1, len(rivals))

    x[180:188] = hand_numbers(hand_key(o.hole), len(rivals))
    if st:
        x[188:224] = board_numbers(tuple(o.hole), tuple(o.board), len(rivals))
    if len(o.payouts) > 0:
        x[226:239] = prize_numbers(o, folded, key)
    x[224] = soft
    return x, class_index(*o.hole)


@lru_cache(maxsize=2000)
def hand_numbers(key, rivals):
    """Eight numbers for a starting hand such as 'AKs' against this many opponents."""
    row = preflop_table()[key]
    hi, lo = ('23456789TJQKA'.index(r) for r in key[:2])
    return (row['equity'][rivals - 1], row['equity'][0], row['top_fraction'], key.endswith('s'), hi == lo,
            hi / 12, lo / 12, (hi - lo) / 12)


def _icm2(chips, i, pay1, pay2):
    """Malmuth-Harville prize share with at most two paid places left."""
    total = sum(chips)
    alive = sum(c > 0 for c in chips)
    if chips[i] <= 0:
        return pay2 / (len(chips) - 1) if alive == 1 else 0.
    if alive == 1:
        return pay1
    second = sum(c / total * chips[i] / (total - c) for j, c in enumerate(chips) if j != i and c > 0)
    return pay1 * chips[i] / total + pay2 * second


def prize_numbers(o, folded, key):
    """What folding, winning and losing the effective stack against the main opponent is worth under ICM."""
    n, i = o.players, o.seat
    pay1, pay2 = (tuple(o.payouts) + (0.,))[:2]
    chips = [o.stacks[j] + (0 if j in folded else o.bets[j]) for j in range(n)]
    total = sum(o.stacks) + o.pot
    if key < 0:
        rivals = [j for j in range(n) if j != i and j not in folded]
        key = max(rivals, key=lambda j: (chips[j], -j))
    mine = o.stack + o.bet
    others = [chips[j] for j in range(n) if j != i]
    eff = min(mine, chips[key])
    dead = o.pot - o.bets[i] - o.bets[key]

    def worth(me, them):
        c = list(chips)
        c[i], c[key] = me, them
        return _icm2(c, i, pay1, pay2)
    fold = worth(o.stack, o.stacks[key] + o.pot)
    win = worth(chips[i] + eff + dead, chips[key] - eff)
    lose = worth(chips[i] - eff, chips[key] + eff + dead)
    need = (fold - lose) / (win - lose) if win - lose > 1e-9 else 1.
    in_chips = (o.stack - (chips[i] - eff)) / (2 * eff + dead)
    return (1, mine / total, sum(c > mine for c in others) / 5, min(3, min(others) / mine) / 3, pay1, pay2,
            max(0, n - 2) / 4, fold, win, lose, need, need - in_chips, _lg(total / n / o.big_blind, 5.5))


@lru_cache(maxsize=60_000)
def board_numbers(hole, board, rivals):
    """The 36 postflop numbers: hand strength, made hand, draws, board texture."""
    p = np.zeros(36, dtype=np.float32)
    now, beat, win, up, down = strength(tuple(sorted(hole)), board)
    p[0:7] = now, beat, -math.log10(beat + .003) / 2.53, win, win ** rivals, up, down
    c1, c2 = _INDEX[hole[0]], _INDEX[hole[1]]
    r1, r2, s1, s2 = c1 >> 2, c2 >> 2, c1 & 3, c2 & 3
    hi, lo = max(r1, r2), min(r1, r2)
    on_board = [_INDEX[c] for c in board]
    counts, suits = [0] * 13, [0] * 4
    for c in on_board:
        counts[c >> 2] += 1
        suits[c & 3] += 1
    top = max(c >> 2 for c in on_board)
    cards = [ECARDS[c] for c in board]
    made = eval7.evaluate([ECARDS[hole[0]], ECARDS[hole[1]], *cards])
    p[7 + (made >> 24)] = 1
    p[16] = r1 == r2
    p[17] = ((counts[r1] > 0) + (counts[r2] > 0 and r1 != r2)) / 2
    paired = r1 if r1 == r2 else hi if counts[hi] else lo if counts[lo] else -1
    p[18] = 1. if paired < 0 else sum(counts[r] > 0 for r in range(paired + 1, 13)) / 5
    p[19] = r1 == r2 and r1 > top
    p[20] = ((r1 > top) + (r2 > top)) / 2
    p[21] = (hi if not counts[hi] else lo if not counts[lo] else hi) / 12
    f1, f2 = suits[s1] + 1 + (s1 == s2), suits[s2] + 1 + (s1 == s2)
    early = len(board) < 5
    if early:
        p[22] = f1 == 4 or f2 == 4
        p[23] = s1 == s2 and f1 == 4
        p[25] = len(board) == 3 and f1 != 4 and f2 != 4 and (f1 == 3 or f2 == 3)
    most = max(suits)
    if most >= 2:
        suit = suits.index(most)
        rank = next(r for r in range(12, -1, -1) if r * 4 + suit not in on_board)
        p[24] = rank * 4 + suit in (c1, c2)
    ranks = 0
    for r in range(13):
        if counts[r]:
            ranks |= _BIT[r]
    if early:
        both = ranks | _BIT[r1] | _BIT[r2]
        if not _is_straight(both):
            outs = sum(1 for r in range(13) if not both & _BIT[r] and _is_straight(both | _BIT[r])
                       and not _is_straight(ranks | _BIT[r]))
            p[26] = min(2, outs) / 2
    p[27], p[28], p[29] = most >= 3, most >= 4, most == 2
    pairs, trips = sum(c == 2 for c in counts), sum(c >= 3 for c in counts)
    p[30], p[31] = pairs > 0 or trips > 0, trips > 0 or pairs > 1
    p[32] = top / 12
    low = ranks << 1 | ranks >> 12 & 1
    p[33] = max(bin(low & 31 << k).count('1') for k in range(10)) / 5
    p[34] = bin(ranks).count('1') / 5
    p[35] = not early and made == eval7.evaluate(cards)
    return p
