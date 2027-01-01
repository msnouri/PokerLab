"""Compile and call sim.c. Needed only for training and its tests, never by the app.

The shared library is built with the system C compiler into a cache folder
named after the source's hash, so an edited source is always rebuilt.
"""
import ctypes as C
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import threading

import numpy as np

from ..agent import CARD_TEXT, preflop_table
from ..ranges import class_index, class_name
from .features import effective
from .net import FLOOR, MARGINS

SOURCES = [Path(__file__).with_name(name) for name in ('ranges.c', 'sim.c', 'amx.h')]  # the first one includes the others
FITTER = [Path(__file__).with_name(name) for name in ('fit.c', 'amx.h')]
NACT, CASH, DENSE, VDENSE, NCLASS, NCNT = 9, 226, 242, 32, 169, 14
SPEEDS = ('regular', 'turbo', 'hyper')
PARAMS = ('open_fraction', 'late_bonus', 'value_equity', 'call_margin', 'bet_pot', 'bluff', 'semi_bluff', 'cbet',
          'trap', 'check_raise', 'protect', 'pot_control', 'polar', 'push_bb', 'realization', 'premium_only',
          'adapt', 'risk')
READS = ('hands', 'vpip', 'pfr', 'three', 'three_opp', 'cbet', 'cbet_opp', 'fold_bet', 'fold_bet_opp', 'post_aggr',
         'post_call', 'post_fold', 'saw_flop', 'wtsd')
PARAM, POSITIONAL, MDF, COMBINED, NET = range(5)
VALUES, ADVANTAGES, AVERAGE = range(3)
VALUE = 2  # the label that says what a spot is worth, where there is one
OWN = 180  # the first of the 44 inputs about the actor's own hand
READ = {c for k in range(5) for c in range(64 + 22 * k, 72 + 22 * k)} | set(range(168, 180))  # inputs about habits of the others
CARD = {c: i for i, c in enumerate(CARD_TEXT)}
_LOCK, _EQUITIES = threading.Lock(), threading.Lock()


class Params(C.Structure):
    _fields_ = [(name, C.c_double) for name in PARAMS]


class Obs(C.Structure):
    _fields_ = [(k, C.c_int) for k in ('seat', 'n', 'active', 'stack', 'bb', 'pot', 'to_call', 'bet', 'min_to',
                                       'max_to', 'street', 'raises', 'preflop_raiser', 'checked')] + \
               [(k, C.c_double) for k in ('position', 'looseness', 'aggression')] + \
               [('tournament', C.c_int), ('remaining', C.c_int)]


class Net(C.Structure):
    _fields_ = [(k, C.c_int) for k in ('d', 'h1', 'h2', 'h3', 'fold', 'parts')] + \
               [(k, C.POINTER(C.c_float)) for k in ('w1', 'wc', 'b1', 'w2', 'b2', 'w3', 'b3', 'w4', 'b4')]


class VNet(C.Structure):
    _fields_ = [('h1', C.c_int), ('h2', C.c_int)] + \
               [(k, C.POINTER(C.c_float)) for k in ('w1', 'b1', 'w2', 'b2', 'w3', 'b3')]


class Pol(C.Structure):
    _fields_ = [('kind', C.c_int), ('p', Params), ('net', C.POINTER(Net)), ('soft', C.c_int), ('mode', C.c_int),
                ('floor', C.c_double), ('strange', C.c_double), ('known', C.c_double), ('critic', C.POINTER(Net)),
                ('base', C.POINTER(Net)), ('heat', C.c_double)]


class Config(C.Structure):
    _fields_ = [('max_session', C.c_int), ('max_warm', C.c_int)] + \
               [(k, C.c_double) for k in ('explore', 'hu_share', 'short_share', 'equal_share', 'tough_share',
                                          'soft_share', 'keep_preflop', 'anonymous', 'cut', 'odd')] + \
               [('fixed_players', C.c_int), ('fixed_depth', C.c_int), ('limps', C.c_double), ('evenly', C.c_double)]


def _is_x86():
    return platform.machine().lower() in ('x86_64', 'amd64')


def compiler():
    return os.environ.get('CC') or shutil.which('cc') or shutil.which('gcc') or shutil.which('clang')


def build(sources=SOURCES):
    cc = compiler()
    if not cc:
        raise RuntimeError('Training needs a C compiler (cc, gcc or clang).')
    flags = ['-O3', '-ffast-math', '-funroll-loops', '-shared', '-fPIC', '-pthread']
    if sys.platform != 'darwin':
        flags += ['-march=native', '-mprefer-vector-width=512'] if _is_x86() else ['-march=native']
    key = hashlib.sha256(b''.join(s.read_bytes() for s in sources) + ' '.join([cc] + flags).encode()).hexdigest()[:16]
    target = Path(tempfile.gettempdir()) / f'pokerlab-{sources[0].stem}-{key}.so'
    if not target.exists():
        partial = target.with_suffix(f'.{os.getpid()}')
        subprocess.run([cc, *flags, str(sources[0]), '-o', str(partial), '-lm'], check=True)
        partial.replace(target)
    return target


def lib():
    with _LOCK:  # the trainer's worker threads may all ask for it first
        return _load()


@lru_cache(maxsize=1)
def _load():
    from ..library.positional import ordering
    native = C.CDLL(str(build()))
    native.api_eval.restype = C.c_uint32
    native.api_generate.restype = native.api_ranges.restype = native.api_boards.restype = C.c_long
    native.api_sng_play.restype = native.api_sng_generate.restype = C.c_long
    native.api_table_value.restype = C.c_double
    table, rank = preflop_table(), ordering()
    names = [class_name(i) for i in range(NCLASS)]
    eq = np.array([table[k]['equity'][:7] for k in names], dtype=np.float64)
    top = np.array([table[k]['top_fraction'] for k in names], dtype=np.float64)
    order = np.array([rank[k] for k in names], dtype=np.float64)
    playable = {'AA', 'KK', 'QQ', 'JJ', 'TT', '99', '88', '77', 'AKs', 'AKo', 'AQs', 'AQo'}
    premium = np.array([k in playable for k in names], dtype=np.uint8)
    native.init_tables(_ptr(eq), _ptr(top), _ptr(order), _ptr(premium))
    native.api_sort_hands()
    return native


def _ptr(array):
    return array.ctypes.data_as(C.c_void_p)


@lru_cache(maxsize=1)
def fitter():
    """The fast fitting step of fit.c, or None on processors without a matrix unit."""
    native = C.CDLL(str(build(FITTER)))
    if not native.fit_ready():
        return None
    native.fit_run.restype = native.fit_spots.restype = C.c_double
    return native


def fit(flat, moments, average, sizes, store, labels, at, batch, lr, done, most, rate, mix, threads=2):
    """Steps of Adam, one for every row of `at`, which says where the blocks of its batch begin in the store.
    Returns the summed loss."""
    dims, at = (C.c_int * 6)(store.x.shape[1], NCLASS, *sizes, NACT), np.ascontiguousarray(at, dtype=np.int64)
    return fitter().fit_run(_ptr(flat), _ptr(moments[0]), _ptr(moments[1]), _ptr(average), C.c_long(len(flat)), dims,
                            _ptr(store.x), _ptr(store.cls), _ptr(store.legal), _ptr(labels), _ptr(at), len(at), batch,
                            C.c_double(lr), C.c_long(done), C.c_double(most), C.c_double(rate), int(mix), threads)


def fit_spots(flat, moments, average, sizes, width, store, what, at, batch, lr, done, most, rate, threads=2):
    """The same for a store of whole spots, where `what` is 0 for advantages, 1 for the mix and 2 for values."""
    dims, at = (C.c_int * 6)(width, NCLASS, *sizes, NACT), np.ascontiguousarray(at, dtype=np.int64)
    return fitter().fit_spots(_ptr(flat), _ptr(moments[0]), _ptr(moments[1]), _ptr(average), C.c_long(len(flat)), dims,
                              _ptr(store.data), C.c_long(store.data.itemsize), _ptr(store.public), len(store.public),
                              store.take, what, _ptr(at), len(at), batch, C.c_double(lr), C.c_long(done),
                              C.c_double(most), C.c_double(rate), threads)


@lru_cache(maxsize=1)
def strength_tables(workers=2, runouts=200):
    """Let the simulator look up hand strength on the flop and turn. The tables take about two minutes to compute
    and 240 MB, and stay in the cache folder."""
    from concurrent.futures import ThreadPoolExecutor
    kept = []
    for nb, boards, most in ((3, 22_100, 1755), (4, 270_725, 16_432)):
        ids, turns = np.zeros(boards, dtype=np.uint16), np.zeros(boards, dtype=np.uint8)
        rows = np.zeros((most, nb), dtype=np.uint8)
        made = lib().api_boards(nb, _ptr(ids), _ptr(turns), _ptr(rows))
        assert made == most
        path = Path(tempfile.gettempdir()) / f'pokerlab-strength-{nb}-{runouts}.npy'
        if path.exists():
            data = np.load(path)
        else:
            data, step = np.zeros((most, 1326, 5), dtype=np.uint16), 32
            with ThreadPoolExecutor(workers) as pool:
                list(pool.map(lambda k: lib().api_strengths(nb, _ptr(rows), C.c_long(k), C.c_long(min(k + step, most)), runouts,
                                                            C.c_uint64(5), _ptr(data[k:])), range(0, most, step)))
            partial = path.with_suffix(f'.{os.getpid()}.npy')
            np.save(partial, data)
            partial.replace(path)
        lib().api_use_strengths(nb, _ptr(ids), _ptr(turns), _ptr(data))
        kept.append((ids, turns, data))
    return kept


def class_equities():
    """How often each starting hand beats each other one all-in before the flop. Takes a few seconds, then stays in
    the cache folder."""
    with _EQUITIES:  # C keeps a pointer to the table, so only one may ever be made
        return _class_equities()


@lru_cache(maxsize=1)
def _class_equities(workers=2, boards=20_000):
    from concurrent.futures import ThreadPoolExecutor
    path = Path(tempfile.gettempdir()) / f'pokerlab-equities-{boards}.npy'
    if path.exists():
        table = np.load(path)
    else:
        table = np.zeros((NCLASS, NCLASS), dtype=np.float32)
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(lambda k: lib().api_class_equities(k, k + 1, boards, C.c_uint64(9), _ptr(table)), range(NCLASS)))
        table = (table + 1 - table.T) / 2  # both ways round are estimates of the same
        partial = path.with_suffix(f'.{os.getpid()}.npy')
        np.save(partial, table)
        partial.replace(path)
    lib().api_use_class_equities(_ptr(table))
    return table


def policy(strategy):
    """The native twin of a parameter-based strategy, or of T02, T03 and T04 (without T01's jam spots)."""
    kinds = {'': PARAM, 'PositionalOpen': POSITIONAL, 'MdfGeometric': MDF, 'TheoryBaseline': COMBINED}
    if strategy.research or strategy.ranges or strategy.policy not in kinds:
        raise ValueError(f'{strategy.id} has no native version.')
    return Pol(kinds[strategy.policy], Params(*(float(getattr(strategy, k)) for k in PARAMS)), None, 0, VALUES)


def net_policy(net, soft=False, base=None, margins=MARGINS, critic=None):
    """A player whose network holds action values. It takes the best one.

    `soft` tells it that the field is heuristic bots. With the network of an average player as `base` it plays
    that player's mix without the actions worth clearly less than the best one, as T10 does (`net.near_best`).
    `critic` says what spots are worth to the player who finishes its hands in training.
    """
    return Pol(NET, Params(), C.pointer(net.struct), int(soft), VALUES, FLOOR, *margins,
               C.pointer(critic.struct) if critic else None, C.pointer(base.struct) if base else None)


def learning_policy(net, critic=None, heat=.05, habit=None, free=False):
    """A player whose network holds advantages. An action that is worse by `heat` pots is taken a third as often. With
    `free` it may take every action of the menu.

    `critic` is a second network that says what a spot is worth to this player. Training uses it as a shortcut.
    With the network of an average player as `habit` it starts from that mix instead of an even one.
    """
    return Pol(NET, Params(), C.pointer(net.struct), int(free), ADVANTAGES, 0., 0., 0.,
               C.pointer(critic.struct) if critic else None, C.pointer(habit.struct) if habit else None, heat)


def average_policy(net, floor=FLOOR, critic=None):
    """A player whose network holds the logarithms of its action frequencies, such as T12. `critic` says what spots are
    worth to it."""
    return Pol(NET, Params(), C.pointer(net.struct), 0, AVERAGE, floor, 0., 0., C.pointer(critic.struct) if critic else None)


def array(policies):
    return (Pol * len(policies))(*policies)


class NativeNet:
    """Weights kept alive in Python with a C view of them. They are those of one network, or of several for different
    spots (`net.part_of`) if the arrays have another axis in front."""

    def __init__(self, weights, fold=False):
        self.weights = {k: np.array(v, dtype=np.float32, order='C') for k, v in weights.items()}
        each = self.weights if self.weights['w1'].ndim == 3 else {k: v[None] for k, v in self.weights.items()}
        count = len(each['w1'])
        nets = (Net * count)(*(Net(*w['w1'].shape, w['w2'].shape[1], w['w3'].shape[1], int(fold), count,
                                   *(w[k].ctypes.data_as(C.POINTER(C.c_float))
                                     for k in ('w1', 'wc', 'b1', 'w2', 'b2', 'w3', 'b3', 'w4', 'b4')))
                               for w in ({k: v[s] for k, v in each.items()} for s in range(count))))
        self.struct = nets[0]
        self.struct.weights = self.weights, nets  # policies point at the struct, so the arrays live as long as they do


class NativeTable:
    """Continuation values of a tournament table: ICM plus a learned correction."""

    def __init__(self, weights):
        self.weights = {k: np.array(v, dtype=np.float32, order='C') for k, v in weights.items()}
        w = self.weights
        self.struct = VNet(w['w1'].shape[1], w['w2'].shape[1],
                           *(w[k].ctypes.data_as(C.POINTER(C.c_float)) for k in ('w1', 'b1', 'w2', 'b2', 'w3', 'b3')))
        self.struct.weights = w


def match(hero, opponents, players, depth, deals, seed, bb=20):
    """Results per hand in big blinds, one column per seat, with reads and counts reset every hand."""
    out = np.zeros(deals * players, dtype=np.float32)
    field = array(opponents[:players - 1])
    lib().api_match(C.byref(hero), field, players, depth, bb, C.c_long(deals), C.c_uint64(seed), _ptr(out))
    return out.reshape(deals, players)


def sessions(hero, lineups, players, depth, hands, use_reads, seed, bb=20):
    """Results per hand of long sessions, one row per session. `lineups` lists each session's opponents."""
    out = np.zeros((len(lineups), hands), dtype=np.float32)
    field = array([p for lineup in lineups for p in lineup])
    lib().api_sessions(C.byref(hero), field, players, depth, bb, len(lineups), hands, int(use_reads),
                       C.c_uint64(seed), _ptr(out))
    return out


def generate(hero, pool, league, config, seed, count):
    """`count` labelled decisions: features, hand class, legal actions, labels and (unit, street, then how often a
    player with advantages takes each action)."""
    xs = np.zeros((count, CASH), dtype=np.uint16)
    classes = np.zeros(count, dtype=np.uint8)
    masks = np.zeros(count, dtype=np.uint16)
    labels = np.zeros((count, NACT), dtype=np.float32)
    info = np.zeros((count, 2 + NACT), dtype=np.float32)
    made = lib().api_generate(C.byref(hero), pool, len(pool), league, len(league) if league is not None else 0,
                              C.byref(config), C.c_uint64(seed), C.c_long(count), _ptr(xs), _ptr(classes),
                              _ptr(masks), _ptr(labels), _ptr(info))
    return xs[:made].view(np.float16), classes[:made], masks[:made], labels[:made], info[:made]


def ranges(player, config, seed, count, take=16, rival=None):
    """The same for one player in all seats, or with copies of `rival` in the others, from whole ranges of hands
    (ranges.c). `take` hands are kept of every spot.
    Labels are what each action is worth compared with folding. Besides come the frequencies of the player's actions and,
    where the smallest raise would be among them, what the spot is worth to the player."""
    class_equities()
    xs = np.zeros((count, CASH), dtype=np.uint16)
    classes = np.zeros(count, dtype=np.uint8)
    masks = np.zeros(count, dtype=np.uint16)
    labels = np.zeros((count, NACT), dtype=np.float32)
    info = np.zeros((count, 2 + NACT), dtype=np.float32)
    made = lib().api_ranges(C.byref(player), C.byref(rival) if rival else None, C.byref(config), C.c_uint64(seed),
                            C.c_long(count), take, _ptr(xs), _ptr(classes), _ptr(masks), _ptr(labels), _ptr(info))
    if made < 0:
        raise MemoryError('ranges.c could not start')
    return xs[:made].view(np.float16), classes[:made], masks[:made], labels[:made], info[:made]


def _pay(payouts):
    return np.array((tuple(payouts) + (0., 0.))[:2], dtype=np.float64)


def sng_play(hero, field, players, speed, count, seed, payouts, fixed=False, use_reads=True, record=0):
    """Prize shares and places of `count` tournaments, and optionally start-of-hand states with the final share."""
    shares, places = np.zeros(count, dtype=np.float32), np.zeros(count, dtype=np.int32)
    states = np.zeros((max(1, record), VDENSE), dtype=np.float32)
    targets = np.zeros(max(1, record), dtype=np.float32)
    field = array(field) if isinstance(field, list) else field
    rows = lib().api_sng_play(C.byref(hero), field, len(field), int(fixed), players, SPEEDS.index(speed),
                              int(use_reads), C.c_long(count), C.c_uint64(seed), _ptr(_pay(payouts)), _ptr(shares),
                              _ptr(places), _ptr(states), _ptr(targets), C.c_long(record))
    return shares, places, states[:rows], targets[:rows]


def sng_generate(hero, pool, league, config, table, payouts, seed, count):
    """Labelled tournament decisions, as `generate` returns for cash games."""
    xs = np.zeros((count, DENSE), dtype=np.uint16)
    classes = np.zeros(count, dtype=np.uint8)
    masks = np.zeros(count, dtype=np.uint16)
    labels = np.zeros((count, NACT), dtype=np.float32)
    info = np.zeros((count, 2 + NACT), dtype=np.float32)
    made = lib().api_sng_generate(C.byref(hero), pool, len(pool), league, len(league) if league is not None else 0,
                                  C.byref(config), C.byref(table.struct) if table else None, _ptr(_pay(payouts)),
                                  C.c_uint64(seed), C.c_long(count), _ptr(xs), _ptr(classes), _ptr(masks),
                                  _ptr(labels), _ptr(info))
    return xs[:made].view(np.float16), classes[:made], masks[:made], labels[:made], info[:made]


def table_value(table, stacks, me, hand, speed, payouts):
    return lib().api_table_value(C.byref(table.struct) if table else None, _ptr(np.array(stacks, dtype=np.int32)),
                                 len(stacks), me, hand, SPEEDS.index(speed), _ptr(_pay(payouts)))


def cards(names):
    return np.array([CARD[c] for c in names], dtype=np.uint8)


ACTIONS = {'fold': 0, 'check': 1, 'call': 1, 'raise': 2, 'allin': 2}


def _script(history):
    return np.array([[ACTIONS[r[2]], int(r[3]) if r[2] in ('raise', 'allin') else 0] for r in history],
                    dtype=np.int32).reshape(-1, 2)


def replay(stacks, bb, holes, board, history):
    """Legal bounds and pots before each action, and the final stacks, for a finished hand."""
    script = _script(history)
    steps = np.zeros((max(1, len(script)), 5), dtype=np.int32)
    final = np.zeros(6, dtype=np.int32)
    n = len(stacks)
    count = lib().api_replay(n, bb, _ptr(np.array(stacks, dtype=np.int32)), _ptr(cards([c for h in holes for c in h])),
                             _ptr(cards(board)), _ptr(script), len(script), _ptr(steps), _ptr(final))
    return count, steps[:max(0, count)], final[:n]


def features_at(stacks, bb, holes, board, history, reads=None, payouts=()):
    """Native features, legal menu, raise amounts and label unit for the next decision after `history`."""
    script = _script(history)
    x = np.zeros(DENSE, dtype=np.float32)
    mask, scale = C.c_int(), C.c_double()
    amounts = np.zeros(NACT, dtype=np.int32)
    n = len(stacks)
    counts = np.zeros((6, NCNT), dtype=np.int32) if reads is None else np.array(reads, dtype=np.int32)
    seat = lib().api_features(n, bb, _ptr(np.array(stacks, dtype=np.int32)),
                              _ptr(cards([c for h in holes for c in h])), _ptr(cards(board)), _ptr(script),
                              len(script), _ptr(counts), _ptr(_pay(payouts)), _ptr(x), C.byref(mask), _ptr(amounts),
                              C.byref(scale))
    return seat, x, mask.value, amounts, scale.value


def mix_at(policy, o, stacks, holes, board):
    """How often a network player takes each action in the observation `o` of a hand with these cards, which
    everybody began with `stacks`."""
    seat, x, mask, _, scale = features_at(stacks, o.big_blind, holes, board, o.history, o.reads or None, o.payouts)
    p, behind = np.zeros(NACT, dtype=np.float64), effective(o, {r[0] for r in o.history if r[2] == 'fold'})
    lib().api_mix(C.byref(policy), _ptr(x), class_index(*holes[seat]), mask, C.c_double(o.pot + o.to_call),
                  C.c_double(behind), C.c_double(scale), _ptr(p))
    return p


def decide(strategy, o, eq, draw):
    """The native heuristic's action for a Python observation and a given equity."""
    pol = policy(strategy)
    obs = Obs(o.seat, o.players, o.active, o.stack, o.big_blind, o.pot, o.to_call, o.bet,
              -1 if o.min_raise_to is None else o.min_raise_to, -1 if o.max_raise_to is None else o.max_raise_to,
              (0, 3, 4, 5).index(len(o.board)), o.street_raises, int(o.preflop_raiser), int(o.checked_before),
              o.position, o.opponent_looseness, o.opponent_aggression, int(o.tournament), o.remaining)
    amount = C.c_int(0)
    board = cards(list(o.board) + ['2c'] * (5 - len(o.board)))
    act = lib().api_decide(pol.kind, C.byref(pol.p), C.byref(obs), _ptr(cards(o.hole)), _ptr(board), C.c_double(eq),
                           C.c_double(draw), C.byref(amount))
    return ('fold', 'call', 'raise')[act], amount.value if act == 2 else 0
