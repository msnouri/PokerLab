"""Fit and validate the opponent range model (pokerlab/ranges.py).

    python -m pokerlab.range_fit fit --hands 60000 --workers 2
    python -m pokerlab.range_fit validate --hands 6000 --workers 2

Fitting simulates tables of the heuristic and library policies (S01 to S80,
T01 to T04) with random table sizes, random stack depths and random seating,
and counts, for every decision, the actor's hand class (preflop) or made-hand
band and draw flag (postflop) against the action taken in its context.
Sparse cells are smoothed toward broader contexts. Validation plays new hands
with different seeds and compares the estimated ranges with the cards the
opponents really held.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import math
import random
import time
from pathlib import Path

import numpy as np

from .agent import preflop_table, hand_key
from .engine import play_hand
from .ranges import (ASSET, BOARD_SIZE, CLASS_COMBOS, COMBO_INDEX, CARD_INDEX, aggressor_of, action_index,
                     board_features, class_index, dead_mask, estimate, equity_vs, post_context, pre_context,
                     class_name)
from .strategies import all_strategies

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'range_results'
TABLE_SIZES = (2, 3, 4, 5, 6)
TABLE_WEIGHTS = (.2, .06, .07, .07, .6)
DEPTHS = (12, 25, 50, 100, 200)
DEPTH_WEIGHTS = (.15, .15, .15, .4, .15)
BB = 20


def population():
    from .strategies import library_strategies
    return all_strategies() + [s for s in library_strategies() if s.id in ('T01', 'T02', 'T03', 'T04')]


def deal_table(rng, pool):
    n = rng.choices(TABLE_SIZES, TABLE_WEIGHTS)[0]
    d = rng.choices(DEPTHS, DEPTH_WEIGHTS)[0]
    stacks = [max(2 * BB, int(d * BB * rng.uniform(.5, 1.5))) for _ in range(n)]
    return [rng.choice(pool) for _ in range(n)], stacks


def combo_of(hole):
    a, b = sorted(CARD_INDEX[c] for c in hole)
    return COMBO_INDEX[(a, b)]


def simulate(job):
    """Counts of (context, hand feature, action) over `hands` simulated hands."""
    seed, hands = job
    rng = random.Random(seed)
    pool = population()
    pre = defaultdict(lambda: np.zeros((169, 4)))
    post = defaultdict(lambda: np.zeros((20, 3)))
    decisions = 0
    for h in range(hands):
        lineup, stacks = deal_table(rng, pool)
        result = play_hand(lineup, stacks, BB, seed * 1_000_003 + h, trace=True)
        n = len(lineup)
        history = result['history']
        aggressor = aggressor_of(history)
        board = tuple(result['board'])
        for record in history:
            seat, street = record[0], record[1]
            hole = result['holes'][seat]
            act = action_index(record[2], street)
            if street == 0:
                pre[pre_context(record, n, BB)][class_index(*hole), act] += 1
            else:
                features, _ = board_features(board[:BOARD_SIZE[street]])
                post[post_context(record, aggressor)][features[combo_of(hole)], act] += 1
            decisions += 1
    return {k: v.tolist() for k, v in pre.items()}, {k: v.tolist() for k, v in post.items()}, decisions


def merge(parts):
    pre = defaultdict(lambda: np.zeros((169, 4)))
    post = defaultdict(lambda: np.zeros((20, 3)))
    decisions = 0
    for p, q, d in parts:
        for k, v in p.items():
            pre[k] += np.asarray(v)
        for k, v in q.items():
            post[k] += np.asarray(v)
        decisions += d
    return pre, post, decisions


def smooth(counts, prior, strength):
    """Rows of action probabilities, pulled toward `prior` with `strength` pseudo-counts."""
    return (counts + strength * prior) / (counts.sum(axis=-1, keepdims=True) + strength)


def bands():
    """13 groups of hand classes with similar preflop strength, used for smoothing."""
    table = preflop_table()
    order = sorted(range(169), key=lambda i: table[class_name(i)]['top_fraction'])
    band = np.zeros(169, dtype=int)
    for rank, i in enumerate(order):
        band[i] = min(12, rank * 13 // 169)
    return band


def fit_tables(pre_counts, post_counts):
    band = bands()
    total_pre = sum(v.sum(axis=0) for v in pre_counts.values())
    root_pre = total_pre / total_pre.sum()
    # Parents: (group, raises, depth, big) -> (group, raises, big) -> (raises, big)
    def parent_counts(keyfn):
        out = defaultdict(lambda: np.zeros((169, 4)))
        for k, v in pre_counts.items():
            out[keyfn(k)] += v
        return out
    by_rb = parent_counts(lambda k: (k[1], k[3]))
    by_grb = parent_counts(lambda k: (k[0], k[1], k[3]))

    def band_rows(counts, prior_rows):
        """Per class probabilities smoothed toward their band, the band toward `prior_rows`."""
        band_counts = np.zeros((13, 4))
        np.add.at(band_counts, band, counts)
        band_prior = np.zeros((13, 4))
        for b in range(13):
            idx = band == b
            band_prior[b] = (prior_rows[idx] * CLASS_COMBOS[idx, None]).sum(axis=0) / CLASS_COMBOS[idx].sum()
        band_p = smooth(band_counts, band_prior, 20.)
        return smooth(counts, band_p[band], 6.)

    level1 = {k: band_rows(v, np.tile(root_pre, (169, 1))) for k, v in by_rb.items()}
    level2 = {k: band_rows(v, level1[(k[1], k[2])]) for k, v in by_grb.items()}
    pre = {k: band_rows(v, level2[(k[0], k[1], k[3])]) for k, v in pre_counts.items()}

    total_post = sum(v.sum(axis=0) for v in post_counts.values())
    root_post = total_post / total_post.sum()
    by_f = defaultdict(lambda: np.zeros((20, 3)))
    by_fm = defaultdict(lambda: np.zeros((20, 3)))
    for k, v in post_counts.items():
        by_f[(k[1],)] += v
        by_fm[(k[1], k[2], k[3])] += v
    p1 = {k: smooth(v, root_post, 10.) for k, v in by_f.items()}
    p2 = {k: smooth(v, p1[(k[0],)], 10.) for k, v in by_fm.items()}
    post = {k: smooth(v, p2[(k[1], k[2], k[3])], 10.) for k, v in post_counts.items()}
    return pre, post, np.tile(root_pre, (169, 1)), np.tile(root_post, (20, 1))


def fit(hands, workers, seed=31_000_000):
    start = time.time()
    chunk = 500
    jobs = [(seed + k, min(chunk, hands - k * chunk)) for k in range((hands + chunk - 1) // chunk)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(simulate, jobs))
    pre_counts, post_counts, decisions = merge(parts)
    pre, post, pre_default, post_default = fit_tables(pre_counts, post_counts)
    key = lambda k: '|'.join(str(int(x)) for x in k)
    data = {
        'schema_version': 1,
        'meta': {'hands': hands, 'decisions': decisions, 'seed': seed,
                 'population': 'S01-S80 and T01-T04, random seating',
                 'table_sizes': dict(zip(map(str, TABLE_SIZES), TABLE_WEIGHTS)),
                 'depths_bb': dict(zip(map(str, DEPTHS), DEPTH_WEIGHTS)),
                 'preflop_contexts': len(pre), 'postflop_contexts': len(post),
                 'seconds': round(time.time() - start, 1)},
        'pre': {key(k): np.round(v, 5).tolist() for k, v in sorted(pre.items())},
        'post': {key(k): np.round(v, 5).tolist() for k, v in sorted(post.items())},
        'pre_default': np.round(pre_default, 5).tolist(),
        'post_default': np.round(post_default, 5).tolist(),
    }
    ASSET.write_text(json.dumps(data, separators=(',', ':')) + '\n')
    print(json.dumps(data['meta'], indent=2))


def true_equity(hole, villain, board):
    """Exact equity of `hole` against `villain`, enumerating every runout."""
    import eval7
    from itertools import combinations
    from .agent import CARD_TEXT, ECARDS
    known = set(hole) | set(villain) | set(board)
    rest = [c for c in CARD_TEXT if c not in known]
    missing = 5 - len(board)
    win = n = 0.
    me = [ECARDS[c] for c in hole]
    them = [ECARDS[c] for c in villain]
    base = [ECARDS[c] for c in board]
    runs = combinations(rest, missing)
    if missing == 5:
        rng = random.Random(hash((hole, villain)) & 0xFFFF)
        runs = (rng.sample(rest, 5) for _ in range(3000))
    for run in runs:
        full = base + [ECARDS[c] for c in run]
        a, b = eval7.evaluate(me + full), eval7.evaluate(them + full)
        win += 1 if a > b else .5 if a == b else 0
        n += 1
    return win / n


def validate_job(job):
    seed, hands, equity_cap = job
    rng = random.Random(seed)
    pool = population()
    bits = defaultdict(list)
    cdf = defaultdict(list)
    eq_rows = []
    for h in range(hands):
        lineup, stacks = deal_table(rng, pool)
        result = play_hand(lineup, stacks, BB, seed * 1_000_003 + h, trace=True)
        n = len(lineup)
        board_full = tuple(result['board'])
        for o in result['observations']:
            history = tuple(tuple(r) for r in o['history'])
            if not history:
                continue
            board = tuple(o['board'])
            known = tuple(o['hole']) + board
            folded = {r[0] for r in history if r[2] == 'fold'}
            seats = [s for s in range(n) if s != o['seat'] and s not in folded and any(r[0] == s for r in history)]
            if not seats:
                continue
            ranges = estimate(history, n, BB, known, board, seats)
            street = len(board) and BOARD_SIZE.index(len(board))
            uniform = 1 / float(np.count_nonzero(~dead_mask(known)))
            for s in seats:
                w = ranges[s]
                truth = combo_of(result['holes'][s])
                bits[street].append(math.log2(max(w[truth], 1e-12) / uniform))
                # Share of probability mass on combos at least as likely as the truth.
                cdf[street].append(float(w[w >= w[truth]].sum()))
            if len(seats) == 1 and o['active'] == 2 and len(eq_rows) < equity_cap:
                s = seats[0]
                villain = tuple(result['holes'][s])
                prior = estimate((), n, BB, known, board, [s])[s]
                eq_rows.append({
                    'street': street, 'facing_bet': bool(o['to_call']),
                    'random': equity_vs(tuple(o['hole']), board, [prior], 1500, h),
                    'range': equity_vs(tuple(o['hole']), board, [ranges[s]], 1500, h + 1),
                    'true': true_equity(tuple(o['hole']), villain, board)})
    return {k: v for k, v in bits.items()}, {k: v for k, v in cdf.items()}, eq_rows


def validate(hands, workers, seed=47_000_000, equity_cap=4000, output=RESULTS):
    start = time.time()
    chunk = 250
    jobs = [(seed + k, min(chunk, hands - k * chunk), equity_cap // max(1, (hands + chunk - 1) // chunk) + 1)
            for k in range((hands + chunk - 1) // chunk)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(validate_job, jobs))
    bits = defaultdict(list)
    cdf = defaultdict(list)
    rows = []
    for b, c, e in parts:
        for k, v in b.items():
            bits[k] += v
        for k, v in c.items():
            cdf[k] += v
        rows += e
    names = ('preflop', 'flop', 'turn', 'river')
    def interval(values):
        a = np.asarray(values, dtype=float)
        return {'n': len(a), 'mean': round(float(a.mean()), 4),
                'ci95': round(float(1.96 * a.std(ddof=1) / math.sqrt(len(a))), 4)}
    summary = {'information_bits': {names[k]: interval(v) for k, v in sorted(bits.items())},
               'coverage': {}}
    for k, v in sorted(cdf.items()):
        a = np.asarray(v)
        summary['coverage'][names[k]] = {
            'n': len(a), 'inside_50_percent_range': round(float((a <= .5).mean()), 4),
            'inside_80_percent_range': round(float((a <= .8).mean()), 4),
            'inside_90_percent_range': round(float((a <= .9).mean()), 4)}
    errors = {}
    for label, pick in (('all', lambda r: True), ('facing_a_bet', lambda r: r['facing_bet']),
                        ('preflop', lambda r: r['street'] == 0), ('postflop', lambda r: r['street'] > 0)):
        chosen = [r for r in rows if pick(r)]
        if len(chosen) < 2:
            continue
        rand = np.array([abs(r['random'] - r['true']) for r in chosen])
        rang = np.array([abs(r['range'] - r['true']) for r in chosen])
        diff = rand - rang
        errors[label] = {'n': len(chosen),
                         'random_mae': round(float(rand.mean()), 4), 'range_mae': round(float(rang.mean()), 4),
                         'improvement': round(float(diff.mean()), 4),
                         'improvement_ci95': round(float(1.96 * diff.std(ddof=1) / math.sqrt(len(diff))), 4),
                         'random_bias': round(float(np.mean([r['random'] - r['true'] for r in chosen])), 4),
                         'range_bias': round(float(np.mean([r['range'] - r['true'] for r in chosen])), 4)}
    summary['equity_error'] = errors
    model_meta = json.loads(ASSET.read_text())['meta']
    out = {'schema_version': 1, 'hands': hands, 'seed': seed, 'model': model_meta,
           'seconds': round(time.time() - start, 1),
           'scope': 'Held-out simulated hands of the same policy population the model was fitted to. '
                    'Not evidence about human opponents.',
           **summary}
    output.mkdir(parents=True, exist_ok=True)
    (output / 'validation.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('fit', 'validate'))
    parser.add_argument('--hands', type=int, default=60000)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--output', type=Path, help='Directory for validation.json')
    args = parser.parse_args()
    if args.stage == 'fit':
        if args.output:
            parser.error('--output applies to validation only')
        fit(args.hands, args.workers)
    else:
        validate(args.hands, args.workers, output=args.output or RESULTS)


if __name__ == '__main__':
    main()
