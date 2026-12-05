"""Automatic tuning of a heuristic strategy by paired simulation.

    python -m pokerlab.tuning --base S55 --field mixed --workers 2

Search: successive halving with local mutation. Round one tries the base and
mutated copies of it on a small set of deals. Each later round keeps the best
few, adds mutations of them with a smaller step, and tests everyone on a
larger set of new deals. Every candidate plays the same deals from every seat
as the base strategy, so a score is a paired difference in big blinds per 100
hands. The winner is then measured once more on held-out deals that no round
used, because the best of many noisy scores is biased upward. Only that
held-out number says whether tuning helped.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, fields, replace
import json
import math
import random
import time
from pathlib import Path

import numpy as np

from .engine import play_hand
from .strategies import Strategy, baseline_strategies, selectable_strategies

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'tuning_results'
BB = 20
SPACE = {
    'open_fraction': (.06, .5), 'late_bonus': (0., .4), 'value_equity': (.45, .85),
    'call_margin': (-.03, .16), 'bet_pot': (.3, 1.3), 'bluff': (0., .25), 'semi_bluff': (0., .8),
    'cbet': (0., .9), 'trap': (0., .6), 'check_raise': (0., .7), 'protect': (0., .8),
    'pot_control': (0., .9), 'realization': (.75, 1.), 'push_bb': (0., 20.),
}
FULL = ((16, 120), (12, 240), (8, 480), (4, 960))
QUICK = ((8, 40), (6, 80), (4, 160))


def editable(strategy):
    """Parameter-based strategies can be tuned; research and library policies cannot."""
    return not strategy.research and not strategy.policy


def params(strategy):
    return {k: getattr(strategy, k) for k in SPACE}


def mutate(strategy, rng, scale, ident):
    changes = {}
    for name, (lo, hi) in SPACE.items():
        if rng.random() < .5:
            value = getattr(strategy, name) + rng.gauss(0, scale * (hi - lo))
            changes[name] = round(min(hi, max(lo, value)), 4)
    return replace(strategy, id=ident, **changes)


def field_strategies(name, players):
    if isinstance(name, (list, tuple)):
        registry = {s.id: s for s in selectable_strategies()}
        return [registry[x] if isinstance(x, str) else x for x in name][:players - 1]
    return baseline_strategies(name)[:players - 1]


def deal_values(job):
    """Average result per hand in big blinds, per deal, for one strategy."""
    strategy, field, players, depth, seeds = job
    out = []
    for seed in seeds:
        total = 0.
        for seat in range(players):
            table = field[:seat] + [strategy] + field[seat:]
            total += play_hand(table, [depth * BB] * players, BB, seed)['net'][seat] / BB
        out.append(total / players)
    return out


def evaluate(strategies, field, players, depth, seeds, workers=1, stop=None, progress=None):
    """Matrix of per-deal values, one row per strategy, on identical deals."""
    chunks = [seeds[k:k + 40] for k in range(0, len(seeds), 40)]
    jobs = [(s, field, players, depth, chunk) for s in strategies for chunk in chunks]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(deal_values, jobs))
    else:
        results = []
        for k, job in enumerate(jobs):
            if stop is not None and stop():
                raise InterruptedError('Tuning stopped.')
            results.append(deal_values(job))
            if progress:
                progress((k + 1) / len(jobs))
    rows = [sum(results[i * len(chunks):(i + 1) * len(chunks)], []) for i in range(len(strategies))]
    return np.array(rows)


def summary(differences):
    d = np.asarray(differences) * 100
    ci = 1.96 * d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else float('nan')
    return {'deals': len(d), 'bb_per_100': round(float(d.mean()), 2), 'ci95': round(float(ci), 2)}


def tune(base, field='mixed', players=6, depth=100, schedule=FULL, holdout=2000, seed=61_000_000,
         workers=1, progress=None, stop=None):
    """Return the best strategy found, the search history and the held-out comparison."""
    if not editable(base):
        raise ValueError('Only parameter-based strategies can be tuned.')
    rng = random.Random(seed)
    opponents = field_strategies(field, players)
    next_seed = seed
    history = []
    population = [replace(base, id='base')] + [mutate(base, rng, .25, f'c0_{k}') for k in range(schedule[0][0] - 1)]
    total_steps = sum(n * d for n, d in schedule) + sum(d for _, d in schedule) + 2 * holdout
    done = 0
    best = base
    for r, (count, deals) in enumerate(schedule):
        seeds = list(range(next_seed, next_seed + deals))
        next_seed += deals
        values = evaluate([base] + population, opponents, players, depth, seeds, workers, stop)
        diffs = values[1:] - values[0]
        done += (len(population) + 1) * deals
        ranking = sorted(range(len(population)), key=lambda i: -diffs[i].mean())
        history.append({'round': r + 1, 'deals': deals, 'candidates': len(population),
                        'scores': [{'id': population[i].id, **summary(diffs[i])} for i in ranking]})
        if progress:
            progress(done / total_steps, f'Round {r + 1} of {len(schedule)}: best {diffs[ranking[0]].mean() * 100:+.1f} bb/100 '
                                         f'over {deals} deals')
        best = population[ranking[0]]
        if r + 1 < len(schedule):
            keep = [population[i] for i in ranking[:max(2, schedule[r + 1][0] // 3)]]
            scale = .25 * (.6 ** (r + 1))
            children = [mutate(keep[k % len(keep)], rng, scale, f'c{r + 1}_{k}')
                        for k in range(schedule[r + 1][0] - len(keep))]
            population = keep + children
    seeds = list(range(next_seed + 1_000_000, next_seed + 1_000_000 + holdout))
    values = evaluate([base, best], opponents, players, depth, seeds, workers, stop)
    held = summary(values[1] - values[0])
    if progress:
        progress(1., f'Held out: {held["bb_per_100"]:+.1f} ± {held["ci95"]:.1f} bb/100 over {holdout} deals')
    tuned = replace(best, id=base.id + '+', label=base.label.split(' / ')[0] + ' (tuned)', family=base.family)
    return {'strategy': tuned, 'params': params(tuned), 'base_params': params(base), 'history': history,
            'holdout': held, 'seeds': {'search_start': seed, 'holdout_start': seeds[0]}}


def robustness(strategy, base, fields_, players, depth, deals, workers, seed=88_000_000):
    out = {}
    for name in fields_:
        seeds = list(range(seed, seed + deals))
        values = evaluate([base, strategy], field_strategies(name, players), players, depth, seeds, workers)
        out[name] = summary(values[1] - values[0])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', default='S55')
    parser.add_argument('--field', default='mixed', choices=('mixed', 'tight', 'aggressive'))
    parser.add_argument('--players', type=int, default=6)
    parser.add_argument('--depth', type=int, default=100)
    parser.add_argument('--holdout', type=int, default=2000)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--ranges', action='store_true', help='Tune the range-aware version of the base (as T05 is for S55)')
    args = parser.parse_args()
    registry = {s.id: s for s in selectable_strategies()}
    base = registry[args.base]
    if args.ranges:
        base = replace(base, id=args.base + 'r', ranges=True, label=base.label + ' with ranges')
    start = time.time()
    result = tune(base, args.field, args.players, args.depth, QUICK if args.quick else FULL, args.holdout,
                  workers=args.workers, progress=lambda f, text: print(f'{f:5.0%} {text}', flush=True))
    others = [f for f in ('mixed', 'tight', 'aggressive') if f != args.field]
    result['other_fields'] = robustness(result['strategy'], base, others, args.players, args.depth, 1000, args.workers)
    result['strategy'] = asdict(result['strategy'])
    result.update(base=base.id, field=args.field, players=args.players, depth_bb=args.depth, ranges=args.ranges,
                  seconds=round(time.time() - start, 1),
                  scope='Simulated chips against the named in-repo opponent field; not evidence about other opponents.')
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f'{base.id}_{args.field}_{args.players}max_{args.depth}bb.json'
    path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('params', 'holdout', 'other_fields', 'seconds')}, indent=2))


if __name__ == '__main__':
    main()
