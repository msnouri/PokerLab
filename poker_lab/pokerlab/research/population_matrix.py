"""Measure the finite 80-heuristic HU population, then freeze a PDO mixture."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np

from ..engine import play_hand
from ..strategies import all_strategies
from .predictive_do import NumpyActor, run

SEED = 4_300_000_000
MIXTURE = Path(__file__).with_name('pdo_mixture.json')


def matchup(spec):
    i, j, pairs = spec
    pool = all_strategies()
    rows = []
    for deal in range(pairs):
        seed = SEED + (i*80+j)*1_000_003 + deal*1009
        for seat in (0, 1):
            lineup = [pool[i], pool[j]] if seat == 0 else [pool[j], pool[i]]
            result = play_hand(lineup, [2000, 2000], 20, seed)
            if sum(result['net']) != 0:
                raise AssertionError('Training hand failed conservation')
            rows.append((i, j, deal, seat, seed, result['net'][seat]))
    return rows


def matrix_from_rows(rows, pairs, size=80):
    matrix = np.zeros((size, size))
    grouped = {}
    for i, j, deal, seat, seed, chips in rows:
        i, j, deal, seat, seed, chips = map(int, (i, j, deal, seat, seed, chips))
        if not 0 <= i < j < size or not 0 <= deal < pairs or seat not in (0, 1):
            raise ValueError('Invalid population row')
        if seed != SEED+(i*80+j)*1_000_003+deal*1009 or abs(chips) > 2000:
            raise ValueError('Invalid population deal or stack result')
        key = i, j, deal, seat
        if key in grouped:
            raise ValueError('Duplicate population row')
        grouped[key] = chips
    if len(grouped) != size*(size-1)*pairs:
        raise ValueError('Missing population hands')
    for i, j in combinations(range(size), 2):
        mean = np.mean([(grouped[i,j,d,0]+grouped[i,j,d,1])/2 for d in range(pairs)])
        matrix[i,j] = mean/2000  # [-1,1], where one unit is 100 BB.
        matrix[j,i] = -matrix[i,j]
    return matrix


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pairs', type=int, default=24)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--output', type=Path, default=Path('poker_lab/research_results/opponent_population_2026_12'))
    p.add_argument('--solve-only', action='store_true')
    a = p.parse_args()
    if min(a.pairs, a.workers) < 1:
        p.error('Positive budgets required')
    a.output.mkdir(parents=True, exist_ok=True)
    target = a.output/'population.npz'
    if not a.solve_only:
        if target.exists():
            p.error('Population evidence already exists; choose a fresh directory or --solve-only')
        started = time.perf_counter()
        rows = []
        jobs = [(i, j, a.pairs) for i, j in combinations(range(80), 2)]
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            for index, part in enumerate(pool.map(matchup, jobs, chunksize=8)):
                rows.extend(part)
                if index % 400 == 0:
                    print(f'population: {index+1}/{len(jobs)} matchups', flush=True)
        rows = np.array(rows, dtype=np.int64)
        matrix = matrix_from_rows(rows, a.pairs)
        np.savez_compressed(target, rows=rows, matrix=matrix, pairs=np.array(a.pairs))
        (a.output/'population_meta.json').write_text(json.dumps({'hands': len(rows), 'pairs_per_matchup': a.pairs,
            'seed': SEED, 'seconds': time.perf_counter()-started, 'strategies': [s.id for s in all_strategies()],
            'payoff_unit_bb': 100, 'sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
            'scope': 'Empirical antisymmetric HU 100-BB population; no full-Holdem equilibrium certificate.'}, indent=2)+'\n')
    from .predictive_train import WEIGHTS
    with np.load(target, allow_pickle=False) as saved:
        matrix = saved['matrix']
    actor = NumpyActor.load(WEIGHTS)
    results = {name: run(matrix, actor if name == 'predictive_do' else None, initial=54,
                         random_admission=name == 'random_admission')
               for name in ('double_oracle', 'predictive_do', 'random_admission')}
    learned = results['predictive_do']
    weights = (np.array(learned['x'])+np.array(learned['y']))/2
    weights /= weights.sum()
    data = {'schema_version': 1, 'ids': [s.id for s in all_strategies()], 'weights': weights.tolist(),
            'seed_policy': 'S55', 'training_matrix_sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
            'actor_sha256': hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(), 'solvers': results,
            'scope': 'One original heuristic sampled per hand; finite empirical HU population only.'}
    MIXTURE.write_text(json.dumps(data, indent=2)+'\n')
    for name, row in results.items():
        print(name, row['admissions'], row['gap'], row['seconds'], flush=True)


if __name__ == '__main__':
    main()
