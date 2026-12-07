"""Fit style likelihoods on simulated labeled training hands, then public-only SLME.

Training labels may use the simulator's private cards. Mixture calibration and
all policy inference use only hero cards and public actions. Seeds for library
training, calibration and scored evaluation are distinct and retained.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from ..engine import play_hand
from ..range_fit import bands, combo_of
from ..ranges import BOARD_SIZE, action_index, board_features, class_index
from ..strategies import all_strategies
from .slme import fit_mixture
from .style_ranges import ASSET, PROFILE, StyleLibrary, pre_key, post_key, public_observation

FIT_SEED = 4_100_000_000
CALIBRATION_SEED = 4_200_000_000
FIELD = ('S08', 'S18', 'S23', 'S33')


def fit_style(spec):
    index, hands = spec
    pool = all_strategies()
    band = bands()
    pre = np.zeros((2, 3, 13, 4))
    post = np.zeros((3, 3, 20, 3))
    decisions = 0
    for hand in range(hands):
        seat = hand % 2
        other = pool[(index * 17 + hand * 13 + 7) % len(pool)]
        lineup = [pool[index], other] if seat == 0 else [other, pool[index]]
        result = play_hand(lineup, [2000, 2000], 20, FIT_SEED + index * 1_000_000 + hand * 1009, trace=True)
        hole = result['holes'][seat]
        for record in result['history']:
            if record[0] != seat:
                continue
            action = action_index(record[2], record[1])
            if record[1] == 0:
                position, raises = pre_key(record)
                pre[position, raises, band[class_index(*hole)], action] += 1
            else:
                street, facing = post_key(record)
                features, _ = board_features(tuple(result['board'][:BOARD_SIZE[record[1]]]))
                post[street, facing, features[combo_of(hole)], action] += 1
            decisions += 1
    return index, pre, post, decisions


def fit_library(hands, workers):
    pre = np.zeros((80, 2, 3, 13, 4))
    post = np.zeros((80, 3, 3, 20, 3))
    decisions = 0
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, p, q, n in pool.map(fit_style, [(i, hands) for i in range(80)]):
            pre[index], post[index] = p, q
            decisions += n
            if index % 10 == 0:
                print(f'fitted {index+1}/80 style models', flush=True)
    # Context/feature population priors. Sparse cells shrink toward this
    # population, retaining positive support for every action class.
    def smooth(counts):
        total = counts.sum(axis=0)
        root = total.sum(axis=tuple(range(total.ndim-1))) + .5
        root /= root.sum()
        parent = (total + 5 * root) / (total.sum(axis=-1, keepdims=True) + 5)
        probabilities = (counts + 12 * parent) / (counts.sum(axis=-1, keepdims=True) + 12)
        probabilities = np.maximum(probabilities, 1e-5)
        return probabilities / probabilities.sum(axis=-1, keepdims=True)
    ids = [s.id for s in all_strategies()]
    pre, post = smooth(pre), smooth(post)
    np.savez_compressed(ASSET, pre=pre, post=post, bands=bands(), ids=np.array(ids))
    return StyleLibrary(pre, post, bands(), ids), {'hands_per_style': hands, 'total_hands': hands*80,
        'decisions': decisions, 'seed': FIT_SEED, 'seconds': time.perf_counter()-started,
        'sha256': hashlib.sha256(ASSET.read_bytes()).hexdigest(),
        'scope': 'Fitted action-class and hand-feature proxies for all 80 heuristic styles; HU 100 BB.'}


def calibrate(fitted, hands):
    pool = {s.id: s for s in all_strategies()}
    likelihoods = []
    observations = []
    started = time.perf_counter()
    for hand in range(hands):
        hero = hand % 2
        other = pool[FIELD[(hand // 2) % len(FIELD)]]
        lineup = [pool['S55'], other] if hero == 0 else [other, pool['S55']]
        result = play_hand(lineup, [2000, 2000], 20, CALIBRATION_SEED + hand * 1009, trace=True)
        observed = public_observation(result, hero, 1-hero)
        observations.append(observed)
        likelihoods.append(fitted.log_likelihood(observed))
    result = fit_mixture(likelihoods)
    weights = result.pop('weights')
    return weights, {'hands': hands, 'seed': CALIBRATION_SEED, 'population': list(FIELD),
        'seconds': time.perf_counter()-started, **result}, observations, np.asarray(likelihoods)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hands-per-style', type=int, default=600)
    p.add_argument('--calibration-hands', type=int, default=500)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--output', type=Path, default=Path('poker_lab/research_results/opponent_population_2026_12'))
    a = p.parse_args()
    if min(a.hands_per_style, a.calibration_hands, a.workers) < 1:
        p.error('Positive training and calibration budgets are required')
    if ASSET.exists() or PROFILE.exists():
        p.error('Refusing to replace retained style assets; move them aside explicitly for a new study')
    a.output.mkdir(parents=True, exist_ok=True)
    fitted, meta = fit_library(a.hands_per_style, a.workers)
    weights, calibration, observations, likelihoods = calibrate(fitted, a.calibration_hands)
    PROFILE.write_text(json.dumps({'schema_version': 1, 'ids': list(fitted.ids), 'weights': weights.tolist(),
        'library': meta, 'calibration': calibration, 'paper': 'https://arxiv.org/abs/2611.40619v1',
        'scope': 'Frozen population mixture, with within-hand style/card inference; no per-person online learning.'}, indent=2)+'\n')
    (a.output/'calibration.json').write_text(json.dumps(observations, separators=(',', ':'))+'\n')
    np.savez_compressed(a.output/'calibration_likelihoods.npz', log_likelihoods=likelihoods)
    print(f'Saved {ASSET} and {PROFILE}', flush=True)


if __name__ == '__main__':
    main()
