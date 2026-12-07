"""Frozen-policy, duplicate-deal offline tests for T08/T09; no game client.

The pair of seat repetitions is one statistical observation. Twelve planned
paired contrasts share a Holm correction; policies are frozen before play.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import csv
import gzip
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import platform
import shutil
import time
import zipfile

import numpy as np
from scipy.stats import t

from ..engine import play_hand
from ..strategies import all_strategies, selectable_strategies
from .population_matrix import matrix_from_rows
from .predictive_do import NumpyActor, kuhn_matrix, run
from .slme import fit_mixture, logsumexp
from .style_ranges import library, profile, public_observation
from .style_train import FIELD

OUTPUT = Path('poker_lab/research_results/opponent_population_2026_12')
ASSETS = ('style_library.npz', 'slme_profile.json', 'pdo_weights.npz', 'pdo_training.json', 'pdo_mixture.json')
CANDIDATES = ('S55', 'T05', 'T08', 'T09')
FIELDS = ('s55', 'calibration_population', 'novel_style')
SEED = 20_100_000_000  # Beyond all training-deal intervals, including population i*80+j offsets.


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_snapshot(directory):
    """Keep the experiment's source without tying future CI to current files."""
    root = Path(__file__).resolve().parents[3]
    names = sorted(p.relative_to(root).as_posix() for p in (root/'poker_lab/pokerlab').rglob('*.py'))
    names += ['poker_lab/pokerlab/preflop.json','poker_lab/pokerlab/range_model.json',
              'requirements.txt','poker_lab/requirements.txt','poker_lab/requirements-dev.txt',
              'requirements-research-training.txt']
    with zipfile.ZipFile(Path(directory)/'source_snapshot.zip','w',compression=zipfile.ZIP_DEFLATED) as archive:
        for name in names:
            info = zipfile.ZipInfo(name,(1980,1,1,0,0,0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info,(root/name).read_bytes())


def opponent(field, deal):
    original = {s.id: s for s in all_strategies()}
    if field == 's55':
        return original['S55']
    if field == 'calibration_population':
        return original[FIELD[deal % len(FIELD)]]
    if field == 'novel_style':
        return replace(original['S55'], id='O01', label='Held-out mixed-pressure style',
                       open_fraction=.34, value_equity=.59, call_margin=.025,
                       bluff=.09, cbet=.6, bet_pot=.83, check_raise=.32)
    raise ValueError('Unknown evaluation field')


def block(spec):
    field, candidate, start, count = spec
    policy = {s.id: s for s in selectable_strategies()}[candidate]
    rows, modes, times = [], Counter(), []
    for deal in range(start, start+count):
        seed = SEED+FIELDS.index(field)*100_000_000+deal*1009
        other = opponent(field, deal)
        for seat in (0, 1):
            lineup = [policy, other] if seat == 0 else [other, policy]
            result = play_hand(lineup, [2000, 2000], 20, seed)
            if sum(result['net']) != 0:
                raise AssertionError('Evaluation hand failed chip conservation')
            rows.append((field, candidate, deal, seat, seed, result['net'][seat]))
            times.extend(result['seat_times_ns'][seat])
            modes.update({k[5:]: v for k, v in result['counts'][seat].items() if k.startswith('mode_')})
    return rows, dict(modes), times


def units(rows, pairs):
    grouped = {}
    for field, candidate, deal, seat, seed, chips in rows:
        if field not in FIELDS or candidate not in CANDIDATES or not 0 <= deal < pairs or seat not in (0, 1):
            raise ValueError('Unexpected evaluation row')
        if seed != SEED+FIELDS.index(field)*100_000_000+deal*1009 or abs(chips) > 2000:
            raise ValueError('Invalid held-out seed or chip result')
        key = field, candidate, deal, seat
        if key in grouped:
            raise ValueError('Duplicate held-out repetition')
        grouped[key] = chips
    if len(grouped) != len(FIELDS)*len(CANDIDATES)*pairs*2:
        raise ValueError('Incomplete held-out evidence')
    return {(f, c): np.array([(grouped[f,c,d,0]+grouped[f,c,d,1])*2.5 for d in range(pairs)])
            for f in FIELDS for c in CANDIDATES}  # chips / 20 * 100 / 2


def interval(values):
    values = np.asarray(values, float)
    mean = float(values.mean())
    se = float(values.std(ddof=1)/np.sqrt(len(values)))
    half = float(t.ppf(.975, len(values)-1)*se)
    p = float(2*t.sf(abs(mean/se), len(values)-1)) if se else float(mean == 0.)
    return {'mean_bb_per_100': mean, 'ci95': [mean-half, mean+half], 'p_two_sided': p}


def summarize(rows, pairs):
    data = units(rows, pairs)
    performance = [dict(field=f, candidate=c, **interval(data[f,c])) for f in FIELDS for c in CANDIDATES]
    contrasts = [dict(field=f, candidate=c, baseline=b, **interval(data[f,c]-data[f,b]))
                 for f in FIELDS for c in ('T08', 'T09') for b in ('S55', 'T05')]
    adjusted = 0.
    for rank, row in enumerate(sorted(contrasts, key=lambda x: x['p_two_sided'])):
        adjusted = max(adjusted, min(1., row['p_two_sided']*(len(contrasts)-rank)))
        row['holm_p'] = adjusted
    return {'performance': performance, 'paired_contrasts': contrasts, 'planned_tests': len(contrasts)}


def solver_test(games=96):
    # Importing the game generator here needs torch only during experiment
    # generation. The frozen policies, audit and GUI never import it.
    from .predictive_train import sample_game
    rng = np.random.default_rng(510003000)
    actor = NumpyActor.load(Path(__file__).with_name('pdo_weights.npz'))
    records, matrices = [], []
    for index in range(games+3):
        a = sample_game(rng) if index < games else kuhn_matrix()[:(16,32,64)[index-games], :(16,32,64)[index-games]]
        label = 'heldout' if index < games else f'kuhn_{len(a)}'
        matrices.append(a.tolist())
        for method in ('double_oracle', 'predictive_do', 'random_admission'):
            result = run(a, actor if method == 'predictive_do' else None, seed=773+index,
                         random_admission=method == 'random_admission')
            records.append(dict(game=index, family=label, shape=list(a.shape), method=method, **result))
    return {'seed': 510003000, 'heldout_games': games, 'matrices': matrices, 'records': records,
            'scope': 'Fresh finite games; matrix accesses are not saved poker simulation queries.'}


def range_test(hands=500):
    pool = {s.id: s for s in all_strategies()}
    logq = []
    for deal in range(hands):
        hero = deal % 2
        other = pool[FIELD[(deal//2) % len(FIELD)]]
        lineup = [pool['S55'], other] if hero == 0 else [other, pool['S55']]
        result = play_hand(lineup, [2000, 2000], 20, 21_000_000_000+deal*1009, trace=True)
        logq.append(library().log_likelihood(public_observation(result, hero, 1-hero)))
    logq = np.asarray(logq)
    with np.errstate(divide='ignore'):
        fitted = logsumexp(logq+np.log(profile()['weights']), axis=1)
    uniform = logsumexp(logq-np.log(logq.shape[1]), axis=1)
    # Known representable two-style mixture: observed action frequency .7
    # corresponds to .75/.25 weights for styles with P(action)=.9 and .1.
    synthetic = fit_mixture(np.log(np.r_[np.tile([[.9,.1]],(700,1)), np.tile([[.1,.9]],(300,1))]))
    return logq, {'hands': hands, 'seed': 21_000_000_000,
        'fitted_mean_log_likelihood': float(fitted.mean()), 'uniform_mean_log_likelihood': float(uniform.mean()),
        'paired_log_score_gain': float((fitted-uniform).mean()),
        'synthetic_expected_weights': [.75,.25], 'synthetic_fitted_weights': synthetic['weights'].tolist(),
        'scope': 'Public-action predictive log score on new hands; not true-style recovery or profit.'}


def read_rows(path):
    with gzip.open(path, 'rt', newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ['field','candidate','deal','seat','seed','net_chips']:
            raise ValueError('Unexpected hand schema')
        return [(r['field'], r['candidate'], *[int(r[k]) for k in ('deal','seat','seed','net_chips')]) for r in reader]


def compare_statistics(actual, expected):
    """Allow round-off across Linux/Apple SciPy builds, not changed evidence."""
    if isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key,value in actual.items():
            compare_statistics(value, expected[key])
    elif isinstance(actual, list):
        assert len(actual) == len(expected)
        for value,reference in zip(actual, expected):
            compare_statistics(value, reference)
    elif isinstance(actual, float):
        np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-10)
    else:
        assert actual == expected


def audit(directory=OUTPUT):
    directory = Path(directory)
    data = json.loads((directory/'benchmark.json').read_text())
    for name, sha in data['sha256'].items():
        assert digest(directory/name) == sha, name
    for name, sha in data['asset_sha256'].items():
        assert digest(Path(__file__).with_name(name)) == sha, name
    with zipfile.ZipFile(directory/'source_snapshot.zip') as archive:
        assert archive.testzip() is None
        assert 'poker_lab/pokerlab/research/opponent_population_benchmark.py' in archive.namelist()
    rows = read_rows(directory/'hands.csv.gz')
    compare_statistics(summarize(rows, data['pairs_per_field']), data['statistics'])
    with np.load(directory/'population.npz', allow_pickle=False) as raw:
        np.testing.assert_array_equal(matrix_from_rows(raw['rows'], int(raw['pairs'])), raw['matrix'])
        population = raw['matrix'].copy()
        raw_pairs = int(raw['pairs'])
    mix = json.loads(Path(__file__).with_name('pdo_mixture.json').read_text())
    x = np.asarray(mix['weights'])
    assert abs(x.sum()-1) < 1e-10 and np.min(x) >= 0
    assert max(population@x)-min(x@population) < 1e-7
    calibration = json.loads((directory/'calibration.json').read_text())
    assert all(set(o) == {'history','board','known','opponent'} for o in calibration)
    with np.load(directory/'calibration_likelihoods.npz', allow_pickle=False) as saved:
        fitted = fit_mixture(saved['log_likelihoods'])
    np.testing.assert_allclose(fitted['weights'], profile()['weights'], atol=1e-10)
    solver = json.loads((directory/'solver_test.json').read_text())
    for r in solver['records']:
        a = np.array(solver['matrices'][r['game']])
        rx, cy = np.array(r['x']), np.array(r['y'])
        assert min(rx.min(),cy.min()) >= 0 and abs(rx.sum()-1) < 1e-10 and abs(cy.sum()-1) < 1e-10
        gap = max(a@cy)-min(rx@a)
        assert abs(gap-r['gap']) < 1e-10 and gap < 1e-7 and r['admissions'] <= sum(r['shape'])-2
    return {'passed': True, 'scored_hands': len(rows), 'population_training_hands': int(len(population)*(len(population)-1)*int(raw_pairs)),
            'paired_tests_recomputed': data['statistics']['planned_tests']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pairs', type=int, default=2000)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--output', type=Path, default=OUTPUT)
    p.add_argument('--audit', action='store_true')
    a = p.parse_args()
    if a.audit:
        print(json.dumps(audit(a.output), indent=2)); return
    if a.pairs < 2 or a.workers < 1:
        p.error('Need at least two deal pairs and one worker')
    if (a.output/'benchmark.json').exists() or (a.output/'hands.csv.gz').exists():
        p.error('Scored evidence exists; use a fresh output directory')
    a.output.mkdir(parents=True, exist_ok=True)
    # A fresh scored run reuses the shipped training evidence/checkpoints.
    # Never refit them from the evaluation hands.
    if a.output.resolve() != OUTPUT.resolve():
        for name in ('population.npz','population_meta.json','calibration.json','calibration_likelihoods.npz'):
            target = a.output/name
            if not target.exists():
                shutil.copy2(OUTPUT/name,target)
    assets = {name: digest(Path(__file__).with_name(name)) for name in ASSETS}
    started = time.perf_counter()
    rows, timing, modes = [], {}, {}
    jobs = [(f,c,start,min(100,a.pairs-start)) for f in FIELDS for c in CANDIDATES for start in range(0,a.pairs,100)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for spec, (part, counts, times) in zip(jobs, pool.map(block, jobs)):
            rows.extend(part)
            key = spec[0]+':'+spec[1]
            timing.setdefault(key, []).extend(times)
            modes.setdefault(key, Counter()).update(counts)
            if spec[2] == 0:
                print('evaluating', key, flush=True)
    rows.sort()
    buffer = io.StringIO(newline='')
    writer = csv.writer(buffer); writer.writerow(['field','candidate','deal','seat','seed','net_chips']); writer.writerows(rows)
    (a.output/'hands.csv.gz').write_bytes(gzip.compress(buffer.getvalue().encode(), mtime=0))
    (a.output/'solver_test.json').write_text(json.dumps(solver_test(), indent=2)+'\n')
    ll, scores = range_test()
    np.savez_compressed(a.output/'range_test.npz', log_likelihoods=ll)
    (a.output/'range_test.json').write_text(json.dumps(scores, indent=2)+'\n')
    source_snapshot(a.output)
    data = {'schema_version': 1, 'pairs_per_field': a.pairs, 'total_scored_hands': len(rows), 'seed': SEED,
        'candidates': CANDIDATES, 'fields': FIELDS, 'statistics': summarize(rows,a.pairs),
        'decision_latency_ms': {k: {'decisions': len(v), 'p50': float(np.percentile(v,50)/1e6),
                                  'p95': float(np.percentile(v,95)/1e6)} for k,v in timing.items()},
        'policy_paths': {k: dict(v) for k,v in modes.items()}, 'asset_sha256': assets,
        'sha256': {name: digest(a.output/name) for name in ('hands.csv.gz','population.npz','population_meta.json',
                  'calibration.json','calibration_likelihoods.npz','solver_test.json','range_test.json','range_test.npz','source_snapshot.zip')},
        'environment': {'python': platform.python_version(), 'platform': platform.platform(),
                        **{name: importlib.metadata.version(name) for name in ('numpy','scipy','pokerkit','eval7','torch')}},
        'seconds': time.perf_counter()-started,
        'protocol': 'HU NLHE cash; 100 BB stacks reset each hand; no rake; identical shuffled deals and seat RNG streams across candidates; two seats per independent deal; twelve predeclared contrasts, Holm correction; no checkpoint selection on these results.',
        'scope': 'Local engine outcomes and policy-call latency, excluding capture/OCR/GUI/cold start. No full-game equilibrium or online profitability claim.'}
    assert assets == {name: digest(Path(__file__).with_name(name)) for name in ASSETS}
    (a.output/'benchmark.json').write_text(json.dumps(data, indent=2)+'\n')
    print(json.dumps(audit(a.output), indent=2))


if __name__ == '__main__':
    main()
