"""Offline, equal-time latest/average policy experiment against heuristic S55.

No network/game client, production registry change, or live solving is involved.
All training ends before held-out duplicate-deal evaluation starts. Artifacts
are explicit arguments to the engine, never replacements for shipped models.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
from functools import lru_cache
import gzip
import hashlib
import importlib.metadata
import io
import json
import platform
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.stats import t as student

from ..engine import play_hand
from ..strategies import all_strategies
from .benchmark import interval
from .solver import BucketGame, Solver
from .train import SPRS

METHODS = ('cfr_plus', 'pdcfr_plus', 'iro_prm_plus')
SOURCE = 'https://arxiv.org/abs/2611.36410v1'
DEFAULT_OUTPUT = Path('poker_lab/research_results/iro_prm_2026_11')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def state_array_bytes(solver):
    """Persistent NumPy state only; not process RSS or Python object overhead."""
    arrays = list(solver.regret.values()) + list(solver.average.values()) + list(solver.policy.values())
    for learner in solver.iro.values():
        arrays += [v for v in vars(learner).values() if isinstance(v, np.ndarray)]
    return sum(a.nbytes for a in {id(a): a for a in arrays}.values())


def freeze(solver, policies):
    def entry(node):
        return {'actions': node.actions, 'commitments': node.commitments, 'player': node.player,
                'children': [c.name if c.payoff is None else None for c in node.children],
                'probabilities': policies[id(node)].tolist()}
    return {'nodes': {n.name: entry(n) for n in solver.game.nodes}, 'iterations': solver.iteration}


def train_model(algorithms, seconds, buckets=12, sprs=SPRS):
    model = {'schema_version': 2, 'buckets': buckets, 'sprs': list(sprs), 'calls': [0.],
             'algorithms': [], 'blueprints': {}, 'candidates': {}, 'training': [],
             'source': SOURCE, 'scope': 'Offline one-street HU private-bucket proxy; S55 fallback.'}
    for algorithm in algorithms:
        for view in ('average', 'latest'):
            key = algorithm + '_' + view
            model['algorithms'].append(key)
            model['candidates'][key] = {'algorithm': algorithm, 'view': view}
        for spr in sprs:
            solver = Solver(BucketGame(buckets, stack=spr, bet_fractions=(.25, .5, 1., 2., 4.)), algorithm)
            started = time.perf_counter()
            # Sequential contexts get equal budgets; one completed iteration may
            # overrun the deadline. Diagnostics are outside the training budget.
            while solver.iteration == 0 or time.perf_counter() - started < seconds:
                solver.step()
            elapsed = time.perf_counter() - started
            diagnostic_start = time.perf_counter()
            policies = {'average': solver.averaged(), 'latest': solver.policy}
            metrics = {view: solver.evaluate(policy) for view, policy in policies.items()}
            row = {'algorithm': algorithm, 'spr': spr, 'iterations': solver.iteration,
                   'budget_seconds': seconds, 'training_seconds': elapsed,
                   'diagnostic_seconds': time.perf_counter() - diagnostic_start,
                   'player_utility_traversals': 2 * solver.iteration,
                   'state_array_bytes': state_array_bytes(solver), 'abstract_metrics': metrics}
            model['training'].append(row)
            for view, policy in policies.items():
                model['blueprints'][f'{algorithm}_{view}:{spr:g}:0'] = freeze(solver, policy)
            print(f"trained {algorithm} SPR={spr:g}: {solver.iteration} rounds in {elapsed:.3f}s", flush=True)
    return model


@lru_cache(maxsize=1)
def load_model(path):
    return json.loads(Path(path).read_text())


def evaluate_block(spec):
    model_path, candidate, start, count, seed_base = spec
    model = load_model(model_path)
    baseline = next(s for s in all_strategies() if s.id == 'S55')
    policy = replace(baseline, id=candidate, research=candidate, label='Offline ' + candidate)
    rows = []
    modes = Counter()
    for deal in range(start, start + count):
        seed = seed_base + deal * 1009
        for seat in (0, 1):
            lineup = [policy, baseline] if seat == 0 else [baseline, policy]
            result = play_hand(lineup, [2000, 2000], 20, seed, blueprint_data=model)
            if sum(result['net']) != 0:
                raise AssertionError('Chip conservation failure')
            rows.append((candidate, deal, seat, seed, result['net'][seat] / 20))
            modes.update({k[5:]: v for k, v in result['counts'][seat].items() if k.startswith('mode_')})
    return rows, dict(modes)


def deal_units(rows, candidates, pairs, seed_base):
    """Reject missing/duplicate seats; two repetitions form ONE observation."""
    grouped = {c: defaultdict(dict) for c in candidates}
    for candidate, deal, seat, seed, net in rows:
        if candidate not in grouped or not 0 <= deal < pairs or seat not in (0, 1):
            raise ValueError('Unexpected candidate, deal or seat')
        if seed != seed_base + deal * 1009 or not np.isfinite(net) or abs(net) > 100:
            raise ValueError('Unexpected deal seed or net chips')
        if seat in grouped[candidate][deal]:
            raise ValueError('Duplicate seat repetition')
        grouped[candidate][deal][seat] = float(net)
    units = {}
    for candidate, deals in grouped.items():
        if len(deals) != pairs or any(set(v) != {0, 1} for v in deals.values()):
            raise ValueError('Every candidate needs both seats on every held-out deal')
        units[candidate] = np.array([100 * (deals[d][0] + deals[d][1]) / 2 for d in range(pairs)])
    return units


def statistical_summary(rows, model, pairs, seed_base):
    units = deal_units(rows, model['candidates'], pairs, seed_base)
    matchups = [dict(candidate=c, **meta, **interval(units[c])) for c, meta in model['candidates'].items()]
    contrasts = []
    for algorithm in dict.fromkeys(meta['algorithm'] for meta in model['candidates'].values()):
        difference = units[algorithm + '_latest'] - units[algorithm + '_average']
        contrasts.append(dict(algorithm=algorithm, **interval(difference)))
    # Nine planned tests for the default three-method run: six vs S55 and
    # three paired latest-minus-average contrasts. Marginal CIs are exploratory.
    tests = [(r, units[r['candidate']]) for r in matchups]
    tests += [(r, units[r['algorithm'] + '_latest'] - units[r['algorithm'] + '_average']) for r in contrasts]
    for row, values in tests:
        sd = values.std(ddof=1)
        row['p_two_sided'] = (float(2 * student.sf(abs(values.mean() / (sd / np.sqrt(len(values)))), len(values) - 1))
                              if sd > 0 else float(values.mean() == 0))
    adjusted = 0.
    for index, (row, _) in enumerate(sorted(tests, key=lambda item: item[0]['p_two_sided'])):
        adjusted = max(adjusted, min(1., row['p_two_sided'] * (len(tests) - index)))
        row['holm_p'] = adjusted
    return {'matchups': matchups, 'latest_minus_average': contrasts, 'planned_tests': len(tests)}


def read_rows(path):
    with gzip.open(path, 'rt', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ['candidate', 'deal', 'seat', 'seed', 'hero_net_bb']:
            raise ValueError('Unexpected raw hand schema')
        return [(r['candidate'], int(r['deal']), int(r['seat']), int(r['seed']), float(r['hero_net_bb'])) for r in reader]


def audit(directory):
    """Recalculate every recorded interval from retained raw hands, read-only."""
    directory = Path(directory)
    result = json.loads((directory / 'benchmark.json').read_text())
    for name, sha in result['sha256'].items():
        if digest(directory / name) != sha:
            raise AssertionError(f'Artifact hash mismatch: {name}')
    model = json.loads((directory / 'blueprints.json').read_text())
    rows = read_rows(directory / 'hands.csv.gz')
    protocol = result['protocol']
    if protocol['pairs_per_candidate'] < 2 or protocol['seat_repetitions'] != 2:
        raise AssertionError('Invalid statistical protocol')
    expected = statistical_summary(rows, model, protocol['pairs_per_candidate'], protocol['seed_base'])
    if len(rows) != result['total_hands'] or expected['planned_tests'] != result['planned_tests']:
        raise AssertionError('Recorded counts do not match retained raw hands')
    for key in ('matchups', 'latest_minus_average'):
        if len(expected[key]) != len(result[key]):
            raise AssertionError('Recorded comparison count does not match raw hands')
        for actual, recorded in zip(expected[key], result[key]):
            if set(actual) != set(recorded):
                raise AssertionError('Recorded statistical schema mismatch')
            for field, value in actual.items():
                if isinstance(value, float):
                    np.testing.assert_allclose(value, recorded[field], rtol=1e-11, atol=1e-11)
                elif value != recorded[field]:
                    raise AssertionError(f'Recorded statistic mismatch: {field}')
    if result['illegal_actions'] != 0 or result['chip_conservation_errors'] != 0:
        raise AssertionError('Engine validation failure')
    for context in model['blueprints'].values():
        for node in context['nodes'].values():
            p = np.asarray(node['probabilities'])
            if not np.isfinite(p).all() or (p < 0).any() or p.shape != (model['buckets'], len(node['actions'])):
                raise AssertionError('Invalid frozen policy')
            np.testing.assert_allclose(p.sum(axis=1), 1., atol=1e-12)
    return {'passed': True, 'audited_hands': len(rows), 'independent_deals_per_candidate': protocol['pairs_per_candidate']}


def report(result, model):
    lines = ['# IRO-PRM+ offline experiment', '',
        '[Paper: Li and Huang, 2026 preprint](' + SOURCE + '). Independently implemented, not author code.', '',
        'This is a local research-proxy experiment, not a reproduction of the paper\'s matrix/Kuhn/Leduc suite. '
        'No full-Hold\'em equilibrium or profitability claim follows. S55 remains the GUI default.', '',
        f"## Held-out S55 matches: {result['total_hands']:,} hands", '',
        '100 BB stacks reset each hand; no rake; heads-up no-limit Texas hold\'em. '
        'All candidates use the same unseen deal seeds and both seats. '
        'Each seat pair is one independent observation. CIs are marginal, exploratory 95% t intervals; '
        f"Holm p-values cover all {result['planned_tests']} planned comparisons together.", '',
        '| Method | Policy | bb/100 vs S55 | 95% CI | Holm p | Blueprint decisions |',
        '|---|---|---:|---|---:|---:|']
    for row in result['matchups']:
        counts = result['policy_modes'][row['candidate']]
        fraction = counts.get('research_blueprint', 0) / max(1, sum(counts.values()))
        lines.append(f"| {row['algorithm']} | {row['view']} | {row['bb100']:+.2f} | "
                     f"[{row['ci95_low']:+.2f}, {row['ci95_high']:+.2f}] | {row['holm_p']:.4g} | {fraction:.1%} |")
    lines += ['', '## Paired latest minus average', '',
        'Same deal units for both policies; positive favors the latest policy.', '',
        '| Method | Difference, bb/100 | 95% CI | Holm p |', '|---|---:|---|---:|']
    for row in result['latest_minus_average']:
        lines.append(f"| {row['algorithm']} | {row['bb100']:+.2f} | "
                     f"[{row['ci95_low']:+.2f}, {row['ci95_high']:+.2f}] | {row['holm_p']:.4g} |")
    lines += ['', '## Equal-time training in the reduced game', '',
        'Sequential CPU training, same budget per method/depth; finishing one iteration may overrun it. '
        'Initialization, exact best-response diagnostics and evaluation are excluded. '
        'NashConv is exact only in this one-street, independent-uniform private-bucket game. '
        'Memory counts persistent NumPy state arrays, including the diagnostic average, not process RSS. '
        'Latest uses each solver\'s final stored policy; for IRO this is the last played profile, '
        'not normalized post-update regrets. CFR+/PDCFR+ use their native post-update policies.', '',
        '| Method | SPR | Iterations | Seconds | Average NashConv | Latest NashConv | State KiB |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for row in model['training']:
        metrics = row['abstract_metrics']
        lines.append(f"| {row['algorithm']} | {row['spr']:g} | {row['iterations']} | {row['training_seconds']:.3f} | "
                     f"{metrics['average']['nash_conv']:.6g} | {metrics['latest']['nash_conv']:.6g} | {row['state_array_bytes']/1024:.2f} |")
    lines += ['', '## Interpretation and reproduction', '',
        f"{len(model['candidates'])//2} methods, {len(model['sprs'])} depth contexts, latest and averaged policies. IRO uses uniform own-reach "
        'averaging; CFR+ uses linear averaging and PDCFR+ its original discounted averaging. '
        'These are algorithm-native baselines, not an averaging-schedule ablation. '
        'Bet translation, no posterior opponent ranges, and no future-street values remain major limitations. '
        'Coverage and S55 fallback are included in playing outcomes. A single local training budget and '
        'one held-out sample do not establish a robust method ranking or real-world performance.', '',
        '[Raw hands](hands.csv.gz) · [Frozen policies and training diagnostics](blueprints.json) · '
        '[Protocol, environment, hashes and statistics](benchmark.json).', '',
        'Run from the repository root with pinned requirements installed. Use a new output directory:', '',
        '```bash', 'PYTHONPATH=poker_lab python -m pokerlab.research.last_iterate \\',
        f"  --seconds-per-context {result['protocol']['seconds_per_context']} --pairs {result['protocol']['pairs_per_candidate']} \\",
        f"  --seed-base {result['protocol']['seed_base']} --output /tmp/pokerlab-iro-rerun", '',
        '# Reuse the exact frozen policies to reproduce outcomes, avoiding timing-dependent retraining:',
        'PYTHONPATH=poker_lab python -m pokerlab.research.last_iterate \\',
        '  --blueprints poker_lab/research_results/iro_prm_2026_11/blueprints.json \\',
        f"  --pairs {result['protocol']['pairs_per_candidate']} --seed-base {result['protocol']['seed_base']} \\",
        '  --output /tmp/pokerlab-iro-frozen-rerun', '',
        'PYTHONPATH=poker_lab python -m pokerlab.research.last_iterate \\',
        '  --audit poker_lab/research_results/iro_prm_2026_11', '```', '',
        'Wall-time retraining can change iteration counts and policies; the artifact records counts and '
        'source hashes. Frozen-policy reruns reproduce seeded outcomes. Evaluation uses local simulated '
        'hands only; no game platform, capture, GUI or online decision latency is measured.', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algorithms', nargs='+', choices=METHODS, default=list(METHODS))
    parser.add_argument('--seconds-per-context', type=float, default=1.)
    parser.add_argument('--pairs', type=int, default=2500)
    parser.add_argument('--seed-base', type=int, default=1661000000)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--blueprints', type=Path, help='Evaluate an existing experiment artifact without retraining')
    parser.add_argument('--audit', type=Path, help='Read-only verification of a saved experiment')
    args = parser.parse_args()
    if args.audit:
        print(json.dumps(audit(args.audit), indent=2))
        return
    if (not np.isfinite(args.seconds_per_context) or args.seconds_per_context <= 0
            or args.pairs < 2 or args.workers < 1 or len(set(args.algorithms)) != len(args.algorithms)):
        parser.error('Need a finite positive training budget, at least two deal pairs, positive workers and distinct methods')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Output must be empty; choose a new directory to retain prior evidence')
    model = json.loads(args.blueprints.read_text()) if args.blueprints else train_model(args.algorithms, args.seconds_per_context)
    args.output.mkdir(parents=True, exist_ok=True)
    model_path = args.output / 'blueprints.json'
    model_path.write_text(json.dumps(model, indent=2) + '\n')
    jobs = [(str(model_path.resolve()), c, start, min(250, args.pairs-start), args.seed_base)
            for c in model['candidates'] for start in range(0, args.pairs, 250)]
    rows = []
    modes = defaultdict(Counter)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for spec, (block, counts) in zip(jobs, pool.map(evaluate_block, jobs)):
            rows.extend(block)
            modes[spec[1]].update(counts)
            print(f'evaluated {len(rows):,} hands', flush=True)
    elapsed = time.perf_counter() - started
    rows.sort()
    raw = args.output / 'hands.csv.gz'
    with raw.open('wb') as binary:
        with gzip.GzipFile(filename='', mode='wb', fileobj=binary, mtime=0) as compressed:
            with io.TextIOWrapper(compressed, newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(('candidate', 'deal', 'seat', 'seed', 'hero_net_bb'))
                writer.writerows(rows)
    result = statistical_summary(rows, model, args.pairs, args.seed_base)
    root = Path(__file__).resolve().parents[3]
    source_paths = ['poker_lab/pokerlab/research/' + n for n in ('last_iterate.py', 'iro_prm.py', 'solver.py', 'policy.py')]
    source_paths += ['poker_lab/pokerlab/' + n for n in ('agent.py', 'engine.py', 'strategies.py')]
    base = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=root, capture_output=True, text=True, check=False)
    result.update(total_hands=len(rows), policy_modes={k: dict(v) for k, v in modes.items()},
        illegal_actions=0, chip_conservation_errors=0, evaluation_seconds=elapsed,
        protocol={'pairs_per_candidate': args.pairs, 'seat_repetitions': 2, 'seed_base': args.seed_base,
                  'seconds_per_context': model['training'][0]['budget_seconds'],
                  'frozen_policy_reuse': bool(args.blueprints), 'starting_stack_bb': 100, 'rake': 0,
                  'confidence_unit': 'One unseen shuffled deal averaged over both seats; common deals across candidates.',
                  'intervals': 'Marginal 95% Student t intervals, exploratory; no optional stopping.',
                  'multiplicity': 'Holm family: each policy vs S55 plus each paired latest-minus-average contrast.',
                  'inference': 'Frozen lookup plus shared 48-sample equity and S55 fallback; no live solving.'},
        sha256={'blueprints.json': digest(model_path), 'hands.csv.gz': digest(raw)},
        source_sha256={p: digest(root / p) for p in source_paths},
        source_base_commit=base.stdout.strip() if base.returncode == 0 else None,
        environment={'platform': platform.platform(), 'python': sys.version.split()[0],
                     'packages': {p: importlib.metadata.version(p) for p in ('numpy', 'scipy', 'pokerkit', 'eval7')}})
    (args.output / 'benchmark.json').write_text(json.dumps(result, indent=2) + '\n')
    (args.output / 'README.md').write_text(report(result, model))
    print(json.dumps(audit(args.output), indent=2))
    for row in result['matchups']:
        print(row, flush=True)


if __name__ == '__main__':
    main()
