"""Offline duplicate-deal cash benchmark. Each deal, averaged over seats, is one observation.

    python -m pokerlab.library.benchmark --deals 4000 --workers 8 --output /tmp/cash
    python -m pokerlab.library.benchmark --output /tmp/cash --audit

A partial run can extend an existing v1.1 run with --candidates T05,T07
only if the per-seat S55 results and the experiment design agree exactly.
"""
import argparse
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.stats import t

from ..engine import play_hand
from ..strategies import baseline_strategies, selectable_strategies

OUT = Path(__file__).resolve().parents[2] / 'library_results' / 'v1.1'
BB = 20
FORMATS = {
    'six_max_100bb': dict(players=6, depth=100, field='mixed'),
    'six_max_15bb': dict(players=6, depth=15, field='mixed'),
    'heads_up_100bb_vs_S55': dict(players=2, depth=100, field='S55'),
    'heads_up_12bb_vs_S55': dict(players=2, depth=12, field='S55'),
}
CANDIDATES = ('S55', 'T01', 'T02', 'T03', 'T04', 'T05', 'T07', 'T10', 'T11', 'T12')


def chunk(args):
    name, candidate, deals, offset = args
    spec = FORMATS[name]
    registry = {s.id: s for s in selectable_strategies()}
    hero, n = registry[candidate], spec['players']
    opponents = [registry['S55']] if spec['field'] == 'S55' else baseline_strategies(spec['field'])[:n-1]
    nets = []
    for d in range(offset, offset + deals):
        for seat in range(n):
            table = opponents[:seat] + [hero] + opponents[seat:]
            result = play_hand(table, [spec['depth'] * BB] * n, BB, seed=9_000_000 + d * 7 + len(name))
            nets.append(result['net'][seat] / BB)
    return name, candidate, offset, nets


def summarize(nets, base=None):
    """Inputs are deal-by-seat matrices in BB. Intervals are marginal half-widths."""
    values = np.asarray(nets, dtype=float)
    if values.ndim != 2 or min(values.shape) < 2 or not np.isfinite(values).all():
        raise ValueError('Expected at least two complete deals with all seats')
    n = len(values)
    critical = t.ppf(.975, n - 1)

    def interval(matrix):
        deals = matrix.mean(axis=1) * 100
        half = critical * deals.std(ddof=1) / np.sqrt(n)
        return round(float(deals.mean()), 2), round(float(half), 2)

    mean, half = interval(values)
    row = dict(hands=values.size, deals=n, bb_per_100=mean, ci95=half)
    if base is not None:
        reference = np.asarray(base, dtype=float)
        if reference.shape != values.shape or not np.isfinite(reference).all():
            raise ValueError('Need the same deals and seats for both policies')
        diff, paired = interval(values - reference)
        row.update(paired_vs_S55_bb_per_100=diff, paired_ci95=paired)
    return row


def report(chips, deals, candidates, digest):
    expected = {f'{name}_{c}' for name in FORMATS for c in candidates}
    if (set(chips) != expected or 'S55' not in candidates or deals < 2
            or len(set(candidates)) != len(candidates) or not set(candidates) <= set(CANDIDATES)):
        raise ValueError('Incomplete cash benchmark')
    results = {}
    for name, spec in FORMATS.items():
        results[name] = {}
        base = chips[f'{name}_S55'] / BB
        for c in candidates:
            raw = chips[f'{name}_{c}']
            if (raw.shape != (deals, spec['players']) or raw.dtype.kind != 'i'
                    or raw.min() < -BB * spec['depth']
                    or raw.max() > BB * spec['depth'] * (spec['players'] - 1)):
                raise ValueError('Invalid deal-by-seat chip matrix')
            results[name][c] = summarize(raw / BB, None if c == 'S55' else base)
    return dict(schema_version=2, version='1.1', deals_per_format=deals, big_blind=BB,
                formats=FORMATS, candidates=list(candidates), raw_sha256=digest,
                seed='9000000 + 7 * zero_based_deal + len(format_name)',
                interval='Two-sided Student t, 95% marginal half-width, df = deals - 1. '
                         'Average all seats within deal. Pair by deal and seat before averaging.',
                scope='Reset stacks, no rake. Internal opponents only. Historical seed replay.',
                results=results)


def audit(directory=OUT):
    directory = Path(directory)
    data = json.loads((directory / 'benchmark.json').read_text())
    if data.get('schema_version') != 2:
        raise ValueError('Historical hand-level results cannot be merged or audited as deal-level data')
    raw = directory / 'chips.npz'
    with np.load(raw, allow_pickle=False) as arrays:
        chips = dict(arrays)
    expected = report(chips, data['deals_per_format'], data['candidates'],
                      hashlib.sha256(raw.read_bytes()).hexdigest())
    if data != expected:
        raise ValueError('Raw chips or reported cash statistics changed')
    return chips


def save(directory, chips, deals):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    candidates = [c for c in CANDIDATES if f'six_max_100bb_{c}' in chips]
    data = report(chips, deals, candidates, '')
    raw = directory / 'chips.npz'
    np.savez_compressed(raw, **chips)
    data['raw_sha256'] = hashlib.sha256(raw.read_bytes()).hexdigest()
    (directory / 'benchmark.json').write_text(json.dumps(data, indent=2) + '\n')
    audit(directory)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deals', type=int, default=4000)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--candidates', help='Comma-separated library benchmark IDs')
    parser.add_argument('--output', type=Path, help='Defaults to cash-replay, or the v1.1 archive for --audit')
    parser.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    args.output = args.output or (OUT if args.audit else Path('cash-replay'))
    if args.audit:
        print('Verified seat results:', sum(a.size for a in audit(args.output).values()))
        return
    chosen = CANDIDATES
    if args.candidates:
        chosen = tuple(dict.fromkeys(['S55'] + args.candidates.split(',')))
    if args.deals < 2 or args.workers < 1 or not set(chosen) <= set(CANDIDATES):
        parser.error('Need at least two deals, a positive worker count and known benchmark IDs')
    previous = {}
    if (args.output / 'benchmark.json').exists() or (args.output / 'chips.npz').exists():
        if not args.candidates or args.output.resolve() == OUT.resolve():
            parser.error('Use a fresh output directory to preserve retained evidence')
        previous = audit(args.output)
        if any(len(a) != args.deals for a in previous.values()):
            parser.error('Deal count must match the existing benchmark')
    size = 100
    jobs = [(f, c, min(size, args.deals-o), o) for o in range(0, args.deals, size)
            for f in FORMATS for c in chosen]
    chips = {f'{f}_{c}': np.empty((args.deals, spec['players']), dtype=np.int32)
             for f, spec in FORMATS.items() for c in chosen}
    with Pool(args.workers) as pool:
        for name, candidate, offset, nets in pool.imap_unordered(chunk, jobs):
            block = np.asarray(nets).reshape(-1, FORMATS[name]['players'])
            chips[f'{name}_{candidate}'][offset:offset+len(block)] = np.rint(block * BB)
    if previous and any(not np.array_equal(previous[f'{f}_S55'], chips[f'{f}_S55']) for f in FORMATS):
        parser.error('S55 did not reproduce every recorded seat. Use a fresh output directory.')
    data = save(args.output, {**previous, **chips}, args.deals)
    print(json.dumps(data['results'], indent=2))


if __name__ == '__main__':
    main()
