"""Sit and go comparison: the same tournaments with different hero policies.

Each tournament number fixes the seating and every deal, and the hero is the
only player whose policy changes, so differences between candidates come from
the hero's decisions (once a decision differs, later deals play out
differently, so the pairing is partial). The result is the hero's share of
the prize pool: 1/6 is break-even in a six-player sit and go.

    python -m pokerlab.library.sng_benchmark --tournaments 2000 --workers 2
    python -m pokerlab.library.sng_benchmark --tournaments 2000 --candidates T10

With --candidates, only those policies and S55 are played and merged into the
existing results, after checking that S55 reproduces its recorded numbers.
"""
import argparse
import json
import math
from multiprocessing import Pool
from pathlib import Path

from ..strategies import baseline_strategies, selectable_strategies
from ..tournament import Structure, run_sng

OUT = Path(__file__).resolve().parents[2] / 'library_results' / 'sng_benchmark.json'
CANDIDATES = ('S55', 'T01', 'T05', 'T06', 'T10', 'T11', 'T12')
SEED = 12_000_000


def chunk(args):
    candidate, start, count, speed = args
    registry = {s.id: s for s in selectable_strategies()}
    lineup = [registry[candidate]] + baseline_strategies('mixed')[:5]
    structure = Structure(6, speed)
    return candidate, start, [run_sng(lineup, SEED + k, structure) for k in range(start, start + count)]


def stats(values):
    n = len(values)
    mean = sum(values) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in values) / (n - 1))
    return mean, 1.96 * sd / math.sqrt(n)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tournaments', type=int, default=2000)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--speed', default='turbo')
    parser.add_argument('--candidates', default=None, help='Comma-separated ids to add to existing results')
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    if args.tournaments < 2 or args.workers < 1:
        parser.error('Need at least two tournaments and one worker')
    chosen = CANDIDATES if not args.candidates else tuple(dict.fromkeys(['S55'] + args.candidates.split(',')))
    size = 100
    jobs = [(c, s, min(size, args.tournaments - s), args.speed) for c in chosen
            for s in range(0, args.tournaments, size)]
    rows = {c: {} for c in chosen}
    with Pool(args.workers) as pool:
        for candidate, start, results in pool.imap_unordered(chunk, jobs):
            rows[candidate][start] = results
    flat = {c: [r for s in sorted(rows[c]) for r in rows[c][s]] for c in chosen}
    base = [r['share'] for r in flat['S55']]
    out = {}
    for c in chosen:
        shares = [r['share'] for r in flat[c]]
        mean, ci = stats(shares)
        row = {'tournaments': len(shares), 'prize_share': round(mean, 4), 'ci95': round(ci, 4),
               'in_the_money': round(sum(r['place'] is not None and r['place'] <= 2 for r in flat[c]) / len(shares), 4),
               'wins': round(sum(r['place'] == 1 for r in flat[c]) / len(shares), 4),
               'average_hands': round(sum(r['hands'] for r in flat[c]) / len(shares), 1),
               'capped': sum(r['capped'] for r in flat[c])}
        if c != 'S55':
            d, dci = stats([a - b for a, b in zip(shares, base)])
            row.update(paired_vs_S55=round(d, 4), paired_ci95=round(dci, 4))
        out[c] = row
        print(c, row, flush=True)
    if args.candidates and args.output.exists():
        previous = json.loads(args.output.read_text())['results']
        if previous['S55'] != out['S55']:
            raise SystemExit('S55 did not reproduce its recorded result; rerun every candidate.')
        out = {**previous, **out}
    out = {c: out[c] for c in CANDIDATES if c in out}
    s = Structure(6, args.speed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        'schema_version': 1, 'tournaments': args.tournaments, 'seed': SEED,
        'structure': {'players': 6, 'speed': args.speed, 'hands_per_level': s.hands_per_level,
                      'starting_chips': s.start, 'payouts': s.payouts},
        'field': 'baseline_strategies("mixed")[:5]',
        'scope': 'Simulated sit and gos against in-repo heuristics; not evidence about human or real-money play.',
        'results': out}, indent=2) + '\n')


if __name__ == '__main__':
    main()
