"""Repeat only the two policies affected by v1.1 in the December heads-up study.

Combine their new rows with unchanged S55 and T09 controls from the archived
experiment. Reuse its pairing, seed validation and twelve-test Holm correction.
Run from the repository root. No training or checkpoint selection.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import io
import json
from pathlib import Path

from . import opponent_population_benchmark as study

REPLAYED = ('T05', 'T08')
PAIRS = 2000
RAW = 'river_replay.csv.gz'
SUMMARY = 'river_replay.json'


def report(rows, digest):
    if any(row[1] not in REPLAYED for row in rows):
        raise ValueError('Unexpected policy in the river replay')
    original = Path(__file__).resolve().parents[3] / study.OUTPUT / 'hands.csv.gz'
    old = study.read_rows(original)
    controls = [r for r in old if r[1] not in REPLAYED]
    combined = controls + rows
    # units() checks every field, seed, policy, seat, deal and chip bound.
    before, after = study.units(old, PAIRS), study.units(combined, PAIRS)
    changes = [dict(field=f, candidate=c, **study.interval(after[f, c] - before[f, c]))
               for f in study.FIELDS for c in REPLAYED]
    return dict(version='1.1', pairs_per_field=PAIRS, replayed_hands=len(rows),
                archived_control_hands=len(controls), original_sha256=study.digest(original),
                raw_sha256=digest, statistics=study.summarize(combined, PAIRS),
                paired_change_vs_archived=changes,
                scope='Same deals and frozen models. Change estimates are exploratory, '
                      'with marginal intervals. Only the original twelve contrasts use Holm.')


def audit(directory):
    data = json.loads((directory / SUMMARY).read_text())
    raw = directory / RAW
    study.compare_statistics(report(study.read_rows(raw), study.digest(raw)), data)
    return data['replayed_hands']


def save(directory, rows):
    if any((directory / name).exists() for name in (RAW, SUMMARY)):
        raise FileExistsError('Use a fresh replay directory')
    stream = io.StringIO(newline='')
    writer = csv.writer(stream)
    writer.writerow(['field', 'candidate', 'deal', 'seat', 'seed', 'net_chips'])
    writer.writerows(sorted(rows))
    directory.mkdir(parents=True, exist_ok=True)
    raw = directory / RAW
    raw.write_bytes(gzip.compress(stream.getvalue().encode(), mtime=0))
    (directory / SUMMARY).write_text(json.dumps(report(rows, study.digest(raw)), indent=2) + '\n')
    return audit(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    if args.audit:
        print('Verified replayed hands:', audit(args.output))
        return
    if any((args.output / name).exists() for name in (RAW, SUMMARY)):
        parser.error('Use a fresh replay directory')
    jobs = [(f, c, start, 100) for start in range(0, PAIRS, 100)
            for f in study.FIELDS for c in REPLAYED]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [r for part, _, _ in pool.map(study.block, jobs) for r in part]
    print('Verified replayed hands:', save(args.output, rows))


if __name__ == '__main__':
    main()
