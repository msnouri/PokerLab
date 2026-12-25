import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from pokerlab.library.benchmark import FORMATS, audit, save, summarize


class DealStatisticsTests(unittest.TestCase):
    def test_seats_cancel_within_deal(self):
        row = summarize([[3, -3], [-10, 10], [2, -2]])
        self.assertEqual((row['hands'], row['deals']), (6, 3))
        self.assertEqual((row['bb_per_100'], row['ci95']), (0., 0.))

    def test_paired_t_interval_uses_deals_and_is_invariant_to_seat_copies(self):
        # Paired deal means are 0, 1 and 2 BB. t(.975, 2) = 4.30265.
        a = np.array([[5, -3], [2, 4], [5, 1]])
        b = np.array([[1, 1], [1, 3], [0, 2]])
        row = summarize(a, b)
        self.assertEqual(row['paired_vs_S55_bb_per_100'], 100.)
        self.assertAlmostEqual(row['paired_ci95'], 248.41, places=2)
        repeated = summarize(np.tile(a, 3), np.tile(b, 3))
        self.assertEqual(row['paired_ci95'], repeated['paired_ci95'])
        self.assertEqual(summarize(a, a)['paired_ci95'], 0.)

    def test_reject_unpaired_or_incomplete_results(self):
        for a, b in (([2, 3], None), ([[1, 2]], None), ([[1, 2], [3, 4]], [[2, 3]]),
                     ([[1, 2], [np.nan, 3]], None)):
            with self.assertRaises(ValueError):
                summarize(a, b)

    def test_audit_rejects_legacy_data_and_changed_results(self):
        with tempfile.TemporaryDirectory() as out:
            chips = {f'{name}_S55': np.zeros((3, spec['players']), dtype=int)
                     for name, spec in FORMATS.items()}
            data = save(out, chips, 3)
            self.assertEqual(set(audit(out)), set(chips))
            data['results']['six_max_100bb']['S55']['ci95'] = 99.
            for invalid in (data, {'schema_version': 1}):
                (Path(out) / 'benchmark.json').write_text(json.dumps(invalid))
                with self.assertRaises(ValueError):
                    audit(out)
