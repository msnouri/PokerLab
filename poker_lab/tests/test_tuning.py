import json
import random
import unittest
from dataclasses import replace
from pathlib import Path

from pokerlab.strategies import selectable_strategies
from pokerlab.tuning import SPACE, editable, evaluate, field_strategies, mutate, params, summary, tune


class TuningTests(unittest.TestCase):
    def setUp(self):
        self.registry = {s.id: s for s in selectable_strategies()}

    def test_mutations_stay_inside_the_search_space(self):
        rng = random.Random(1)
        base = self.registry['S55']
        for k in range(50):
            child = mutate(base, rng, .5, f'c{k}')
            for name, (lo, hi) in SPACE.items():
                self.assertTrue(lo <= getattr(child, name) <= hi, name)
            self.assertEqual((child.ranges, child.polar, child.adapt), (base.ranges, base.polar, base.adapt))
        self.assertTrue(editable(base))
        self.assertFalse(editable(self.registry['T05']))
        self.assertFalse(editable(self.registry['R01']))

    def test_paired_evaluation_is_deterministic(self):
        field = field_strategies('mixed', 6)
        a = evaluate([self.registry['S55'], self.registry['S18']], field, 6, 100, [1, 2, 3])
        b = evaluate([self.registry['S55'], self.registry['S18']], field, 6, 100, [1, 2, 3])
        self.assertEqual(a.shape, (2, 3))
        self.assertEqual(a.tolist(), b.tolist())
        same = evaluate([self.registry['S55'], replace(self.registry['S55'], id='copy')], field, 6, 100, [4, 5])
        self.assertEqual(summary(same[1] - same[0])['bb_per_100'], 0.)

    def test_a_tiny_search_returns_a_checked_candidate(self):
        progress = []
        result = tune(self.registry['S55'], 'mixed', 2, 50, ((3, 3), (2, 3)), holdout=3,
                      progress=lambda f, text: progress.append(f))
        self.assertEqual(set(result['params']), set(SPACE))
        self.assertEqual(result['holdout']['deals'], 3)
        self.assertEqual([r['candidates'] for r in result['history']], [3, 2])
        self.assertAlmostEqual(progress[-1], 1.)
        with self.assertRaises(ValueError):
            tune(self.registry['T05'], schedule=((2, 2),), holdout=2)
        with self.assertRaises(InterruptedError):
            tune(self.registry['S55'], 'mixed', 2, 50, ((3, 3),), holdout=2, stop=lambda: True)

    def test_the_tuned_library_policy_matches_its_recorded_search(self):
        from pokerlab.library.tuned import TUNED
        record = json.loads((Path(__file__).resolve().parents[1] / 'tuning_results' /
                             'S55r_mixed_6max_100bb.json').read_text())
        self.assertEqual(TUNED, record['params'])
        self.assertTrue(record['ranges'])
        held = record['holdout']
        self.assertGreater(held['bb_per_100'] - held['ci95'], 0)
        for name, value in TUNED.items():
            lo, hi = SPACE[name]
            self.assertTrue(lo <= value <= hi, name)


if __name__ == '__main__':
    unittest.main()
