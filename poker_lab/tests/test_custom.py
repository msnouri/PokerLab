import json
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from pokerlab.custom import delete_custom, from_dict, load_custom, next_id, save_custom
from pokerlab.strategies import selectable_strategies


class CustomStrategyTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.base = next(s for s in selectable_strategies() if s.id == 'S55')

    def test_save_load_overwrite_and_delete(self):
        self.assertEqual(next_id(self.dir), 'U01')
        saved = save_custom(replace(self.base, open_fraction=.31, ranges=True), 'Wider S55', self.dir)
        self.assertEqual((saved.id, saved.label, saved.family), ('U01', 'Wider S55', 'custom'))
        self.assertIn('S55', saved.source)
        loaded = load_custom(self.dir)
        self.assertEqual(loaded, [saved])
        again = save_custom(replace(saved, open_fraction=.2), 'Narrower', self.dir, ident='U01')
        self.assertEqual(load_custom(self.dir), [again])
        self.assertEqual(next_id(self.dir), 'U02')
        delete_custom('U01', self.dir)
        self.assertEqual(load_custom(self.dir), [])
        with self.assertRaises(ValueError):
            delete_custom('S55', self.dir)

    def test_bad_files_are_rejected_or_skipped(self):
        with self.assertRaises(ValueError):
            from_dict({'id': 'S01'})
        with self.assertRaises(ValueError):
            from_dict({'id': 'U02', 'open_fraction': 'wide'})
        with self.assertRaises(ValueError):
            from_dict({'id': 'U02', 'bogus': 1})
        with self.assertRaises(ValueError):
            from_dict({'id': 'U02', 'policy': 'IcmJamFold'})
        Path(self.dir, 'strategies').mkdir(exist_ok=True)
        (Path(self.dir) / 'U03.json').write_text('{not json')
        self.assertEqual(load_custom(self.dir), [])

    def test_the_json_bot_plays_a_custom_strategy(self):
        save_custom(replace(self.base, ranges=True), 'Bot test', Path(self.dir) / 'strategies')
        line = json.dumps({'hole': ['As', 'Ah'], 'board': [], 'seat': 2, 'players': 6, 'active': 6, 'stack': 2000,
                           'big_blind': 20, 'pot': 30, 'to_call': 20, 'bet': 0, 'min_raise_to': 40,
                           'max_raise_to': 2000, 'position': .4, 'street_raises': 0, 'preflop_raiser': False,
                           'checked_before': False, 'history': []})
        root = Path(__file__).resolve().parents[1]
        out = subprocess.run([sys.executable, '-m', 'pokerlab.bot', '--strategy', 'U01'], input=line + '\n',
                             capture_output=True, text=True, cwd=root, env={**os.environ, 'POKERLAB_DATA_DIR': self.dir},
                             timeout=120)
        self.assertEqual(json.loads(out.stdout)['action'], 'raise', out.stderr)


if __name__ == '__main__':
    unittest.main()
