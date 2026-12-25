import csv
import json
import os
import tempfile
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ['POKERLAB_DATA_DIR'] = tempfile.mkdtemp(prefix='pokerlab-test-')
import unittest
from pathlib import Path
from unittest.mock import patch

from PySide6.QtWidgets import QApplication, QMessageBox

from desktop.labmodel import Coach, LabTable, grade
from desktop.sessions import (Store, decision_loss, disagreements, estimated_cost, leak_table, pack_view, regrade,
                              summary, tendencies, unpack_view)


def row(**k):
    base = {'verdict': 'differs', 'action': 'fold', 'coach_action': 'call', 'range_equity': None, 'equity': .4,
            'pot_bb': 10., 'to_call_bb': 2., 'mode': 'coach', 'position': 'BTN', 'street': 0}
    return {**base, **k}


def record_session(store, seed=5, hands=12, fmt='cash'):
    """Play hands at a lab table, folding whenever the coach would continue, and store everything."""
    table = LabTable(seed=seed, fmt=fmt, speed='hyper')
    coach = Coach(seed=seed)
    session = store.start_session(fmt, 6, table.depth_bb, 'hyper' if fmt == 'sng' else None, 'S55', table.lineup, seed)
    for _ in range(hands):
        if table.over:
            break
        if not table.state.status:
            table.new_hand()
        while table.view()['pending']:
            view = table.view()
            o = view['observation']
            advice = coach.advise(o, 'S55')
            action = 'fold' if o['to_call'] and advice['action'] != 'fold' else advice['action']
            amount = advice['raise_to'] or 0 if action == 'raise' else 0
            store.add_decision(session, view['hand_no'], view, o, action, amount, advice,
                               grade(action, amount, advice), 'coach')
            table.act('call' if action == 'check' else action, amount)
        store.add_hand(session, table.view(), ['log line'])
    return session, table


class AnalysisTests(unittest.TestCase):
    def test_estimated_cost_is_pot_odds_on_one_street(self):
        self.assertAlmostEqual(estimated_cost(row()), .4 * 12 - 2)
        self.assertAlmostEqual(estimated_cost(row(range_equity=.1)), 0.)
        self.assertAlmostEqual(estimated_cost(row(action='call', coach_action='fold', equity=.1)), .8)
        self.assertIsNone(estimated_cost(row(coach_action='raise')))
        self.assertIsNone(estimated_cost(row(verdict='match')))

    def test_the_value_network_prices_every_kind_of_mistake(self):
        o = LabTable(seed=4).view()['observation']
        best = Coach(seed=1).advise(o, 'T10')
        self.assertAlmostEqual(decision_loss(o, best['action'], best['raise_to'] or 0), 0, places=6)
        self.assertGreater(decision_loss(o, 'raise', o['max_raise_to']), 1)
        self.assertIsNone(decision_loss({**o, 'stacks': (), 'bets': ()}, 'fold'))
        self.assertEqual(estimated_cost(row(coach_action='raise', loss=1.234)), 1.23)
        self.assertAlmostEqual(estimated_cost(row(loss=None)), .4 * 12 - 2)

    def test_tables_count_only_the_players_own_decisions(self):
        rows = [row(), row(verdict='match', action='call'), row(street=1, verdict='size', action='raise',
                                                                  coach_action='raise'),
                row(mode='watch'), row(position='BB', action='call', coach_action='fold', equity=.2)]
        leaks = leak_table(rows)
        self.assertEqual(leaks['BTN'][0], (1, 2))
        self.assertEqual(leaks['BTN'][1], (1, 1))
        self.assertEqual(leaks['BB'][0], (0, 1))
        self.assertEqual(tendencies(rows)[('fold', 'call')], 1)
        listed = disagreements(rows)
        self.assertEqual([d['position'] for d in listed], ['BTN', 'BB'])
        self.assertGreaterEqual(listed[0]['cost'], listed[1]['cost'])
        s = summary([], [{'net_bb': 3.}, {'net_bb': -1.}], rows)
        self.assertEqual((s['hands'], s['decisions'], s['agreement']), (2, 4, .5))
        self.assertAlmostEqual(s['bb_per_100'], 100.)


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.store = Store(Path(self.dir) / 'sessions.sqlite3')

    def tearDown(self):
        self.store.close()

    def test_files_from_before_the_value_network_are_graded_on_opening(self):
        record_session(self.store, hands=4)
        before = [d['loss'] for d in self.store.decisions()]
        self.assertTrue(all(v is not None and v >= 0 for v in before))
        self.store.db.execute('ALTER TABLE decisions DROP COLUMN loss')
        self.store.db.commit()
        self.store.close()
        self.store = Store(Path(self.dir) / 'sessions.sqlite3')
        self.assertEqual([d['loss'] for d in self.store.decisions()], before)

    def test_sessions_hands_and_decisions_round_trip(self):
        session, table = record_session(self.store)
        decisions = self.store.decisions(session)
        hands = self.store.hands(session)
        self.assertEqual(len(hands), table.session()['hands'])
        self.assertTrue(decisions)
        self.assertTrue(any(d['verdict'] == 'differs' for d in decisions))
        stored = self.store.sessions()[0]
        self.assertEqual(stored['hands'], len(hands))
        self.assertAlmostEqual(stored['net_bb'], table.session()['net_bb'])
        view = unpack_view(decisions[0]['view'])
        self.assertEqual(view['hand_no'], decisions[0]['hand_no'])
        self.assertIsInstance(view['hole'], tuple)
        self.assertEqual(unpack_view(pack_view(view)), view)
        self.assertEqual(json.loads(decisions[0]['observation'])['seat'], view['hero'])

    def test_legacy_river_regrade_and_export_preserve_original(self):
        from dataclasses import asdict
        from pokerlab.agent import Observation
        from pokerlab.ranges import hero_equity
        o = Observation(('As', '4s'), ('9d', 'Ad', 'Kd', 'Th', 'Qc'), 0, 2, 2, 1884, 20,
                        382, 150, 0, 300, 1884, 0., 1, False, True,
                        history=((1, 3, 'raise', 150, 0, 232, 0, 1884, 2),))
        old = row(street=3, observation=json.dumps(asdict(o)), range_equity=.99, amount=0)
        expected = hero_equity(o)
        self.assertNotAlmostEqual(expected, old['range_equity'])
        self.assertAlmostEqual(regrade([old], 'T05')[0]['range_equity'], expected)
        path = Path(self.dir) / 'river.csv'
        with patch.object(self.store, 'decisions', return_value=[old]):
            self.store.export_csv(path)
        with path.open() as stream:
            saved = next(csv.DictReader(stream))
        self.assertAlmostEqual(float(saved['range_equity']), expected)
        self.assertEqual(float(saved['recorded_range_equity']), .99)
        self.assertEqual(old['range_equity'], .99)

    def test_regrading_export_and_delete(self):
        session, _ = record_session(self.store)
        decisions = self.store.decisions(session)
        same = regrade(decisions, 'S55')
        self.assertEqual(len(same), len(decisions))
        self.assertTrue(all(d['coach'] == 'S55' for d in same))
        other = regrade(decisions, 'S03')
        self.assertTrue(all(d['coach'] == 'S03' for d in other))
        path = Path(self.dir) / 'out.csv'
        self.assertEqual(self.store.export_csv(path, session), len(decisions))
        with path.open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), len(decisions))
        self.assertIn('estimated_cost_bb', rows[0])
        self.store.delete(session)
        self.assertEqual((self.store.sessions(), self.store.decisions(), self.store.hands()), ([], [], []))

    def test_tournament_sessions_keep_their_place(self):
        session, table = record_session(self.store, seed=8, hands=400, fmt='sng')
        place = table.places.get(0)
        self.store.finish(session, place, (.65, .35)[place - 1] if place and place <= 2 else 0.)
        s = summary(self.store.sessions(), self.store.hands(), self.store.decisions())
        self.assertEqual(s['tournaments'], 1 if place else 0)


class ReviewWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        from desktop.lab import prepare
        prepare(cls.app)

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.store = Store(Path(self.dir) / 'sessions.sqlite3')
        self.session, _ = record_session(self.store, seed=6, hands=15)

    def tearDown(self):
        self.store.close()

    def test_review_lists_leaks_and_replays_disagreements(self):
        from desktop.review import ReviewWindow
        window = ReviewWindow(self.store, current=self.session, coach='S55')
        window.show()
        self.app.processEvents()
        self.assertEqual(window.selected(), self.session)
        self.assertEqual(window.tile['decisions'].text(), str(len(self.store.decisions(self.session))))
        self.assertGreater(window.table.rowCount(), 0)
        self.assertTrue(window.replay_title.text().startswith('You: '))
        self.assertIsNotNone(window.felt.view)
        window.policy.setCurrentIndex(window.policy.findData('S03'))
        self.assertTrue(all(d['coach'] == 'S03' for d in window.decisions))
        first = window.rows[0] if window.rows else None
        if first:
            window.set_filter((first['position'], first['street']))
            self.assertTrue(all(r['position'] == first['position'] for r in window.rows))
            window.set_filter((first['position'], first['street']))
            self.assertIsNone(window.filter)
        target = str(Path(self.dir) / 'review.csv')
        with patch('desktop.review.QFileDialog.getSaveFileName', return_value=(target, '')):
            window.export()
        self.assertTrue(Path(target).exists())
        self.assertFalse(window.grab().isNull())
        with patch('desktop.review.QMessageBox.question', return_value=QMessageBox.StandardButton.Yes):
            window.delete()
        self.assertEqual(self.store.sessions(), [])
        self.assertEqual(window.replay_title.text(), 'Nothing saved yet')
        window.close()


if __name__ == '__main__':
    unittest.main()
