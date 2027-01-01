import os
import tempfile
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
# Sessions and custom strategies go to a throwaway folder, never the user's own.
os.environ['POKERLAB_DATA_DIR'] = tempfile.mkdtemp(prefix='pokerlab-test-')
import unittest
from collections import Counter
from dataclasses import replace
from unittest.mock import patch

from PySide6.QtWidgets import QApplication
from desktop.labmodel import (LabTable, Coach, STRATEGIES, REGISTRY, DEPTHS, TABLE_SIZES, RANDOM, PRESETS, RANDOM_POOL, PREVIEWS,
                              autoplay, bet_presets, draft_matrix, grade, explain, hud_numbers, preview_data,
                              policy_share, reasons, refresh_custom, value_rows)
from desktop.model import validate

refresh_custom()


class LabModelTests(unittest.TestCase):
    def test_tables_conserve_chips_and_keep_opponent_cards_private(self):
        for players in TABLE_SIZES:
            for depth in DEPTHS if players in (2, 6) else (100,):
                table = LabTable(seed=depth + players, players=players, depth_bb=depth)
                coach = Coach(seed=1)
                reveals = 0
                for _ in range(25):
                    if not table.state.status:
                        table.new_hand()
                    while True:
                        view = table.view()
                        if not view['pending']:
                            break
                        self.assertEqual(view['shown'], {})
                        self.assertNotIn('holes', view)
                        result = coach.advise(view['observation'], 'S55')
                        table.act(result['action'], result['raise_to'] or 0)
                    view = table.view()
                    self.assertTrue(view['done'])
                    self.assertEqual(sum(table.state.stacks), sum(table.start))
                    self.assertAlmostEqual(sum(view['deltas']), 0)
                    for seat in view['shown']:
                        self.assertTrue(view['active'][seat])
                        self.assertNotEqual(seat, view['hero'])
                    reveals += bool(view['shown'])
                    if sum(view['active']) < 2:
                        self.assertEqual(view['shown'], {})
                self.assertIn(table.session()['hands'], (25, 26))   # a walk can end the opening hand
                self.assertAlmostEqual(table.session()['series'][-1], sum(table.results))

    def test_players_keep_their_seat_while_the_button_moves(self):
        table = LabTable(seed=2, opponents=['S03', 'S18', 'S23', 'S33', 'S55'])
        coach = Coach(seed=2)
        self.assertEqual(table.lineup, ('S03', 'S18', 'S23', 'S33', 'S55'))
        names, seen, carried = list(table.names), [], None
        for _ in range(12):
            if not table.state.status:
                table.new_hand()
            view = table.view()
            self.assertEqual(sorted(view['order']), list(range(6)))
            self.assertEqual(view['order'][0], view['hero'])
            for player, seat in enumerate(view['order']):
                self.assertEqual(view['names'][seat], names[player])
                self.assertEqual(view['strategies'][seat], None if player == 0 else table.lineup[player - 1])
            if carried is not None:
                self.assertEqual(table.start, [carried[table.player_at(s)] for s in range(6)])
            seen.append(view['positions'][view['hero']])
            autoplay(table, coach, 'S55', 1)
            carried = list(table.stacks)
            self.assertTrue(all(x >= 0 for x in carried))
            if min(carried) < table.bb:
                table.new_hand()
                self.assertTrue(any('rebuy' in note for note in table.view()['notes']))
                self.assertGreaterEqual(min(table.start), table.bb)
        self.assertEqual(set(seen), {'SB', 'BB', 'UTG', 'HJ', 'CO', 'BTN'})

    def test_random_and_chosen_opponents(self):
        a = LabTable(seed=1, opponents=[RANDOM] * 5)
        b = LabTable(seed=2, opponents=[RANDOM] * 5)
        self.assertTrue(set(a.lineup) <= set(RANDOM_POOL))
        self.assertNotEqual(a.lineup, b.lineup)
        self.assertEqual(LabTable(seed=1, opponents=[RANDOM] * 5).lineup, a.lineup)
        mixed = LabTable(seed=3, opponents=['T04', RANDOM, 'S55', RANDOM, 'R06'])
        self.assertEqual((mixed.lineup[0], mixed.lineup[2], mixed.lineup[4]), ('T04', 'S55', 'R06'))
        self.assertEqual(LabTable(seed=3, players=2, opponents=['T01']).lineup, ('T01',))
        for spec in PRESETS.values():
            self.assertEqual(len(spec), 5)
            LabTable(seed=4, opponents=spec)
        fixed = LabTable(seed=5, carry=False)
        autoplay(fixed, Coach(seed=5), 'S55', 8)
        fixed.new_hand() if not fixed.state.status else None
        self.assertEqual(set(fixed.start), {100 * fixed.bb})
        with self.assertRaises(ValueError):
            LabTable(opponents=['S55'])
        with self.assertRaises(ValueError):
            LabTable(opponents=['nope'] * 5)

    def test_deals_are_reproducible_and_hands_cannot_be_skipped(self):
        a, b = LabTable(seed=9), LabTable(seed=9)
        av,bv = a.view(),b.view()
        # The public session label is deliberately independent of the deck.
        # Strip only that label; every card/action/view field must still match.
        if av['observation'] is not None:
            self.assertNotEqual(av['observation'].pop('hand_id'),bv['observation'].pop('hand_id'))
        self.assertEqual(av,bv)
        if a.view()['pending']:
            with self.assertRaises(ValueError):
                a.new_hand()
        for players in (1, 7):
            with self.assertRaises(ValueError):
                LabTable(players=players)
        with self.assertRaises(ValueError):
            LabTable(depth_bb=33)

    def test_value_networks_say_what_each_action_is_worth(self):
        data = LabTable(seed=4).view()['observation']
        coach = Coach(seed=2)
        for sid in ('T10', 'T11'):
            result = coach.advise(data, sid)
            rows = value_rows(data, result)
            self.assertIn(result['title'], {r['title'] for r in rows if r['share']})
            self.assertEqual([r['value'] for r in rows], sorted((r['value'] for r in rows), reverse=True))
            self.assertIn('fold', {r['kind'] for r in rows})
            self.assertLessEqual(len(rows), 5)
            self.assertRegex(result['reasons'][0], r'^((Raising|Calling|Folding|Checking) (is worth .* more than \w+|looks .* '
                                                   r'better, (too close to matter here|but it keeps to the balanced mix until it '
                                                   r'knows the players))|A close decision, so it mixes|The balanced mix .* of the time)\.$')
            matrix = coach.matrix(data, sid)
            mine = next(c for row in matrix['cells'] for c in row if c['hand'] == explain(data)['hand'])
            for kind in ('raise', 'call', 'fold'):
                share = sum(d['probability'] for d in result['policy_details']['distribution'] if d['action'] == kind)
                self.assertAlmostEqual(mine[kind], share, places=5)
            self.assertTrue(all(' bb' in c['note'] for row in matrix['cells'] for c in row))
            self.assertTrue(all(abs(c['raise'] + c['call'] + c['fold'] - 1) < 1e-5 for row in matrix['cells'] for c in row))
        call = coach.advise(data, 'T10') | {'action': 'call'}
        call['policy_details'] = call['policy_details'] | {
            'distribution': [{'action': 'call', 'raise_to': None, 'probability': 1.}],
            'values': [{'action': a, 'raise_to': None, 'value': v, 'unit': 'prize'} for a, v in (('fold', 0.), ('call', -.004))]}
        self.assertEqual(reasons(explain(data), call)[0], 'Folding looks 0.40% better, too close to matter here.')
        call['policy_details']['close'] = False
        self.assertEqual(reasons(explain(data), call)[0],
                         'Folding looks 0.40% better, but it keeps to the balanced mix until it knows the players.')
        call['policy_details']['values'][1]['value'] = .021
        self.assertEqual(reasons(explain(data), call)[0], 'Calling is worth +2.1% more than folding.')
        self.assertEqual(value_rows(data, coach.advise(data, 'S55')), [])
        mixed = coach.advise(data, 'T12')
        self.assertAlmostEqual(sum(d['probability'] for d in mixed['policy_details']['distribution']), 1, places=5)
        self.assertRegex(mixed['reasons'][0], r'^(Always (folds|raises|calls|checks) here|With this hand it .* of the time)\.$')
        cells = [c for row in coach.matrix(data, 'T12')['cells'] for c in row]
        self.assertTrue(all(abs(c['raise'] + c['call'] + c['fold'] - 1) < 1e-5 for c in cells))
        self.assertTrue(any(.05 < c['raise'] < .95 for c in cells))

    def test_every_players_record_reaches_the_policies(self):
        table, coach = LabTable(seed=3), Coach(seed=3)
        autoplay(table, coach, 'S55', 12)
        while not table.view()['pending']:
            table.new_hand()
        data = table.view()['observation']
        self.assertEqual({len(r) for r in data['reads']}, {14})
        self.assertGreaterEqual(min(r[0] for r in data['reads']), 12)
        self.assertEqual(validate(data).reads, data['reads'])
        for bad in (data['reads'][:5], ((1,) * 13,) * 6, ((-1,) * 14,) * 6, ((.5,) * 14,) * 6):
            with self.assertRaises(ValueError):
                validate({**data, 'reads': bad})

    def test_every_selectable_policy_returns_legal_advice_and_a_full_matrix(self):
        table = LabTable(seed=4)
        data = table.view()['observation']
        self.assertEqual(data['board'], ())
        coach = Coach(seed=2)
        for sid in STRATEGIES:
            result = coach.advise(data, sid)
            self.assertIn(result['action'], ('fold', 'call', 'check', 'raise'))
            if result['action'] == 'raise':
                self.assertTrue(data['min_raise_to'] <= result['raise_to'] <= data['max_raise_to'])
            self.assertTrue(result['reasons'])
        for sid in ('S55', 'S03', 'T01', 'T02', 'T04', 'R06'):
            m = coach.matrix(data, sid)
            self.assertEqual((len(m['cells']), len(m['cells'][0])), (13, 13))
            self.assertAlmostEqual(m['raise'] + m['call'] + m['fold'], 1)
            self.assertEqual(m['cells'][0][0]['hand'], 'AA')
            self.assertEqual(m['cells'][0][1]['hand'], 'AKs')
            self.assertEqual(m['cells'][1][0]['hand'], 'AKo')
            self.assertGreaterEqual(m['cells'][0][0]['raise'] + m['cells'][0][0]['call'], .8)
            self.assertIs(coach.matrix(data, sid), m)
        self.assertEqual([r['id'] for r in coach.compare(data, ['S55', 'T04'])], ['S55', 'T04'])

    def test_matrix_is_preflop_only_and_presets_are_legal(self):
        table = LabTable(seed=11)
        coach = Coach(seed=3)
        seen_postflop = False
        for _ in range(80):
            if not table.state.status:
                table.new_hand()
            view = table.view()
            if not view['pending']:
                continue
            data = view['observation']
            for _, value in bet_presets(data):
                self.assertTrue(data['min_raise_to'] <= value <= data['max_raise_to'])
            if data['board']:
                seen_postflop = True
                self.assertIsNone(coach.matrix(data, 'S55'))
                facts = explain(data)
                self.assertTrue(0 <= facts['equity'] <= 1)
            table.act('call')
        self.assertTrue(seen_postflop)

    def test_grading(self):
        raise_ = {'action': 'raise', 'raise_to': 100}
        self.assertEqual(grade('raise', 110, raise_), 'match')
        self.assertEqual(grade('raise', 300, raise_), 'size')
        self.assertEqual(grade('call', 0, raise_), 'differs')
        self.assertEqual(grade('call', 0, {'action': 'check', 'raise_to': None}), 'match')
        self.assertEqual(grade('fold', 0, {'action': 'fold', 'raise_to': None}), 'match')

    def test_a_policy_that_mixes_accepts_every_action_it_takes(self):
        mix = [{'action': 'raise', 'raise_to': 50, 'probability': .6}, {'action': 'call', 'raise_to': None, 'probability': .35},
               {'action': 'fold', 'raise_to': None, 'probability': .05}]
        result = {'action': 'raise', 'raise_to': 50, 'policy_details': {'distribution': mix}}
        self.assertEqual([grade(*move, result) for move in (('raise', 55), ('raise', 200), ('call', 0), ('fold', 0))],
                         ['match', 'size', 'match', 'differs'])
        self.assertAlmostEqual(policy_share('check', 0, result), .35)
        self.assertEqual(policy_share('raise', 200, result), 0)

    def test_autoplay_is_fast_enough_for_the_watch_mode(self):
        table = LabTable(seed=5)
        seconds = autoplay(table, Coach(seed=5), 'S55', 60)
        self.assertGreaterEqual(table.session()['hands'], 60)
        self.assertLess(seconds, 20)

    def test_observations_carry_the_public_record(self):
        for fmt, payouts in (('cash', ()), ('sng', (.65, .35))):
            table = LabTable(seed=12, fmt=fmt)
            seen = 0
            for _ in range(30):
                if not table.state.status:
                    table.new_hand()
                view = table.view()
                if not view['pending']:
                    continue
                o = view['observation']
                self.assertEqual(len(o['stacks']), view['players'])
                self.assertEqual(len(o['bets']), view['players'])
                self.assertEqual(tuple(o['payouts']), payouts)
                for record in o['history']:
                    self.assertEqual(len(record), 9)
                    self.assertIn(record[2], ('fold', 'check', 'call', 'raise', 'allin'))
                seen += bool(o['history'])
                table.act('call')
            self.assertGreater(seen, 5)

    def test_sit_and_go_runs_to_a_finish_with_places(self):
        table = LabTable(seed=31, fmt='sng', speed='hyper', opponents=['S55', 'T06', 'S18', 'S33', 'S03'])
        self.assertEqual(table.view()['tournament']['entrants'], 6)
        total = 6 * table.structure.start
        autoplay(table, Coach(seed=31), 'S55', 400)
        self.assertTrue(table.over)
        self.assertEqual(sum(table.stacks), total)
        t = table.tournament()
        place = table.places[0]
        self.assertEqual(t['hero_place'], place)
        self.assertEqual(t['hero_prize'], (.65, .35)[place - 1] if place <= 2 else 0.)
        self.assertTrue(set(table.places.values()) <= set(range(1, 7)))
        if place == 1:
            self.assertEqual(len(table.places), 6)
        for player in table.places:
            if table.places[player] > 1:
                self.assertEqual(table.stacks[player], 0)
        with self.assertRaises(ValueError):
            table.new_hand()

    def test_hud_counts_follow_the_public_actions(self):
        table = LabTable(seed=14, opponents=['S03', 'S18', 'S23', 'S33', 'S55'])
        autoplay(table, Coach(seed=14), 'S55', 40)
        roster = table.view()['roster']
        self.assertIsNone(roster[0]['hud'])
        for row in roster[1:]:
            h = row['hud']
            self.assertGreaterEqual(h['hands'], 40)
            self.assertTrue(0 <= h['pfr'] <= h['vpip'] <= 100)
        h = hud_numbers(Counter(hands=10, vpip=4, pfr=2, post_aggr=3))
        self.assertEqual((h['vpip'], h['pfr'], h['three_bet'], h['aggression']), (40, 20, None, 3.))

    def test_showdowns_reveal_every_player_who_did_not_fold(self):
        table = LabTable(seed=17)
        showdowns = 0
        for _ in range(60):
            if not table.state.status:
                table.new_hand()
            while table.view()['pending']:
                table.act('call')
            view = table.view()
            folded = {r[0] for r in table.public if r[2] == 'fold'}
            live = table.contenders()
            self.assertEqual(live, [seat not in folded for seat in range(table.n)])
            if sum(live) >= 2:
                showdowns += 1
                self.assertEqual(set(view['shown']), {s for s in range(table.n) if live[s] and s != table.hero})
        self.assertGreater(showdowns, 5)
        self.assertTrue(any(table.hud[p]['wtsd'] for p in table.hud))

    def test_opponent_ranges_and_range_equity_appear_once_someone_acts(self):
        coach = Coach(seed=3)
        checked = narrowed = 0
        for seed in range(40):
            view = LabTable(seed=seed).view()
            if not view['pending']:
                continue
            data = view['observation']
            folded = {r[0] for r in data['history'] if r[2] == 'fold'}
            acted = {r[0] for r in data['history']} - folded - {data['seat']}
            self.assertEqual(explain(data)['range_equity'] is not None, bool(acted))
            for seat in acted:
                estimate = coach.opponent_range(data, seat)
                self.assertEqual((len(estimate['grid']), len(estimate['grid'][0])), (13, 13))
                self.assertTrue(0 < estimate['width'] <= 1)
                self.assertTrue(0 <= estimate['equity'] <= 1)
                self.assertGreaterEqual(estimate['actions'], 1)
                if any(r[0] == seat and r[2] in ('raise', 'allin') for r in data['history']):
                    self.assertLess(estimate['width'], .5)
                    narrowed += 1
            for seat in folded:
                self.assertIsNone(coach.opponent_range(data, seat))
            checked += 1
        self.assertGreater(checked, 10)
        self.assertGreater(narrowed, 3)

    def test_editor_previews_come_from_the_engine(self):
        for name in PREVIEWS:
            data = preview_data(name)
            self.assertEqual(data['board'], ())
            m = draft_matrix(data, REGISTRY['S55'])
            self.assertAlmostEqual(m['raise'] + m['call'] + m['fold'], 1)
        three_bet = preview_data('Cutoff facing a button 3-bet')
        self.assertEqual((three_bet['seat'], three_bet['to_call'], len(three_bet['history'])), (4, 100, 6))
        defend = preview_data('Big blind against a button open')
        self.assertEqual((defend['seat'], defend['to_call']), (1, 30))
        spot = preview_data('Cutoff opens (6-max, 100 bb)')
        tight = draft_matrix(spot, replace(REGISTRY['S55'], open_fraction=.08))
        loose = draft_matrix(spot, replace(REGISTRY['S55'], open_fraction=.45))
        self.assertLess(1 - tight['fold'], 1 - loose['fold'])


class LabWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        from desktop.lab import prepare
        prepare(cls.app)

    def setUp(self):
        from desktop.lab import LabWindow
        self.window = LabWindow(seed=21)
        self.window.show()
        self.app.processEvents()

    def tearDown(self):
        self.window.close()
        self.app.processEvents()

    def test_opens_with_a_live_decision_all_policies_and_a_range(self):
        w = self.window
        self.assertEqual(w.strategy.count(), len(STRATEGIES))
        self.assertEqual(w.sid(), 'T10')
        self.assertTrue(w.view['pending'])
        self.assertIsNotNone(w.advice)
        self.assertIsNotNone(w.grid.matrix)
        self.assertEqual(w.compare_box.count(), len(w.pinned))
        self.assertFalse(w.grab().isNull())

    def test_value_chart_replaces_the_facts_when_the_coach_values_its_actions(self):
        w = self.window
        self.assertTrue(w.values.isVisible())
        self.assertFalse(w.why.isVisible())
        self.assertIn(w.advice['title'], {r['title'] for r in w.values.rows if r['share']})
        w.set_mode('quiz')
        self.assertFalse(w.values.isVisible())
        share = {a: sum(r['probability'] for r in w.advice['policy_details']['values'] if r['action'] == a)
                 for a in ('fold', 'call', 'raise')}
        never = next(a for a in share if share[a] < .1 and a != w.advice['action'])
        w.play(never, w.view['observation']['min_raise_to'] if never == 'raise' else 0)
        self.assertIn('Different from T10', w.verdict.text())
        w.set_mode('coach')
        w.strategy.setCurrentIndex(w.strategy.findData('S55'))
        self.assertFalse(w.values.isVisible())
        self.assertTrue(w.why.isVisible())

    def test_mac_screen_button_opens_the_recording_view(self):
        with patch('subprocess.Popen') as launch:
            self.window.screen_button.click()
        self.assertEqual(launch.call_count, 1)
        self.assertEqual(launch.call_args.args[0][-1], '--screen')
        self.assertNotIn('shell', launch.call_args.kwargs)

    def test_playing_hands_updates_session_and_grades_decisions(self):
        w = self.window
        for _ in range(200):
            if w.table.session()['hands'] >= 6:
                break
            if w.view['done']:
                w.deal.click()
            elif w.view['pending']:
                w.follow.click()
        self.assertGreaterEqual(w.table.session()['hands'], 6)
        self.assertEqual(w.coach.agreement(), 1.)
        self.assertEqual(w.stat['hands'].text(), str(w.table.session()['hands']))
        self.assertTrue(w.verdict.isVisible())

    def test_quiz_hides_the_answer_until_the_player_acts(self):
        w = self.window
        w.set_mode('quiz')
        self.assertEqual(w.action.text(), 'Your move first')
        self.assertIsNone(w.grid.matrix)
        self.assertFalse(w.follow.isEnabled())
        graded = w.coach.graded
        w.call.click()
        self.assertEqual(w.coach.graded, graded + 1)
        self.assertIn(w.sid(), w.verdict.text())

    def test_watch_mode_plays_without_the_user(self):
        w = self.window
        w.set_mode('watch')
        self.assertFalse(w.call.isEnabled())
        for _ in range(60):
            w.watch_step()
        self.assertGreaterEqual(w.table.session()['hands'], 3)
        self.assertEqual(w.coach.graded, 0)
        w.set_mode('coach')
        self.assertFalse(w.timer.isActive())

    def test_table_options_and_policy_switch_rebuild_cleanly(self):
        w = self.window
        w.players.setCurrentIndex(w.players.findData(2))
        w.depth.setCurrentIndex(w.depth.findData(12))
        self.assertEqual((w.table.players, w.table.depth_bb), (2, 12))
        w.strategy.setCurrentIndex(w.strategy.findData('T01'))
        self.assertEqual(w.advice['strategy'], 'T01')
        w.pin_current()
        self.assertIn('T01', w.pinned)
        w.unpin('T01')
        self.assertNotIn('T01', w.pinned)
        w.four.setChecked(True)
        self.assertFalse(w.grab().isNull())

    def test_every_table_size_from_two_to_six(self):
        from desktop.lab import OpponentsDialog
        w = self.window
        self.assertEqual([w.players.itemData(k) for k in range(w.players.count())], [6, 5, 4, 3, 2])
        for n in (5, 4, 3, 2, 6):
            w.players.setCurrentIndex(w.players.findData(n))
            self.assertEqual((w.table.players, len(w.table.lineup)), (n, n - 1))
            self.assertTrue(self.play_until(lambda: w.view['pending'] and w.table.session()['hands'] >= 2))
            self.assertEqual(w.view['observation']['players'], n)
            self.assertIn(w.advice['action'], ('fold', 'check', 'call', 'raise'))
            self.assertFalse(w.grab().isNull())
            plates = [w.felt.plates[p] for p in range(n)]
            self.assertEqual(len(w.felt.plates), n)
            self.assertFalse(any(a.intersects(b) for k, a in enumerate(plates) for b in plates[k + 1:]))
            dialog = OpponentsDialog(w, w.opponents, True, True, n)
            self.assertEqual([c.isEnabled() for c in dialog.seats], [k < n - 1 for k in range(5)])
            dialog.close()
        w.format.setCurrentIndex(w.format.findData('sng'))
        w.players.setCurrentIndex(w.players.findData(5))
        self.assertEqual(w.table.tournament()['entrants'], 5)
        self.assertFalse(w.grab().isNull())

    def test_opponents_can_be_chosen_or_random_and_hidden(self):
        from desktop.lab import OpponentsDialog
        w = self.window
        dialog = OpponentsDialog(w, w.opponents, True, True)
        dialog.preset.setCurrentIndex(dialog.preset.findData('All random'))
        dialog.apply_preset()
        self.assertEqual(dialog.spec(), [RANDOM] * 5)
        dialog.seats[0].setCurrentIndex(dialog.seats[0].findData('T04'))
        w.set_opponents(dialog.spec(), reveal=False, carry=False)
        self.assertEqual(w.table.lineup[0], 'T04')
        self.assertEqual(len(w.table.lineup), 5)
        self.assertFalse(w.felt.reveal)
        self.assertFalse(w.table.carry)
        self.assertLessEqual(w.table.session()['hands'], 1)
        self.assertFalse(w.grab().isNull())
        w.players.setCurrentIndex(w.players.findData(2))
        self.assertEqual(w.table.lineup, ('T04',))
        dialog.close()

    def play_until(self, test, limit=300):
        w = self.window
        for _ in range(limit):
            if test():
                return True
            if w.view['done']:
                w.deal.click()
            elif w.view['pending']:
                w.follow.click()
        return test()

    def test_sit_and_go_mode_records_hands_and_the_final_place(self):
        w = self.window
        w.format.setCurrentIndex(w.format.findData('sng'))
        w.speed.setCurrentIndex(w.speed.findData('hyper'))
        self.assertEqual((w.table.format, w.table.speed), ('sng', 'hyper'))
        self.assertTrue(w.speed.isVisibleTo(w) and not w.depth.isVisibleTo(w))
        session = w.session
        self.assertTrue(self.play_until(lambda: w.table.session()['hands'] >= 3))
        stored = w.store.hands(session)
        self.assertGreaterEqual(len(stored), 2)
        self.assertTrue(all(h['level'] for h in stored))
        self.assertTrue(w.store.decisions(session))
        autoplay(w.table, w.coach, 'S55', 400)
        w.refresh()
        self.assertTrue(w.table.over)
        self.assertIn('Tournament over', w.status.text())
        self.assertTrue(w.deal.text().startswith('New tournament'))
        record = next(s for s in w.store.sessions() if s['id'] == session)
        self.assertEqual(record['place'], w.table.places[0])
        self.assertFalse(w.grab().isNull())
        w.next_hand()
        self.assertFalse(w.table.over)
        self.assertNotEqual(w.session, session)

    def test_clicking_a_player_shows_their_estimated_range(self):
        w = self.window

        def opponent_acted():
            o = w.view['observation']
            return bool(w.view['pending'] and {r[0] for r in o['history'] if r[2] != 'fold'} - {o['seat']})
        self.assertTrue(self.play_until(opponent_acted))
        o = w.view['observation']
        seat = sorted({r[0] for r in o['history'] if r[2] != 'fold'} - {o['seat']})[0]
        player = w.view['order'].index(seat)
        w.seat_clicked(player)
        self.assertEqual((w.focus, w.felt.focus), (player, player))
        self.assertIn('ESTIMATED RANGE', w.range_tag.text())
        self.assertIn('Keeps', w.range_note.text())
        self.assertIsNotNone(w.grid.heat)
        self.assertFalse(w.grab().isNull())
        w.seat_clicked(player)
        self.assertIsNone(w.focus)
        self.assertIn('YOUR PREFLOP RANGE', w.range_tag.text())

    def test_hud_and_view_menu_toggles(self):
        w = self.window
        self.assertTrue(self.play_until(lambda: w.table.session()['hands'] >= 4))
        self.assertTrue(w.hud_toggle.isChecked())
        w.hud_toggle.setChecked(False)
        self.assertFalse(w.felt.show_hud)
        w.reveal_toggle.setChecked(False)
        self.assertFalse(w.felt.reveal)
        w.hud_toggle.setChecked(True)
        self.assertTrue(w.felt.show_hud)
        self.assertFalse(w.grab().isNull())

    def test_strategy_editor_opens_tests_and_saves(self):
        from desktop.editor import StrategyEditor, editable_start
        from pokerlab.custom import delete_custom
        from pokerlab.library.tuned import TUNED
        self.assertEqual(editable_start('S18'), ('S18', {}))
        self.assertEqual(editable_start('T05'), ('S55', {'ranges': True}))
        self.assertEqual(editable_start('T07')[0], 'S55')
        self.assertEqual(editable_start('R03'), ('S55', {}))
        w = self.window
        dialog = StrategyEditor(w, 'T07', opponents=list(w.table.lineup), players=6)
        self.assertTrue(dialog.switches['ranges'].isChecked())
        self.assertAlmostEqual(dialog.from_slider('bet_pot'), TUNED['bet_pot'], places=2)
        self.assertAlmostEqual(dialog.from_slider('value_equity'), TUNED['value_equity'], places=2)
        dialog.update_preview()
        wide = 1 - dialog.grid.matrix['fold']
        dialog.sliders['open_fraction'].setValue(0)
        dialog.update_preview()
        self.assertLess(1 - dialog.grid.matrix['fold'], wide)
        dialog.quick_test(deals=2)
        self.assertTrue(dialog.worker.wait(120_000))
        for _ in range(20):
            self.app.processEvents()
        self.assertIn('bb/100', dialog.test_note.text())
        self.assertTrue(dialog.test_button.isEnabled())
        dialog.name.setText('Tight test')
        dialog.save(new=True)
        try:
            self.assertEqual(dialog.saved.id, 'U01')
            self.assertEqual(dialog.saved.label, 'Tight test')
            self.assertTrue(dialog.saved.ranges)
            self.assertIn('U01', refresh_custom())
        finally:
            delete_custom('U01')
            refresh_custom()
        self.assertNotIn('U01', REGISTRY)

    def test_illegal_clicks_are_ignored(self):
        w = self.window
        hands = w.table.hand_no
        w.next_hand()                      # hand still running
        self.assertEqual(w.table.hand_no, hands)
        if not w.view['observation']['to_call']:
            w.play('fold')
            self.assertTrue(w.view['pending'])


if __name__ == '__main__':
    unittest.main()
