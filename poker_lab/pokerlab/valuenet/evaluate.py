"""Checks on the value network that the paired library benchmark does not cover.

    python -m pokerlab.valuenet.evaluate          # library_results/value_network.json

- sessions: 300-hand sessions against randomly drawn line-ups, with and without
  the record of earlier hands, to see what the records are worth;
- tough table: the same policies against five copies of T12 and against one,
  and S55 against five copies of each;
- calibration: what T10 says its action is worth against what that action won,
  with T12 in the other seats and playing the rest of the hand;
- exploitability: what a network trained only against each policy wins from it
  heads-up, at full tables and in sit and gos, a lower bound (respond.py). Two
  networks are trained each time and the better one counts. T12 also meets a
  second kind, which learns from whole ranges. T10 plays T12's mix among
  strangers, so what T12 loses holds for it too. What it loses after leaving
  that mix is measured with the margins it reaches;
- opening ranges: how often T10 and T12 open from each seat, next to the
  published solver frequencies that T02 uses.

The hands are played in sim.c. tests/test_valuenet.py checks it against
PokerKit, the Python policies and the Python features.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import random

import numpy as np

from ..agent import Observation
from ..library.learned import preflop_choices, preflop_mix
from ..library.positional import open_frequency
from ..ranges import class_name
from ..strategies import selectable_strategies
from . import native
from .net import DEEP, MARGINS, network
from .respond import respond, respond_prizes, respond_whole
from .tour import PAY
from .train import opponents

OUT = Path(__file__).resolve().parents[2] / 'library_results' / 'value_network.json'
BLOCK = 50
REACHED = MARGINS[1], 2 * MARGINS[1]  # the margins of T10 once it knows everybody well, and after 25 hands with them


def players():
    """Native versions of the policies compared here, by id."""
    registry = {s.id: s for s in selectable_strategies()}
    net = {name: native.NativeNet(network(name).w, fold=name == 'balanced.npz')
           for name in ('weights.npz', 'exploiter.npz', 'balanced.npz')}
    return {'S55': native.policy(registry['S55']), 'T10': native.net_policy(net['weights.npz'], base=net['balanced.npz']),
            'T11': native.net_policy(net['exploiter.npz'], soft=True), 'T12': native.average_policy(net['balanced.npz'])}


def prize_players():
    """The same policies in sit and gos."""
    net = {name: native.NativeNet(network(name).w, fold=True)
           for name in ('tournament.npz', 'exploiter_prizes.npz', 'balanced_prizes.npz')}
    return {'S55': players()['S55'], 'T10': native.net_policy(net['tournament.npz'], base=net['balanced_prizes.npz']),
            'T11': native.net_policy(net['exploiter_prizes.npz'], soft=True),
            'T12': native.average_policy(net['balanced_prizes.npz'])}


def with_margin(margin):
    """T10 leaving T12's mix for gains of this size, whoever sits there. None: always the best action."""
    net, mix = native.NativeNet(network('weights.npz').w), native.NativeNet(network('balanced.npz').w, fold=True)
    return native.net_policy(net) if margin is None else native.net_policy(net, base=mix, margins=(margin, margin))


def exploiter(job):
    """What one network wins after training against one policy. Runs in a process of its own."""
    name, depth, seats, seed, rounds = job
    deals = 200_000 if seats == 2 else 60_000
    if depth == 'prizes':
        return job, respond_prizes(prize_players()[name], PAY, rounds, seed=seed, workers=1)
    if depth == 'whole':
        return job, respond_whole(players()[name], 100, seed=seed, workers=1, players=seats, deals=deals)
    policy = players()[name] if isinstance(name, str) else with_margin(name[0])
    return job, respond(policy, depth, rounds, seed=seed, workers=1, players=seats, deals=deals)


def exploitability(rounds, last=None, processes=2):
    """By policy, depth and table size, what the better of two exploiters wins at a table of copies of that policy.
    (margin,) stands for `with_margin`. In place of a depth 'prizes' stands for sit and gos and 'whole' for the trainees
    who learn from whole ranges at 100 big blinds. S55 and T11 are taken from `last`, earlier results, when given."""
    who = [(name, depth, 2) for name in ('T12', 'S55', 'T11') for depth in (100, 12)]
    who += [((margin,), 100, 2) for margin in (None, *REACHED)]
    who += [(name, 100, seats) for name in ('T12', 'S55') for seats in (6, 5)]
    who += [(name, 'prizes', 6) for name in ('T12', 'S55')] + [('T12', 'whole', seats) for seats in (2, 6)]
    os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')  # one core for each process
    best = {}
    if last:
        for name, depth, seats in [spot for spot in who if spot[0] in ('S55', 'T11')]:
            row = last['exploitability_sit_and_gos'][name] if depth == 'prizes' else \
                last['exploitability_heads_up'][name][f'{depth}bb'] if seats == 2 else \
                last['exploitability_full_tables_100bb'][str(seats)][name]
            best[name, depth, seats] = tuple(row.values())
        who = [spot for spot in who if spot not in best]
    with multiprocessing.get_context('spawn').Pool(processes) as pool:
        for (*spot, seed, _), result in pool.imap_unordered(
                exploiter, [(*spot, seed, rounds) for spot in who for seed in (1, 2)]):
            print('exploiter', seed, 'against', *spot, tuple(round(v, 1) for v in result), flush=True)
            best[tuple(spot)] = max(best.get(tuple(spot), result), result)
    unit = {spot: 'trainee_wins_percent_of_prizes' if spot[1] == 'prizes' else 'loses_at_least_bb_per_100' for spot in best}
    return {spot: {unit[spot]: round(won, 1), 'ci95': round(ci, 1)} for spot, (won, ci) in best.items()}


def interval(per_session):
    return round(float(1.96 * per_session.std(ddof=1) / len(per_session) ** .5), 1)


def play(hero, lineups, seed, reads=True, hands=300, depth=100, workers=2):
    """Big blinds per 100 hands for every hand of one session per line-up of opponents."""
    with ThreadPoolExecutor(workers) as threads:
        parts = threads.map(lambda k: native.sessions(hero, lineups[k::workers], len(lineups[0]) + 1, depth, hands, reads,
                                                      seed + k), range(workers))
        return np.concatenate(list(parts)) * 100


def sessions(lineups, seed):
    """Every policy plays the same deals against the same line-ups."""
    policy = players()
    out, base = {}, None
    for name, who, reads in (('S55', 'S55', False), ('T10 without records', 'T10', False), ('T10', 'T10', True),
                             ('T11', 'T11', True), ('T12', 'T12', True)):
        net = play(policy[who], lineups, seed, reads)
        per = net.mean(1)
        row = {'bb_per_100': round(float(per.mean()), 1), 'ci95': interval(per),
               'by_block_of_50': [round(float(net[:, k:k + BLOCK].mean()), 1) for k in range(0, net.shape[1], BLOCK)]}
        if name == 'T10 without records':
            base = per
        elif name == 'T10':
            row.update(paired_vs_no_records=round(float((per - base).mean()), 1), paired_ci95=interval(per - base))
        out[name] = row
        print(name, row, flush=True)
    return out


def table_sizes(pool, count, seed=36_000_001):
    """Sessions with records against random line-ups at the lab's other table sizes."""
    policy, rng, out = players(), random.Random(43), {}
    for seats in (5, 4, 3, 2):
        lineups = [rng.sample(pool, seats - 1) for _ in range(count)]
        out[seats] = {}
        for name in ('S55', 'T10', 'T12'):
            per = play(policy[name], lineups, seed).mean(1)
            out[seats][name] = {'bb_per_100': round(float(per.mean()), 1), 'ci95': interval(per)}
        print('players', seats, out[seats], flush=True)
    return out


def tournaments(pool, entrants=6, count=20_000, seed=35_000_001):
    """Share of the prize pool in turbo sit and gos against random line-ups. An even share is one over `entrants`."""
    policy, out = prize_players(), {}
    for name, who, reads in (('S55', 'S55', False), ('T10 without records', 'T10', False), ('T10', 'T10', True),
                             ('T11', 'T11', True), ('T12', 'T12', True)):
        share = native.sng_play(policy[who], pool, entrants, 'turbo', count, seed, PAY, use_reads=reads)[0]
        out[name] = {'prize_share': round(float(share.mean()), 3), 'ci95': round(float(1.96 * share.std() / count ** .5), 3)}
        print('sit and gos', entrants, name, out[name], flush=True)
    return out


def calibration(pieces=6, count=200_000, seed=33_000_001, workers=2):
    """Predicted and realized worth of T10's choices, in big blinds, at 100 bb with five T12 at the table."""
    policy, net = players(), network('weights.npz')
    field = native.array([policy['T12']])
    cfg = native.Config(max_session=1, max_warm=0, explore=0., hu_share=0., short_share=0., equal_share=1.,
                        tough_share=1., soft_share=0., keep_preflop=1., anonymous=1., fixed_players=6, fixed_depth=100)

    def piece(k):
        """The street, what T10's favourite says, what it won and whether it is not a fold, for each decision."""
        x, cls, mask, y, info = native.generate(policy['T10'], field, field, cfg, seed + k, count)
        q = np.concatenate([net.values(x[i:i + 50_000].astype(np.float32), cls[i:i + 50_000]) for i in range(0, len(x), 50_000)])
        legal = (mask[:, None] >> np.arange(native.NACT)) & 1
        legal[x[:, 27] > np.log1p(DEEP) / 3, 8] = 0  # T10 goes all-in only for a few times the pot
        best, rows = np.where(legal, q, -np.inf).argmax(1), np.arange(len(x))
        return info[:, 1], q[rows, best] * info[:, 0], y[rows, best] * info[:, 0], best > 0

    with ThreadPoolExecutor(workers) as threads:
        at, said, won, plays = (np.concatenate(column) for column in zip(*threads.map(piece, range(pieces))))
    out = {'decisions': len(at), 'by_street': [], 'by_predicted_value': []}
    for street, name in enumerate(('preflop', 'flop', 'turn', 'river')):
        k = at == street
        out['by_street'].append({'street': name, 'said': round(float(said[k].mean()), 2), 'won': round(float(won[k].mean()), 2)})
    for low, high in ((0, .5), (.5, 2), (2, 5), (5, 10), (10, 20), (20, 200)):
        k = plays & (said >= low) & (said < high)
        out['by_predicted_value'].append({'bb': [low, high], 'decisions': int(k.sum()), 'said': round(float(said[k].mean()), 2),
                                          'won': round(float(won[k].mean()), 2),
                                          'ci95': round(float(1.96 * won[k].std() / k.sum() ** .5), 2)})
    for row in out['by_street'] + out['by_predicted_value']:
        print(row, flush=True)
    return out


def opening_spot(seat, depth=100, bb=20):
    """The decision at a six-max seat when everyone in front of it has folded."""
    acted = (2, 3, 4, 5, 0, 1)[:(seat - 2) % 6]
    bets = (bb // 2, bb, 0, 0, 0, 0)
    stacks = tuple(depth * bb - b for b in bets)
    history = tuple((s, 0, 'fold', 0, bb - bets[s], 30, 0, stacks[s], 6 - k) for k, s in enumerate(acted))
    return Observation(('As', 'Kd'), (), seat, 6, 6 - len(acted), stacks[seat], bb, 30, bb - bets[seat], bets[seat],
                       2 * bb, depth * bb, seat / 5, 0, False, False, history=history, stacks=stacks, bets=bets)


def opening_range(sid, seat):
    """Shares of all hands that T10, T11 or T12 raises, limps and folds there."""
    o = opening_spot(seat)
    combos = np.array([6 if len(name) == 2 else 4 if name[2] == 's' else 12 for name in map(class_name, range(169))]) / 1326
    p = combos @ (preflop_mix(o) if sid == 'T12' else preflop_choices(o, sid == 'T11')[2])
    return {'raise': round(float(p[2:].sum()), 3), 'limp': round(float(p[1]), 3), 'fold': round(float(p[0]), 3)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sessions', type=int, default=1200)
    parser.add_argument('--rounds', type=int, default=16, help='training rounds of each exploiter')
    parser.add_argument('--keep', action='store_true', help='S55 and T11 have not changed: take how beatable they are '
                                                            'from the results already there')
    parser.add_argument('--out', default=str(OUT))
    args = parser.parse_args()
    last = json.loads(Path(args.out).read_text()) if args.keep else None
    native.strength_tables()
    rng = random.Random(41)
    pool = opponents(seed=9_001, count=400)  # other random styles than the training field
    result = {'schema_version': 1, 'hands_per_session': 300, 'sessions': args.sessions, 'depth_bb': 100, 'players': 6}
    result['sessions_random_lineups'] = sessions([rng.sample(pool, 5) for _ in range(args.sessions)], 31_000_001)
    for name, others in (('five', 5), ('one', 1)):
        result[f'sessions_{name}_T12'] = sessions([[players()['T12']] * others] * (args.sessions // 2), 32_000_001)
    policy, result['S55_against_five'] = players(), {}
    for name, rival in policy.items():  # everybody has a record of S55, and T10 and T11 use it
        won = play(policy['S55'], [[rival] * 5] * (args.sessions // 2), 34_000_001).mean(1)
        result['S55_against_five'][name] = {'bb_per_100': round(float(won.mean()), 1), 'ci95': interval(won)}
        print('S55 against five', name, result['S55_against_five'][name], flush=True)
    result['sessions_by_table_size'] = table_sizes(pool, args.sessions)
    result['sit_and_gos_random_lineups'] = tournaments(pool)
    result['sit_and_gos_by_entrants'] = {seats: tournaments(pool, seats) for seats in (5, 4, 3)}
    result['calibration_five_T12'] = calibration()
    lost = exploitability(args.rounds, last)
    result['exploitability_heads_up'] = {name: {f'{depth}bb': lost[name, depth, 2] for depth in (100, 12)}
                                         for name in ('S55', 'T11', 'T12')}
    result['exploitability_by_margin_100bb'] = {
        'none, always the best action': lost[(None,), 100, 2], **{str(m): lost[(m,), 100, 2] for m in REACHED},
        'no values, T12 and T10 among strangers': lost['T12', 100, 2]}
    result['exploitability_full_tables_100bb'] = {seats: {name: lost[name, 100, seats] for name in ('S55', 'T12')}
                                                  for seats in (6, 5)}
    result['exploitability_whole_ranges_100bb'] = {seats: {'T12': lost['T12', 'whole', seats]} for seats in (2, 6)}
    result['exploitability_sit_and_gos'] = {name: lost[name, 'prizes', 6] for name in ('S55', 'T12')}
    result['opening_ranges_100bb'] = {
        name: {**{sid: opening_range(sid, seat) for sid in ('T10', 'T11', 'T12')},
               'published_solver_raise': open_frequency(seat, 6) if seat else None}
        for name, seat in (('UTG', 2), ('HJ', 3), ('CO', 4), ('BTN', 5), ('SB', 0))}
    for row in result['opening_ranges_100bb'].items():
        print(*row)
    result['scope'] = ('Simulated chips against this repository\'s bots and against T12. '
                       'Exploitability figures are lower bounds. Nothing here is evidence about human or real-money play.')
    Path(args.out).write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
