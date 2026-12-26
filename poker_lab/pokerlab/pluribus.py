"""A test from outside this lab: what Pluribus and professional players did.

    python -m pokerlab.pluribus                     # T10, T12 and S55 on all 10,000 hands
    python -m pokerlab.pluribus T07 --hands 2000

In 2019 the program Pluribus played 10,000 hands of six-player no-limit hold'em
against professionals, five of them at a time and 100 big blinds deep. Its
authors published every card and every action (Brown and Sandholm, "Superhuman
AI for multiplayer poker", Science 365, 2019). At each of the 91,356 decisions
this module asks a policy what it would do with the same cards after the same
actions, and compares that with what the player did.

No policy here was trained or tuned on these hands, and none should be, or the
test is worth nothing.

Agreement does not measure strength. Good players mix their actions, and two of
them often differ. But where a policy folds, calls or raises far more often
than all of these players did with the same cards, it has a habit worth looking
into. That is how T10's was found: it raised or folded where they just called.

`pluribus_hands.npz` holds the hands. They come from the PHH dataset
(https://github.com/uoftcprg/phh-dataset, MIT licence, see
THIRD_PARTY_NOTICES.txt).
"""
import argparse
import ast
from collections import Counter, namedtuple
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import random

import numpy as np

from .agent import CARD_TEXT, Agent, Observation

ASSET = Path(__file__).with_name('pluribus_hands.npz')
STREETS = ('preflop', 'flop', 'turn', 'river')
ACTIONS = ('fold', 'call', 'raise')
SEATS = ('SB', 'BB', 'UTG', 'HJ', 'CO', 'BTN')
STACK, BLIND, NONE = 10_000, 100, 255

Decision = namedtuple('Decision', 'observation player action amount')


def build(folder, out=ASSET):
    """Pack the .phh files of the dataset's `data/pluribus` folder into one small file."""
    names, seats, cards, starts, kinds, amounts = [], [], [], [0], [], []
    paths = sorted(Path(folder).rglob('*.phh'), key=lambda p: (int(p.parent.name.rstrip('b')), p.parent.name, int(p.stem)))
    for path in paths:
        row = dict(line.split(' = ', 1) for line in path.read_text().splitlines() if ' = ' in line)
        hand = {k: ast.literal_eval(row[k]) for k in ('actions', 'players', 'starting_stacks', 'blinds_or_straddles')}
        if hand['starting_stacks'] != [STACK] * 6 or hand['blinds_or_straddles'][:2] != [50, 100]:
            raise ValueError(f'{path} is not a hand of this match')
        names += [p for p in hand['players'] if p not in names]
        seats.append([names.index(p) for p in hand['players']])
        hole, board = {}, []
        for action in hand['actions']:
            who, what, *rest = action.split()
            if who == 'd':
                text = rest[-1]
                dealt = [CARD_TEXT.index(text[k:k + 2]) for k in range(0, len(text), 2)]
                if what == 'dh':
                    hole[int(rest[0][1:]) - 1] = dealt
                else:
                    board += dealt
            elif what != 'sm':  # cards shown at the end
                kinds.append(('f', 'cc', 'cbr').index(what))
                amounts.append(int(rest[0]) if what == 'cbr' else 0)
        cards.append([c for i in range(6) for c in hole[i]] + board + [NONE] * (5 - len(board)))
        starts.append(len(kinds))
    np.savez_compressed(out, names=np.array(names), seats=np.array(seats, np.uint8), cards=np.array(cards, np.uint8),
                        starts=np.array(starts, np.int32), kinds=np.array(kinds, np.uint8), amounts=np.array(amounts, np.uint16))


@lru_cache(maxsize=1)
def _hands():
    with np.load(ASSET, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def count():
    return len(_hands()['seats'])


def decisions(hands=None):
    """Every decision of the given hand numbers as (Observation, player's name, action, raise to), in order."""
    data = _hands()
    for h in range(count()) if hands is None else hands:
        cards = [None if c == NONE else CARD_TEXT[c] for c in data['cards'][h]]
        actions = zip(data['kinds'][data['starts'][h]:data['starts'][h + 1]], data['amounts'][data['starts'][h]:])
        bets, stacks, inside = [50, 100, 0, 0, 0, 0], [STACK - 50, STACK - 100] + [STACK] * 4, set(range(6))
        street, raises, step, opener, checked, history = 0, 0, BLIND, None, set(), []
        waiting = [2, 3, 4, 5, 0, 1]
        for kind, amount in actions:
            while not waiting:  # the betting round is over
                street, raises, step, checked, bets = street + 1, 0, BLIND, set(), [0] * 6
                waiting = [i for i in range(6) if i in inside and stacks[i]]
            i, kind, amount = waiting.pop(0), int(kind), int(amount)
            pot, most = 6 * STACK - sum(stacks), max(bets)
            call = min(most - bets[i], stacks[i])
            can_raise = stacks[i] > call and any(stacks[j] for j in inside if j != i)
            others = sorted(inside - {i})
            o = Observation(
                tuple(cards[2 * i:2 * i + 2]), tuple(cards[12:12 + (0, 3, 4, 5)[street]]), i, 6, len(inside), stacks[i], BLIND,
                pot, call, bets[i], min(most + step, stacks[i] + bets[i]) if can_raise else None,
                stacks[i] + bets[i] if can_raise else None, i / 5, raises, opener == i, i in checked, remaining=6,
                heads_up_in_position=i > others[0] if len(others) == 1 else None, history=tuple(history),
                stacks=tuple(stacks), bets=tuple(bets))
            yield Decision(o, str(data['names'][data['seats'][h][i]]), ACTIONS[kind], amount)
            shown = ('fold', 'call' if call else 'check', 'allin' if amount == stacks[i] + bets[i] else 'raise')[kind]
            history.append((i, street, shown, (0, call, amount)[kind], call, pot, raises, stacks[i], len(inside)))
            if kind == 0:
                inside.discard(i)
            elif kind == 1:
                stacks[i] -= call
                bets[i] += call
                if not call:
                    checked.add(i)
            else:
                stacks[i] -= amount - bets[i]
                step, bets[i], raises = max(step, amount - most), amount, raises + 1
                opener = i if street == 0 else opener
                waiting = [j % 6 for j in range(i + 1, i + 6) if j % 6 in inside and stacks[j % 6]]


def _strategy(policy_id):
    from .strategies import selectable_strategies
    known = {s.id: s for s in selectable_strategies()}
    if policy_id in known:
        return known[policy_id]
    from .custom import load_custom
    return {s.id: s for s in load_custom()}[policy_id]


def _spot(o):
    """The groups that a decision counts in."""
    street = STREETS[(0, 3, 4, 5).index(len(o.board))]
    out = ['all', 'preflop' if street == 'preflop' else 'postflop']
    if street != 'preflop':
        out += [f'{street}, facing a bet', 'postflop, facing a bet'] if o.to_call else [f'{street}, no bet yet']
    elif o.street_raises == 0 and all(r[2] == 'fold' for r in o.history):
        out.append(f'{SEATS[o.seat]}, first in')
    elif o.street_raises == 1:
        out.append('big blind, facing a raise' if o.seat == 1 else 'others, facing a raise')
    elif o.street_raises > 1:
        out.append('facing a re-raise')
    return out


def _tally(job):
    """Counts of actions and agreements for one slice of the hands."""
    policy_ids, hands = job
    agents, out = {k: Agent(_strategy(k)) for k in policy_ids}, Counter()
    for h in hands:
        for agent in agents.values():
            agent.start_hand()
        rng = random.Random(h)
        for d in decisions([h]):
            group = 'Pluribus' if d.player == 'Pluribus' else 'Professionals'
            spots, draw = _spot(d.observation), rng.random()
            for spot in spots:
                out[group, spot, d.action] += 1
            for k, agent in agents.items():
                action = agent.decide(d.observation, draw)[0]
                for spot in spots:
                    out[k, spot, action] += 1
                    out[k, spot, 'agree', group] += action == d.action
    return out


def compare(policy_ids, hands=None, workers=1):
    """Shares of folds, calls and raises of the players and of each policy in every group of spots, and how often
    a policy chose what the player did."""
    hands = list(range(count()) if hands is None else hands)
    jobs = [(tuple(policy_ids), hands[k::4 * workers]) for k in range(4 * workers)]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            parts = list(pool.map(_tally, jobs))
    else:
        parts = [_tally(job) for job in jobs]
    total = sum(parts, Counter())
    result = {'hands': len(hands), 'spots': {}}
    for spot in sorted({key[1] for key in total}):
        row = result['spots'][spot] = {}
        for who in ('Professionals', 'Pluribus', *policy_ids):
            n = sum(total[who, spot, a] for a in ACTIONS)
            if n:
                row[who] = {'decisions': n, **{a: round(total[who, spot, a] / n, 4) for a in ACTIONS}}
        for k in policy_ids:
            for group in ('Professionals', 'Pluribus'):
                if group in row:
                    row[k][f'same as {group}'] = round(total[k, spot, 'agree', group] / row[group]['decisions'], 4)
            row[k]['same'] = round(sum(total[k, spot, 'agree', g] for g in ('Professionals', 'Pluribus')) / row[k]['decisions'], 4)
    return result


def table(result, spots):
    """The shares as text."""
    lines = []
    for spot in spots:
        rows = result['spots'].get(spot, {})
        lines.append(f'\n{spot:32s}  fold  call raise   same choice')
        for who, r in rows.items():
            shares = ' '.join(f'{100 * r[a]:4.0f}%' for a in ACTIONS)
            lines.append(f'  {who:30s} {shares}' + (f'   {100 * r["same"]:5.1f}%' if 'same' in r else f'   ({r["decisions"]:,} decisions)'))
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description='Compare policies with Pluribus and professional players.')
    parser.add_argument('policies', nargs='*', default=['T10', 'T12', 'S55'])
    parser.add_argument('--hands', type=int, default=0, help='number of hands, spread over the match (default: all)')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--output', default='', help='write every number to this JSON file')
    parser.add_argument('--build', default='', help='rebuild the data file from this folder of .phh files')
    args = parser.parse_args()
    if args.build:
        return build(args.build)
    hands = np.linspace(0, count() - 1, args.hands).astype(int).tolist() if args.hands else None
    result = compare(args.policies, hands, args.workers)
    print(table(result, ['all', 'preflop', 'UTG, first in', 'big blind, facing a raise', 'postflop', 'flop, facing a bet',
                         'turn, facing a bet', 'river, facing a bet', 'flop, no bet yet']))
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=1) + '\n')


if __name__ == '__main__':
    main()
