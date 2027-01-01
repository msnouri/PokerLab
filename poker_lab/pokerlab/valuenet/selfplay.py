"""Learn a balanced player by self-play, from nothing.

    python -m pokerlab.valuenet.selfplay --seed 11 --out run11.npz      # one run, from nothing
    python -m pokerlab.valuenet.selfplay --join run11.npz run12.npz     # balanced.npz, T12 in cash games
    python -m pokerlab.valuenet.selfplay --prizes                       # balanced_prizes.npz, T12 in sit and gos

Three players' worth of networks learn side by side. Each has eight: one for
every street, at tables of two players and at larger ones (`net.part_of`).

The first holds advantages. Copies of the current player take all seats, but
nobody holds one particular hand. Each has 128 hands that stand for all he could
have, with the chance of each after what he did (ranges.c). At a decision every
legal action is judged for sixteen of them against everything the others may
hold, and against all the answers those hands give. Only the cards to come are
drawn. Playing one hand against one other says much less, because most of its
result is the luck of who held what. The network learns by how much each action
did better or worse than the player's own mix of actions, on average over the
rounds so far. Round t counts in proportion to t.

The next player prefers the better actions, but softly. It takes each one in
proportion to exp(advantage / heat), with advantages measured in pots, so an
action that is worse by one `heat` is taken about a third as often. The heat
falls from a fifth of the pot to three hundredths. After the first part of the
run the choice starts from the player's average mix so far (`--habit`), not from
an even one. An action that stays worse then keeps getting rarer, where a soft
choice alone would go on making it at the rate that the heat sets. Both ideas
come from Sokota et al., "A Unified Approach to Reinforcement Learning, Quantal
Response Equilibria, and Two-Player Zero-Sum Games" (ICLR 2023), and Perolat et
al., "Mastering the game of Stratego with model-free multiagent reinforcement
learning" (Science, 2022).

Players who answer each other like this run in circles when they react late, and
networks do. Three things keep the circles small. A share `LEAD` of the
advantages comes from the latest rounds only, a hint of where the others are
going (compare the predictive methods of Farina, Kroer and Sandholm, AAAI 2021).
The running averages of the weights are short. And the rounds are many and small.

The players of single rounds still wander. Their average is far steadier, so the
second network learns how often the players of all rounds took each action, again
in proportion to t. Runs from different random weights end at different players
all the same, and each can be beaten in its own way. `--join` therefore puts
several of them into one player, who decides like somebody who draws one of them
before every hand. That is T12. evaluate.py measures how beatable it is, because
with networks, drawn cards and up to six players there is no guarantee that this
ends at an equilibrium.

The third network, the critic, says what a spot is worth to the current player.
Labels stop at the player's next decision and count that value. The critic learns
from those same labels, so what it says about one spot rests on what it says
about later ones. To keep it from talking itself into ever larger values, each
street has its own network and no spot may be worth more than can be won there.

Every label of a run is kept, on disk.

With --prizes the same thing happens inside sit and gos that pay two places,
starting from the cash player. A hand is then scored by what the stacks it
leaves are worth under ICM. Those hands are still judged one by one.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import time

import numpy as np

from ..strategies import baseline_strategies, selectable_strategies
from . import native
from .net import part_of
from .learner import BLOCK, HERE, PARTS, SIZES, Spots, Team, cosine, cut, init, learner_of, load, save, widen

CASH, PRIZES = HERE / 'balanced.npz', HERE / 'balanced_prizes.npz'
ADVANTAGES, CRITIC = '_advantages.npz', '_critic.npz'  # needed to go on training, not to play
PAY = (.65, .35)
RATES = .03, .005, .03  # of the running averages of the three networks' weights, for every fitting step
LEAD = .3  # share of the advantages that come from the latest rounds only


def player(path=CASH):
    """The finished player, ready to sit at a simulated table."""
    return native.average_policy(native.NativeNet(load(path)[0], fold=True))


def config(round_no, players=0, depth=0):
    return native.Config(max_session=1, max_warm=0, explore=.1, hu_share=.3, short_share=.25, equal_share=.55,
                         tough_share=1., soft_share=0., keep_preflop=.4, anonymous=1., cut=cut(round_no), odd=.2,
                         limps=.05, evenly=.2, fixed_players=players, fixed_depth=depth)


def sound(y, most=1e4):
    """Labels are numbers, and nobody wins thousands of pots."""
    if not np.isfinite(y).all() or np.abs(y).max() > most:
        raise FloatingPointError('broken labels')
    return y


def judged(player, cfg, seed, count, take, threads, workers=2, rival=None):
    """A round of decisions judged for whole ranges: inputs, starting hands, legal actions, advantages with the worth of
    the spot among them, and how often the player takes each action. The others are copies of him, or of `rival`."""
    jobs = [threads.submit(native.ranges, player, cfg, seed + k, count // workers, take, rival) for k in range(workers)]
    x, cls, mask, y, about = (np.concatenate(part) for part in zip(*(job.result() for job in jobs)))
    often = about[:, 2:]
    worth = often[:, native.VALUE].copy()
    y = np.where(mask[:, None] >> np.arange(native.NACT) & 1, sound(y) - sound(worth)[:, None], 0)
    y[:, native.VALUE], often[:, native.VALUE] = worth, 0
    return x, cls, mask | 1 << native.VALUE, y, often


def played(me, cfg, seed, count, threads, workers=2):
    """The same from single hands in sit and gos. He tries things out only early in a hand there, and more often."""
    cfg.explore = .3
    jobs = [threads.submit(native.sng_generate, me[0], me, me, cfg, None, PAY, seed + k, count // workers)
            for k in range(workers)]
    x, cls, mask, y, about = (np.concatenate(part) for part in zip(*(job.result() for job in jobs)))
    return x, cls, mask, sound(y), about[:, 2:]


def keep(stores, x, cls, mask, y, often, rng):
    """Every decision goes to the store of the network that is for it."""
    part = part_of(x, len(stores))
    for k, store in enumerate(stores):
        rows = part == k
        store.add(x[rows], cls[rows], mask[rows], y[rows], often[rows], rng)


def know(w, start, rng, threads, rounds=100, states=51_200, take=8, batch=1024, lr=1e-3, seed=77_000_003):
    """What every spot is worth to the finished average player. The critic of self-play knew the players of its rounds.
    It goes on learning with the average player in all seats. T10 learns from the result."""
    stores = [Spots(rounds * states, take, native.CASH) for _ in range(PARTS)]
    critic, net = Team(start, stores, rng, .01, labels='worth', recent=16), native.NativeNet(w, fold=True)
    for r in range(rounds):
        me = native.average_policy(net, critic=native.NativeNet(critic.average, fold=True))
        keep(stores, *judged(me, config(rounds), seed + r * 64, states, take, threads), rng)
        critic.fit(max(1, int(3 * states / batch / PARTS)), batch, cosine(lr, r, rounds))
    return corrected(critic.average, native.average_policy(net), rng, threads)


def corrected(critic, player, rng, threads, rounds=16, states=250_000, batch=1024, lr=2e-4, seed=78_000_003, workers=2):
    """What the critic says of later spots went into everything it has learned so far, and that left its values about a
    tenth too high. So in the end it learns from what the player's hands really brought in."""
    learner, field = learner_of(critic, rounds * states, rng, .002, fold=True), native.array([player])
    tables = config(rounds)
    tables.explore, tables.keep_preflop, tables.cut = .3, .2, 0.
    for r in range(rounds):
        jobs = [threads.submit(native.generate, player, field, field, tables, seed + r * 64 + k, states // workers)
                for k in range(workers)]
        for x, cls, mask, y, _ in (job.result() for job in jobs):
            known = mask > 0
            learner.store(x[known], cls[known], mask[known], y[known])
        learner.use(4 * states, batch, cosine(lr, r, rounds))
    return learner.average


def together(players, rng, threads, rounds=300, states=51_200, take=8, batch=1024, steps=8000, seed=88_000_003):
    """One player who decides like somebody who draws one of these average players before every hand and follows him.
    He learns it from their decisions at tables where the others follow any one of them too."""
    stores = [Spots(rounds * states, take, native.CASH) for _ in range(PARTS)]
    nobody = native.NativeNet({k: np.zeros_like(v) for k, v in players[0].items()}, fold=True)  # only the mix matters here
    each = [native.average_policy(native.NativeNet(w, fold=True), critic=nobody) for w in players]
    for r in range(rounds):
        one, others = each[r % len(each)], each[r // len(each) % len(each)]
        keep(stores, *judged(one, config(rounds), seed + r * 64, states, take, threads, rival=others), rng)
    joined = Team(players[0], stores, rng, RATES[1], labels='often')
    for k in range(20):
        joined.fit(steps // 20, batch, cosine(1e-3, k, 20))
    return joined.average


def score(me, latest, prizes=False, seed=900_001):
    """Progress: results against S55, and what the player of the latest round wins from the average so far."""
    if prizes:
        field = [native.policy(s) for s in baseline_strategies('mixed')[:5]]
        shares, *_ = native.sng_play(me, field, 6, 'turbo', 6000, seed, PAY, fixed=True, use_reads=False)
        return {'prize_share': round(float(shares.mean()), 4), 'ci95': round(float(1.96 * shares.std() / 6000 ** .5), 4)}
    s55 = native.policy({s.id: s for s in selectable_strategies()}['S55'])
    row = {f'hu_{d}_vs_S55': round(float(native.match(me, [s55], 2, d, 30_000, seed).mean() * 100), 1) for d in (100, 12)}
    row['hu_100_lost_to_latest'] = round(float(native.match(latest, [me], 2, 100, 30_000, seed).mean() * 100), 1)
    row['swing_6max_bb'] = round(float(np.abs(native.match(me, [me] * 5, 6, 100, 4000, seed)).mean()), 2)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rounds', type=int, default=0, help='1000 for cash games and 400 with --prizes unless given')
    parser.add_argument('--states', type=int, default=51_200, help='labelled decisions per round')
    parser.add_argument('--take', type=int, default=8, help='hands kept of every spot')
    parser.add_argument('--heat', type=float, nargs=2, default=None, help='share of the pot, in the first and last round')
    parser.add_argument('--habit', type=float, default=-1., help='share of the run after which the choice starts from the '
                                                                 'average mix: 0.15, and 0 with --prizes unless given')
    parser.add_argument('--recent', type=int, default=800_000, help='latest decisions that the critic learns from')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--batch', type=int, default=1024)
    parser.add_argument('--reuse', type=float, default=6., help='how often a labelled decision is used for fitting')
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--polish', type=int, default=3000, help='last fitting steps of the average player')
    parser.add_argument('--know', type=int, default=100, help='rounds after that in which the critic gets to know that player')
    parser.add_argument('--check', type=int, default=0, help='rounds between progress reports')
    parser.add_argument('--players', type=int, default=0, help='train for one table size only')
    parser.add_argument('--depth', type=int, default=0, help='train for one stack depth only, in big blinds')
    parser.add_argument('--seed', type=int, default=11)
    parser.add_argument('--prizes', action='store_true', help='sit and gos with two prizes, starting from the cash player')
    parser.add_argument('--start', default='', help='player to go on from. --prizes starts from the cash player unless given')
    parser.add_argument('--join', nargs='+', default=[], help='put the players of these finished runs into one instead')
    parser.add_argument('--out', default='')
    parser.add_argument('--folder', default='', help='keep the decisions and the state there, and go on from it after a stop')
    args = parser.parse_args()
    args.rounds = args.rounds or (400 if args.prizes else 1000)
    args.habit = args.habit if args.habit >= 0 else 0. if args.prizes else .15
    first, last = args.heat or ((.05, .03) if args.prizes else (.2, .03))
    start_from, out = args.start or (str(CASH) if args.prizes else ''), args.out or str(PRIZES if args.prizes else CASH)
    rng, threads = np.random.default_rng(args.seed), ThreadPoolExecutor(args.workers)
    native.strength_tables(args.workers)
    if args.join:
        players, runs = zip(*map(load, args.join))
        w, critic = together(players, rng, threads), load(args.join[0].replace('.npz', CRITIC))[0]
        save(out, w, {'states': sum(run['states'] for run in runs), 'runs': runs})
        save(out.replace('.npz', CRITIC), know(w, critic, rng, threads, args.know), {'of': 'the average player'})
        shutil.copy(args.join[0].replace('.npz', ADVANTAGES), out.replace('.npz', ADVANTAGES))  # --prizes starts from them
        return
    begin = [load(start_from.replace('.npz', end))[0] if start_from else init(SIZES, rng, parts=PARTS)
             for end in (ADVANTAGES, '.npz', CRITIC)]
    if args.prizes and begin[0]['w1'].shape[1] < native.DENSE:
        begin = [widen(w) for w in begin]
    for w in begin:
        w['w1'][:, list(native.READ)] = 0  # nobody in self-play knows the habits of the others
    args.states = max(1, args.states // (args.workers * BLOCK)) * args.workers * BLOCK
    take, folder = 1 if args.prizes else args.take, Path(args.folder) if args.folder else None
    if folder:
        folder.mkdir(parents=True, exist_ok=True)
    stores = [Spots(args.rounds * args.states, take, begin[0]['w1'].shape[1], folder and folder / f'part{k}.bin')
              for k in range(PARTS)]
    advantages = Team(begin[0], stores, rng, RATES[0], power=1, lead=LEAD)
    average = Team(begin[1], stores, rng, RATES[1], labels='often', power=1)
    critic = Team(begin[2], stores, rng, RATES[2], labels='worth', recent=max(1, args.recent // args.states))
    everybody = [part for who in (advantages, average, critic) for part in who.parts]
    log, begun, start, check = [], 0, time.time(), args.check or max(1, args.rounds // 10)

    def remember(done):
        state = {f'{k}{n}': v for n, part in enumerate(everybody) for k, v in part.state().items()}
        state.update({f'store{s}_{k}': v for s, store in enumerate(stores) for k, v in store.state().items()})
        about = {'done': done, 'log': log, 'seconds': time.time() - start, 'rng': rng.bit_generator.state}
        np.savez(folder / 'new.npz', about=json.dumps(about), **state)
        (folder / 'new.npz').replace(folder / 'state.npz')

    if folder and (folder / 'state.npz').exists():
        with np.load(folder / 'state.npz') as data:
            about = json.loads(str(data['about']))
            for n, part in enumerate(everybody):
                part.restore({k: data[f'{k}{n}'] for k in part.state()})
            for s, store in enumerate(stores):
                store.restore({k.split('_')[1]: data[k] for k in data.files if k.startswith(f'store{s}_')})
        begun, log, start, rng.bit_generator.state = about['done'], about['log'], start - about['seconds'], about['rng']
        print('going on after round', begun, flush=True)

    def report(r, losses, heat):
        mix = native.NativeNet(average.average, fold=True)
        latest = native.learning_policy(native.NativeNet(advantages.average, fold=True), heat=heat,
                                        habit=mix if r > args.habit * args.rounds else None)
        log.append({'round': r, 'minutes': round((time.time() - start) / 60, 1), 'states': r * args.states,
                    'heat': round(heat, 4), 'losses': [[round(v, 4) for v in row] for row in losses],
                    **score(native.average_policy(mix), latest, args.prizes)})
        print(json.dumps(log[-1]), flush=True)
        meta = {'states': r * args.states, 'rounds': r, 'seed': args.seed, 'log': log,
                **({'payouts': PAY} if args.prizes else {})}
        save(out, average.average, meta)
        for end, who in ((ADVANTAGES, advantages), (CRITIC, critic)):
            save(out.replace('.npz', end), who.average, meta)

    steps = max(1, round(args.reuse * args.states / args.batch / PARTS))
    for r in range(begun, args.rounds):
        heat, lr = first / (1 + (first / last - 1) * r / max(1, args.rounds - 1)), cosine(args.lr, r, args.rounds)
        nets = [native.NativeNet(who.average, fold=True) for who in (advantages, critic, average)]
        me = native.array([native.learning_policy(*nets[:2], heat, nets[2] if r >= args.habit * args.rounds else None)])
        seed, cfg = args.seed * 1_000_003 + r * 64, config(r, args.players, args.depth)
        keep(stores, *(played(me, cfg, seed, args.states, threads, args.workers) if args.prizes else
                       judged(me[0], cfg, seed, args.states, take, threads, args.workers)), rng)
        losses = [advantages.fit(steps, args.batch, lr), average.fit(max(1, round(steps / 3)), args.batch, args.lr),
                  critic.fit(max(1, round(steps * .8)), args.batch, lr)]
        sound(np.array(losses))
        if folder and (r + 1) % 50 == 0:
            remember(r + 1)
        if (r + 1) % check == 0 and r + 1 < args.rounds:
            report(r + 1, losses, heat)
    for k in range(20):
        losses[1] = average.fit(args.polish // 20, args.batch, cosine(args.lr, k, 20))
    report(args.rounds, losses, last)
    if not args.prizes and args.know:
        save(out.replace('.npz', CRITIC), know(average.average, critic.average, rng, threads, args.know),
             {'of': 'the average player'})
    if folder:  # nothing but the files of this run
        for name in ('state.npz', *(f'part{k}.bin' for k in range(PARTS))):
            (folder / name).unlink(missing_ok=True)
        if not any(folder.iterdir()):
            folder.rmdir()


if __name__ == '__main__':
    main()
