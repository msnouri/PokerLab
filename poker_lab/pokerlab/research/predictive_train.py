"""CPU-only GNN/asymmetric-critic PPO training for Local Predictive DO.

Independent small-budget implementation of arXiv:2612.05665. PyTorch is needed
only here, not in the GUI or frozen policies. Architecture and reduced training
budgets are disclosed; this does not reproduce the authors' experimental suite.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .predictive_do import (NumpyActor, actor_input, candidates, critic_input,
                            kuhn_matrix, run, state)

WEIGHTS = Path(__file__).with_name('pdo_weights.npz')
META = Path(__file__).with_name('pdo_training.json')


def mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.Tanh(), nn.Linear(hidden, outputs))


class MessageLayer(nn.Module):
    def __init__(self, inputs, hidden):
        super().__init__()
        self.own = nn.Linear(inputs, hidden)
        self.messages = nn.ModuleList(nn.Linear(inputs, hidden, bias=False) for _ in range(3))

    def forward(self, h, adjacency):
        z = self.own(h)
        for weight, edges in zip(self.messages, adjacency):
            z = z + weight(edges @ h)
        return torch.tanh(z)


def pool(h, indices):
    return h[indices].mean(dim=0) if len(indices) else h.new_zeros(h.shape[1])


class Actor(nn.Module):
    def __init__(self, hidden=16):
        super().__init__()
        self.encoder = nn.ModuleList([MessageLayer(6, hidden), MessageLayer(hidden, hidden)])
        self.context = mlp(4*hidden+1, hidden, hidden)
        self.row = mlp(2*hidden, hidden, 1)
        self.column = mlp(3*hidden, hidden, 1)
        self.row_pass = nn.Linear(hidden, 1)
        self.column_pass = nn.Linear(2*hidden, 1)

    def embeddings(self, obs):
        h = torch.as_tensor(obs['features'])
        adj = torch.as_tensor(obs['adjacency'])
        for layer in self.encoder:
            h = layer(h, adj)
        context = self.context(torch.cat([pool(h, obs['included_rows']), pool(h, obs['row_nodes']),
            pool(h, obs['included_columns']), pool(h, obs['column_nodes']), torch.as_tensor(obs['gap'])]))
        return h, context

    def distribution(self, obs, row_choice=None):
        h, ctx = self.embeddings(obs)
        if row_choice is None:
            logits = [self.row(torch.cat([h[i], ctx])).squeeze() for i in obs['row_nodes']]
            logits.append(self.row_pass(ctx).squeeze())
            logits = torch.stack(logits)
            if not obs['candidate_columns']:
                logits = torch.cat([logits[:-1], logits.new_full((1,), -torch.inf)])
        else:
            chosen = h[obs['row_nodes'][row_choice]] if row_choice < len(obs['row_nodes']) else torch.zeros_like(ctx)
            logits = [self.column(torch.cat([h[j], ctx, chosen])).squeeze() for j in obs['column_nodes']]
            logits.append(self.column_pass(torch.cat([ctx, chosen])).squeeze())
            logits = torch.stack(logits)
            if row_choice == len(obs['row_nodes']):
                logits = torch.cat([logits[:-1], logits.new_full((1,), -torch.inf)])
        return Categorical(logits=logits)

    def action(self, obs, action=None):
        row = self.distribution(obs)
        ri = row.sample() if action is None else torch.tensor(action[0])
        col = self.distribution(obs, int(ri))
        ci = col.sample() if action is None else torch.tensor(action[1])
        return (int(ri), int(ci)), row.log_prob(ri)+col.log_prob(ci), row.entropy()+col.entropy()


class Critic(nn.Module):
    def __init__(self, hidden=16):
        super().__init__()
        self.encoder = nn.ModuleList([MessageLayer(16, hidden), MessageLayer(hidden, hidden)])
        self.value = mlp(4*hidden+6, hidden, 1)

    def forward(self, obs):
        h = torch.as_tensor(obs['features'])
        adj = torch.as_tensor(obs['adjacency'])
        for layer in self.encoder:
            h = layer(h, adj)
        return self.value(torch.cat([*(pool(h, group) for group in obs['groups']),
                                     torch.as_tensor(obs['context'])])).squeeze()


class Networks(nn.Module):
    def __init__(self, hidden=16):
        super().__init__()
        self.actor = Actor(hidden)
        self.critic = Critic(hidden)


_KUHN = None


def sample_game(rng, size=None):
    global _KUHN
    size = int(rng.integers(6, 13)) if size is None else size
    kind = int(rng.integers(3))
    if kind == 0:
        if _KUHN is None:
            _KUHN = kuhn_matrix()
        a = _KUHN[np.ix_(rng.choice(64, size, replace=False), rng.choice(64, size, replace=False))] / 2
    elif kind == 1:
        a = rng.uniform(-1, 1, (size, size))
    else:
        strength = rng.uniform(-.5, .5, size)
        cycle = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]])
        roles = rng.integers(0, 3, size)
        a = .5*cycle[np.ix_(roles, roles)] + strength[:, None]-strength[None, :]
        a /= max(1., abs(a).max())
    return a


def collect(networks, matrix, rng):
    s = state(matrix, [0], [0])
    trajectory = []
    while s.gap > 1e-8:
        sets = candidates(s, rng)
        obs, privileged = actor_input(s, sets), critic_input(s)
        with torch.no_grad():
            action, logprob, _ = networks.actor.action(obs)
            value = networks.critic(privileged)
        ri, ci = action
        rows = s.rows+([sets[0][ri]] if ri < len(sets[0]) else [])
        cols = s.columns+([sets[1][ci]] if ci < len(sets[1]) else [])
        if len(rows)+len(cols) <= len(s.rows)+len(s.columns):
            raise AssertionError('PPO sampled a non-progressing admission')
        following = state(matrix, rows, cols)
        trajectory.append({'actor': obs, 'critic': privileged, 'action': action,
                           'logprob': float(logprob), 'value': float(value),
                           'reward': s.gap-following.gap-1})
        s = following
        if len(trajectory) > sum(matrix.shape)-2:
            raise AssertionError('Admission bound exceeded in PPO training')
    total = 0.
    for step in reversed(trajectory):
        total += step['reward']
        step['return'] = total
    return trajectory


def weights_of(networks):
    return {key: value.detach().cpu().numpy().copy() for key, value in networks.state_dict().items()}


def train(updates=64, episodes=6, seed=510001000, validation_games=24):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    networks = Networks()
    optimizer = torch.optim.Adam(networks.parameters(), lr=3e-4)
    val_rng = np.random.default_rng(510002000)
    validation = [sample_game(val_rng) for _ in range(validation_games)]
    baseline = [run(a)['admissions'] for a in validation]
    curve = []
    best_weights = None
    best_score = np.inf
    started = time.perf_counter()
    for update in range(1, updates+1):
        batch = []
        for _ in range(episodes):
            batch.extend(collect(networks, sample_game(rng), rng))
        advantages = np.array([step['return']-step['value'] for step in batch], dtype=np.float32)
        advantages = (advantages-advantages.mean())/max(1e-6, advantages.std())
        losses = []
        for _ in range(3):
            order = rng.permutation(len(batch))
            for offset in range(0, len(order), 32):
                pieces = []
                for index in order[offset:offset+32]:
                    step = batch[index]
                    _, logprob, entropy = networks.actor.action(step['actor'], step['action'])
                    ratio = torch.exp(logprob-step['logprob'])
                    advantage = float(advantages[index])
                    actor_loss = -torch.minimum(ratio*advantage, torch.clamp(ratio, .8, 1.2)*advantage)-.01*entropy
                    value_loss = (networks.critic(step['critic'])-step['return'])**2
                    pieces.append(actor_loss+.5*value_loss)
                loss = torch.stack(pieces).mean()
                optimizer.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(networks.parameters(), .5)
                optimizer.step()
                losses.append(float(loss.detach()))
        if update == 1 or update % 8 == 0 or update == updates:
            weights = weights_of(networks)
            actor = NumpyActor(weights)
            scored = [run(a, actor, seed=991+i)['admissions'] for i, a in enumerate(validation)]
            score = float(np.mean(scored))
            if score < best_score:
                best_score, best_weights, best_update = score, weights, update
            curve.append({'update': update, 'loss': float(np.mean(losses)), 'transitions': len(batch),
                          'validation_mean_admissions': score})
            print(curve[-1], flush=True)
    if best_weights is None:
        raise RuntimeError('No trained checkpoint was selected')
    return best_weights, {'seed': seed, 'validation_seed': 510002000, 'updates': updates,
        'episodes_per_update': episodes, 'ppo_epochs': 3, 'clip': .2, 'entropy_coefficient': .01,
        'discount': 1., 'learning_rate': .0003, 'hidden': 16, 'message_layers': 2, 'rank_channels': 3,
        'candidate_top_k': 3, 'random_candidates': 3, 'training_game_sizes': [6, 12],
        'training_families': ['Kuhn normal-form subsets', 'random', 'transitive plus cyclic'],
        'validation_games': validation_games, 'validation_do_admissions': float(np.mean(baseline)),
        'selected_update': best_update, 'selected_validation_admissions': best_score, 'curve': curve,
        'seconds': time.perf_counter()-started, 'torch': torch.__version__,
        'scope': 'Independent small-budget local Predictive-DO; author code/checkpoints not used; no S55 matrix in PPO training.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--updates', type=int, default=64)
    p.add_argument('--episodes', type=int, default=6)
    a = p.parse_args()
    if min(a.updates, a.episodes) < 1:
        p.error('Positive PPO budgets required')
    if WEIGHTS.exists() or META.exists():
        p.error('Retained PPO assets already exist; move them aside explicitly to retrain')
    weights, meta = train(a.updates, a.episodes)
    np.savez_compressed(WEIGHTS, **weights)
    meta['sha256'] = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    META.write_text(json.dumps(meta, indent=2)+'\n')


if __name__ == '__main__':
    main()
