"""Local Predictive Double Oracle, arXiv:2612.05665 (independent implementation).

Finite two-player matrix games only. Every expansion adds a new strategy and
the full-matrix best-response gap is checked before stopping. For an empirical
poker matrix this certifies that matrix, not full Hold'em or its true payoffs.
Actor features contain BR ranks, inclusion/mass and the oracle gap; payoff
values/statistics are passed only to the privileged training critic.
"""
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linprog


def equilibrium(matrix):
    a = np.asarray(matrix, float)
    if a.ndim != 2 or min(a.shape) < 1 or not np.isfinite(a).all():
        raise ValueError('A nonempty finite payoff matrix is required')
    m, n = a.shape
    row = linprog(np.r_[np.zeros(m), -1.], A_ub=np.c_[-a.T, np.ones(n)], b_ub=np.zeros(n),
                  A_eq=np.r_[np.ones(m), 0.][None, :], b_eq=[1.],
                  bounds=[(0, None)]*m+[(None, None)], method='highs')
    col = linprog(np.r_[np.zeros(n), 1.], A_ub=np.c_[a, -np.ones(m)], b_ub=np.zeros(m),
                  A_eq=np.r_[np.ones(n), 0.][None, :], b_eq=[1.],
                  bounds=[(0, None)]*n+[(None, None)], method='highs')
    if not row.success or not col.success:
        raise RuntimeError('Restricted-game LP failed')
    x, y = np.maximum(row.x[:-1], 0), np.maximum(col.x[:-1], 0)
    x /= x.sum(); y /= y.sum()
    if (a @ y).max() - (x @ a).min() > 1e-7:
        raise RuntimeError('Restricted-game equilibrium failed its best-response check')
    return x, y


@dataclass
class State:
    matrix: np.ndarray
    rows: list
    columns: list
    x: np.ndarray
    y: np.ndarray
    gap: float
    value: float
    row_values: np.ndarray
    column_values: np.ndarray


def state(matrix, rows, columns):
    a = np.asarray(matrix, float)
    rx, cy = equilibrium(a[np.ix_(rows, columns)])
    x, y = np.zeros(a.shape[0]), np.zeros(a.shape[1])
    x[rows], y[columns] = rx, cy
    rv, cv = a @ y, x @ a
    return State(a, list(rows), list(columns), x, y, float(max(0., rv.max()-cv.min())),
                 float(x @ a @ y), rv, cv)


def candidates(s, rng, k=3, random_count=3):
    excluded_r = [i for i in range(len(s.x)) if i not in s.rows]
    excluded_c = [j for j in range(len(s.y)) if j not in s.columns]
    br = sorted(excluded_r, key=lambda i: (-s.row_values[i], i))[:k]
    bc = sorted(excluded_c, key=lambda j: (s.column_values[j], j))[:k]
    def augment(best, excluded):
        rest = [i for i in excluded if i not in best]
        picked = rng.choice(rest, min(random_count, len(rest)), replace=False).tolist() if rest else []
        return best + picked
    return augment(br, excluded_r), augment(bc, excluded_c), br, bc


def actor_input(s, candidate_sets, p=3):
    cr, cc, br, bc = candidate_sets
    rows, cols = s.rows + cr, s.columns + cc
    r, c = len(rows), len(cols)
    z = np.zeros((r+c, 6), dtype=np.float32)
    z[:r, 0] = 1; z[r:, 1] = 1
    z[:len(s.rows), 2] = 1; z[r:r+len(s.columns), 2] = 1
    z[:r, 3] = s.x[rows]; z[r:, 3] = s.y[cols]
    for rank, i in enumerate(br):
        z[rows.index(i), 4:] = [1., (3-rank)/3]
    for rank, j in enumerate(bc):
        z[r+cols.index(j), 4:] = [1., (3-rank)/3]
    adj = np.zeros((p, r+c, r+c), dtype=np.float32)
    a = s.matrix[np.ix_(rows, cols)]
    for i in range(r):
        for rank, j in enumerate(np.argsort(a[i], kind='stable')[:p]):
            adj[rank, i, r+j] = 1
    for j in range(c):
        for rank, i in enumerate(np.argsort(-a[:, j], kind='stable')[:p]):
            adj[rank, r+j, i] = 1
    # Only graph ranks are retained; no matrix or full payoff statistics.
    return {'features': z, 'adjacency': adj, 'gap': np.array([s.gap], dtype=np.float32),
            'included_rows': np.arange(len(s.rows)), 'included_columns': np.arange(r, r+len(s.columns)),
            'row_nodes': np.arange(len(s.rows), r), 'column_nodes': np.arange(r+len(s.columns), r+c),
            'candidate_rows': cr, 'candidate_columns': cc}


def _statistics(utilities, opponent_strength):
    n = utilities.shape[1]
    count = max(1, n//4)
    order = np.argsort(opponent_strength, kind='stable')
    def ranks(v):
        # Average ranks for ties, avoiding label-dependent value features.
        return np.array([(np.count_nonzero(v < x) + .5*np.count_nonzero(v == x))/len(v) for x in v])
    return np.c_[utilities.mean(axis=1), utilities.max(axis=1),
                 np.quantile(utilities, [.1, .25, .5, .75, .9], axis=1).T,
                 (utilities > 0).mean(axis=1), (utilities < 0).mean(axis=1),
                 utilities[:, order[-count:]].mean(axis=1), utilities[:, order[:count]].mean(axis=1),
                 ranks(utilities.mean(axis=1)), ranks(utilities.min(axis=1))]


def critic_input(s, training_size=12):
    a = s.matrix
    m, n = a.shape
    z = np.zeros((m+n, 16), dtype=np.float32)
    z[s.rows, 0] = 1; z[m+np.array(s.columns), 0] = 1
    z[:m, 1] = s.x; z[m:, 1] = s.y
    z[:m, 2] = s.row_values-s.value; z[m:, 2] = s.value-s.column_values
    z[:m, 3:] = _statistics(a, -a.mean(axis=0))
    z[m:, 3:] = _statistics(-a.T, a.mean(axis=1))
    adj = np.zeros((3, m+n, m+n), dtype=np.float32)
    for power in range(3):
        adj[power, :m, m:] = a**power/n
        adj[power, m:, :m] = (-a.T)**power/m
    return {'features': z, 'adjacency': adj,
        'context': np.array([s.value, s.gap, len(s.rows)/m, len(s.columns)/n,
                             m/training_size, n/training_size], dtype=np.float32),
        'groups': [np.array(s.rows), np.array([i for i in range(m) if i not in s.rows], dtype=int),
                   m+np.array(s.columns), np.array([m+j for j in range(n) if j not in s.columns], dtype=int)]}


def _linear(a, weights, key):
    return a @ weights[key+'.weight'].T + weights[key+'.bias']


def _mlp(a, weights, key):
    return _linear(np.tanh(_linear(a, weights, key+'.0')), weights, key+'.2')


class NumpyActor:
    """Portable inference for the exported PyTorch GNN actor; no torch import."""
    def __init__(self, weights):
        self.weights = weights

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls({k: data[k].copy() for k in data.files if k.startswith('actor.')})

    def embeddings(self, obs):
        h = obs['features']
        for layer in range(2):
            base = f'actor.encoder.{layer}'
            combined = _linear(h, self.weights, base+'.own')
            for p, adjacency in enumerate(obs['adjacency']):
                combined += (adjacency @ h) @ self.weights[f'{base}.messages.{p}.weight'].T
            h = np.tanh(combined)
        def pool(indices):
            return h[indices].mean(axis=0) if len(indices) else np.zeros(h.shape[1], dtype=h.dtype)
        context = _mlp(np.r_[pool(obs['included_rows']), pool(obs['row_nodes']),
                            pool(obs['included_columns']), pool(obs['column_nodes']), obs['gap']], self.weights, 'actor.context')
        return h, context

    def scores(self, obs, row_choice=None):
        h, ctx = self.embeddings(obs)
        if row_choice is None:
            scores = [float(_mlp(np.r_[h[i], ctx], self.weights, 'actor.row').item()) for i in obs['row_nodes']]
            scores.append(float(_linear(ctx, self.weights, 'actor.row_pass').item()))
            if not obs['candidate_columns']:
                scores[-1] = -np.inf
        else:
            chosen = h[obs['row_nodes'][row_choice]] if row_choice < len(obs['row_nodes']) else np.zeros_like(ctx)
            scores = [float(_mlp(np.r_[h[j], ctx, chosen], self.weights, 'actor.column').item()) for j in obs['column_nodes']]
            scores.append(float(_linear(np.r_[ctx, chosen], self.weights, 'actor.column_pass').item()))
            if row_choice == len(obs['row_nodes']):
                scores[-1] = -np.inf
        return np.asarray(scores)

    def choose(self, obs):
        row = int(np.argmax(self.scores(obs)))
        col = int(np.argmax(self.scores(obs, row)))
        return row, col


def run(matrix, actor=None, initial=0, seed=17, tolerance=1e-8, random_admission=False):
    """Classical DO or local learned admission, with identical initialization."""
    rng = np.random.default_rng(seed)
    s = state(matrix, [initial], [initial])
    started = time.perf_counter()
    trace = []
    touched = set()
    while True:
        # Matrix-entry access accounting, not simulated payoff-query savings:
        # the empirical matrix was already measured before this solver runs.
        touched.update((i, j) for i in range(len(s.x)) for j in np.flatnonzero(s.y))
        touched.update((i, j) for i in np.flatnonzero(s.x) for j in range(len(s.y)))
        trace.append({'gap': s.gap, 'rows': list(s.rows), 'columns': list(s.columns)})
        if s.gap <= tolerance:
            break
        if len(trace) > sum(s.matrix.shape)-1:
            raise AssertionError('Finite-admission bound exceeded')
        if actor is None and not random_admission:
            r = int(np.argmax(s.row_values)); c = int(np.argmin(s.column_values))
            r = None if r in s.rows else r
            c = None if c in s.columns else c
        else:
            sets = candidates(s, rng)
            obs = actor_input(s, sets)
            local_r, local_c = s.rows+sets[0], s.columns+sets[1]
            touched.update((i, j) for i in local_r for j in local_c)
            if random_admission:
                pairs = [(i, j) for i in range(len(sets[0])+1) for j in range(len(sets[1])+1)
                         if (i < len(sets[0]) or j < len(sets[1]))]
                ri, ci = pairs[int(rng.integers(len(pairs)))]
            else:
                ri, ci = actor.choose(obs)
            r = sets[0][ri] if ri < len(sets[0]) else None
            c = sets[1][ci] if ci < len(sets[1]) else None
        if r is None and c is None:
            raise AssertionError('An admission must add a strategy')
        s = state(s.matrix, s.rows+([] if r is None else [r]), s.columns+([] if c is None else [c]))
    return {'x': s.x.tolist(), 'y': s.y.tolist(), 'gap': s.gap, 'value': s.value,
            'restricted_solves': len(trace), 'admissions': len(trace)-1,
            'best_response_calls': 2*len(trace), 'unique_matrix_entries_accessed': len(touched),
            'seconds': time.perf_counter()-started, 'trace': trace}


def kuhn_matrix():
    """Independent normal-form enumeration of standard Kuhn: 64 policies each."""
    a = np.zeros((64, 64))
    # Each hand rank has two choices: opening/check-response (P0), and
    # response-to-bet/after-check opening (P1). Bits shared over hidden cards.
    for i in range(64):
        for j in range(64):
            for x in range(3):
                for y in range(3):
                    if x == y:
                        continue
                    sign = 1 if x > y else -1
                    if (i >> (2*x)) & 1:
                        value = 2*sign if (j >> (2*y)) & 1 else 1
                    elif (j >> (2*y+1)) & 1:
                        value = 2*sign if (i >> (2*x+1)) & 1 else -1
                    else:
                        value = sign
                    a[i, j] += value/6
    return a
