"""Independent IRO-PRM+ learner, Li and Huang (2026), arXiv:2611.36410v1.

Implements equations (1)--(3), including the *unclipped* played vector in the
accumulation. A caller must play before observing a utility vector. Predictions
are the previous observed utilities; no second payoff evaluation is requested.
The matrix-game convergence theorem is not a full-poker guarantee.
"""
import numpy as np


def probabilities(positive):
    """Normalize without an absolute cutoff that would break scale invariance."""
    total = positive.sum(axis=-1, keepdims=True)
    return np.divide(positive, total, out=np.full_like(positive, 1 / positive.shape[-1]),
                     where=total > 0)


def equal_norm_shift(regret, prediction):
    """Return unclipped v with ||[v]+||_2 = ||regret||_2, row by row.

    Sort the actions, solve the quadratic for each possible active prefix, and
    choose the prefix containing its root. Centering and radius scaling avoid
    cancellation from common utility offsets. Zero-regret rows ignore forecasts
    as required by the paper's initialization rule.
    """
    regret = np.asarray(regret, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    if regret.ndim != 2 or prediction.shape != regret.shape or regret.shape[-1] == 0:
        raise ValueError('Expected matching, nonempty (information sets, actions) arrays')
    if not np.isfinite(regret).all() or not np.isfinite(prediction).all() or (regret < 0).any():
        raise ValueError('Regrets must be finite and nonnegative; predictions must be finite')
    radius = np.hypot.reduce(regret, axis=1)
    active = radius > 0
    result = np.zeros_like(regret)
    if not active.any():
        return result
    a = (regret[active] + prediction[active]) / radius[active, None]
    a -= a.max(axis=1, keepdims=True)
    ordered = np.sort(a, axis=1)[:, ::-1]
    count = np.arange(1, a.shape[1] + 1)
    sums = ordered.cumsum(axis=1)
    variance_sum = np.maximum((ordered * ordered).cumsum(axis=1) - sums * sums / count, 0)
    discriminant = (1 - variance_sum) / count
    roots = sums / count - np.sqrt(np.maximum(discriminant, 0))
    next_action = np.concatenate((ordered[:, 1:], np.full((len(a), 1), -np.inf)), axis=1)
    valid = ((discriminant >= -1e-12) & (roots <= ordered + 1e-12)
             & (roots >= next_action - 1e-12))
    if not valid.any(axis=1).all():
        raise FloatingPointError('Could not resolve the equal-norm shift')
    shift = roots[np.arange(len(a)), valid.argmax(axis=1)]
    result[active] = (a - shift[:, None]) * radius[active, None]
    return result


class IRORegretMatcher:
    """One single-call learner per row; utilities are maximization payoffs."""
    def __init__(self, regret):
        self.regret = regret
        self.previous_utility = np.zeros_like(regret)
        self.prediction = np.zeros_like(regret)
        self.unclipped = np.zeros_like(regret)
        self.played = probabilities(regret)
        self.play()

    def play(self):
        self.prediction[:] = self.previous_utility
        self.prediction[~self.regret.any(axis=1)] = 0
        self.unclipped[:] = equal_norm_shift(self.regret, self.prediction)
        self.played = probabilities(np.maximum(self.unclipped, 0))
        return self.played

    def observe(self, utility):
        utility = np.asarray(utility, dtype=float)
        if utility.shape != self.regret.shape or not np.isfinite(utility).all():
            raise ValueError('Utility must be a finite vector for every information set')
        difference = utility - self.prediction
        correction = difference - (difference * self.played).sum(axis=1, keepdims=True)
        self.regret[:] = np.maximum(self.unclipped + correction, 0)
        self.previous_utility[:] = utility
