"""SLME equation (3) and EM updates, Nguyen et al., arXiv:2611.40619.

The optimizer is independent of the poker likelihood approximation. Each row
is ONE partially observed play, marginalized over its compatible hidden hands;
the latent library member is held fixed for the whole play, not each action.
"""
import numpy as np


def logsumexp(values, axis=-1):
    maximum = np.max(values, axis=axis, keepdims=True)
    finite = np.isfinite(maximum)
    centered = values - np.where(finite, maximum, 0)
    total = np.exp(centered).sum(axis=axis, keepdims=True)
    with np.errstate(divide='ignore'):
        out = np.where(finite, maximum + np.log(total), -np.inf)
    return np.squeeze(out, axis=axis)


def fit_mixture(log_likelihoods, iterations=2000, tolerance=1e-9):
    """Uniform-start maximum-likelihood EM; no hidden labels or payoff input."""
    q = np.asarray(log_likelihoods, dtype=float)
    if q.ndim != 2 or q.shape[1] < 1 or np.isnan(q).any() or np.isposinf(q).any():
        raise ValueError('Expected a finite-or-negative-infinity play-by-library log-likelihood table')
    if iterations < 1 or tolerance < 0 or not np.isfinite(tolerance):
        raise ValueError('Invalid EM budget or tolerance')
    if len(q) and not np.isfinite(q.max(axis=1)).all():
        raise ValueError('Each observation must be possible under some library member')
    weights = np.full(q.shape[1], 1 / q.shape[1])
    if not len(q):
        return {'weights': weights, 'iterations': 0, 'mean_log_likelihood': None, 'objective': []}
    # Row offsets change the objective by a constant but not its maximizer.
    offsets = q.max(axis=1)
    q = np.exp(q - offsets[:, None])
    curve = []
    for step in range(iterations):
        joint = q * weights
        denominator = joint.sum(axis=1)
        objective = float((np.log(denominator) + offsets).mean())
        curve.append(objective)
        updated = (joint / denominator[:, None]).mean(axis=0)
        updated /= updated.sum()
        if np.max(np.abs(updated - weights)) < tolerance:
            weights = updated
            break
        weights = updated
    objective = float((np.log(q @ weights) + offsets).mean())
    curve.append(objective)
    return {'weights': weights, 'iterations': step + 1,
            'mean_log_likelihood': objective, 'objective': curve}
