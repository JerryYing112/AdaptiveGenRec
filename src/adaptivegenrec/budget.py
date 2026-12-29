"""Offline, matched-rate comparisons. Evaluate outcomes only after assigning calls."""

import numpy as np

FRACTIONS = (0, 0.10, 0.25, 0.50, 0.75, 0.90, 1)


def select(scores, folds, fraction):
    """Reproduce the budget sweep: round separately per fold; stable row-order ties."""
    scores, folds = np.asarray(scores), np.asarray(folds)
    if scores.ndim != 1 or scores.shape != folds.shape or not len(scores):
        raise ValueError("Expected non-empty, aligned vectors")
    if not 0 <= fraction <= 1 or not np.isfinite(scores).all():
        raise ValueError("Invalid budget or score")
    chosen = np.zeros(len(folds), bool)
    rates = np.empty(len(folds))
    for f in np.unique(folds):
        ids = np.flatnonzero(folds == f)
        k = round(fraction * len(ids))
        chosen[ids[np.argsort(-scores[ids], kind="stable")[:k]]] = True
        rates[ids] = k / len(ids)
    return chosen, rates


def interval(delta, clusters, draws=10000, seed=20261225):
    """Resample whole clusters. Reweight by request count, keep original fold rates."""
    _, labels = np.unique(clusters, return_inverse=True)
    count = np.bincount(labels)
    total = np.bincount(labels, weights=delta)
    rng = np.random.default_rng(seed)
    samples = []
    for offset in range(0, draws, 128):
        ix = rng.integers(len(count), size=(min(128, draws - offset), len(count)))
        samples.extend(total[ix].sum(1) / count[ix].sum(1))
    return np.round(100 * np.quantile(samples, [0.025, 0.975]), 4).tolist()


def summary(scores, folds, base, qwen, hot, fraction, *, users=None, targets=None):
    chosen, rate = select(scores, folds, fraction)
    base, qwen, hot = (np.asarray(a, dtype=bool) for a in (base, qwen, hot))
    if any(a.shape != chosen.shape for a in (base, qwen, hot)):
        raise ValueError("Outcome length mismatch")
    hit = np.where(chosen, qwen, hot)
    expected = rate * qwen + (1 - rate) * hot
    delta = hit - expected
    change = hit.astype(int) - hot
    result = dict(
        budget=fraction,
        calls=int(chosen.sum()),
        hits=int(hit.sum()),
        hr20=round(float(hit.mean()), 7),
        random_hits=round(float(expected.sum()), 4),
        delta_pp=round(float(delta.mean() * 100), 5),
        recovered_net_vs_hot=int(change[~base].sum()),
        retained_net_vs_hot=int(change[base].sum()),
    )
    # Stream order reproduces the original paired cluster audit.
    rng = np.random.default_rng(20261225)
    for name, group in [("item", targets), ("user", users)]:
        if group is not None:
            result[name + "_ci95_pp"] = interval(delta, group, seed=rng)
    return result
