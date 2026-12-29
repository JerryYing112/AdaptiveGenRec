"""User-disjoint nested ranking labels and a pre-generation gate."""

import math
from itertools import combinations

import numpy as np
from .recall import HISTORY_SIZE, score_itemcf
from .ranker import fit, score, plan, apply_plan, FOLDS, KEEP, K
from .evaluation import TAIL_MAX_FREQUENCY

PRE_FEATURES = (
    "log_length",
    "recent_focus",
    "recent_mean_log_pop",
    "last_log_pop",
    "last_tail",
    "last_cold",
    "unique_prefix_ratio",
    "cf_sid_overlap",
    "cf_top_strength",
    "cf_head_share",
    "cf_coverage",
    "base_mean_log_pop",
    "swappable_before_generation",
    "tail_cf_strength",
    "agreement_top5",
)


def before(history, fixed, cat, pop, cf):
    """使用最近五件、训练共现及传统列表，不访问生成结果。"""
    recent = history[-HISTORY_SIZE:][::-1]
    last = recent[0]
    scores = score_itemcf(recent, set(history), cf)
    base = fixed["traditional"]
    a, b = fixed["itemcf"], fixed["official"]
    strength = [scores.get(i, 0.0) for i in a]

    def logpop(i):
        return math.log1p(pop.get(i, 0))

    return [
        math.log1p(len(history)),
        sum(cat[i][0] == cat[last][0] for i in recent) / len(recent),
        sum(map(logpop, recent)) / len(recent),
        logpop(last),
        int(0 < pop.get(last, 0) <= TAIL_MAX_FREQUENCY),
        int(last not in pop),
        len(set(cat[i][0] for i in recent)) / len(recent),
        len(set(a) & set(b)) / K,
        math.log1p(100 * max(strength)),
        max(strength) / max(1.0e-12, sum(strength)),
        sum(s > 0 for s in strength) / K,
        sum(map(logpop, base)) / K,
        sum(pop[i] > TAIL_MAX_FREQUENCY for i in base[KEEP:]),
        math.log1p(100 * sum(scores.get(i, 0.0) for i in base[KEEP:]) / (K - KEEP)),
        len(set(a[:5]) & set(b[:5])) / 5,
    ]


def binary_fit(x, y):
    # 事件全缺失时仍能为新请求给出平滑常数。
    if y.sum() == 0 or y.sum() == len(y):
        p = (float(y.sum()) + 0.5) / (len(y) + 1.0)
        return dict(
            mean=[0.0] * x.shape[1],
            scale=[1.0] * x.shape[1],
            weights=[math.log(p / (1 - p))] + [0.0] * x.shape[1],
            examples=len(y),
            positives=int(y.sum()),
        )
    return fit(x, y)


def action(offer, model):
    probabilities = score(offer.x, model)
    pairs, n = plan(offer, probabilities, True)
    return apply_plan(offer.base, pairs, n), pairs, n


def gate_scores(x, models):
    gain = score(x, models["gain"])
    loss = score(x, models["loss"])
    return gain, loss, gain - loss


def cross_fit(x, offers, targets, folds, progress=None):
    """外折留给最终评估。内折产生路由标签，内层打分也不接触外折。"""
    assert len(x) == len(offers) == len(targets) == len(folds)
    assert set(folds) == set(range(FOLDS))
    matrix = np.concatenate([o.x for o in offers])
    y = np.array(
        [int(i == t) for o, t in zip(offers, targets) for i in o.items()], dtype=float
    )
    owner = np.repeat(np.arange(len(offers)), [len(o.x) for o in offers])

    def candidate_model(excluded):
        use = ~np.isin(folds[owner], list(excluded))
        return binary_fit(matrix[use], y[use])

    deltas = np.full((FOLDS, len(targets)), np.nan)
    for f, g in combinations(range(FOLDS), 2):
        ranker = candidate_model((f, g))
        for outer, inner in [(f, g), (g, f)]:
            for j in np.flatnonzero(folds == inner):
                base = offers[j].base
                items, _, _ = action(offers[j], ranker)
                deltas[outer, j] = int(targets[j] in items) - int(targets[j] in base)
    if progress:
        progress("nested labels")
    models = []
    for f in range(FOLDS):
        use = folds != f
        assert np.isfinite(deltas[f, use]).all() and np.isnan(deltas[f, ~use]).all()
        models.append(
            dict(
                ranker=candidate_model((f,)),
                fold=f,
                training_queries=int(use.sum()),
                inner_excluded=[f],
            )
        )
    return models, deltas


def relative_gate(x, folds, qlabels, plabels):
    # 两路内折标签都以传统为参照。相减后即为同一请求用 Qwen 替代热门的成败。
    v = np.full(len(x), np.nan)
    models = []
    for k in range(FOLDS):
        train = folds != k
        d = qlabels[k, train] - plabels[k, train]
        assert np.isfinite(d).all() and set(d) <= {-1, 0, 1}
        m = dict(
            fold=k,
            gain=binary_fit(x[train], (d == 1).astype(float)),
            loss=binary_fit(x[train], (d == -1).astype(float)),
        )
        models.append(m)
        v[~train] = gate_scores(x[~train], m)[2]
    assert np.isfinite(v).all()
    return v, models
