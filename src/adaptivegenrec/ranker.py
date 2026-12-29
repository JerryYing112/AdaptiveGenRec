"""Candidate scores, protected slots and the replacement plan."""

import hashlib
import math
from dataclasses import dataclass

import numpy as np
from .evaluation import TAIL_MAX_FREQUENCY
from .recall import score_itemcf

K, KEEP = 20, 10
FOLDS = 5
RIDGE = 10.0
FEATURES = (
    "incoming",
    "log_pop",
    "log_cf",
    "log_last_cf",
    "cf_rank",
    "sid_rank",
    "base_rank",
    "gen_rank",
    "prefix_depth",
    "recent_prefix",
    "same_title",
    "incoming_history_len",
    "incoming_history_pop",
    "incoming_history_focus",
    "incoming_overlap",
    "item_log_mass",
    "incoming_concentration",
)
WITHOUT_CONF = len(FEATURES) - 2


def fold(user):
    return int.from_bytes(hashlib.sha256(user.encode()).digest()[:4], "big") % FOLDS


@dataclass
class Offer:
    base: list
    slots: list
    incoming: list
    x: np.ndarray
    concentration: float
    focus: float

    @property
    def capacity(self):
        return min(len(self.slots), len(self.incoming))

    def items(self):
        return [self.base[j] for j in self.slots] + self.incoming


def swappable(base, generated, pop):
    slots = [
        j
        for j in reversed(range(KEEP, K))
        if pop[base[j]] > TAIL_MAX_FREQUENCY and base[j] not in generated
    ]
    return slots, [i for i in generated if i not in base]


def make_offer(history, fixed, gen, mass, pop, cf, cat, titles):
    base = fixed["traditional"]
    slots, incoming = swappable(base, gen, pop)
    recent = history[-5:][::-1]
    cf_scores = score_itemcf(recent, set(history), cf)
    last = cf.get(recent[0], {})
    log_pop = sum(math.log1p(pop[i]) for i in recent) / len(recent)
    focus = sum(cat[i][0] == cat[recent[0]][0] for i in recent) / len(recent)
    overlap = len(set(base).intersection(gen)) / K
    strength = [math.exp(mass[i]) for i in gen]
    concentration = strength[0] / sum(strength)
    names = {titles[i] for i in history if i in titles}
    rank = [
        {i: 1 / math.sqrt(j + 1) for j, i in enumerate(lst)}
        for lst in (fixed["itemcf"], fixed["official"], base, gen)
    ]

    def features(i, new):
        matches = [sum(cat[j][:d] == cat[i][:d] for d in (1, 2, 3)) for j in recent]
        return [
            new,
            math.log1p(pop[i]),
            math.log1p(100 * cf_scores.get(i, 0)),
            math.log1p(100 * last.get(i, 0)),
            *[r.get(i, 0.0) for r in rank],
            max(matches),
            max(m / (j + 1) for j, m in enumerate(matches)),
            titles[i] in names,
            new * math.log1p(len(history)),
            new * log_pop,
            new * focus,
            new * overlap,
            mass.get(i, -16.0),
            new * concentration,
        ]

    x = [features(base[j], 0) for j in slots] + [features(i, 1) for i in incoming]
    return Offer(
        base,
        slots,
        incoming,
        np.array(x, dtype=float).reshape(-1, len(FEATURES)),
        concentration,
        focus,
    )


def sigmoid(x):
    return 1 / (1 + np.exp(-x.clip(-60, 60)))


def fit(x, y):
    """标准化 + L2 逻辑回归，截距不惩罚。保留池中没有命中的请求。"""
    mu = x.mean(0)
    scale = x.std(0).clip(min=1.0e-6)
    z = np.column_stack((np.ones(len(x)), (x - mu) / scale))
    w = np.zeros(z.shape[1])
    assert 0 < y.sum() < len(y)
    w[0] = math.log(y.sum() / (len(y) - y.sum()))
    penalty = np.diag([0.0] + [RIDGE] * x.shape[1])

    def loss(v):
        s = z @ v
        return np.logaddexp(0, s).sum() - y @ s + 0.5 * v @ penalty @ v

    for _ in range(40):
        p = sigmoid(z @ w)
        grad = z.T @ (p - y) + penalty @ w
        if np.max(np.abs(grad)) < 1.0e-6:
            break
        h = (z.T * (p * (1 - p))) @ z + penalty
        step = np.linalg.solve(h, grad)
        alpha = 1.0
        prev = loss(w)
        while loss(w - alpha * step) > prev + 1.0e-9:
            alpha *= 0.5
            assert alpha > 1.0e-9
        w -= alpha * step
    else:
        raise RuntimeError("回归未收敛")
    return dict(
        mean=mu.tolist(),
        scale=scale.tolist(),
        weights=w.tolist(),
        examples=len(y),
        positives=int(y.sum()),
    )


def score(x, params):
    w = np.asarray(params["weights"])
    z = (x[:, : len(w) - 1] - params["mean"]) / params["scale"]
    return sigmoid(z @ w[1:] + w[0])


def plan(offer, p, rerank):
    """按换入与换出的概率差求 0..capacity 的最优前缀长度。并列选较小名额。"""
    n = len(offer.slots)
    old = list(range(n))
    new = list(range(len(offer.incoming)))
    if rerank:
        old.sort(key=lambda j: p[j])
        new.sort(key=lambda j: -p[n + j])
    pairs = [
        (offer.slots[a], offer.incoming[b], float(p[n + b] - p[a]))
        for a, b in zip(old, new)
    ]
    gain = np.cumsum([0.0] + [v for _, _, v in pairs])
    return pairs, int(gain.argmax())


def apply_plan(base, pairs, q):
    if q < 0:
        raise ValueError("负名额")
    selected = pairs[:q]
    output = base.copy()
    # 按生成侧顺序填入被释放的位置，保护位置不动。
    for j, (_, item, _) in zip(sorted(j for j, _, _ in selected), selected):
        output[j] = item
    return output
