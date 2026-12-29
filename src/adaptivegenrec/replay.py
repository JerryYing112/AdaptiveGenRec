"""Fit on validation predictions and replay two policies on held-out requests."""

import argparse
import ast
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from .dataset import count_training_popularity, load_catalog, load_split
from .recall import (
    build_itemcf_neighbors,
    build_prefix_index,
    fill_with_popularity,
    ranked_recall_sources,
    reciprocal_rank_fusion,
)
from .ranker import fold, K, make_offer
from .routing import before, action, gate_scores, cross_fit, relative_gate
from .budget import FRACTIONS, summary


def expand(beam, catalog, groups, history, pop):
    """One SID can match many items. Split its mass over unseen train items."""
    paths = [catalog[i] for i in beam["items"]]
    scores = beam["logp"]
    if (
        len(set(paths)) != 32
        or len(paths) != 32
        or len(scores) != 32
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected 32 distinct paths with finite log scores")
    if sorted(scores, reverse=True) != scores or scores[0] > 0 or scores[-1] <= -1e9:
        raise ValueError("Unexpected path scores")
    mass = {}
    for p, s in zip(paths, scores):
        eligible = [i for i in groups.get(p, ()) if i not in history]
        denom = sum(pop[i] for i in eligible)
        for i in eligible:
            mass[i] = s + math.log(pop[i] / denom)
    return sorted(mass, key=mass.get, reverse=True)[:K], mass


class Catalog:
    def __init__(self, folder):
        self.codes = load_catalog(folder, min_code_length=3)
        train = load_split(folder / "train.csv", self.codes)
        self.pop = count_training_popularity(train)
        self.order = sorted(self.pop, key=lambda i: (-self.pop[i], i))
        self.ranks = {x: j for j, x in enumerate(self.order)}
        self.index = build_prefix_index(self.codes, self.order)
        self.cf = build_itemcf_neighbors(train, self.pop)
        self.groups = defaultdict(list)
        total = sum(self.pop.values())
        self.hot = {i: math.log(self.pop[i] / total) for i in self.order}
        for item in self.order:
            self.groups[self.codes[item]].append(item)
        self.titles = {}
        with (folder / "train.csv").open(encoding="utf8", newline="") as source:
            for raw, row in zip(csv.DictReader(source), train, strict=True):
                names = ast.literal_eval(raw["history_item_title"]) + [
                    raw["item_title"]
                ]
                for i, name in zip((*row.history, row.target), names, strict=True):
                    if self.titles.setdefault(i, name) != name:
                        raise ValueError("Inconsistent title in training data")

    def prepare(self, history):
        sid, cf, _ = ranked_recall_sources(
            history, self.codes, self.index, self.cf, self.ranks
        )

        def complete(items):
            return fill_with_popularity(items, self.order, set(history))[:K]

        a, b = complete(sid), complete(cf)
        base = reciprocal_rank_fusion(a, b, 10, 0.5, self.ranks)[:K]
        fixed = dict(official=a, itemcf=b, traditional=base)
        return fixed, before(history, fixed, self.codes, self.pop, self.cf)

    def offers(self, history, fixed, beam):
        generated, weights = expand(beam, self.codes, self.groups, history, self.pop)
        hot = [i for i in self.order[: K + len(history)] if i not in history][:K]
        if len(generated) != K or len(hot) != K:
            raise ValueError("Insufficient unseen candidates for Top 20")

        def offer(pool, mass):
            return make_offer(
                history, fixed, pool, mass, self.pop, self.cf, self.codes, self.titles
            )

        return (
            offer(generated, weights),
            offer(hot, {i: self.hot[i] for i in hot}),
            generated,
        )


def replay(folder, cache, split, context, trained=None):
    rows = load_split(folder / f"{split}.csv", context.codes)
    ids = [i for i, r in enumerate(rows) if r.target not in r.history]
    beams = json.loads((cache / f"{split}.json").read_text())
    if ids != [b["index"] for b in beams]:
        raise ValueError(
            f"{split}: cache indices must match all eligible rows in order"
        )
    data = [rows[i] for i in ids]
    users = np.array([r.user for r in data])
    folds = np.array([fold(u) for u in users])
    targets = np.array([r.target for r in data])
    fixed, features = zip(*(context.prepare(r.history) for r in data))
    x = np.array(features)
    q, p, generated = zip(
        *(
            context.offers(r.history, b, z)
            for r, b, z in zip(data, fixed, beams, strict=True)
        )
    )
    if split == "valid" and trained is None:
        qm, ql = cross_fit(x, q, targets, folds)
        pm, pl = cross_fit(x, p, targets, folds)
        scores, gate = relative_gate(x, folds, ql, pl)
        trained = qm, pm, gate
    elif split == "test" and trained is not None:
        qm, pm, gate = trained
        scores = np.full(len(x), np.nan)
        for k, model in enumerate(gate):
            scores[folds == k] = gate_scores(x[folds == k], model)[2]
    else:
        raise ValueError("Only validation can fit a policy")

    def hits(lists):
        return np.array([t in seq for t, seq in zip(targets, lists, strict=True)])

    def rerank(offers, models):
        return hits(
            action(o, models[k]["ranker"])[0]
            for o, k in zip(offers, folds, strict=True)
        )

    base = hits(b["traditional"] for b in fixed)
    qh, ph = rerank(q, qm), rerank(p, pm)
    curve = []
    for fraction in FRACTIONS:
        groups = (
            dict(users=users, targets=targets)
            if split == "test" and fraction in (0.25, 0.5)
            else {}
        )
        curve.append(summary(scores, folds, base, qh, ph, fraction, **groups))
    return trained, dict(
        queries=len(ids),
        users=len(set(users)),
        base_hits=int(base.sum()),
        generator_hits=int(hits(generated).sum()),
        curve=curve,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, default=Path("outputs/beams"))
    parser.add_argument("--output", type=Path, default=Path("outputs/routing.json"))
    args = parser.parse_args()
    context = Catalog(args.data_dir)
    trained, valid = replay(args.data_dir, args.cache, "valid", context)
    selected = max(valid["curve"], key=lambda r: (r["hits"], -r["calls"]))["budget"]
    _, test = replay(args.data_dir, args.cache, "test", context, trained)
    report = dict(valid=valid, validation_pick=selected, test=test)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("Validation pick:", selected)
    for row in test["curve"]:
        print(row)


if __name__ == "__main__":
    main()
