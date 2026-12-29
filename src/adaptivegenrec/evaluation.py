"""新商品评估样本、单目标排名指标和目标商品分层。"""

import math
from collections import defaultdict


TAIL_MAX_FREQUENCY = 5


def novelty_queries(rows, catalog_size, *, top_k):
    # 新商品召回只考核当前可观测历史中未出现的目标。
    novel = [row for row in rows if row.target not in row.history]
    if not novel:
        raise ValueError("没有可评估的未见商品样本")
    if any(catalog_size - len(set(row.history)) < top_k for row in novel):
        raise ValueError("候选目录无法为每条评估样本提供固定预算的候选")
    return novel


def target_rank(candidates, target):
    try:
        return candidates.index(target) + 1
    except ValueError:
        return 0


def summarize(ranks, baseline, positions, reference="popularity"):
    ranked_pairs = [(ranks[i], baseline[i]) for i in positions]
    total = len(ranked_pairs)
    hits = sum(rank > 0 for rank, _ in ranked_pairs)
    return {
        "queries": total,
        "hits": hits,
        "recall_at_50": hits / total if total else None,
        "ndcg_at_50": (
            sum(1 / math.log2(rank + 1) for rank, _ in ranked_pairs if rank) / total
            if total
            else None
        ),
        f"new_hits_vs_{reference}": sum(
            rank > 0 and base == 0 for rank, base in ranked_pairs
        ),
        f"lost_hits_vs_{reference}": sum(
            rank == 0 and base > 0 for rank, base in ranked_pairs
        ),
    }


def target_frequency_groups(rows, frequency):
    return {
        "all": range(len(rows)),
        "head": [
            i
            for i, row in enumerate(rows)
            if frequency[row.target] > TAIL_MAX_FREQUENCY
        ],
        "long_tail": [
            i
            for i, row in enumerate(rows)
            if frequency[row.target] <= TAIL_MAX_FREQUENCY
        ],
    }


def ndcg(rank):
    return 1 / math.log2(rank + 1) if rank else 0.0


def paired_metrics(rows, challenger, reference, bootstrap_draws=10000):
    import numpy as np

    clusters = defaultdict(lambda: [0, 0.0, 0.0])
    added = lost = both_hit = 0
    for row in rows:
        before = row["predictions"][reference]["item_rank"]
        after = row["predictions"][challenger]["item_rank"]
        added += bool(after) and not before
        lost += bool(before) and not after
        both_hit += bool(before and after)
        cluster = clusters[row["user"]]
        cluster[0] += 1
        cluster[1] += int(bool(after)) - int(bool(before))
        cluster[2] += ndcg(after) - ndcg(before)
    by_user = np.array(list(clusters.values()))
    rng = np.random.default_rng(20261204)
    draws = rng.integers(len(clusters), size=(bootstrap_draws, len(clusters)))
    resampled = by_user[draws].sum(axis=1)
    intervals = np.quantile(resampled[:, 1:] / resampled[:, :1], [0.025, 0.975], axis=0)
    return {
        "added_hits": added,
        "lost_hits": lost,
        "both_hit": both_hit,
        "both_miss": len(rows) - added - lost - both_hit,
        "delta_hr": (added - lost) / len(rows),
        "delta_ndcg": float(by_user[:, 2].sum() / len(rows)),
        "hr_ci_95": intervals[:, 0].tolist(),
        "ndcg_ci_95": intervals[:, 1].tolist(),
        "bootstrap_users": len(clusters),
        "bootstrap_draws": bootstrap_draws,
    }
