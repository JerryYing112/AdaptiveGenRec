"""在同一离线评估口径下比较 SID、ItemCF 和排名融合策略。"""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path

from .dataset import count_training_popularity, load_catalog, load_split
from .evaluation import novelty_queries, summarize, target_frequency_groups, target_rank
from .recall import (
    HISTORY_SIZE,
    PREFIX_DEPTHS,
    RECENCY_DECAY,
    TOP_K,
    build_itemcf_neighbors,
    build_prefix_index,
    fill_with_popularity,
    rank_itemcf,
    rank_weighted_sid,
    reciprocal_rank_fusion,
    semantic_candidates,
)


QUOTAS = (25, 40, 50)
RRF_OFFSETS = (10, 30)
ITEMCF_WEIGHTS = (0.35, 0.50, 0.65)


@dataclass(frozen=True)
class Policy:
    branch: str
    quota: int
    rrf_offset: int = 0
    itemcf_weight: float = 0.0


ORIGINAL = Policy("original_sid", quota=25)


def evaluate(rows, policies, catalog, popularity_order, neighbors):
    popularity_rank = {item: rank for rank, item in enumerate(popularity_order)}
    prefix_index = build_prefix_index(catalog, popularity_order)
    ranks = {policy: [] for policy in policies}
    groups = defaultdict(list)
    for policy in ranks:
        groups[policy.branch, policy.rrf_offset, policy.itemcf_weight].append(policy)

    for row in rows:
        seen = set(row.history)
        recent = tuple(reversed(row.history[-HISTORY_SIZE:]))
        branches = {
            "original_sid": semantic_candidates(
                row.history, catalog, prefix_index, TOP_K, seen
            ),
            "weighted_sid": rank_weighted_sid(
                recent, seen, catalog, prefix_index, popularity_rank
            ),
            "itemcf": rank_itemcf(recent, seen, neighbors, popularity_rank),
        }
        for (branch, offset, weight), settings in groups.items():
            candidates = branches[branch]
            if offset:
                candidates = reciprocal_rank_fusion(
                    candidates,
                    branches["itemcf"],
                    offset,
                    weight,
                    popularity_rank,
                )
            for policy in settings:
                prediction = fill_with_popularity(
                    candidates[: policy.quota], popularity_order, seen
                )
                ranks[policy].append(target_rank(prediction, row.target))
    return ranks


def run(data_dir):
    catalog = load_catalog(data_dir, min_code_length=max(PREFIX_DEPTHS))
    train = load_split(data_dir / "train.csv", catalog)
    if not train:
        raise ValueError("训练集为空")
    frequency = count_training_popularity(train)
    neighbors = build_itemcf_neighbors(train, frequency)
    popularity_order = sorted(catalog, key=lambda item: (-frequency[item], item))

    single_branch = [
        Policy(branch, quota)
        for branch, quota in product(("original_sid", "weighted_sid", "itemcf"), QUOTAS)
    ]
    fused = [
        Policy(branch, quota, offset, weight)
        for branch, quota, offset, weight in product(
            ("original_sid", "weighted_sid"),
            QUOTAS,
            RRF_OFFSETS,
            ITEMCF_WEIGHTS,
        )
    ]
    valid = novelty_queries(
        load_split(data_dir / "valid.csv", catalog), len(catalog), top_k=TOP_K
    )
    validation_ranks = evaluate(
        valid, [*single_branch, *fused], catalog, popularity_order, neighbors
    )
    validation = {
        policy: summarize(
            ranks,
            validation_ranks[ORIGINAL],
            range(len(valid)),
            reference="original_sid",
        )
        for policy, ranks in validation_ranks.items()
    }
    selected = max(
        validation,
        key=lambda policy: (
            validation[policy]["recall_at_50"],
            validation[policy]["ndcg_at_50"],
            -policy.quota,
        ),
    )

    # 固定验证集选出的配置后才读取测试集。
    test = novelty_queries(
        load_split(data_dir / "test.csv", catalog), len(catalog), top_k=TOP_K
    )
    controls = {
        "original_sid": ORIGINAL,
        "original_sid_same_quota": replace(ORIGINAL, quota=selected.quota),
        "weighted_sid_same_quota": Policy("weighted_sid", quota=selected.quota),
        "itemcf_same_quota": Policy("itemcf", quota=selected.quota),
        "selected_original_quota": replace(selected, quota=ORIGINAL.quota),
        "selected": selected,
    }
    test_ranks = evaluate(test, controls.values(), catalog, popularity_order, neighbors)
    reference = test_ranks[ORIGINAL]
    segments = target_frequency_groups(test, frequency)
    return {
        "history_size": HISTORY_SIZE,
        "recency_decay": RECENCY_DECAY,
        "selected_policy": asdict(selected),
        "validation": [
            {"policy": asdict(policy), **metrics}
            for policy, metrics in validation.items()
        ],
        "test": {
            name: {
                "policy": asdict(policy),
                **{
                    segment: summarize(
                        test_ranks[policy],
                        reference,
                        positions,
                        reference="original_sid",
                    )
                    for segment, positions in segments.items()
                },
            }
            for name, policy in controls.items()
        },
    }


def main():
    root = Path.cwd()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=root / "data")
    parser.add_argument(
        "--output", type=Path, default=root / "results" / "improvement.json"
    )
    args = parser.parse_args()
    result = run(args.data_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    for name, groups in result["test"].items():
        overall = groups["all"]
        print(
            f"{name:28} Recall@50={overall['recall_at_50']:.4f}  NDCG@50={overall['ndcg_at_50']:.4f}"
        )
    print(f"结果文件 {args.output}")


if __name__ == "__main__":
    main()
