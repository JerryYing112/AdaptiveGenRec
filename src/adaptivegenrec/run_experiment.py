"""在 MiniOneRec 已公开的商品索引上评估 SID 前缀召回与打乱对照。"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from .dataset import count_training_popularity, load_catalog, load_split
from .evaluation import (
    TAIL_MAX_FREQUENCY,
    novelty_queries,
    summarize,
    target_frequency_groups,
    target_rank,
)
from .recall import (
    HISTORY_SIZE,
    PREFIX_DEPTHS,
    TOP_K,
    build_prefix_index,
    fill_with_popularity,
    semantic_candidates,
)


SID_QUOTAS = (10, 25, 40)
SHUFFLE_SEEDS = (42, 43, 44, 45, 46)


def shuffled_codes(item_codes, seed):
    item_ids = sorted(item_codes)
    codes = [item_codes[item] for item in item_ids]
    random.Random(seed).shuffle(codes)
    return dict(zip(item_ids, codes))


def evaluate_ranks(rows, popularity_order, item_codes, quotas):
    ranks = {quota: [] for quota in quotas}
    prefix_index = build_prefix_index(item_codes, popularity_order)
    for row in rows:
        seen = set(row.history)
        semantic = semantic_candidates(
            row.history, item_codes, prefix_index, max(quotas), seen
        )
        for quota in quotas:
            candidates = fill_with_popularity(semantic[:quota], popularity_order, seen)
            ranks[quota].append(target_rank(candidates, row.target))
    return ranks


def average_shuffles(shuffle_results):
    average = {}
    for segment in shuffle_results[0]:
        results = [run[segment] for run in shuffle_results]
        average[segment] = {
            name: sum(row[name] for row in results) / len(results)
            if value is not None
            else None
            for name, value in results[0].items()
            if name != "queries"
        }
        average[segment]["queries"] = results[0]["queries"]
    return average


def run(data_dir):
    item_codes = load_catalog(data_dir, min_code_length=max(PREFIX_DEPTHS))
    train = load_split(data_dir / "train.csv", item_codes)
    if not train:
        raise ValueError("训练集为空")
    frequency = count_training_popularity(train)
    popularity_order = sorted(item_codes, key=lambda item: (-frequency[item], item))

    valid_all = load_split(data_dir / "valid.csv", item_codes)
    valid = novelty_queries(valid_all, len(item_codes), top_k=TOP_K)
    valid_baseline = [
        target_rank(
            fill_with_popularity([], popularity_order, set(row.history)), row.target
        )
        for row in valid
    ]
    valid_positions = range(len(valid))
    valid_results = {
        quota: summarize(ranks, valid_baseline, valid_positions)
        for quota, ranks in evaluate_ranks(
            valid, popularity_order, item_codes, SID_QUOTAS
        ).items()
    }
    selected_quota = max(
        SID_QUOTAS,
        key=lambda quota: (
            valid_results[quota]["recall_at_50"],
            valid_results[quota]["ndcg_at_50"],
            -quota,
        ),
    )

    test_all = load_split(data_dir / "test.csv", item_codes)
    test = novelty_queries(test_all, len(item_codes), top_k=TOP_K)
    baseline = [
        target_rank(
            fill_with_popularity([], popularity_order, set(row.history)), row.target
        )
        for row in test
    ]
    groups = target_frequency_groups(test, frequency)
    real_ranks = evaluate_ranks(test, popularity_order, item_codes, (selected_quota,))[
        selected_quota
    ]
    real = {
        name: summarize(real_ranks, baseline, positions)
        for name, positions in groups.items()
    }
    shuffles = {}
    for seed in SHUFFLE_SEEDS:
        codes = shuffled_codes(item_codes, seed)
        ranks = evaluate_ranks(test, popularity_order, codes, (selected_quota,))[
            selected_quota
        ]
        shuffles[seed] = {
            name: summarize(ranks, baseline, positions)
            for name, positions in groups.items()
        }

    code_counts = Counter(item_codes.values())
    return {
        "data": {
            "catalog_items": len(item_codes),
            "catalog_items_with_training_activity": len(frequency),
            "items_sharing_a_full_sid": sum(
                count for count in code_counts.values() if count > 1
            ),
            "training_rows": len(train),
            "training_users": len({row.user for row in train}),
            "distinct_training_user_item_pairs": sum(frequency.values()),
            "validation_rows": len(valid_all),
            "validation_repeat_targets_excluded": len(valid_all) - len(valid),
            "test_rows": len(test_all),
            "test_repeat_targets_excluded": len(test_all) - len(test),
            "test_novel_targets_without_training_activity": sum(
                frequency[row.target] == 0 for row in test
            ),
        },
        "settings": {
            "top_k": TOP_K,
            "history_size": HISTORY_SIZE,
            "prefix_depths": PREFIX_DEPTHS,
            "candidate_quotas": SID_QUOTAS,
            "selected_semantic_quota": selected_quota,
            "popularity_measure": "distinct_training_users",
            "tail_max_training_frequency": TAIL_MAX_FREQUENCY,
        },
        "validation": {
            "popularity": summarize(valid_baseline, valid_baseline, valid_positions),
            "semantic_by_quota": valid_results,
        },
        "test": {
            "popularity": {
                name: summarize(baseline, baseline, positions)
                for name, positions in groups.items()
            },
            "popularity_plus_sid": real,
            "popularity_plus_shuffled_sid_mean": average_shuffles(
                list(shuffles.values())
            ),
            "shuffled_sid_by_seed": shuffles,
        },
    }


def main():
    root = Path.cwd()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=root / "data")
    parser.add_argument(
        "--output", type=Path, default=root / "results" / "metrics.json"
    )
    args = parser.parse_args()
    result = run(args.data_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    for name, groups in result["test"].items():
        if name == "shuffled_sid_by_seed":
            continue
        overall = groups["all"]
        print(
            f"{name:36} Recall@50={overall['recall_at_50']:.4f}  NDCG@50={overall['ndcg_at_50']:.4f}"
        )
    print(f"结果文件 {args.output}")


if __name__ == "__main__":
    main()
