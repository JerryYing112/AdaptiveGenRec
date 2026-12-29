"""商品召回、候选融合和热门度兜底。"""

import math
from collections import defaultdict
from itertools import combinations, islice

from .dataset import training_items_by_user


TOP_K = 50
HISTORY_SIZE = 5
PREFIX_DEPTHS = (2, 1)
RECENCY_DECAY = 0.8
DEFAULT_RRF_OFFSET = 10
DEFAULT_ITEMCF_WEIGHT = 0.5


def build_prefix_index(item_codes, popularity_order):
    index = defaultdict(list)
    for item in popularity_order:
        for depth in PREFIX_DEPTHS:
            index[item_codes[item][:depth]].append(item)
    return index


def semantic_candidates(history, item_codes, index, quota, seen):
    # 优先更长的共享前缀，其次是更近的历史行为，最后是训练热度。
    candidates = []
    selected = set(seen)
    recent = history[-HISTORY_SIZE:]
    for depth in PREFIX_DEPTHS:
        visited_prefixes = set()
        for item in reversed(recent):
            prefix = item_codes[item][:depth]
            if prefix in visited_prefixes:
                continue
            visited_prefixes.add(prefix)
            for candidate in index[prefix]:
                if candidate not in selected:
                    candidates.append(candidate)
                    selected.add(candidate)
                    if len(candidates) == quota:
                        return candidates
    return candidates


def fill_with_popularity(semantic, popularity_order, seen):
    unavailable = seen.union(semantic)
    available = (item for item in popularity_order if item not in unavailable)
    return [*semantic, *islice(available, TOP_K - len(semantic))]


def build_itemcf_neighbors(train, frequency):
    cooccurrence = defaultdict(lambda: defaultdict(float))
    for items in training_items_by_user(train).values():
        # 降低超高活跃用户给大量弱相关商品对带来的共现权重。
        contribution = 1 / math.log1p(len(items))
        for item, other in combinations(sorted(items), 2):
            cooccurrence[item][other] += contribution
            cooccurrence[other][item] += contribution
    return {
        item: {
            other: support / math.sqrt(frequency[item] * frequency[other])
            for other, support in matches.items()
        }
        for item, matches in cooccurrence.items()
    }


def rank_scores(scores, popularity_rank):
    return sorted(scores, key=lambda item: (-scores[item], popularity_rank[item]))[
        :TOP_K
    ]


def rank_weighted_sid(recent, seen, catalog, prefix_index, popularity_rank):
    prefix_scores = defaultdict(float)
    for age, item in enumerate(recent):
        for depth in PREFIX_DEPTHS:
            prefix_scores[catalog[item][:depth]] += depth * RECENCY_DECAY**age
    scores = defaultdict(float)
    for prefix, score in prefix_scores.items():
        for item in prefix_index[prefix]:
            if item not in seen:
                scores[item] += score
    return rank_scores(scores, popularity_rank)


def score_itemcf(recent, seen, neighbors):
    scores = defaultdict(float)
    for age, item in enumerate(recent):
        decay = RECENCY_DECAY**age
        for other, similarity in neighbors.get(item, {}).items():
            if other not in seen:
                scores[other] += decay * similarity
    return scores


def rank_itemcf(recent, seen, neighbors, popularity_rank):
    return rank_scores(score_itemcf(recent, seen, neighbors), popularity_rank)


def ranked_recall_sources(history, catalog, prefix_index, neighbors, popularity_rank):
    seen = set(history)
    recent = tuple(reversed(history[-HISTORY_SIZE:]))
    sid = semantic_candidates(history, catalog, prefix_index, TOP_K, seen)
    scores = score_itemcf(recent, seen, neighbors)
    return sid, rank_scores(scores, popularity_rank), scores


def reciprocal_rank_fusion(sid, itemcf, offset, itemcf_weight, popularity_rank):
    scores = defaultdict(float)
    for ranking, weight in ((sid, 1 - itemcf_weight), (itemcf, itemcf_weight)):
        for rank, item in enumerate(ranking, start=1):
            scores[item] += weight / (offset + rank)
    return rank_scores(scores, popularity_rank)
