"""合法 SID 路径、冲突映射及 ItemCF 的条件前缀先验。"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import log


@dataclass(frozen=True)
class SidTrie:
    children: dict
    item_paths: dict
    item_counts_by_prefix: Counter
    representative_items: dict

    @classmethod
    def build(cls, item_paths, training_frequency):
        if not item_paths or any(not path for path in item_paths.values()):
            raise ValueError("SID 路径应包含至少一个 token")
        children = defaultdict(set)
        item_counts = Counter()
        path_items = defaultdict(list)
        for item, path in item_paths.items():
            path_items[path].append(item)
            item_counts.update(path[:depth] for depth in range(len(path) + 1))
            for depth, token in enumerate(path):
                children[path[:depth]].add(token)
        return cls(
            {prefix: tuple(sorted(tokens)) for prefix, tokens in children.items()},
            item_paths,
            item_counts,
            {
                path: min(items, key=lambda item: (-training_frequency[item], item))
                for path, items in path_items.items()
            },
        )


@dataclass(frozen=True)
class PrefixPrior:
    uniform_per_item: float
    item_counts_by_prefix: Counter
    extra_mass_by_prefix: dict

    def mass(self, prefix):
        return self.uniform_per_item * self.item_counts_by_prefix[
            prefix
        ] + self.extra_mass_by_prefix.get(prefix, 0)

    def log_probability(self, prefix, token):
        return log(self.mass((*prefix, token)) / self.mass(prefix))


def build_prefix_prior(trie, itemcf_scores, mixture):
    if not 0 < mixture < 1:
        raise ValueError("先验混合系数应位于 0 和 1 之间")
    total = sum(itemcf_scores.values())
    if not total:
        return None
    uniform_per_item = (1 - mixture) / len(trie.item_paths)
    extra_mass = defaultdict(float)
    for item, score in itemcf_scores.items():
        path = trie.item_paths[item]
        for depth in range(len(path) + 1):
            extra_mass[path[:depth]] += mixture * score / total
    return PrefixPrior(uniform_per_item, trie.item_counts_by_prefix, extra_mass)


def collect_predictions(beams, trie, eos_token, cutoff):
    valid_paths = []
    for sequence in beams:
        if eos_token not in sequence:
            continue
        path = tuple(sequence[: sequence.index(eos_token) + 1])
        if path in trie.representative_items:
            valid_paths.append(path)
    unique_paths = list(dict.fromkeys(valid_paths))[:cutoff]
    items = [trie.representative_items[path] for path in unique_paths]
    return unique_paths, items, len(beams) - len(valid_paths)
