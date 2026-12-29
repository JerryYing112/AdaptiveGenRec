"""读取 MiniOneRec 的商品索引和交互切分。"""

import ast
import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class Interaction:
    user: str
    history: tuple
    target: int


def load_catalog(data_dir, *, min_code_length):
    with (data_dir / "index.json").open(encoding="utf-8") as source:
        item_codes = {
            int(item): tuple(code) for item, code in json.load(source).items()
        }
    if not item_codes or any(
        len(code) < min_code_length for code in item_codes.values()
    ):
        raise ValueError("商品索引为空或包含过短的 Semantic ID")
    return item_codes


def load_split(path, catalog):
    interactions = []
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            history = tuple(ast.literal_eval(row["history_item_id"]))
            target = int(row["item_id"])
            if target not in catalog or any(item not in catalog for item in history):
                raise ValueError(
                    f"{path.name} 第 {reader.line_num} 行的物品不在商品索引中"
                )
            interactions.append(Interaction(row["user_id"], history, target))
    return interactions


def training_items_by_user(interactions):
    # 训练历史包含重叠的滑动窗口，每个用户对同一商品只贡献一次。
    user_items = defaultdict(set)
    for row in interactions:
        user_items[row.user].update(row.history)
        user_items[row.user].add(row.target)
    return user_items


def count_training_popularity(interactions):
    user_items = training_items_by_user(interactions)
    return Counter(item for items in user_items.values() for item in items)
