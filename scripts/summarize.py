"""Keep only aggregate metrics from the Top-50 experiments."""

import json
import sys
from pathlib import Path


def summarize(folder):
    result = {}
    for name in ("industrial", "office", "leave_last"):
        source = json.loads((folder / f"{name}.json").read_text())
        result[name] = dict(
            selected=source["selected_policy"],
            test={
                k: dict(
                    hits=v["all"]["hits"],
                    queries=v["all"]["queries"],
                    recall=v["all"]["recall_at_50"],
                    long_tail_hits=v["long_tail"]["hits"],
                )
                for k, v in source["test"].items()
            },
        )
    shuffle = json.loads((folder / "shuffle.json").read_text())["test"]
    result["industrial_controls"] = {
        k: v["all"]["recall_at_50"]
        for k, v in shuffle.items()
        if k != "shuffled_sid_by_seed"
    }
    return result


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2))
