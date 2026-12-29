"""Leave out the last two rows per eligible user. Assumes inputs are already ordered."""

import argparse
import csv
import shutil
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data"))
    parser.add_argument("--dest", type=Path, default=Path("data_time"))
    args = parser.parse_args()
    source_dir, dest = args.source, args.dest
    if dest.exists():
        parser.error("Choose an unused destination")
    with (source_dir / "train.csv").open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames
        rows = list(reader)
    by_user = defaultdict(list)
    for row in rows:
        by_user[row["user_id"]].append(row)

    train, valid, test = [], [], []
    split_users = 0
    for user, group in by_user.items():
        if len(group) >= 3:
            train.extend(group[:-2])
            valid.append(group[-2])
            test.append(group[-1])
            split_users += 1
        else:
            train.extend(group)

    dest.mkdir(exist_ok=True)
    shutil.copyfile(source_dir / "index.json", dest / "index.json")
    for name, data in (("train.csv", train), ("valid.csv", valid), ("test.csv", test)):
        with (dest / name).open("w", encoding="utf-8", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=fields)
            writer.writeheader()
            writer.writerows(data)
    print(
        f"users={len(by_user)}, split_users={split_users}, "
        f"train_rows={len(train)}, valid_rows={len(valid)}, test_rows={len(test)}"
    )
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
