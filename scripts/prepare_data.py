"""Verify a local MiniOneRec Amazon export before copying to an unused folder."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source",
        type=Path,
        help="data/Amazon from the pinned snapshot, or a flat export",
    )
    parser.add_argument("dest", type=Path)
    parser.add_argument("--office", action="store_true")
    args = parser.parse_args()
    if args.dest.exists():
        parser.error("Choose an unused destination directory")
    key = "Office_Products" if args.office else "Industrial_and_Scientific"
    manifest = json.loads(Path(__file__).with_name("inputs.json").read_text())
    files = {}
    for name, sha in manifest[key].items():
        split = Path(name).stem
        source = args.source / name
        if not source.is_file():
            pattern = f"{key}.index.json" if split == "index" else f"{key}_*.csv"
            matches = list((args.source / split).glob(pattern))
            if len(matches) != 1:
                parser.error(f"Expected one {split}/{pattern}, found {len(matches)}")
            source = matches[0]
        if hashlib.sha256(source.read_bytes()).hexdigest() != sha:
            parser.error(f"Unexpected input version: {name}")
        files[name] = source
    args.dest.mkdir(parents=True)
    for name, source in files.items():
        shutil.copyfile(source, args.dest / name)
    print(f"{key}: verified {len(files)} inputs in {args.dest}")


if __name__ == "__main__":
    main()
