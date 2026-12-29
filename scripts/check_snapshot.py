"""Compare a local research snapshot with both aggregate reports. No weights needed."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from summarize import summarize

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def check(name, actual):
    if read(ROOT / "reports" / f"{name}.json") != actual:
        raise SystemExit(
            f"{name} differs from reference. Check inputs, environment and code."
        )
    print(f"{name}: matches reference", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "snapshot", type=Path, help="Root containing data/, data_office/ and results/"
    )
    args = parser.parse_args()
    root = args.snapshot.resolve()

    def run(*args):
        subprocess.run([sys.executable, *args], check=True)

    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        run(ROOT / "scripts/prepare_data.py", root / "data", work / "industrial")
        run(
            ROOT / "scripts/prepare_data.py",
            root / "data_office",
            work / "office",
            "--office",
        )
        run(
            ROOT / "scripts/leave_last.py",
            "--source",
            work / "industrial",
            "--dest",
            work / "leave_last",
        )
        for dataset in ("industrial", "office", "leave_last"):
            run(
                "-m",
                "adaptivegenrec.run_improvement",
                "--data-dir",
                work / dataset,
                "--output",
                work / f"{dataset}.json",
            )
        run(
            "-m",
            "adaptivegenrec.run_experiment",
            "--data-dir",
            work / "industrial",
            "--output",
            work / "shuffle.json",
        )
        check("retrieval", summarize(work))

        # The first 704 validation predictions were saved in two earlier pilots.
        r = root / "results"
        v = r / "incremental_value"
        valid = read(v / "new_beams.json")
        for folder in (r / "grpo_pilot", r / "grpo_pilot/confirmation"):
            valid.extend(read(folder / "s800_valid.json"))
        (work / "valid.json").write_text(
            json.dumps(sorted(valid, key=lambda row: row["index"]))
        )
        (work / "test.json").write_bytes((v / "test/beams.json").read_bytes())
        run(
            "-m",
            "adaptivegenrec.replay",
            "--data-dir",
            work / "industrial",
            "--cache",
            work,
            "--output",
            work / "routing.json",
        )
        check("routing", read(work / "routing.json"))


if __name__ == "__main__":
    main()
