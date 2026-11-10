"""The check of finish.sh against what was asked for: every seed of the sample that a submission listed must have a row
in the manifest or a `convert` record. A seed whose job never delivered anything has neither, and `validate` cannot
see it.

    check_submitted.py <sample> <out>

Reads the job lists of every <out>/_batch/submission-*.txt (submit.sh), pending ones included: their jobs may have been
submitted. Prints how many seeds were asked for, and exits 1 if none was, or naming any seed with neither, at most
_MAX_SEEDS_SHOWN of them, and their count.
"""

import argparse
import sys
from pathlib import Path

import pyarrow.parquet as pq

from colviews.failures import failed_seeds

_JOB_LIST_HEADER = "job list, "  # the line of a submission record after which its job list follows (submit.sh)
_MAX_SEEDS_SHOWN = 20


def submitted_seeds(out: Path, sample: str) -> set[int]:
    """The seeds of `sample` in the job lists of every <out>/_batch/submission-*.txt, each line being
    `<sample> <input base> <seed>,<seed>,...`."""
    seeds = set()
    for record in sorted((out / "_batch").glob("submission-*.txt")):
        lines = record.read_text(encoding="utf-8").splitlines()
        header = next(index for index, line in enumerate(lines) if line.startswith(_JOB_LIST_HEADER))
        for line in lines[header + 1 :]:
            name, _, seed_list = line.split(" ")
            if name == sample:
                seeds.update(int(seed) for seed in seed_list.split(","))
    return seeds


def main() -> int:
    """Run the check; the exit status is 1 when a submitted seed has neither a manifest row nor a `convert` record."""
    parser = argparse.ArgumentParser(description="Check that every submitted seed of a sample has a trace in <out>.")
    parser.add_argument("sample", help="sample config name (samples/<name>.yaml)")
    parser.add_argument("out", type=Path, help="output directory of the batch run")
    args = parser.parse_args()

    sample_directory = args.out / args.sample
    asked = submitted_seeds(args.out, args.sample)
    if not asked:
        print(f"[finish] no {args.out}/_batch/submission-*.txt lists {args.sample}", file=sys.stderr)
        return 1
    manifest = sample_directory / "manifest.parquet"
    with_rows = set()  # no manifest when `pair` stopped before writing one; validate names that
    if manifest.exists():
        with_rows = set(pq.read_table(manifest, columns=["seed"]).column("seed").to_pylist())
    untraced = sorted(asked - with_rows - set(failed_seeds(sample_directory, "convert")))
    print(f"[finish] {len(asked)} seeds submitted for {args.sample}")
    if not untraced:
        return 0
    shown = ", ".join(map(str, untraced[:_MAX_SEEDS_SHOWN]))
    more = "" if len(untraced) <= _MAX_SEEDS_SHOWN else f" (first {_MAX_SEEDS_SHOWN} of {len(untraced)})"
    problem = f"{len(untraced)} submitted seeds have no manifest row and no convert record: {shown}{more}"
    print(f"[finish] {problem}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
