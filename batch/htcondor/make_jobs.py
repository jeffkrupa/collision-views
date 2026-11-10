"""The job list of the jet-level batch run, written to stdout for colviews.sub: one line per chunk of at most --chunk
seeds of one sample, `<sample> <input base> <seed>,<seed>,...`.

The samples are the packaged configs samples/prod100k_v1_*.yaml, and a sample's input base is
<input root>/<its `sample`>. Every seed directory found is listed, sorted; a seed with incomplete inputs becomes a
record of the batch run (docs/DECISIONS.md, D28 and D29).
"""

import argparse
from importlib import resources
from pathlib import Path

from colviews.samples import find_seeds, load_sample

PRODUCTION = "prod100k_v1"


def job_lines(input_root: Path, chunk: int) -> list[str]:
    """The job list's lines: the samples in name order, each sample's seeds in order, chunked within the sample."""
    names = sorted(
        entry.name.removesuffix(".yaml")
        for entry in (resources.files("colviews") / "samples").iterdir()
        if entry.name.startswith(f"{PRODUCTION}_") and entry.name.endswith(".yaml")
    )
    lines = []
    for name in names:
        config = load_sample(name)
        input_base = input_root / config.sample
        seeds = find_seeds(input_base, config)
        for start in range(0, len(seeds), chunk):
            lines.append(f"{name} {input_base} {','.join(map(str, seeds[start : start + chunk]))}")
    return lines


def main() -> None:
    """Parse the command line and print the job list."""
    parser = argparse.ArgumentParser(description=f"Write the job list of the jet-level run over {PRODUCTION}.")
    parser.add_argument("--input-root", type=Path, required=True, help="directory holding one directory per sample")
    parser.add_argument("--chunk", type=int, default=50, help="most seeds per job (default: 50)")
    args = parser.parse_args()
    if args.chunk < 1:
        parser.error("--chunk must be at least 1")
    for line in job_lines(args.input_root, args.chunk):
        print(line)


if __name__ == "__main__":
    main()
