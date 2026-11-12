"""The job list of the jet-level batch run over one production, written to stdout for colviews.sub: one line per chunk
of at most --chunk seeds of one sample, `<sample> <input base> <seed>,<seed>,...`.

The samples are the packaged configs samples/*.yaml whose `production` is --production, and a sample's input base is
<input root>/<its `sample`>. Every seed directory found is listed, sorted; a seed with incomplete inputs becomes a
record of the batch run (docs/DECISIONS.md, D28, D29 and D31).
"""

import argparse
from importlib import resources
from pathlib import Path

from colviews.samples import SampleConfig, find_seeds, load_sample


def packaged_samples() -> list[SampleConfig]:
    """Every packaged sample config, in name order."""
    directory = resources.files("colviews") / "samples"
    names = sorted(entry.name.removesuffix(".yaml") for entry in directory.iterdir() if entry.name.endswith(".yaml"))
    return [load_sample(name) for name in names]


def job_lines(configs: list[SampleConfig], input_root: Path, chunk: int) -> list[str]:
    """The job list's lines: the samples in the order given, each sample's seeds in order, chunked within the sample."""
    lines = []
    for config in configs:
        input_base = input_root / config.sample
        seeds = find_seeds(input_base, config)
        for start in range(0, len(seeds), chunk):
            lines.append(f"{config.name} {input_base} {','.join(map(str, seeds[start : start + chunk]))}")
    return lines


def main() -> None:
    """Parse the command line and print the job list."""
    parser = argparse.ArgumentParser(description="Write the job list of the jet-level run over one production.")
    parser.add_argument("--production", required=True, help="`production` of the sample configs to run, e.g. prod_v2")
    parser.add_argument("--input-root", type=Path, required=True, help="directory holding one directory per sample")
    parser.add_argument("--chunk", type=int, default=50, help="most seeds per job (default: 50)")
    args = parser.parse_args()
    if args.chunk < 1:
        parser.error("--chunk must be at least 1")
    configs = packaged_samples()
    chosen = [config for config in configs if config.production == args.production]
    if not chosen:
        known = ", ".join(sorted({config.production for config in configs}))
        parser.error(f"no packaged sample config has production {args.production}; these productions do: {known}")
    for line in job_lines(chosen, args.input_root, args.chunk):
        print(line)


if __name__ == "__main__":
    main()
