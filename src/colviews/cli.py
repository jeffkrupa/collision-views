"""The `colviews` command line: `convert` turns input files into per-source Parquet, `pair` builds the manifest."""

import argparse
import sys
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

import awkward as ak
import numpy as np

from colviews.pairing import EventKey, build_manifest, write_manifest
from colviews.samples import SampleConfig, find_seeds, load_sample, read_generation_provenance
from colviews.schema import load_schema
from colviews.sources import READERS
from colviews.writers.parquet import provenance_metadata, write_chunks

_MAX_KEYS_SHOWN = 20  # problem keys printed per list; pairing_report.json has them all


def _log(message: str) -> None:
    print(message, file=sys.stderr)


def _with_seed(chunks: Iterable[ak.Array], seed: int) -> Iterator[ak.Array]:
    """The reader's chunks with the int64 `seed` field added: readers know nothing about seeds (docs/DESIGN.md)."""
    for chunk in chunks:
        yield ak.with_field(chunk, np.full(len(chunk), seed, dtype=np.int64), "seed")


def _convert_seed(config: SampleConfig, seed: int, input_base: Path, out: Path, step_size: int) -> None:
    """Convert one seed's input files, skipping any source whose output exists."""
    seed_directory = input_base / config.seed_directory.format(seed=seed)
    for source, input_file in config.sources.items():
        output = out / config.name / source / f"seed{seed}.parquet"
        if output.exists():
            _log(f"skipped {output}: already exists")
            continue
        metadata = provenance_metadata(config, seed, read_generation_provenance(seed_directory, config), input_file)
        chunks = READERS[source](str(seed_directory / input_file), load_schema(source), step_size)
        n_events = write_chunks(_with_seed(chunks, seed), output, metadata)
        _log(f"wrote {output}: {n_events} events")


def _run_convert(args: argparse.Namespace) -> int:
    config = load_sample(args.sample)
    seeds = args.seeds or find_seeds(args.input_base, config)
    if not seeds:
        _log(f"no seed directory matching {config.seed_directory!r} under {args.input_base}")
        return 1
    for seed in seeds:
        _convert_seed(config, seed, args.input_base, args.out, args.step_size)
    return 0


def _log_keys(description: str, keys: Sequence[EventKey]) -> None:
    """Print at most _MAX_KEYS_SHOWN problem keys, as (seed, event_number)."""
    if keys:
        shown = ", ".join(map(str, keys[:_MAX_KEYS_SHOWN]))
        _log(f"    {description} (first {min(len(keys), _MAX_KEYS_SHOWN)} of {len(keys)}): {shown}")


def _run_pair(args: argparse.Namespace) -> int:
    config = load_sample(args.sample)
    sample_directory = args.out / config.name
    manifest, report = build_manifest(sample_directory, config)
    write_manifest(sample_directory, manifest, report)

    _log(f"{config.name}: {report.n_paired} of {manifest.num_rows} events paired")
    for source in report.sources:
        missing, duplicates = report.missing[source], report.duplicates[source]
        _log(f"  {source}: {report.n_events[source]} events, {len(missing)} keys missing, {len(duplicates)} duplicated")
        _log_keys("missing", missing)
        _log_keys("duplicated", duplicates)
    return 0 if report.ok else 1


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the command line and run it, returning the process exit status."""
    parser = argparse.ArgumentParser(prog="colviews", description="Turn collider-simulation files into ML datasets.")
    commands = parser.add_subparsers(required=True)

    convert = commands.add_parser("convert", help="convert a sample's input files to per-source Parquet files")
    convert.add_argument("sample", help="sample config name (samples/<name>.yaml)")
    convert.add_argument("--input-base", type=Path, required=True, help="directory holding the seed directories")
    convert.add_argument("--out", type=Path, required=True, help="output directory")
    convert.add_argument("--seeds", type=int, nargs="+", help="seeds to convert (default: every seed found)")
    convert.add_argument("--step-size", type=int, default=1000, help="events per chunk and row group (default: 1000)")
    convert.set_defaults(run=_run_convert)

    pair = commands.add_parser("pair", help="join the converted sources into the manifest and report problems")
    pair.add_argument("sample", help="sample config name (samples/<name>.yaml)")
    pair.add_argument("--out", type=Path, required=True, help="output directory given to `convert`")
    pair.set_defaults(run=_run_pair)

    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
