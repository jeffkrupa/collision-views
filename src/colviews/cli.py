"""The `colviews` command line: `convert` turns input files into per-source Parquet, `pair` builds the manifest,
`build truth` writes the common truth jets, `build events` and `build jets` write the event-level and jet-level views,
`export jets` writes the padded h5 files of the jet view, `validate` checks a sample's output, and `info` describes one
input file.

A seed that cannot be processed is left out and listed (colviews.failures), and the run goes on. The exit status is 0
when no seed failed, 3 when it finished with some seeds left out and some not, and 1 when there was nothing to do or
every seed attempted failed (docs/DECISIONS.md, D28)."""

import argparse
import sys
from collections.abc import Callable, Iterable, Iterator, Sequence
from itertools import groupby
from pathlib import Path
from typing import Any

import awkward as ak
import numpy as np
import pyarrow.parquet as pq
import uproot

from colviews.failures import EXIT_SEEDS_FAILED, attempt_seed, failed_seeds
from colviews.pairing import EventKey, PairingReport, build_manifest, write_manifest
from colviews.samples import GenerationProvenance, SampleConfig, find_seeds, load_sample, read_generation_provenance
from colviews.schema import SourceSchema, load_schema
from colviews.sources import READERS, absent_in_file
from colviews.sources.atlas_eventformat import read_key_map
from colviews.truth import build_truth_jets
from colviews.validate import ValidationSummary, summarise_sample, validate_sample
from colviews.views.events import EventViewConfig, build_event_view, load_event_view_config
from colviews.views.jets import JetViewConfig, build_jet_view, load_jet_view_config
from colviews.writers.h5 import JetExportConfig, load_jet_export_config, read_unexpected_missing, write_jet_export
from colviews.writers.parquet import ABSENT_COLLECTIONS_KEY, provenance_metadata, read_file_metadata, write_chunks

_MAX_KEYS_SHOWN = 20  # problem keys, or failed seeds, printed per list; pairing_report.json has all the keys
_INFO_MAX_EVENTS = 100  # `colviews info` reads at most this many events


def _log(message: str) -> None:
    print(message, file=sys.stderr)


def _first_seeds(seeds: Sequence[int]) -> str:
    """At most _MAX_KEYS_SHOWN seeds, comma-separated; says so if there are more."""
    more = "" if len(seeds) <= _MAX_KEYS_SHOWN else f" (first {_MAX_KEYS_SHOWN} of {len(seeds)})"
    return ", ".join(map(str, seeds[:_MAX_KEYS_SHOWN])) + more


def _run_seeds(sample_directory: Path, stage: str, seeds: Iterable[int], work: Callable[[int], None]) -> list[int]:
    """Call `work` for each seed, in order. A seed that fails is recorded (colviews.failures), logged and left out, and
    the others carry on. Returns the seeds that failed."""
    failed = []
    for seed in seeds:
        first_line = attempt_seed(sample_directory, stage, seed, work)
        if first_line is not None:
            _log(f"seed {seed}: {stage} failed, left out: {first_line}")
            failed.append(seed)
    return failed


def _finish_stage(stage: str, n_attempted: int, failed: Sequence[int]) -> int:
    """The exit status of a stage that attempted `n_attempted` seeds. When any failed, this logs the stage's last line:
    how many, out of those attempted, and which."""
    if not failed:
        return 0
    _log(f"{stage}: seeds failed: {len(failed)} of {n_attempted} attempted ({_first_seeds(failed)})")
    return 1 if len(failed) == n_attempted else EXIT_SEEDS_FAILED


def _with_seed(chunks: Iterable[ak.Array], seed: int) -> Iterator[ak.Array]:
    """The reader's chunks with the int64 `seed` field added: readers know nothing about seeds (docs/DESIGN.md)."""
    for chunk in chunks:
        yield ak.with_field(chunk, np.full(len(chunk), seed, dtype=np.int64), "seed")


def _convert_seed(
    config: SampleConfig, schemas: dict[str, SourceSchema], seed: int, input_base: Path, out: Path, step_size: int
) -> None:
    """Convert one seed's input files, skipping any source whose output exists."""
    seed_directory = input_base / config.seed_directory.format(seed=seed)
    for source, input_file in config.sources.items():
        output = out / config.name / source / f"seed{seed}.parquet"
        if output.exists():
            _log(f"skipped {output}: already exists")
            continue
        path = str(seed_directory / input_file)
        metadata = provenance_metadata(config, seed, read_generation_provenance(seed_directory, config), input_file)
        metadata[ABSENT_COLLECTIONS_KEY] = ",".join(absent_in_file(source, path, schemas[source]))
        chunks = READERS[source](path, schemas[source], step_size)
        n_events = write_chunks(_with_seed(chunks, seed), output, metadata)
        _log(f"wrote {output}: {n_events} events")


def _run_convert(args: argparse.Namespace) -> int:
    config = load_sample(args.sample)
    schemas = {source: load_schema(source) for source in config.sources}  # a mistake here must not look like a bad seed
    seeds = args.seeds or find_seeds(args.input_base, config)
    if not seeds:
        _log(f"no seed directory matching {config.seed_directory!r} under {args.input_base}")
        return 1
    failed = _run_seeds(
        args.out / config.name,
        "convert",
        seeds,
        lambda seed: _convert_seed(config, schemas, seed, args.input_base, args.out, args.step_size),
    )
    return _finish_stage("convert", len(seeds), failed)


def _log_keys(description: str, keys: Sequence[EventKey]) -> None:
    """Print at most _MAX_KEYS_SHOWN problem keys, as (seed, event_number)."""
    if keys:
        shown = ", ".join(map(str, keys[:_MAX_KEYS_SHOWN]))
        _log(f"    {description} (first {min(len(keys), _MAX_KEYS_SHOWN)} of {len(keys)}): {shown}")


def _pair_status(report: PairingReport, left_out_by_convert: Iterable[int]) -> int:
    """The exit status of `pair` (docs/specs/T16-failed-seeds.md).

    left_out_by_convert: the seeds with a `convert` record, which explain any keys of theirs that are missing.
    """
    missing = {key for keys in report.missing.values() for key in keys}
    unexplained = {seed for seed, _ in missing} - set(left_out_by_convert)
    if report.n_paired == 0 or any(report.duplicates.values()) or unexplained:
        return 1
    return EXIT_SEEDS_FAILED if missing else 0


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
    left_out = failed_seeds(sample_directory, "convert")
    if left_out:
        _log(f"{config.name}: {len(left_out)} seeds left out by `convert` (failed/convert/): {_first_seeds(left_out)}")
    return _pair_status(report, left_out)


def _paired_events(sample_directory: Path, rows: Sequence[dict[str, Any]], source: str) -> ak.Array:
    """The source's converted events of the given manifest rows, in row order. A seed has one file per source."""
    files = {row[f"{source}_file"] for row in rows}
    if len(files) != 1:
        raise ValueError(f"{source}: the manifest rows of one seed reference {sorted(files)}, expected a single file")
    entries = np.array([row[f"{source}_entry"] for row in rows], dtype=np.int64)
    return ak.from_parquet(sample_directory / files.pop())[entries]


def _generation_of_converted_files(paths: Sequence[Path]) -> GenerationProvenance:
    """The generation commit and uncommitted changes shared by a seed's converted files; ValueError if they differ."""
    found = {
        (metadata["colviews.generation_commit"], metadata["colviews.generation_uncommitted"])
        for metadata in map(read_file_metadata, paths)
    }
    if len(found) != 1:
        raise ValueError(f"{sorted(map(str, paths))}: converted files of one seed differ in generation provenance")
    return GenerationProvenance(*found.pop())


def _absent_in_sources(sample_directory: Path, rows: Sequence[dict[str, Any]], sources: Iterable[str]) -> str:
    """colviews.absent_collections of a file built from one seed's converted sources: what each source's file records
    as absent, as <source>:<collection>, sorted and comma-joined, or empty. A seed has one file per source."""
    absent = []
    for source in sources:
        names = read_file_metadata(sample_directory / rows[0][f"{source}_file"])[ABSENT_COLLECTIONS_KEY]
        absent += [f"{source}:{name}" for name in names.split(",") if name]
    return ",".join(sorted(absent))


def _write_seed_view(
    config: SampleConfig,
    view_config: EventViewConfig,
    sample_directory: Path,
    seed: int,
    rows: Sequence[dict[str, Any]],
) -> None:
    """Build and write the event view of one seed from its paired manifest rows, in row order (by event_number).

    The file's input_file provenance names the converted files it was built from, relative to the sample directory.
    """
    sources = [*view_config.object_lists, view_config.truth_source]
    files = sorted({row[f"{source}_file"] for source in sources for row in rows})
    generation = _generation_of_converted_files([sample_directory / file for file in files])
    metadata = provenance_metadata(config, seed, generation, ",".join(files))
    metadata[ABSENT_COLLECTIONS_KEY] = _absent_in_sources(sample_directory, rows, sources)
    view = build_event_view(
        {source: _paired_events(sample_directory, rows, source) for source in sources},
        view_config.object_lists,
        view_config.truth_source,
        view_config.truth_collection,
    )
    output = sample_directory / "views" / "events" / f"seed{seed}.parquet"
    write_chunks([view], output, metadata)
    _log(f"wrote {output}: {len(view)} events")


def _paired_manifest_rows(
    config: SampleConfig, sample_directory: Path, sources: Iterable[str]
) -> dict[int, list[dict[str, Any]]] | None:
    """The manifest's paired rows of each seed, sorted by (seed, event_number). None, after saying why, if the sample
    lacks one of `sources` or has no manifest."""
    missing = sorted(set(sources) - set(config.sources))
    if missing:
        _log(f"{config.name}: the view needs sources {missing}, which the sample does not have")
        return None
    manifest_path = sample_directory / "manifest.parquet"
    if not manifest_path.exists():
        _log(f"{manifest_path}: no manifest; run `colviews pair` first")
        return None
    rows = pq.read_table(manifest_path).to_pylist()
    paired = [row for row in rows if row["paired"]]
    if len(paired) < len(rows):
        _log(f"{config.name}: left out {len(rows) - len(paired)} unpaired rows of {len(rows)}")
    return {seed: list(seed_rows) for seed, seed_rows in groupby(paired, key=lambda row: row["seed"])}


def _run_build_events(args: argparse.Namespace) -> int:
    config = load_sample(args.sample)
    view_config = load_event_view_config()
    sample_directory = args.out / config.name
    rows = _paired_manifest_rows(config, sample_directory, [*view_config.object_lists, view_config.truth_source])
    if rows is None:
        return 1
    failed = _run_seeds(
        sample_directory,
        "build_events",
        rows,
        lambda seed: _write_seed_view(config, view_config, sample_directory, seed, rows[seed]),
    )
    return _finish_stage("build_events", len(rows), failed)


def _write_seed_jets(
    config: SampleConfig,
    view_config: JetViewConfig,
    sample_directory: Path,
    seed: int,
    rows: Sequence[dict[str, Any]],
) -> None:
    """Build and write the jet view of one seed from its paired manifest rows, one file per side, skipping any side
    whose file exists.

    The files' input_file provenance names the converted files and the truth file, relative to the sample directory.
    Raises FileNotFoundError if the seed has no truth file, and ValueError if it does not hold the seed's events.
    """
    outputs = {
        side: sample_directory / "views" / "jets" / side / f"seed{seed}.parquet"
        for side in ("truth", *view_config.reco)
    }
    to_write = {side: path for side, path in outputs.items() if not path.exists()}
    for side, path in outputs.items():
        if side not in to_write:
            _log(f"skipped {path}: already exists")
    if not to_write:
        return

    sources = [*view_config.reco, view_config.truth_source]
    truth_file = f"truth/seed{seed}.parquet"
    if not (sample_directory / truth_file).exists():
        raise FileNotFoundError(f"{sample_directory / truth_file}: no truth jets; run `colviews build truth` first")
    files = sorted({truth_file, *(row[f"{source}_file"] for source in sources for row in rows)})
    generation = _generation_of_converted_files([sample_directory / file for file in files])
    metadata = provenance_metadata(config, seed, generation, ",".join(files))
    metadata[ABSENT_COLLECTIONS_KEY] = _absent_in_sources(sample_directory, rows, sources)

    events = {source: _paired_events(sample_directory, rows, source) for source in sources}
    # A truth file has the event order of its converted HepMC file, so the same manifest entries select its rows.
    entries = np.array([row[f"{view_config.truth_source}_entry"] for row in rows], dtype=np.int64)
    truth = ak.from_parquet(sample_directory / truth_file)[entries]
    if not ak.array_equal(truth.event_number, events[view_config.truth_source].event_number):
        raise ValueError(f"{truth_file}: does not hold the events of {view_config.truth_source} in the same order")

    view = build_jet_view(events, truth.truth_jet, view_config)
    for side, output in to_write.items():
        write_chunks([view[side]], output, metadata)
        _log(f"wrote {output}: {len(view[side])} jets")


def _run_build_jets(args: argparse.Namespace) -> int:
    config = load_sample(args.sample)
    view_config = load_jet_view_config()
    sample_directory = args.out / config.name
    rows = _paired_manifest_rows(config, sample_directory, [*view_config.reco, view_config.truth_source])
    if rows is None:
        return 1
    failed = _run_seeds(
        sample_directory,
        "build_jets",
        rows,
        lambda seed: _write_seed_jets(config, view_config, sample_directory, seed, rows[seed]),
    )
    return _finish_stage("build_jets", len(rows), failed)


def _export_seed_jets(
    config: SampleConfig,
    export_config: JetExportConfig,
    sample_directory: Path,
    seed: int,
) -> Path | None:
    """Write export/jets/seed<N>.h5, the padded file of one seed, from its jet view files, and return its path. Returns
    None if the file exists.

    The file's input_file provenance names the view files, relative to the sample directory, and its absent_collections
    is the union over them, since each side of a seed was built from the same sources. Raises FileNotFoundError naming
    any side's view file that is missing.
    """
    output = sample_directory / "export" / "jets" / f"seed{seed}.h5"
    if output.exists():
        _log(f"skipped {output}: already exists")
        return None
    view_directory = sample_directory / "views" / "jets"
    views = {side: view_directory / side / f"seed{seed}.parquet" for side in export_config.sides}
    missing = [str(path) for path in views.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"{', '.join(missing)}: no jet view; run `colviews build jets` first")
    files = sorted(path.relative_to(sample_directory).as_posix() for path in views.values())
    metadata = provenance_metadata(config, seed, _generation_of_converted_files(list(views.values())), ",".join(files))
    per_view = [read_file_metadata(path)[ABSENT_COLLECTIONS_KEY].split(",") for path in views.values()]
    metadata[ABSENT_COLLECTIONS_KEY] = ",".join(sorted({name for names in per_view for name in names if name}))
    rows = {side: ak.from_parquet(path) for side, path in views.items()}
    n_paired = write_jet_export(rows, export_config, output, metadata)
    _log(f"wrote {output}: {n_paired} paired jets")
    return output


def _log_unexpected_missing(output: Path) -> None:
    """One line naming `output` and its features with values missing that no `_valid` flag marks, if it has any."""
    counts = read_unexpected_missing(output)
    if counts:
        features = ", ".join(f"{feature}: {count}" for feature, count in counts.items())
        _log(f"{output}: values missing where none were expected, written as 0: {features}")


def _run_export_jets(args: argparse.Namespace) -> int:
    config = load_sample(args.sample)
    export_config = load_jet_export_config()
    sample_directory = args.out / config.name
    view_directory = sample_directory / "views" / "jets"
    seeds = sorted(
        {
            int(path.stem.removeprefix("seed"))
            for side in export_config.sides
            for path in (view_directory / side).glob("seed*.parquet")
        }
    )
    if not seeds:
        _log(f"{view_directory}: no jet view (seed*.parquet); run `colviews build jets` first")
        return 1

    written: list[Path] = []

    def export_seed(seed: int) -> None:
        output = _export_seed_jets(config, export_config, sample_directory, seed)
        if output is not None:
            written.append(output)

    failed = _run_seeds(sample_directory, "export_jets", seeds, export_seed)
    for output in written:  # after every `wrote` line, so that they are visible at the end of the run
        _log_unexpected_missing(output)
    return _finish_stage("export_jets", len(seeds), failed)


def _build_seed_truth(config: SampleConfig, sample_directory: Path, hepmc_file: Path) -> None:
    """Write truth/seed<N>.parquet from one converted HepMC file, unless it already exists.

    One row per event in the input's order. The file's input_file provenance names the converted HepMC file, relative
    to the sample directory.
    """
    output = sample_directory / "truth" / hepmc_file.name
    if output.exists():
        _log(f"skipped {output}: already exists")
        return
    seed = int(hepmc_file.stem.removeprefix("seed"))
    generation = _generation_of_converted_files([hepmc_file])
    metadata = provenance_metadata(config, seed, generation, hepmc_file.relative_to(sample_directory).as_posix())
    events = ak.from_parquet(hepmc_file, columns=["seed", "event_number", "particle"])
    truth = ak.zip(
        {"seed": events.seed, "event_number": events.event_number, "truth_jet": build_truth_jets(events.particle)},
        depth_limit=1,
    )
    n_events = write_chunks([truth], output, metadata)
    _log(f"wrote {output}: {n_events} events")


def _run_build_truth(args: argparse.Namespace) -> int:
    config = load_sample(args.sample)
    sample_directory = args.out / config.name
    hepmc_files = sorted((sample_directory / "hepmc3").glob("seed*.parquet"))
    if not hepmc_files:
        _log(f"{sample_directory / 'hepmc3'}: no converted HepMC files (seed*.parquet); run `colviews convert` first")
        return 1
    file_of_seed = {int(path.stem.removeprefix("seed")): path for path in hepmc_files}
    failed = _run_seeds(
        sample_directory,
        "build_truth",
        file_of_seed,
        lambda seed: _build_seed_truth(config, sample_directory, file_of_seed[seed]),
    )
    return _finish_stage("build_truth", len(file_of_seed), failed)


def _log_summary(name: str, summary: ValidationSummary, view: str) -> None:
    """What `validate` logs whether or not there are problems (docs/specs/T16-failed-seeds.md)."""
    _log(f"{name}: {summary.n_seeds_with_paired_rows} seeds with paired rows")
    for stage, seeds in summary.failed_seeds.items():
        _log(f"  {stage}: seeds failed: {len(seeds)}" + (f" ({_first_seeds(seeds)})" if seeds else ""))
    if view == "jets":
        totals = ", ".join(f"{feature}: {count}" for feature, count in summary.unexpected_missing.items())
        _log(f"  values missing where none were expected, over the h5 files: {totals or 'none'}")
        absent = ", ".join(f"{key}: {count}" for key, count in summary.seeds_per_absent_collection.items())
        _log(f"  seeds per collection absent from the input: {absent or 'none'}")


def _run_validate(args: argparse.Namespace) -> int:
    config = load_sample(args.sample)
    sample_directory = args.out / config.name
    problems = validate_sample(sample_directory, config, args.view)
    for problem in problems:
        _log(problem)
    summary = summarise_sample(sample_directory, args.view)
    _log_summary(config.name, summary, args.view)
    if problems:
        _log(f"{config.name}: {len(problems)} problems found")
        return 1
    if any(summary.failed_seeds.values()):
        _log(f"{config.name}: valid, with seeds left out")
        return EXIT_SEEDS_FAILED
    _log(f"{config.name}: valid")
    return 0


def _identify_source(path: Path) -> str | None:
    """The source name of an input file (HepMC3 by file name, ROOT by the tree it holds); None if there is no match."""
    if path.name.endswith((".hepmc3", ".hepmc3.gz")):
        return "hepmc3"
    try:
        with uproot.open(path) as file:
            trees = {key.split(";")[0] for key in file.keys()}
    except (ValueError, OSError):  # how uproot rejects a file that is not ROOT
        return None
    matches = [source for source in READERS if load_schema(source).tree in trees]
    return matches[0] if len(matches) == 1 else None


def _run_info(args: argparse.Namespace) -> int:
    source = _identify_source(args.path)
    if source is None:
        _log(f"{args.path}: not a recognised input (.hepmc3[.gz], or a ROOT file with tree CollectionTree or Events)")
        return 1
    schema = load_schema(source)
    events = next(READERS[source](str(args.path), schema, _INFO_MAX_EVENTS), None)
    n_read = 0 if events is None else len(events)
    if schema.tree is not None:
        with uproot.open(args.path) as file:
            n_events = str(file[schema.tree].num_entries)
    else:  # no tree to count: HepMC3 has only the events read, and more may follow
        n_events = str(n_read) if n_read < _INFO_MAX_EVENTS else f"{n_read} (the first {n_read} of the file were read)"
    print(f"source: {source}")
    print(f"events: {n_events}")
    if source == "atlas_physlite":
        print(f"key map entries: {len(read_key_map(str(args.path)))}")
    print(f"mean objects per event (of the first {n_read} events):")
    for collection in schema.collections:
        mean = float(ak.mean(ak.num(events[collection.name]))) if events is not None else 0.0
        print(f"  {collection.name}: {mean:.1f}")
    return 0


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

    build = commands.add_parser("build", help="build a view from the paired, converted sources")
    view_kinds = build.add_subparsers(required=True)
    truth = view_kinds.add_parser("truth", help="write the common truth jets from the converted HepMC events")
    truth.add_argument("sample", help="sample config name (samples/<name>.yaml)")
    truth.add_argument("--out", type=Path, required=True, help="output directory given to `convert`")
    truth.set_defaults(run=_run_build_truth)

    events = view_kinds.add_parser("events", help="write the event-level view, one Parquet file per seed")
    events.add_argument("sample", help="sample config name (samples/<name>.yaml)")
    events.add_argument("--out", type=Path, required=True, help="output directory given to `convert`")
    events.set_defaults(run=_run_build_events)

    jets = view_kinds.add_parser("jets", help="write the paired-jet view, one Parquet file per seed and side")
    jets.add_argument("sample", help="sample config name (samples/<name>.yaml)")
    jets.add_argument("--out", type=Path, required=True, help="output directory given to `convert`")
    jets.set_defaults(run=_run_build_jets)

    export = commands.add_parser("export", help="write a training file from a view")
    export_kinds = export.add_subparsers(required=True)
    export_jets = export_kinds.add_parser("jets", help="write the padded h5 file of the jet view, one per seed")
    export_jets.add_argument("sample", help="sample config name (samples/<name>.yaml)")
    export_jets.add_argument("--out", type=Path, required=True, help="output directory given to `convert`")
    export_jets.set_defaults(run=_run_export_jets)

    validate = commands.add_parser("validate", help="check a sample's output; exits non-zero naming any problem")
    validate.add_argument("sample", help="sample config name (samples/<name>.yaml)")
    validate.add_argument("--out", type=Path, required=True, help="output directory given to `convert`")
    validate.add_argument(
        "--view",
        choices=("events", "jets"),
        default="events",
        help="the view whose output to check (default: events); the jet-level run validates with jets",
    )
    validate.set_defaults(run=_run_validate)

    info = commands.add_parser("info", help="identify an input file and summarise its first events")
    info.add_argument("path", type=Path, help="a .hepmc3[.gz] file, or a PHYSLITE or NanoAOD ROOT file")
    info.set_defaults(run=_run_info)

    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
