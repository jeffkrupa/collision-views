"""The manifest: join the converted sources on the event key, and report the keys that do not pair.

The key is (seed, event_number) (docs/DECISIONS.md, D1). Rows of a source file are in input entry order and are never
re-sorted (D7), so the position of an event in a file is its entry in the input file.
"""

import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from colviews.samples import SampleConfig
from colviews.writers.parquet import atomic_output, manifest_provenance_metadata

EventKey = tuple[int, int]  # (seed, event_number)


@dataclass(frozen=True)
class PairingReport:
    """What the join found, per source."""

    sources: tuple[str, ...]
    n_events: dict[str, int]  # rows in the source's files, counting a duplicated key each time
    n_paired: int
    missing: dict[str, list[EventKey]]  # source -> keys present in another source but not in it, sorted
    duplicates: dict[str, list[EventKey]]  # source -> keys held by more than one row, each once, sorted

    @property
    def ok(self) -> bool:
        """True if events exist and every key is present exactly once in every source."""
        return self.n_paired > 0 and not any(self.missing.values()) and not any(self.duplicates.values())


def _converted_files(sample_directory: Path, source: str) -> list[Path]:
    """A source's converted files, in file name order."""
    return sorted((sample_directory / source).glob("seed*.parquet"))


def _source_rows(sample_directory: Path, source: str) -> Iterator[tuple[EventKey, str, int]]:
    """Each row of a source's files as (key, file relative to the sample directory, row in that file)."""
    for path in _converted_files(sample_directory, source):
        columns = pq.read_table(path, columns=["seed", "event_number"])
        file = path.relative_to(sample_directory).as_posix()
        keys = zip(columns["seed"].to_pylist(), columns["event_number"].to_pylist())
        for row, key in enumerate(keys):
            yield key, file, row


def build_manifest(sample_directory: Path, config: SampleConfig) -> tuple[pa.Table, PairingReport]:
    """Join the sample's converted sources on (seed, event_number). One row per key, sorted by key, with columns seed,
    event_number, paired (bool), and for each source <source>_file (path relative to the sample directory) and
    <source>_entry (row in that file, which is the entry in the input file; -1 when absent). A duplicated key is not
    paired.

    <source>_file is null when the key is absent from that source. A duplicated key points at its first row, in file
    name order and then row order. A source with no files counts as holding no keys. The table's schema metadata is
    the manifest's provenance (see manifest_provenance_metadata), which raises ValueError for a file lacking its own.
    """
    sources = tuple(config.sources)
    located: dict[str, dict[EventKey, tuple[str, int]]] = {source: {} for source in sources}
    repeated: dict[str, set[EventKey]] = {source: set() for source in sources}
    n_events = dict.fromkeys(sources, 0)
    for source in sources:
        for key, file, row in _source_rows(sample_directory, source):
            n_events[source] += 1
            if key in located[source]:
                repeated[source].add(key)
            else:
                located[source][key] = (file, row)

    keys = sorted(set().union(*located.values()))
    missing = {source: [key for key in keys if key not in located[source]] for source in sources}
    unpaired = set().union(*repeated.values(), *missing.values())
    paired = [key not in unpaired for key in keys]

    columns = {
        "seed": pa.array([seed for seed, _ in keys], pa.int64()),
        "event_number": pa.array([event_number for _, event_number in keys], pa.int64()),
        "paired": pa.array(paired, pa.bool_()),
    }
    for source in sources:
        locations = [located[source].get(key, (None, -1)) for key in keys]
        columns[f"{source}_file"] = pa.array([file for file, _ in locations], pa.string())
        columns[f"{source}_entry"] = pa.array([entry for _, entry in locations], pa.int64())

    report = PairingReport(
        sources=sources,
        n_events=n_events,
        n_paired=sum(paired),
        missing=missing,
        duplicates={source: sorted(repeated[source]) for source in sources},
    )
    converted_files = [path for source in sources for path in _converted_files(sample_directory, source)]
    return pa.table(columns, metadata=manifest_provenance_metadata(config, converted_files)), report


def write_manifest(sample_directory: Path, manifest: pa.Table, report: PairingReport) -> None:
    """Write manifest.parquet and pairing_report.json, each through atomic_output, so that a failed or killed write
    leaves the previous file in place. Both are byte-identical for identical inputs."""
    with atomic_output(sample_directory / "manifest.parquet") as temporary:
        pq.write_table(manifest, temporary, compression="zstd")
    document = {**asdict(report), "ok": report.ok}
    text = json.dumps(document, indent=2, sort_keys=True)
    with atomic_output(sample_directory / "pairing_report.json") as temporary:
        temporary.write_text(f"{text}\n", encoding="utf-8")
