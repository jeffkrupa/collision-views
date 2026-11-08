"""Write event arrays to Parquet with provenance metadata ("Output layout" in docs/DESIGN.md).

One output file holds the events of one input file in input entry order (docs/DECISIONS.md, D7), one row group per chunk
of the reader. Writing is streaming, so nothing here holds more than one chunk in memory.
"""

from collections.abc import Iterable, Mapping
from itertools import chain
from pathlib import Path

import awkward as ak
import pyarrow as pa
import pyarrow.parquet as pq

from colviews import __version__
from colviews.samples import GenerationProvenance, SampleConfig

# awkward keeps its own schema description under this prefix, which ak.from_parquet reads back.
_AWKWARD_METADATA_PREFIX = b"ak:"


def provenance_metadata(
    config: SampleConfig, seed: int, generation: GenerationProvenance, input_file: str
) -> dict[str, str]:
    """Key-value metadata of a per-seed file: that of docs/DESIGN.md, plus colviews.generation_uncommitted (the seed's
    uncommitted changes, empty when clean) and colviews.input_file, which is stored as given.

    `colviews convert` passes the input's path relative to the seed directory, so that outputs do not depend on where
    the input happened to be staged.
    """
    return {
        "colviews.production": config.production,
        "colviews.generation_commit": generation.commit,
        "colviews.generation_uncommitted": generation.uncommitted,
        "colviews.sample": config.sample,
        "colviews.seed": str(seed),
        "colviews.version": __version__,
        "colviews.input_file": input_file,
    }


def manifest_provenance_metadata(config: SampleConfig, converted_files: Iterable[Path]) -> dict[str, str]:
    """Key-value metadata of manifest.parquet, which covers many seeds and so has no colviews.seed.

    From the converted files' own metadata: colviews.generation_commit is their sorted unique commits, comma-joined, and
    colviews.generation_uncommitted is non-empty if any seed came from a dirty tree, holding those seeds sorted and
    comma-joined; the changes themselves are in those seeds' files. Raises ValueError naming a file without these keys.
    """
    commits, dirty_seeds = set(), set()
    for path in converted_files:
        file_metadata = read_file_metadata(path)
        try:
            commits.add(file_metadata["colviews.generation_commit"])
            if file_metadata["colviews.generation_uncommitted"]:
                dirty_seeds.add(int(file_metadata["colviews.seed"]))
        except KeyError as error:
            raise ValueError(f"{path}: no provenance key {error}") from error
    return {
        "colviews.production": config.production,
        "colviews.generation_commit": ",".join(sorted(commits)),
        "colviews.generation_uncommitted": ",".join(map(str, sorted(dirty_seeds))),
        "colviews.sample": config.sample,
        "colviews.version": __version__,
    }


def _matching_schema(table: pa.Table, schema: pa.Schema, path: Path) -> pa.Table:
    """`table` with exactly `schema`, because all row groups of a file share one.

    A list that is empty in every event of a chunk has no element type of its own, and casting gives it that of the
    first chunk. Raises ValueError naming the file if the chunk cannot be cast, which includes a chunk whose columns
    differ from the first chunk's.
    """
    try:
        return table.cast(schema)
    except (ValueError, pa.ArrowException) as error:
        raise ValueError(f"{path}: a chunk does not match the schema of the first chunk: {error}") from error


def write_chunks(chunks: Iterable[ak.Array], path: Path, metadata: Mapping[str, str]) -> int:
    """Write one Parquet file (zstd), one row group per chunk, and return its row count. Writes to a temporary name and
    renames, so a file at `path` is always complete.

    The first chunk defines the file's schema; every later chunk is converted to it (see _matching_schema). Raises
    ValueError, leaving `path` untouched, if there are no chunks or if a chunk cannot be converted.
    """
    tables = (ak.to_arrow_table(chunk, extensionarray=False) for chunk in chunks)
    first = next(tables, None)
    if first is None:
        raise ValueError(f"{path}: no events to write, so the file would have no schema")
    schema = first.schema.with_metadata({**(first.schema.metadata or {}), **metadata})

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    n_rows = 0
    try:
        # Dictionary encoding is Parquet's default; without it the test seed's files are 3 to 28 % smaller.
        with pq.ParquetWriter(temporary, schema, compression="zstd", use_dictionary=False) as writer:
            for table in chain((first,), tables):
                writer.write_table(_matching_schema(table, schema, path))
                n_rows += table.num_rows
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return n_rows


def read_file_metadata(path: Path) -> dict[str, str]:
    """The key-value metadata stored by `write_chunks`, without awkward's own `ak:` entries."""
    stored = pq.read_schema(path).metadata or {}
    return {
        key.decode(): value.decode() for key, value in stored.items() if not key.startswith(_AWKWARD_METADATA_PREFIX)
    }
