"""Write event arrays to Parquet with provenance metadata ("Output layout" in docs/DESIGN.md).

One output file holds the events of one input file in input entry order (docs/DECISIONS.md, D7), one row group per chunk
of the reader. Writing is streaming, so nothing here holds more than one chunk in memory.
"""

import os
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from itertools import chain
from pathlib import Path
from uuid import uuid4

import awkward as ak
import pyarrow.parquet as pq

from colviews import __version__
from colviews.samples import GenerationProvenance, SampleConfig

# awkward keeps its own schema description under this prefix, which ak.from_parquet reads back.
_AWKWARD_METADATA_PREFIX = b"ak:"

# On a source Parquet file: the canonical collections its input does not store, sorted and comma-joined. On an
# event-view file, a jet-view file and an h5 export: their union over the seed's sources, as <source>:<collection>.
# Empty when none (see docs/DESIGN.md).
ABSENT_COLLECTIONS_KEY = "colviews.absent_collections"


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


@contextmanager
def atomic_output(path: Path) -> Iterator[Path]:
    """Yield a temporary path beside `path`; if the body succeeds, sync that file to disk and rename it to `path`.

    A file at `path` is therefore always complete, and if the body fails, whatever was there stays. The name is unique,
    so overlapping writers of one path cannot mix their rows, and ends in .tmp, so that the `seed*.parquet` glob of the
    pairing ignores it. Syncing first means a node crash cannot leave a renamed file without its data, which a rerun
    would then skip.
    """
    temporary = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    try:
        yield temporary
        with temporary.open("rb+") as file:
            os.fsync(file.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_chunks(chunks: Iterable[ak.Array], path: Path, metadata: Mapping[str, str]) -> int:
    """Write one Parquet file (zstd), one row group per chunk, and return its row count. Writes to a temporary name and
    renames (see atomic_output), so a file at `path` is always complete.

    The first chunk defines the file's schema. Raises ValueError, leaving `path` untouched, if there are no chunks or if
    a later chunk's schema differs in any way, so that a reader breaking the type rules of docs/DESIGN.md is caught.
    """
    tables = (ak.to_arrow_table(chunk, extensionarray=False) for chunk in chunks)
    first = next(tables, None)
    if first is None:
        raise ValueError(f"{path}: no events to write, so the file would have no schema")
    schema = first.schema.with_metadata({**(first.schema.metadata or {}), **metadata})

    path.parent.mkdir(parents=True, exist_ok=True)
    n_rows = 0
    with atomic_output(path) as temporary:
        # Dictionary encoding is Parquet's default; without it the test seed's files are 3 to 28 % smaller.
        with pq.ParquetWriter(temporary, schema, compression="zstd", use_dictionary=False) as writer:
            for table in chain((first,), tables):
                writer.write_table(table)
                n_rows += table.num_rows
    return n_rows


def read_file_metadata(path: Path) -> dict[str, str]:
    """The key-value metadata stored by `write_chunks`, without awkward's own `ak:` entries."""
    stored = pq.read_schema(path).metadata or {}
    return {
        key.decode(): value.decode() for key, value in stored.items() if not key.startswith(_AWKWARD_METADATA_PREFIX)
    }
