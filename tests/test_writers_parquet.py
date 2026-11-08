"""The Parquet writer, on small synthetic chunks."""

import os
from collections.abc import Iterator

import awkward as ak
import numpy as np
import pyarrow.parquet as pq
import pytest

from colviews import __version__
from colviews.samples import GenerationProvenance, SampleConfig
from colviews.writers import parquet
from colviews.writers.parquet import provenance_metadata, read_file_metadata, write_chunks

METADATA = {"colviews.production": "prod100k_v1", "colviews.seed": "7"}
SCHEMA_MISMATCH = "does not match schema used to create file"


def _events(event_numbers: list[int], pts: list[list[float]]) -> ak.Array:
    """Events with a jagged float32 pt and an index column, inside a list of records that holds a nested raw record."""
    pt = ak.values_astype(ak.Array(pts), np.float32)
    jet = ak.zip(
        {
            "pt": pt,
            "constituent_index": ak.values_astype(ak.local_index(pt), np.int32),
            "raw": ak.zip({"rawPt": pt * 1000}, depth_limit=2),
        },
        depth_limit=2,
    )
    return ak.zip({"event_number": np.array(event_numbers, dtype=np.int64), "jet": jet}, depth_limit=1)


def _assert_same_events(written: ak.Array, expected: ak.Array) -> None:
    """Equal in value and in type, with NaN equal to NaN (inf compares equal without help)."""
    assert ak.array_equal(written, expected, equal_nan=True)
    assert str(written.type) == str(expected.type)


def _failing_chunks(chunk: ak.Array) -> Iterator[ak.Array]:
    yield chunk
    raise RuntimeError("the reader failed")


def test_returns_row_count_and_writes_one_zstd_row_group_per_chunk(tmp_path):
    path = tmp_path / "events.parquet"
    chunks = [_events([1, 2], [[10.0], [20.0, 30.0]]), _events([3], [[40.0]]), _events([4, 5, 6], [[], [1.0], [2.0]])]

    assert write_chunks(chunks, path, METADATA) == 6

    parquet_file = pq.ParquetFile(path)
    assert parquet_file.num_row_groups == 3
    assert [parquet_file.metadata.row_group(i).num_rows for i in range(3)] == [2, 1, 3]
    assert parquet_file.metadata.row_group(0).column(0).compression == "ZSTD"
    _assert_same_events(ak.from_parquet(path), ak.concatenate(chunks))


def test_round_trip_keeps_nan_and_inf_and_jagged_columns(tmp_path):
    path = tmp_path / "events.parquet"
    chunk = _events([1, 2], [[np.nan, np.inf], [-np.inf, 1.5]])

    write_chunks([chunk], path, METADATA)

    written = ak.from_parquet(path)
    _assert_same_events(written, chunk)
    flat_pt = ak.to_numpy(ak.flatten(written.jet.pt))
    assert np.isnan(flat_pt).sum() == 1 and np.isposinf(flat_pt).sum() == 1 and np.isneginf(flat_pt).sum() == 1
    assert written.jet.constituent_index.tolist() == [[0, 1], [0, 1]]
    assert written.jet.raw.rawPt[1, 1] == 1500.0


def test_the_comparison_used_here_detects_a_changed_value():
    chunk = _events([1, 2], [[np.nan, np.inf], [-np.inf, 1.5]])
    changed = _events([1, 2], [[np.nan, np.inf], [-np.inf, 2.5]])
    assert not ak.array_equal(changed, chunk, equal_nan=True)
    assert not ak.array_equal(chunk, chunk, equal_nan=False)  # NaN


def test_a_first_chunk_of_unknown_type_is_rejected(tmp_path):
    path = tmp_path / "events.parquet"
    unknown = ak.zip({"event_number": np.array([1], dtype=np.int64), "jet": ak.Array([[]])}, depth_limit=1)
    with pytest.raises(ValueError, match=SCHEMA_MISMATCH):
        write_chunks([unknown, _events([2], [[1.0]])], path, METADATA)
    assert list(tmp_path.iterdir()) == []


def test_a_chunk_with_other_columns_is_rejected(tmp_path):
    path = tmp_path / "events.parquet"
    other = ak.zip({"event_number": np.array([2], dtype=np.int64), "muon": ak.Array([[1.0]])}, depth_limit=1)
    with pytest.raises(ValueError, match=SCHEMA_MISMATCH):
        write_chunks([_events([1], [[1.0]]), other], path, METADATA)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("first_values", "later_values"),
    [
        (np.array([1.5], dtype=np.float32), np.array([1e300], dtype=np.float64)),  # a cast would store inf
        (np.array([True]), np.array([3], dtype=np.int64)),  # a cast would store True
    ],
    ids=["float64 after float32", "int64 after bool"],
)
def test_a_later_chunk_of_another_type_is_rejected_rather_than_converted(tmp_path, first_values, later_values):
    path = tmp_path / "events.parquet"
    chunks = [ak.zip({"value": values}, depth_limit=1) for values in (first_values, later_values)]
    with pytest.raises(ValueError, match=SCHEMA_MISMATCH):
        write_chunks(chunks, path, METADATA)
    assert list(tmp_path.iterdir()) == []


def test_no_chunks_raises_and_writes_nothing(tmp_path):
    with pytest.raises(ValueError, match="no events to write"):
        write_chunks([], tmp_path / "events.parquet", METADATA)
    assert list(tmp_path.iterdir()) == []


def test_failed_write_leaves_no_file_at_path(tmp_path):
    path = tmp_path / "events.parquet"
    with pytest.raises(RuntimeError, match="the reader failed"):
        write_chunks(_failing_chunks(_events([1], [[1.0]])), path, METADATA)
    assert not path.exists()
    assert list(tmp_path.iterdir()) == []  # nor a temporary file


def test_failed_rewrite_keeps_the_existing_complete_file(tmp_path):
    path = tmp_path / "events.parquet"
    original = _events([1], [[1.0]])
    write_chunks([original], path, METADATA)
    before = path.read_bytes()

    with pytest.raises(RuntimeError):
        write_chunks(_failing_chunks(_events([2], [[2.0]])), path, METADATA)

    assert path.read_bytes() == before
    assert [entry.name for entry in tmp_path.iterdir()] == ["events.parquet"]


def test_overlapping_writers_of_one_path_do_not_mix_their_rows(tmp_path):
    path = tmp_path / "seed7.parquet"

    def chunks_interrupted_by_another_writer() -> Iterator[ak.Array]:
        yield _events([1], [[1.0]])
        write_chunks([_events([99], [[9.0]])], path, METADATA)  # a second conversion starts and finishes meanwhile
        yield _events([2], [[2.0]])

    write_chunks(chunks_interrupted_by_another_writer(), path, METADATA)

    assert ak.from_parquet(path).event_number.tolist() == [1, 2]  # whichever finishes last wins, whole
    assert [entry.name for entry in tmp_path.iterdir()] == ["seed7.parquet"]


def test_temporary_file_is_beside_the_output_and_the_seed_glob_ignores_it(tmp_path):
    path = tmp_path / "seed7.parquet"
    present_during_the_write, matched_by_the_glob = [], []

    def chunks() -> Iterator[ak.Array]:
        yield _events([1], [[1.0]])
        present_during_the_write.extend(entry.name for entry in tmp_path.iterdir())
        matched_by_the_glob.extend(tmp_path.glob("seed*.parquet"))
        yield _events([2], [[2.0]])

    write_chunks(chunks(), path, METADATA)

    assert len(present_during_the_write) == 1 and present_during_the_write[0].endswith(".tmp")
    assert matched_by_the_glob == []


def test_file_is_synced_complete_before_the_rename(tmp_path, monkeypatch):
    path = tmp_path / "events.parquet"
    synced = []
    real_fsync = os.fsync

    def recording_fsync(descriptor: int) -> None:
        synced.append((os.fstat(descriptor).st_size, path.exists()))
        real_fsync(descriptor)

    monkeypatch.setattr(parquet.os, "fsync", recording_fsync)
    write_chunks([_events([1], [[1.0]])], path, METADATA)

    assert synced == [(path.stat().st_size, False)]


def test_creates_missing_parent_directories(tmp_path):
    path = tmp_path / "sample" / "hepmc3" / "seed7.parquet"
    write_chunks([_events([1], [[1.0]])], path, METADATA)
    assert path.is_file()


def test_two_writes_are_byte_identical(tmp_path):
    chunks = [_events([1, 2], [[10.0], [20.0, 30.0]]), _events([3], [[1.5]])]
    write_chunks(chunks, tmp_path / "first.parquet", METADATA)
    write_chunks(chunks, tmp_path / "second.parquet", METADATA)
    assert (tmp_path / "first.parquet").read_bytes() == (tmp_path / "second.parquet").read_bytes()


def test_read_file_metadata_returns_what_was_written(tmp_path):
    path = tmp_path / "events.parquet"
    write_chunks([_events([1], [[1.0]])], path, METADATA)
    assert read_file_metadata(path) == METADATA


def test_provenance_metadata():
    config = SampleConfig(
        name="prod100k_v1_ttbar_13TeV",
        sample="ttbar_13TeV",
        production="prod100k_v1",
        seed_directory="seed{seed}",
        provenance_file="PROVENANCE",
        sources={},
    )
    generation = GenerationProvenance("abc123", " M scripts/run.py")
    assert provenance_metadata(config, 1001341, generation, "gen/events.hepmc3.gz") == {
        "colviews.production": "prod100k_v1",
        "colviews.generation_commit": "abc123",
        "colviews.generation_uncommitted": " M scripts/run.py",
        "colviews.sample": "ttbar_13TeV",
        "colviews.seed": "1001341",
        "colviews.version": __version__,
        "colviews.input_file": "gen/events.hepmc3.gz",
    }
