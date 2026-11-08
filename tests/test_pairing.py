"""The manifest and its report, on small synthetic Parquet files holding only what pairing reads."""

import json
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from colviews import __version__
from colviews.cli import main
from colviews.pairing import build_manifest, write_manifest
from colviews.samples import load_sample
from colviews.writers.parquet import read_file_metadata

SAMPLE_NAME = "prod100k_v1_ttbar_13TeV"
CONFIG = load_sample(SAMPLE_NAME)
SOURCES = ("hepmc3", "atlas_physlite", "cms_nano")


def _write_source(
    sample_directory: Path,
    source: str,
    seed: int,
    event_numbers: list[int],
    commit: str = "abc123",
    uncommitted: str = "",
) -> None:
    """A converted source file, with one row per event number in the given order and the provenance pairing reads."""
    directory = sample_directory / source
    directory.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "seed": pa.array([seed] * len(event_numbers), pa.int64()),
            "event_number": pa.array(event_numbers, pa.int64()),
        },
        metadata={
            "colviews.generation_commit": commit,
            "colviews.generation_uncommitted": uncommitted,
            "colviews.seed": str(seed),
        },
    )
    pq.write_table(table, directory / f"seed{seed}.parquet")


def _write_all_sources(sample_directory: Path, seed: int, event_numbers: list[int], **provenance: str) -> None:
    for source in SOURCES:
        _write_source(sample_directory, source, seed, event_numbers, **provenance)


def _rows(manifest: pa.Table) -> dict[tuple[int, int], dict]:
    return {(row["seed"], row["event_number"]): row for row in manifest.to_pylist()}


def test_complete_sample_is_paired_and_each_source_keeps_its_own_order(tmp_path):
    _write_source(tmp_path, "hepmc3", 5, [1, 2, 3])
    _write_source(tmp_path, "atlas_physlite", 5, [3, 1, 2])
    _write_source(tmp_path, "cms_nano", 5, [2, 3, 1])

    manifest, report = build_manifest(tmp_path, CONFIG)

    assert report.ok
    assert report.n_paired == 3
    assert report.sources == SOURCES
    assert report.n_events == {"hepmc3": 3, "atlas_physlite": 3, "cms_nano": 3}
    assert all(not keys for keys in report.missing.values())
    assert all(not keys for keys in report.duplicates.values())

    assert manifest.column_names == [
        "seed",
        "event_number",
        "paired",
        "hepmc3_file",
        "hepmc3_entry",
        "atlas_physlite_file",
        "atlas_physlite_entry",
        "cms_nano_file",
        "cms_nano_entry",
    ]
    assert manifest["seed"].type == pa.int64() and manifest["event_number"].type == pa.int64()
    assert manifest["paired"].type == pa.bool_()
    assert manifest["cms_nano_entry"].type == pa.int64()
    assert manifest["event_number"].to_pylist() == [1, 2, 3]
    assert manifest["paired"].to_pylist() == [True, True, True]
    assert manifest["hepmc3_entry"].to_pylist() == [0, 1, 2]
    assert manifest["atlas_physlite_entry"].to_pylist() == [1, 2, 0]
    assert manifest["cms_nano_entry"].to_pylist() == [2, 0, 1]
    assert manifest["atlas_physlite_file"].to_pylist() == ["atlas_physlite/seed5.parquet"] * 3


def test_key_missing_from_one_source_is_reported_and_not_paired(tmp_path):
    _write_source(tmp_path, "hepmc3", 5, [1, 2, 3])
    _write_source(tmp_path, "atlas_physlite", 5, [1, 2, 3])
    _write_source(tmp_path, "cms_nano", 5, [1, 3])

    manifest, report = build_manifest(tmp_path, CONFIG)

    assert not report.ok
    assert report.n_paired == 2
    assert report.n_events == {"hepmc3": 3, "atlas_physlite": 3, "cms_nano": 2}
    assert report.missing == {"hepmc3": [], "atlas_physlite": [], "cms_nano": [(5, 2)]}
    row = _rows(manifest)[(5, 2)]
    assert row["paired"] is False
    assert row["cms_nano_entry"] == -1
    assert row["cms_nano_file"] is None
    assert row["hepmc3_entry"] == 1


def test_key_missing_from_every_other_source_is_reported_for_each(tmp_path):
    _write_source(tmp_path, "hepmc3", 5, [1])
    _write_source(tmp_path, "atlas_physlite", 5, [1, 2])
    _write_source(tmp_path, "cms_nano", 5, [1])

    _, report = build_manifest(tmp_path, CONFIG)

    assert report.missing == {"hepmc3": [(5, 2)], "atlas_physlite": [], "cms_nano": [(5, 2)]}


def test_duplicate_key_is_reported_once_and_not_paired(tmp_path):
    _write_source(tmp_path, "hepmc3", 5, [1, 2])
    _write_source(tmp_path, "atlas_physlite", 5, [2, 1, 2, 2])
    _write_source(tmp_path, "cms_nano", 5, [1, 2])

    manifest, report = build_manifest(tmp_path, CONFIG)

    assert not report.ok
    assert report.n_paired == 1
    assert report.n_events["atlas_physlite"] == 4  # rows, counting each repeat
    assert report.duplicates == {"hepmc3": [], "atlas_physlite": [(5, 2)], "cms_nano": []}
    assert manifest.num_rows == 2  # one row per key
    row = _rows(manifest)[(5, 2)]
    assert row["paired"] is False
    assert row["atlas_physlite_entry"] == 0  # the first of the repeated rows
    assert _rows(manifest)[(5, 1)]["paired"] is True


def test_same_event_number_in_two_seeds_are_different_keys(tmp_path):
    _write_all_sources(tmp_path, 1, [1, 2])
    _write_all_sources(tmp_path, 2, [1, 2])

    manifest, report = build_manifest(tmp_path, CONFIG)

    assert report.ok
    assert report.n_paired == 4
    assert manifest["seed"].to_pylist() == [1, 1, 2, 2]
    assert manifest["event_number"].to_pylist() == [1, 2, 1, 2]
    assert manifest["cms_nano_file"].to_pylist() == ["cms_nano/seed1.parquet"] * 2 + ["cms_nano/seed2.parquet"] * 2


def test_event_number_present_only_in_another_seed_is_still_missing(tmp_path):
    _write_all_sources(tmp_path, 1, [1, 2])
    _write_source(tmp_path, "hepmc3", 2, [2])  # joining on event_number alone would pair this one
    _write_source(tmp_path, "atlas_physlite", 2, [2])

    _, report = build_manifest(tmp_path, CONFIG)

    assert report.missing["cms_nano"] == [(2, 2)]
    assert report.n_paired == 2


def test_source_without_files_is_missing_every_key(tmp_path):
    _write_source(tmp_path, "hepmc3", 5, [1])
    _write_source(tmp_path, "atlas_physlite", 5, [1])

    _, report = build_manifest(tmp_path, CONFIG)

    assert report.n_events["cms_nano"] == 0
    assert report.missing["cms_nano"] == [(5, 1)]
    assert not report.ok


def test_no_events_at_all_is_not_ok(tmp_path):
    manifest, report = build_manifest(tmp_path, CONFIG)
    assert manifest.num_rows == 0
    assert not report.ok


def test_write_manifest_is_deterministic_and_writes_both_files(tmp_path):
    _write_source(tmp_path, "hepmc3", 5, [2, 1])
    _write_source(tmp_path, "atlas_physlite", 5, [1, 2])
    _write_source(tmp_path, "cms_nano", 5, [1])

    manifest, report = build_manifest(tmp_path, CONFIG)
    write_manifest(tmp_path, manifest, report)
    first_manifest = (tmp_path / "manifest.parquet").read_bytes()
    first_report = (tmp_path / "pairing_report.json").read_bytes()
    write_manifest(tmp_path, manifest, report)

    assert (tmp_path / "manifest.parquet").read_bytes() == first_manifest
    assert (tmp_path / "pairing_report.json").read_bytes() == first_report
    assert pq.read_table(tmp_path / "manifest.parquet").equals(manifest)
    document = json.loads(first_report)
    assert document["ok"] is False
    assert document["n_paired"] == 1
    assert document["missing"]["cms_nano"] == [[5, 2]]


def test_manifest_carries_the_provenance_of_the_converted_files(tmp_path):
    _write_all_sources(tmp_path, 1, [1], commit="bbb222")
    _write_all_sources(tmp_path, 2, [1], commit="aaa111")
    _write_all_sources(tmp_path, 3, [1], commit="bbb222")

    manifest, report = build_manifest(tmp_path, CONFIG)
    write_manifest(tmp_path, manifest, report)

    assert read_file_metadata(tmp_path / "manifest.parquet") == {
        "colviews.production": "prod100k_v1",
        "colviews.generation_commit": "aaa111,bbb222",  # sorted and unique
        "colviews.generation_uncommitted": "",
        "colviews.sample": "ttbar_13TeV",
        "colviews.version": __version__,
    }  # and no colviews.seed: the manifest covers many


def test_manifest_names_the_seeds_generated_from_a_dirty_tree(tmp_path):
    _write_all_sources(tmp_path, 10, [1], uncommitted=" M scripts/run.py")
    _write_all_sources(tmp_path, 9, [1])
    _write_source(tmp_path, "hepmc3", 2, [1], uncommitted="?? notes.txt")  # one file of the seed is enough
    _write_source(tmp_path, "atlas_physlite", 2, [1])
    _write_source(tmp_path, "cms_nano", 2, [1])

    manifest, report = build_manifest(tmp_path, CONFIG)
    write_manifest(tmp_path, manifest, report)

    assert read_file_metadata(tmp_path / "manifest.parquet")["colviews.generation_uncommitted"] == "2,10"


def test_converted_file_without_provenance_raises_naming_it(tmp_path):
    _write_all_sources(tmp_path, 5, [1])
    path = tmp_path / "cms_nano" / "seed5.parquet"
    pq.write_table(pq.read_table(path).replace_schema_metadata({"colviews.seed": "5"}), path)

    with pytest.raises(ValueError, match="cms_nano/seed5.parquet.*colviews.generation_commit"):
        build_manifest(tmp_path, CONFIG)


@pytest.fixture()
def previously_written(tmp_path: Path) -> tuple:
    """A sample directory (tmp_path) in which a manifest and report exist; returns what writing them again takes."""
    _write_all_sources(tmp_path, 5, [1])
    manifest, report = build_manifest(tmp_path, CONFIG)
    write_manifest(tmp_path, manifest, report)
    return manifest, report


def test_interrupted_manifest_write_keeps_the_previous_manifest(tmp_path, previously_written, monkeypatch):
    before = (tmp_path / "manifest.parquet").read_bytes()

    def write_part_then_fail(table: pa.Table, where: Path, **options: object) -> None:
        Path(where).write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(pq, "write_table", write_part_then_fail)
    with pytest.raises(OSError, match="disk full"):
        write_manifest(tmp_path, *previously_written)

    assert (tmp_path / "manifest.parquet").read_bytes() == before
    assert list(tmp_path.glob("*.tmp")) == []


def test_interrupted_report_write_keeps_the_previous_report(tmp_path, previously_written, monkeypatch):
    before = (tmp_path / "pairing_report.json").read_bytes()

    def write_part_then_fail(self: Path, text: str, encoding: str) -> None:
        self.write_bytes(text[:5].encode())
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", write_part_then_fail)
    with pytest.raises(OSError, match="disk full"):
        write_manifest(tmp_path, *previously_written)

    assert (tmp_path / "pairing_report.json").read_bytes() == before
    assert list(tmp_path.glob("*.tmp")) == []


def _sample_directory(out: Path) -> Path:
    return out / CONFIG.name


def test_python_dash_m_runs_the_cli_and_returns_its_exit_status(tmp_path):
    sample_directory = _sample_directory(tmp_path)
    _write_source(sample_directory, "hepmc3", 5, [1, 2])
    _write_source(sample_directory, "atlas_physlite", 5, [1, 2])
    _write_source(sample_directory, "cms_nano", 5, [1])

    result = subprocess.run(
        [sys.executable, "-m", "colviews.cli", "pair", SAMPLE_NAME, "--out", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert "(5, 2)" in result.stderr


def test_cli_exits_zero_and_prints_the_counts_when_all_is_paired(tmp_path, capsys):
    _write_all_sources(_sample_directory(tmp_path), 5, [1, 2])

    assert main(["pair", SAMPLE_NAME, "--out", str(tmp_path)]) == 0

    stderr = capsys.readouterr().err
    assert "2 of 2 events paired" in stderr
    assert "hepmc3: 2 events, 0 keys missing, 0 duplicated" in stderr
    assert (_sample_directory(tmp_path) / "manifest.parquet").is_file()
    assert (_sample_directory(tmp_path) / "pairing_report.json").is_file()


def test_cli_exits_non_zero_and_prints_a_missing_key(tmp_path, capsys):
    sample_directory = _sample_directory(tmp_path)
    _write_source(sample_directory, "hepmc3", 5, [1, 2])
    _write_source(sample_directory, "atlas_physlite", 5, [1, 2])
    _write_source(sample_directory, "cms_nano", 5, [1])

    status = main(["pair", SAMPLE_NAME, "--out", str(tmp_path)])

    assert status != 0
    stderr = capsys.readouterr().err
    assert "1 of 2 events paired" in stderr
    assert "cms_nano: 1 events, 1 keys missing, 0 duplicated" in stderr
    assert "(5, 2)" in stderr
    assert (sample_directory / "pairing_report.json").is_file()  # written even though the join failed


def test_cli_exits_non_zero_and_prints_a_duplicate_key(tmp_path, capsys):
    sample_directory = _sample_directory(tmp_path)
    _write_source(sample_directory, "hepmc3", 5, [1, 2])
    _write_source(sample_directory, "atlas_physlite", 5, [1, 2, 2])
    _write_source(sample_directory, "cms_nano", 5, [1, 2])

    assert main(["pair", SAMPLE_NAME, "--out", str(tmp_path)]) != 0
    stderr = capsys.readouterr().err
    assert "atlas_physlite: 3 events, 0 keys missing, 1 duplicated" in stderr
    assert "duplicated (first 1 of 1): (5, 2)" in stderr


def test_cli_prints_only_the_first_20_problem_keys(tmp_path, capsys):
    sample_directory = _sample_directory(tmp_path)
    _write_source(sample_directory, "hepmc3", 5, list(range(1, 26)))
    _write_source(sample_directory, "atlas_physlite", 5, list(range(1, 26)))
    _write_source(sample_directory, "cms_nano", 5, [1000])

    assert main(["pair", SAMPLE_NAME, "--out", str(tmp_path)]) != 0

    stderr = capsys.readouterr().err
    assert "first 20 of 25" in stderr
    assert "(5, 20)" in stderr
    assert "(5, 21)" not in stderr
