"""`colviews build jets` on the test seed."""

import shutil
from pathlib import Path

import awkward as ak
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from colviews import __version__
from colviews.cli import main
from colviews.writers.parquet import read_file_metadata

SAMPLE_NAME = "prod100k_v1_ttbar_13TeV"
SEED = 1001341
SIDES = ("truth", "atlas_physlite", "cms_nano")
PROVENANCE_COMMIT = "5823182a99ef6e00de611e7da8273e0ab038fc5a"  # from the test seed's PROVENANCE file


def _side_path(sample_directory: Path, side: str) -> Path:
    return sample_directory / "views" / "jets" / side / f"seed{SEED}.parquet"


@pytest.fixture(scope="module")
def good_directory(jets_output: Path) -> Path:
    return jets_output / SAMPLE_NAME


def _copy_without_views(good_directory: Path, out: Path) -> Path:
    shutil.copytree(good_directory, out / SAMPLE_NAME)
    shutil.rmtree(out / SAMPLE_NAME / "views" / "jets")
    return out


@pytest.mark.parametrize("side", SIDES)
def test_writes_a_file_per_side_with_rows_in_event_order(good_directory, side):
    rows = ak.from_parquet(_side_path(good_directory, side))
    assert len(rows) > 0
    assert rows.event_number.tolist() == sorted(rows.event_number.tolist())
    assert ak.all(rows.seed == SEED)


@pytest.mark.parametrize("side", SIDES)
def test_records_provenance(good_directory, side):
    assert read_file_metadata(_side_path(good_directory, side)) == {
        "colviews.production": "prod100k_v1",
        "colviews.generation_commit": PROVENANCE_COMMIT,
        "colviews.generation_uncommitted": "",
        "colviews.sample": "ttbar_13TeV",
        "colviews.seed": str(SEED),
        "colviews.version": __version__,
        "colviews.input_file": ",".join(
            sorted(f"{source}/seed{SEED}.parquet" for source in ("hepmc3", "atlas_physlite", "cms_nano", "truth"))
        ),
        "colviews.absent_collections": "",
    }


def test_two_runs_are_byte_identical(good_directory, tmp_path):
    out = _copy_without_views(good_directory, tmp_path / "out")
    assert main(["build", "jets", SAMPLE_NAME, "--out", str(out)]) == 0
    for side in SIDES:
        assert _side_path(out / SAMPLE_NAME, side).read_bytes() == _side_path(good_directory, side).read_bytes()


def test_rerun_skips_every_existing_output(good_directory, tmp_path, capsys):
    out = tmp_path / "out"
    shutil.copytree(good_directory, out / SAMPLE_NAME)
    capsys.readouterr()
    assert main(["build", "jets", SAMPLE_NAME, "--out", str(out)]) == 0
    logged = capsys.readouterr().err
    for side in SIDES:
        assert f"skipped {_side_path(out / SAMPLE_NAME, side)}: already exists" in logged
        assert _side_path(out / SAMPLE_NAME, side).read_bytes() == _side_path(good_directory, side).read_bytes()


def test_only_a_missing_side_is_written(good_directory, tmp_path, capsys):
    out = tmp_path / "out"
    shutil.copytree(good_directory, out / SAMPLE_NAME)
    _side_path(out / SAMPLE_NAME, "cms_nano").unlink()
    capsys.readouterr()
    assert main(["build", "jets", SAMPLE_NAME, "--out", str(out)]) == 0
    assert _side_path(out / SAMPLE_NAME, "cms_nano").read_bytes() == _side_path(good_directory, "cms_nano").read_bytes()
    assert f"skipped {_side_path(out / SAMPLE_NAME, 'truth')}" in capsys.readouterr().err


def test_leaves_out_the_manifests_unpaired_rows(good_directory, tmp_path, capsys):
    out = _copy_without_views(good_directory, tmp_path / "out")
    manifest_path = out / SAMPLE_NAME / "manifest.parquet"
    manifest = pq.read_table(manifest_path)
    paired = manifest.column("paired").to_pylist()
    paired[0] = False  # event_number 1
    pq.write_table(
        manifest.set_column(manifest.schema.get_field_index("paired"), "paired", pa.array(paired, pa.bool_())),
        manifest_path,
        compression="zstd",
    )
    capsys.readouterr()
    assert main(["build", "jets", SAMPLE_NAME, "--out", str(out)]) == 0
    assert "left out 1 unpaired rows" in capsys.readouterr().err
    for side in SIDES:
        event_numbers = ak.from_parquet(_side_path(out / SAMPLE_NAME, side)).event_number.tolist()
        assert 1 not in event_numbers


def test_without_a_manifest_says_to_run_pair(tmp_path, capsys):
    assert main(["build", "jets", SAMPLE_NAME, "--out", str(tmp_path)]) != 0
    assert "colviews pair" in capsys.readouterr().err


def test_without_truth_files_says_to_run_build_truth(good_directory, tmp_path, capsys):
    """A seed with no truth file is that seed's failure; alone, it is every seed attempted, so the status is 1."""
    out = _copy_without_views(good_directory, tmp_path / "out")
    shutil.rmtree(out / SAMPLE_NAME / "truth")
    capsys.readouterr()
    assert main(["build", "jets", SAMPLE_NAME, "--out", str(out)]) == 1
    first_line = (out / SAMPLE_NAME / "failed" / "build_jets" / f"seed{SEED}.txt").read_text().splitlines()[0]
    truth_file = out / SAMPLE_NAME / "truth" / f"seed{SEED}.parquet"
    expected = f"FileNotFoundError: {truth_file}: no truth jets; run `colviews build truth` first"
    assert first_line == expected
    assert expected in capsys.readouterr().err
    for side in SIDES:
        assert not _side_path(out / SAMPLE_NAME, side).exists()
