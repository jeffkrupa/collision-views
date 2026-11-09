"""`colviews build events`, `validate` and `info` on the test seed."""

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
PROVENANCE_COMMIT = "5823182a99ef6e00de611e7da8273e0ab038fc5a"  # from the test seed's PROVENANCE file
INPUT_FILES = {
    "hepmc3": "gen/events.hepmc3.gz",
    "atlas_physlite": "atlas/DAOD_PHYSLITE.out.pool.root",
    "cms_nano": "cms/step6_nano.root",
}


def _view_path(sample_directory: Path) -> Path:
    return sample_directory / "views" / "events" / f"seed{SEED}.parquet"


@pytest.fixture(scope="module")
def good_directory(sample_output: Path) -> Path:
    return sample_output / SAMPLE_NAME


@pytest.fixture(scope="module")
def view_file(good_directory: Path) -> Path:
    return _view_path(good_directory)


def test_build_events_writes_every_paired_event_in_event_number_order(view_file, good_directory):
    view = ak.from_parquet(view_file)
    assert len(view) == 100
    assert view.event_number.tolist() == sorted(view.event_number.tolist())
    manifest = pq.read_table(good_directory / "manifest.parquet").to_pylist()
    assert view.event_number.tolist() == [row["event_number"] for row in manifest]


def test_build_events_records_provenance(view_file):
    assert read_file_metadata(view_file) == {
        "colviews.production": "prod100k_v1",
        "colviews.generation_commit": PROVENANCE_COMMIT,
        "colviews.generation_uncommitted": "",
        "colviews.sample": "ttbar_13TeV",
        "colviews.seed": str(SEED),
        "colviews.version": __version__,
        "colviews.input_file": ",".join(sorted(f"{source}/seed{SEED}.parquet" for source in INPUT_FILES)),
        "colviews.absent_collections": "",
    }


def test_build_events_records_the_absent_collections_of_the_seeds_sources(good_directory, tmp_path):
    out = tmp_path / "out"
    shutil.copytree(good_directory, out / SAMPLE_NAME)
    for source, absent in (("cms_nano", "muon,track"), ("atlas_physlite", "large_r_jet")):
        path = out / SAMPLE_NAME / source / f"seed{SEED}.parquet"
        table = pq.read_table(path)
        metadata = {**table.schema.metadata, b"colviews.absent_collections": absent.encode()}
        pq.write_table(table.replace_schema_metadata(metadata), path)

    assert main(["build", "events", SAMPLE_NAME, "--out", str(out)]) == 0

    assert read_file_metadata(_view_path(out / SAMPLE_NAME))["colviews.absent_collections"] == (
        "atlas_physlite:large_r_jet,cms_nano:muon,cms_nano:track"
    )


def test_build_events_rerun_is_byte_identical(good_directory, tmp_path, view_file):
    out = tmp_path / "out"
    shutil.copytree(good_directory, out / SAMPLE_NAME)
    shutil.rmtree(out / SAMPLE_NAME / "views")
    assert main(["build", "events", SAMPLE_NAME, "--out", str(out)]) == 0
    assert _view_path(out / SAMPLE_NAME).read_bytes() == view_file.read_bytes()


def test_build_events_uses_only_paired_rows(good_directory, tmp_path, capsys):
    out = tmp_path / "out"
    shutil.copytree(good_directory, out / SAMPLE_NAME)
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

    assert main(["build", "events", SAMPLE_NAME, "--out", str(out)]) == 0

    assert "left out 1 unpaired rows" in capsys.readouterr().err
    view = ak.from_parquet(_view_path(out / SAMPLE_NAME))
    assert len(view) == 99
    assert 1 not in view.event_number.tolist()


def test_build_events_without_a_manifest_exits_non_zero(tmp_path, capsys):
    assert main(["build", "events", SAMPLE_NAME, "--out", str(tmp_path)]) != 0
    assert "no manifest" in capsys.readouterr().err


def test_validate_exits_zero_on_a_good_output(sample_output, capsys):
    capsys.readouterr()
    assert main(["validate", SAMPLE_NAME, "--out", str(sample_output)]) == 0
    assert "valid" in capsys.readouterr().err


def test_validate_exits_non_zero_and_names_a_missing_file(good_directory, tmp_path, capsys):
    out = tmp_path / "out"
    shutil.copytree(good_directory, out / SAMPLE_NAME)
    (out / SAMPLE_NAME / f"cms_nano/seed{SEED}.parquet").unlink()
    assert main(["validate", SAMPLE_NAME, "--out", str(out)]) != 0
    assert f"cms_nano/seed{SEED}.parquet: file is missing" in capsys.readouterr().err


@pytest.mark.parametrize(("source", "input_file"), INPUT_FILES.items())
def test_info_prints_the_source_and_event_count(testdata, capsys, source, input_file):
    assert main(["info", str(testdata / input_file)]) == 0
    out = capsys.readouterr().out
    assert f"source: {source}\n" in out
    assert "events: 100" in out
    assert ("key map entries: 509" in out) == (source == "atlas_physlite")


def test_info_prints_the_mean_objects_of_every_canonical_collection(testdata, capsys):
    assert main(["info", str(testdata / INPUT_FILES["cms_nano"])]) == 0
    out = capsys.readouterr().out
    assert "pf_candidate: 1495.2" in out  # docs/BRIEF.md: 1495 PF candidates per event
    assert "gen_cand: 510.5" in out


def test_info_on_an_unknown_file_exits_non_zero_and_names_it(tmp_path, capsys):
    path = tmp_path / "unknown.txt"
    path.write_text("not a recognised input")
    assert main(["info", str(path)]) != 0
    assert f"{path}: not a recognised input" in capsys.readouterr().err
