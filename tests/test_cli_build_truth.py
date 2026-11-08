"""`colviews build truth` on the test seed."""

import shutil
from pathlib import Path

import awkward as ak
import pytest

from colviews import __version__
from colviews.cli import main
from colviews.truth import build_truth_jets
from colviews.writers.parquet import read_file_metadata

SAMPLE_NAME = "prod100k_v1_ttbar_13TeV"
SEED = 1001341
PROVENANCE_COMMIT = "5823182a99ef6e00de611e7da8273e0ab038fc5a"  # from the test seed's PROVENANCE file


def _with_converted_hepmc(sample_output: Path, out: Path) -> Path:
    """An output directory holding only the converted HepMC files of `sample_output`."""
    shutil.copytree(sample_output / SAMPLE_NAME / "hepmc3", out / SAMPLE_NAME / "hepmc3")
    return out


def _truth_path(out: Path) -> Path:
    return out / SAMPLE_NAME / "truth" / f"seed{SEED}.parquet"


@pytest.fixture(scope="module")
def built_out(sample_output: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = _with_converted_hepmc(sample_output, tmp_path_factory.mktemp("build_truth"))
    assert main(["build", "truth", SAMPLE_NAME, "--out", str(out)]) == 0
    return out


def test_writes_one_row_per_event_in_the_input_order(built_out, sample_output):
    hepmc = ak.from_parquet(sample_output / SAMPLE_NAME / "hepmc3" / f"seed{SEED}.parquet")
    truth = ak.from_parquet(_truth_path(built_out))
    assert ak.fields(truth) == ["seed", "event_number", "truth_jet"]
    assert truth.event_number.to_list() == hepmc.event_number.to_list()
    assert ak.all(truth.seed == SEED)
    assert ak.array_equal(truth.truth_jet, build_truth_jets(hepmc.particle))


def test_records_provenance(built_out):
    assert read_file_metadata(_truth_path(built_out)) == {
        "colviews.production": "prod100k_v1",
        "colviews.generation_commit": PROVENANCE_COMMIT,
        "colviews.generation_uncommitted": "",
        "colviews.sample": "ttbar_13TeV",
        "colviews.seed": str(SEED),
        "colviews.version": __version__,
        "colviews.input_file": f"hepmc3/seed{SEED}.parquet",
    }


def test_two_runs_are_byte_identical(built_out, sample_output, tmp_path):
    out = _with_converted_hepmc(sample_output, tmp_path / "out")
    assert main(["build", "truth", SAMPLE_NAME, "--out", str(out)]) == 0
    assert _truth_path(out).read_bytes() == _truth_path(built_out).read_bytes()


def test_rerun_skips_an_existing_output(built_out, tmp_path, capsys):
    out = tmp_path / "out"
    shutil.copytree(built_out / SAMPLE_NAME, out / SAMPLE_NAME)
    existing = _truth_path(out).read_bytes()
    capsys.readouterr()

    assert main(["build", "truth", SAMPLE_NAME, "--out", str(out)]) == 0

    assert f"skipped {_truth_path(out)}: already exists" in capsys.readouterr().err
    assert _truth_path(out).read_bytes() == existing


def test_no_converted_hepmc_files_exits_non_zero_and_says_so(tmp_path, capsys):
    assert main(["build", "truth", SAMPLE_NAME, "--out", str(tmp_path)]) != 0
    assert "no converted HepMC files" in capsys.readouterr().err
