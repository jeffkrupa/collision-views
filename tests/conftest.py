"""Fixtures shared by all tests."""

import os
import shutil
from pathlib import Path

import pytest

SAMPLE_NAME = "prod100k_v1_ttbar_13TeV"


@pytest.fixture(scope="session")
def testdata() -> Path:
    """The staged test seed directory (holds atlas/, cms/, gen/ and PROVENANCE), from $COLVIEWS_TESTDATA."""
    value = os.environ.get("COLVIEWS_TESTDATA")
    if not value or not Path(value).is_dir():
        pytest.fail(
            f"COLVIEWS_TESTDATA is unset or not a directory (got {value!r}). Set it to a staged test seed directory, "
            "at NERSC: "
            "COLVIEWS_TESTDATA=/pscratch/sd/j/jkrupa/collision-views/testdata/prod100k_v1/ttbar_13TeV/seed1001341"
        )
    return Path(value)


@pytest.fixture(scope="session")
def sample_output(testdata: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The output directory after `convert`, `pair` and `build events` on the test seed. Copy it before changing it."""
    from colviews.cli import main  # imported here so that pytester's child runs of this conftest do not need colviews

    out = tmp_path_factory.mktemp("sample_output")
    for arguments in (
        ["convert", SAMPLE_NAME, "--input-base", str(testdata.parent), "--seeds", testdata.name.removeprefix("seed")],
        ["pair", SAMPLE_NAME],
        ["build", "events", SAMPLE_NAME],
    ):
        assert main([*arguments, "--out", str(out)]) == 0
    return out


@pytest.fixture(scope="session")
def jets_output(sample_output: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A copy of `sample_output` after `build truth` and `build jets`. Copy it before changing it."""
    from colviews.cli import main  # as in sample_output

    out = tmp_path_factory.mktemp("jets_output")
    shutil.copytree(sample_output / SAMPLE_NAME, out / SAMPLE_NAME)
    for arguments in (["build", "truth", SAMPLE_NAME], ["build", "jets", SAMPLE_NAME]):
        assert main([*arguments, "--out", str(out)]) == 0
    return out
