"""Fixtures shared by all tests."""

import os
from pathlib import Path

import pytest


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
