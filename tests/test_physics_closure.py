"""Physics closure of the jet table against the lead's numbers on the test seed (docs/BRIEF.md, "Physics closure").

Each value is asserted to the rounding of the brief. The expected values are the brief's, written out here so that a
mistake in the script cannot agree with itself. The definitions are in scripts/closure_jets.py.
"""

import importlib.util
from pathlib import Path

import pytest

SAMPLE_NAME = "prod100k_v1_ttbar_13TeV"

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "closure_jets.py"
_spec = importlib.util.spec_from_file_location("closure_jets", _SCRIPT)
closure_jets = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(closure_jets)


@pytest.fixture(scope="module")
def closure(jets_output: Path) -> dict:
    return closure_jets.measure_closure(jets_output / SAMPLE_NAME)


@pytest.mark.parametrize(
    ("name", "decimals", "expected"),
    [
        ("atlas_response", 3, 0.969),
        ("cms_response", 3, 1.017),  # nearest reco jet of the source list; see scripts/closure_jets.py
        ("atlas_constituents", 1, 17.9),
        ("cms_constituents", 1, 21.4),
        ("truth_constituents", 1, 18.3),
        ("leading_jet_correlation", 2, 0.95),
    ],
)
def test_reproduces_the_brief(closure, name, decimals, expected):
    assert round(closure[name].measured, decimals) == expected


def test_prints_each_row_with_its_measured_value_and_status(closure, jets_output, capsys):
    capsys.readouterr()
    assert closure_jets.main([str(jets_output / SAMPLE_NAME)]) == 0
    table = capsys.readouterr().out
    for row in closure.values():
        status = "yes" if row.reproduced else "no"
        assert f"| {row.quantity} | {row.measured:.4f} | {row.brief} | {status} | {row.n} |" in table
