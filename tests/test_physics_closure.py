"""Physics closure against the lead's numbers on the test seed (docs/BRIEF.md, "Physics closure").

Each value is asserted to the rounding of the brief, with one exception for the jet table: its own pairs give a CMS
response of 1.0148, which does not reproduce the brief's 1.017. The value asserted as 1.017 is measured differently,
from the nearest reco jet in the source jet list, where one reco jet can serve two truth jets. The expected values are
the brief's, written out here so that a mistake in the script cannot agree with itself. The definitions are in
scripts/closure_jets.py.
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
        # Nearest reco jet of the source list, not the jet table's pairs: those give 1.0148 and do not reproduce 1.017.
        ("cms_response_nearest_source_jet", 3, 1.017),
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
    # Literal on purpose: the status above comes from the same `reproduced` that main prints.
    assert "| CMS matched-jet response, the jet table's own pairs | 1.0148 | 1.017 | no |" in table
