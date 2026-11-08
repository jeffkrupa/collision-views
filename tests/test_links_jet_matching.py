"""The one-to-one jet matching on the test seed: ATLAS truth jets above 20 GeV as references, against the ATLAS and the
CMS reco jets (docs/DECISIONS.md, D20)."""

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import NamedTuple

import awkward as ak
import numpy as np
import pytest

from colviews.links import one_to_one_delta_r_match
from colviews.schema import SourceSchema, load_schema
from colviews.sources import atlas_physlite, cms_nano

TRUTH_JET_MIN_PT_GEV = 20.0
MAX_DELTA_R = 0.3
N_TRUTH_JETS = 558
# Measured. A nearest match finds 556 and 542. The one CMS jet fewer is event_number 15, where two truth jets (53 and
# 46 GeV) have the same nearest CMS jet and the farther one has no other CMS jet in the window.
N_PAIRS = {"atlas": 556, "cms": 541}


def _in_event_number_order(
    read_events: Callable[[str, SourceSchema, int], Iterator[ak.Array]], path: Path, schema_name: str,
) -> ak.Array:
    """All events of one file, sorted by event_number: the ATLAS and CMS files list them in different orders."""
    events = ak.concatenate(list(read_events(str(path), load_schema(schema_name), 100)))
    return events[np.argsort(ak.to_numpy(events.event_number))]


@pytest.fixture(scope="module")
def atlas(testdata: Path) -> ak.Array:
    path = testdata / "atlas/DAOD_PHYSLITE.out.pool.root"
    return _in_event_number_order(atlas_physlite.read_events, path, "atlas_physlite")


@pytest.fixture(scope="module")
def cms(testdata: Path) -> ak.Array:
    return _in_event_number_order(cms_nano.read_events, testdata / "cms/step6_nano.root", "cms_nano")


@pytest.fixture(scope="module")
def truth_jets(atlas: ak.Array) -> ak.Array:
    return atlas.truth_jet[atlas.truth_jet.pt > TRUTH_JET_MIN_PT_GEV]


class Matched(NamedTuple):
    reco_jets: ak.Array
    truth_position: ak.Array  # per reco jet, the position of its partner in the selected truth jets, -1 for none
    n_pairs: int


@pytest.fixture(scope="module", params=["atlas", "cms"])
def matched(request: pytest.FixtureRequest, atlas: ak.Array, cms: ak.Array, truth_jets: ak.Array) -> Matched:
    reco_jets = {"atlas": atlas, "cms": cms}[request.param].jet
    truth_position = one_to_one_delta_r_match(truth_jets.eta, truth_jets.phi, reco_jets.eta, reco_jets.phi, MAX_DELTA_R)
    return Matched(reco_jets, truth_position, N_PAIRS[request.param])


def test_the_two_files_hold_the_same_events_once_sorted(atlas: ak.Array, cms: ak.Array) -> None:
    assert atlas.event_number.tolist() == cms.event_number.tolist() == list(range(1, 101))


def test_number_of_selected_truth_jets(truth_jets: ak.Array) -> None:
    assert ak.sum(ak.num(truth_jets)) == N_TRUTH_JETS


def test_no_truth_jet_is_paired_twice_in_an_event(matched: Matched) -> None:
    for positions in matched.truth_position.tolist():
        paired = [position for position in positions if position >= 0]
        assert len(paired) == len(set(paired))


def test_every_pair_lies_within_the_window(matched: Matched, truth_jets: ak.Array) -> None:
    is_paired = matched.truth_position >= 0
    partner = truth_jets[matched.truth_position[is_paired]]
    phi_difference = matched.reco_jets.phi[is_paired] - partner.phi
    delta_phi = np.arctan2(np.sin(phi_difference), np.cos(phi_difference))
    assert ak.max(np.hypot(matched.reco_jets.eta[is_paired] - partner.eta, delta_phi)) < MAX_DELTA_R


def test_number_of_pairs(matched: Matched) -> None:
    assert ak.sum(matched.truth_position >= 0) == matched.n_pairs
