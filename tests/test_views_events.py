"""build_event_view on small synthetic arrays, and the packaged views/events.yaml."""

import awkward as ak
import pytest

from colviews.schema import load_schema
from colviews.sources.uproot_common import empty_lists
from colviews.views.events import build_event_view, load_event_view_config

OBJECT_LISTS = {"atlas": ["jet"], "cms": ["jet", "muon"]}
OBJECT_LISTS_CMS_ONLY = {"cms": ["jet", "muon"]}


def _reco(seed: int, event_numbers: list[int], first_rho: float) -> ak.Array:
    """Reco events holding values that identify the source and the position, with `raw` records and link columns."""
    return ak.Array(
        [
            {
                "seed": seed,
                "event_number": number,
                "entry": position,
                "event": {"rho": first_rho + position, "raw": {"native": position}},
                "jet": [
                    {
                        "pt": first_rho + position + jet / 10,
                        "raw_factor": 0.5,
                        "raw": {"native": 1.0},
                        "constituent_index": [0, 1],
                        "constituent_target": [0, 1],
                        "ghost_track_index": [2],
                    }
                    for jet in range(position + 1)
                ],
                "muon": [{"pt": 5.0 + position, "raw": {"native": 2.0}, "track_index": 1}][: position % 2],
            }
            for position, number in enumerate(event_numbers)
        ]
    )


def test_an_absent_collection_counts_zero_objects():
    sources = {"cms": _reco(1, [11, 12], 3.0), "gen": _truth(1, [11, 12])}
    absent = ak.zip({"pt": empty_lists(2, "float32")}, depth_limit=2)
    sources["cms"] = ak.with_field(sources["cms"], absent, "muon")

    view = build_event_view(sources, OBJECT_LISTS_CMS_ONLY, "gen", "particle")

    assert ak.to_list(ak.num(view.cms.muon)) == [0, 0]
    assert ak.fields(view.cms.muon) == ["pt"]


def _truth(seed: int, event_numbers: list[int]) -> ak.Array:
    return ak.Array(
        [
            {
                "seed": seed,
                "event_number": number,
                "entry": position,
                "event": {"weight": position * 2.0, "raw": {"native": 1.0}},
                "particle": [{"status": status, "raw": {"native": 1.0}} for status in (1, 2)][: position + 1],
            }
            for position, number in enumerate(event_numbers)
        ]
    )


@pytest.fixture
def view() -> ak.Array:
    numbers = [3, 1, 2]
    return build_event_view(
        {"atlas": _reco(7, numbers, 10.0), "cms": _reco(7, numbers, 20.0), "hepmc": _truth(7, numbers)},
        OBJECT_LISTS,
        "hepmc",
        "particle",
    )


def test_fields(view):
    assert view.fields == ["seed", "event_number", "atlas", "cms", "truth"]
    assert view.atlas.fields == ["event", "jet"]
    assert view.cms.fields == ["event", "jet", "muon"]
    assert view.truth.fields == ["n_particles", "n_status_1", "weight"]
    assert view.atlas.event.fields == ["rho"]


def test_no_raw_and_no_link_columns_but_raw_prefixed_canonical_fields_stay(view):
    assert view.atlas.jet.fields == ["pt", "raw_factor"]
    assert view.cms.jet.fields == ["pt", "raw_factor"]


def test_events_stay_in_input_order_and_the_two_sources_aligned(view):
    assert view.seed.tolist() == [7, 7, 7]
    assert view.event_number.tolist() == [3, 1, 2]
    assert view.atlas.event.rho.tolist() == [10.0, 11.0, 12.0]
    assert view.cms.event.rho.tolist() == [20.0, 21.0, 22.0]
    assert ak.num(view.atlas.jet).tolist() == [1, 2, 3]
    assert ak.num(view.cms.jet).tolist() == [1, 2, 3]
    assert view.atlas.jet.pt[1].tolist() == [11.0, 11.1]
    assert view.cms.jet.pt[1].tolist() == [21.0, 21.1]


def test_an_object_list_empty_in_some_events_keeps_its_type(view):
    assert ak.num(view.cms.muon).tolist() == [0, 1, 0]
    assert view.cms.muon.pt[1].tolist() == [6.0]
    assert view.cms.muon.fields == ["pt"]


def test_an_object_list_empty_in_every_event_keeps_its_fields():
    numbers = [1, 2]
    reco = _reco(7, numbers, 10.0)
    empty = ak.with_field(reco, reco.muon[reco.muon.pt > 1e9], "muon")
    view = build_event_view({"reco": empty, "hepmc": _truth(7, numbers)}, {"reco": ["muon"]}, "hepmc", "particle")
    assert len(view) == 2
    assert ak.sum(ak.num(view.reco.muon)) == 0
    assert view.reco.muon.fields == ["pt"]


def test_truth_summary(view):
    assert view.truth.n_particles.tolist() == [1, 2, 2]
    assert view.truth.n_status_1.tolist() == [1, 1, 1]
    assert view.truth.weight.tolist() == [0.0, 2.0, 4.0]
    assert view.truth.n_particles.type.content.primitive == "int32"
    assert view.truth.n_status_1.type.content.primitive == "int32"


@pytest.mark.parametrize("seed", [8, 7])
def test_misaligned_inputs_raise(seed):
    numbers = [3, 1, 2]
    shuffled = [1, 3, 2] if seed == 7 else numbers  # same numbers in another order, or another seed
    sources = {"atlas": _reco(7, numbers, 10.0), "cms": _reco(seed, shuffled, 20.0), "hepmc": _truth(7, numbers)}
    with pytest.raises(ValueError, match="'cms'"):
        build_event_view(sources, OBJECT_LISTS, "hepmc", "particle")


def test_packaged_config_lists_only_collections_the_schemas_declare():
    config = load_event_view_config()
    assert config.object_lists == {
        "atlas_physlite": ("jet", "large_r_jet", "electron", "muon", "photon", "tau", "vertex"),
        "cms_nano": ("jet", "fat_jet", "electron", "muon", "photon", "tau", "other_pv"),
    }
    assert (config.truth_source, config.truth_collection) == ("hepmc3", "particle")
    for source, collections in config.object_lists.items():
        declared = {collection.name for collection in load_schema(source).collections}
        assert set(collections) <= declared
    truth = {collection.name: collection for collection in load_schema(config.truth_source).collections}
    assert "status" in {field.name for field in truth[config.truth_collection].fields}
