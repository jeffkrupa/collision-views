"""build_jet_view on small synthetic arrays, and the packaged views/jets.yaml."""

import math
from importlib import resources

import awkward as ak
import pytest

from colviews.sources.uproot_common import empty_lists
from colviews.views.jets import FlagLink, JetViewConfig, RecoSideConfig, build_jet_view, load_jet_view_config

SEED = 7
SIDE = RecoSideConfig(
    jet="jet",
    records={"tag": ("tag", "tag")},
    lists={
        "charged": {"is_constituent": FlagLink("constituent", "charged", 0)},
        "neutral": {"is_constituent": FlagLink("constituent", "neutral", 1)},
        "track": {
            "is_ghost_associated": FlagLink("ghost"),
            "is_constituent": FlagLink("constituent", "charged", 0, then="track_index"),
        },
        "cluster": {"is_constituent": FlagLink("constituent", "neutral", 1, then="cluster_index")},
        "hit": {},
    },
)
CONFIG = JetViewConfig(0.3, 0.4, 20.0, "gen", "particle", {"reco": SIDE})


# Objects: charged has pt and mass; neutral has pt only; track has pt only; cluster has energy and mass; hit has energy.
def _charged(eta=9.0, phi=0.0, pt=1.0, mass=0.1, track=-1):
    return {"pt": pt, "eta": eta, "phi": phi, "mass": mass, "raw": {"native": 5}, "track_index": track}


def _neutral(eta=9.0, phi=0.0, pt=1.0, cluster=-1):
    return {"pt": pt, "eta": eta, "phi": phi, "raw": {"native": 5}, "cluster_index": cluster}


def _track(eta=9.0, phi=0.0, pt=1.0):
    return {"pt": pt, "eta": eta, "phi": phi, "raw": {"native": 5}}


def _cluster(eta=9.0, phi=0.0, energy=2.0, mass=0.2):
    return {"energy": energy, "eta": eta, "phi": phi, "mass": mass, "raw": {"native": 5}}


def _hit(eta=9.0, phi=0.0, energy=2.0):
    return {"energy": energy, "eta": eta, "phi": phi, "raw": {"native": 5}}


def _jet(pt=50.0, eta=0.0, phi=0.0, constituents=(), ghosts=(), tag=-1):
    """A reco jet; constituents is a sequence of (index, target code)."""
    return {
        "pt": pt, "eta": eta, "phi": phi, "raw": {"native": 1.5},
        "constituent_index": [index for index, _ in constituents],
        "constituent_target": [target for _, target in constituents],
        "ghost_index": list(ghosts),
        "tag_index": tag,
    }


def _truth_jet(eta=0.0, phi=0.0, pt=40.0, ghost_label=5, cone_label=4, constituents=()):
    return {
        "pt": pt, "eta": eta, "phi": phi, "mass": 1.0, "hadron_flavour_ghost": ghost_label,
        "hadron_flavour_cone": cone_label, "n_b_hadrons_ghost": 1, "n_c_hadrons_ghost": 0,
        "constituent_index": list(constituents),
    }


_PROTOTYPE_RECO_EVENT = {
    "charged": [_charged()], "neutral": [_neutral()], "track": [_track()], "cluster": [_cluster()], "hit": [_hit()],
    "tag": [{"score": 0.0}], "jet": [_jet(constituents=[(0, 0)], ghosts=[0])],
}
_PROTOTYPE_PARTICLE = {
    "pdg_id": 211, "pt": 1.0, "eta": 0.0, "phi": 0.0, "energy": 2.0, "raw": {"id": 1},
    "production_vertex_index": 0, "end_vertex_index": -1,
}
_PROTOTYPE_TRUTH_JET = _truth_jet(constituents=[0])


def _with_prototype(rows: list, prototype: dict) -> ak.Array:
    """`rows` as an awkward array whose every column has its full type even when empty in all of them: the type comes
    from a prototype row that is then sliced off."""
    return ak.Array([*rows, prototype])[:-1]


def _reco_events(events: list[dict], numbers: list[int] | None = None, seed: int = SEED) -> ak.Array:
    """Reco events in the shape of a converted source; `numbers` are their event numbers (default 1, 2, ...)."""
    numbers = numbers or list(range(1, len(events) + 1))
    defaults = {name: [] for name in _PROTOTYPE_RECO_EVENT}
    head = {"seed": seed, "entry": 0, "event": {"rho": 3.0, "raw": {"native": 1}}}
    pairs = zip(numbers, events, strict=True)
    rows = [{**head, "event_number": number, **defaults, **event} for number, event in pairs]
    prototype = {
        "seed": 0, "event_number": 0, "entry": 0, "event": {"rho": 0.0, "raw": {"native": 0}}, **_PROTOTYPE_RECO_EVENT,
    }
    return _with_prototype(rows, prototype)


def _gen_events(particle_lists: list[list[dict]], numbers: list[int] | None = None, seed: int = SEED) -> ak.Array:
    numbers = numbers or list(range(1, len(particle_lists) + 1))
    rows = [
        {"seed": seed, "event_number": number, "entry": 0, "event": {"weight": 2.0 * number}, "particle": particles}
        for number, particles in zip(numbers, particle_lists, strict=True)
    ]
    prototype = {"seed": 0, "event_number": 0, "entry": 0, "event": {"weight": 0.0}, "particle": [_PROTOTYPE_PARTICLE]}
    return _with_prototype(rows, prototype)


def _truth_jets(jet_lists: list[list[dict]]) -> ak.Array:
    return _with_prototype(jet_lists, [_PROTOTYPE_TRUTH_JET])


def _view(reco: list[dict], truth: list[list[dict]] | None = None, particles=None) -> dict[str, ak.Array]:
    """The view of one reco side and matching truth; `truth` defaults to no truth jets in any event."""
    truth = truth if truth is not None else [[] for _ in reco]
    particles = particles if particles is not None else [[] for _ in reco]
    sources = {"gen": _gen_events(particles), "reco": _reco_events(reco)}
    return build_jet_view(sources, _truth_jets(truth), CONFIG)


def _reco_rows(reco: list[dict], truth: list[list[dict]] | None = None) -> ak.Array:
    return _view(reco, truth)["reco"]


def _row(event: dict) -> ak.Record:
    """The single row of a single event holding one jet."""
    rows = _reco_rows([event])
    assert len(rows) == 1
    return rows[0]


# The row rule


def test_row_rule_for_two_sides():
    truth = [[_truth_jet(eta=0.0), _truth_jet(eta=2.0)]]
    side_a = _reco_events(
        [{"jet": [_jet(pt=5.0, eta=0.1), _jet(pt=25.0, eta=2.0, phi=2.0), _jet(pt=5.0, eta=2.0, phi=-2.0)]}]
    )
    side_b = _reco_events([{"jet": [_jet(pt=30.0, eta=2.0)]}])
    config = JetViewConfig(0.3, 0.4, 20.0, "gen", "particle", {"a": SIDE, "b": SIDE})
    view = build_jet_view({"gen": _gen_events([[]]), "a": side_a, "b": side_b}, _truth_jets(truth), config)

    # Below the threshold and matched: kept. Above and unmatched: kept with -1. Below and unmatched: dropped.
    assert view["a"].pt.tolist() == [5.0, 25.0]
    assert view["a"].jet_index.tolist() == [0, 1]
    assert view["a"].pair_id.tolist() == [0, -1]
    assert view["b"].pair_id.tolist() == [1]  # truth jet 1 is matched on side b only
    assert view["truth"].pair_id.tolist() == [0, 1]


def test_row_rule_uses_the_pairing_window_and_rows_are_in_event_order():
    # Events 1 and 3 have jets; event 2 has none. Rows stay in event order and each carries its own event's key.
    truth = [[_truth_jet()], [], [_truth_jet()]]
    rows = _reco_rows(
        [
            {"jet": [_jet(pt=10.0, eta=0.2), _jet(pt=30.0, eta=3.0)]},
            {},
            {"jet": [_jet(pt=10.0, eta=0.35)]},  # delta R 0.35 is outside the 0.3 pairing window, and pt is below 20
        ],
        truth,
    )
    assert rows.event_number.tolist() == [1, 1]
    assert rows.seed.tolist() == [SEED, SEED]
    assert rows.jet_index.tolist() == [0, 1]
    assert rows.pair_id.tolist() == [0, -1]


def test_truth_flavour_of_the_partner_and_minus_one_without_one():
    truth = [[_truth_jet(ghost_label=5, cone_label=4), _truth_jet(eta=2.0, ghost_label=0, cone_label=0)]]
    rows = _reco_rows([{"jet": [_jet(eta=2.0), _jet(eta=0.1), _jet(eta=5.0)]}], truth)
    assert rows.pair_id.tolist() == [1, 0, -1]
    assert rows.truth_flavour_ghost.tolist() == [0, 5, -1]
    assert rows.truth_flavour_cone.tolist() == [0, 4, -1]


def test_column_types():
    rows = _reco_rows([{"jet": [_jet()], "charged": [_charged(eta=0.1)]}])
    assert str(rows.seed.type.content) == "int64"
    assert str(rows.event_number.type.content) == "int64"
    assert str(rows.jet_index.type.content) == "int32"
    assert str(rows.pair_id.type.content) == "int32"
    assert str(rows.truth_flavour_ghost.type.content) == "int8"
    assert str(rows.truth_flavour_cone.type.content) == "int8"
    members = rows.charged
    for name in ("delta_eta", "delta_phi", "log_pt", "log_energy"):
        assert str(members[name].type.content.content) == "float32"
    for name in ("is_constituent", "associated_by_link"):
        assert str(members[name].type.content.content) == "bool"


# Membership


def test_linked_outside_the_cone_cone_without_link_and_outside_both():
    event = {
        "jet": [_jet(constituents=[(0, 0)])],
        "charged": [_charged(eta=1.0), _charged(eta=0.1), _charged(eta=1.0, phi=1.5)],
    }
    members = _row(event).charged
    assert members.eta.tolist() == pytest.approx([1.0, 0.1])  # object 2 outside both is absent; source order is kept
    assert members.is_constituent.tolist() == [True, False]
    assert members.associated_by_link.tolist() == [True, False]


def test_target_selects_one_collection():
    event = {
        "jet": [_jet(constituents=[(1, 1)])],  # neutral 1
        "charged": [_charged(), _charged(eta=1.0)],  # charged 1 is not linked and is outside the cone
        "neutral": [_neutral(), _neutral(eta=1.0)],
    }
    row = _row(event)
    assert len(row.charged) == 0
    assert row.neutral.eta.tolist() == pytest.approx([1.0])
    assert row.neutral.is_constituent.tolist() == [True]


def test_then_hop_reaches_the_object_of_the_final_list():
    event = {
        "jet": [_jet(constituents=[(0, 0), (0, 1)])],
        "charged": [_charged(track=1)],
        "neutral": [_neutral(cluster=0)],
        "track": [_track(eta=1.0), _track(eta=1.0, phi=1.0)],
        "cluster": [_cluster(eta=1.0, phi=2.0)],
    }
    row = _row(event)
    assert row.track.phi.tolist() == pytest.approx([1.0])  # track 1 only
    assert row.track.is_constituent.tolist() == [True]
    assert row.track.associated_by_link.tolist() == [True]
    assert row.cluster.phi.tolist() == pytest.approx([2.0])
    assert row.cluster.is_constituent.tolist() == [True]


def test_ghost_flag_and_then_flag_together_mark_the_same_track_separately():
    event = {
        "jet": [_jet(constituents=[(0, 0)], ghosts=[0, 1])],
        "charged": [_charged(track=0)],
        "track": [_track(eta=1.0), _track(eta=1.0, phi=1.0)],
    }
    row = _row(event)
    assert row.track.is_ghost_associated.tolist() == [True, True]
    assert row.track.is_constituent.tolist() == [True, False]


def test_link_of_minus_one_is_ignored():
    event = {
        "jet": [_jet(constituents=[(-1, -1), (0, 0)], ghosts=[-1])],
        "charged": [_charged(track=-1), _charged(eta=8.0)],  # the -1 hop and link must not select the last object
        "track": [_track(), _track(eta=8.0)],
        "cluster": [_cluster()],
    }
    row = _row(event)
    assert row.charged.eta.tolist() == pytest.approx([9.0])
    assert len(row.track) == 0


def test_nan_coordinate_is_included_through_a_link_only():
    nan = math.nan
    event = {
        "jet": [_jet(constituents=[(1, 0)])],
        "charged": [_charged(eta=nan), _charged(eta=nan), _charged(phi=nan)],
    }
    members = _row(event).charged
    assert len(members) == 1
    assert members.is_constituent.tolist() == [True]
    assert math.isnan(members.eta[0])


@pytest.mark.parametrize(
    ("jet_phi", "object_phi", "delta_phi"),
    [(3.1, -3.1, 2.0 * math.pi - 6.2), (-3.1, 3.1, 6.2 - 2.0 * math.pi), (0.5, 0.7, 0.2)],
)
def test_phi_wrap_around_in_membership_and_delta_phi(jet_phi, object_phi, delta_phi):
    event = {"jet": [_jet(phi=jet_phi)], "hit": [_hit(eta=0.1, phi=object_phi)]}
    member = _row(event).hit[0]
    assert member.delta_eta == pytest.approx(0.1, abs=1e-6)
    assert member.delta_phi == pytest.approx(delta_phi, abs=1e-5)


def test_delta_r_is_strict():
    event = {"jet": [_jet()], "hit": [_hit(eta=0.4), _hit(eta=0.3999999)]}
    members = _row(event).hit
    assert members.eta.tolist() == pytest.approx([0.3999999])


def test_an_object_in_the_cones_of_two_jets_appears_in_both_with_its_own_flags():
    rows = _reco_rows(
        [
            {
                "jet": [_jet(eta=0.0), _jet(eta=0.3, constituents=[(0, 0)])],
                "charged": [_charged(eta=0.15)],
            }
        ]
    )
    assert rows.charged.is_constituent.tolist() == [[False], [True]]
    assert rows.charged.associated_by_link.tolist() == [[False], [True]]


def test_cone_only_list_marks_every_member_by_delta_r():
    event = {"jet": [_jet()], "hit": [_hit(eta=0.1), _hit(eta=5.0)]}
    members = _row(event).hit
    assert members.eta.tolist() == pytest.approx([0.1])
    assert members.associated_by_link.tolist() == [False]
    assert "is_constituent" not in ak.fields(members)


def test_a_collection_absent_from_the_file_gives_every_jet_an_empty_list():
    sources = {"gen": _gen_events([[]]), "reco": _reco_events([{"jet": [_jet()]}])}
    absent = ak.zip({name: empty_lists(1, "float32") for name in ("energy", "eta", "phi")}, depth_limit=2)
    sources["reco"] = ak.with_field(sources["reco"], absent, "hit")

    rows = build_jet_view(sources, _truth_jets([[]]), CONFIG)["reco"]

    assert ak.to_list(rows.hit) == [[]]
    assert set(ak.fields(rows.hit)) == {"energy", "eta", "phi", "delta_eta", "delta_phi", "log_pt", "log_energy",
                                        "associated_by_link"}  # fmt: skip


def test_a_jet_with_no_members_at_an_event_boundary():
    """The pitfall of T9: an empty inner list at an event boundary must stay with its own event."""
    rows = _reco_rows(
        [
            {"jet": [_jet()], "charged": [_charged(eta=0.1)]},
            {"jet": [_jet()]},
            {"jet": [_jet()], "charged": [_charged(eta=0.2), _charged(eta=0.3)]},
            {},
            {"jet": [_jet(), _jet(eta=2.0)], "charged": [_charged(eta=0.1)]},
        ]
    )
    assert rows.event_number.tolist() == [1, 2, 3, 5, 5]
    assert ak.num(rows.charged).tolist() == [1, 0, 2, 1, 0]
    assert ak.flatten(rows.charged.eta).tolist() == pytest.approx([0.1, 0.2, 0.3, 0.1])


# Derived fields


@pytest.mark.parametrize(
    ("event", "log_pt", "log_energy"),
    [
        # pt and mass, no energy
        (
            {"charged": [_charged(eta=0.1, pt=2.0, mass=0.5)]},
            math.log(2.0),
            math.log(math.hypot(2.0 * math.cosh(0.1), 0.5)),
        ),
        # pt only
        ({"neutral": [_neutral(eta=0.1, pt=2.0)]}, math.log(2.0), math.log(2.0 * math.cosh(0.1))),
        # energy and mass, no pt
        ({"cluster": [_cluster(eta=0.1, energy=2.0, mass=0.5)]}, math.log(2.0 / math.cosh(0.1)), math.log(2.0)),
        # energy only
        ({"hit": [_hit(eta=0.1, energy=2.0)]}, math.log(2.0 / math.cosh(0.1)), math.log(2.0)),
        # zero and negative values give NaN, not -inf
        ({"charged": [_charged(eta=0.1, pt=0.0, mass=0.5)]}, math.nan, math.log(0.5)),
        ({"neutral": [_neutral(eta=0.1, pt=0.0)]}, math.nan, math.nan),
        ({"cluster": [_cluster(eta=0.1, energy=0.0)]}, math.nan, math.nan),
        ({"cluster": [_cluster(eta=0.1, energy=-1.0)]}, math.nan, math.nan),
    ],
    ids=[
        "pt_and_mass", "pt_only", "energy_and_mass", "energy_only", "zero_pt_massive", "zero_pt_massless", "zero_e",
        "neg_e",
    ],
)
def test_log_pt_and_log_energy(event, log_pt, log_energy):
    collection = next(iter(event))
    member = _row({"jet": [_jet()], **event})[collection][0]
    assert member.log_pt == pytest.approx(log_pt, nan_ok=True, abs=1e-6)
    assert member.log_energy == pytest.approx(log_energy, nan_ok=True, abs=1e-6)


def test_records_are_null_at_link_minus_one():
    rows = _reco_rows(
        [{"jet": [_jet(tag=1), _jet(tag=-1, eta=2.0)], "tag": [{"score": 0.5}, {"score": 0.9}]}]
    )
    assert rows.tag.to_list() == [{"score": 0.9}, None]


def test_event_record_has_no_raw_and_nothing_has_link_columns():
    rows = _reco_rows(
        [
            {
                "jet": [_jet(constituents=[(0, 0)], tag=0)],
                "charged": [_charged(eta=0.1, track=0)],
                "track": [_track()],
                "tag": [{"score": 0.5}],
            }
        ]
    )
    assert rows.event.fields == ["rho"]
    assert rows.event.rho.tolist() == [3.0]
    assert "raw" in rows.fields
    assert not {"constituent_index", "constituent_target", "ghost_index", "tag_index"} & set(rows.fields)
    assert "raw" in ak.fields(rows.charged)
    assert "track_index" not in ak.fields(rows.charged)
    assert rows.tag.fields == ["score"]


# Events and types


@pytest.mark.parametrize("seed, numbers", [(8, [1]), (7, [2]), (7, [1, 2])])
def test_events_that_do_not_line_up_raise(seed, numbers):
    sources = {"gen": _gen_events([[]]), "reco": _reco_events([{}] * len(numbers), numbers, seed)}
    with pytest.raises(ValueError, match="reco"):
        build_jet_view(sources, _truth_jets([[]]), CONFIG)


def test_truth_jets_of_the_wrong_length_raise():
    sources = {"gen": _gen_events([[]]), "reco": _reco_events([{}])}
    with pytest.raises(ValueError, match="truth_jets"):
        build_jet_view(sources, _truth_jets([[], []]), CONFIG)


def test_a_link_past_the_end_of_its_collection_raises():
    """Left unchecked, the flat position would silently select an object of the next event."""
    event = {"jet": [_jet(constituents=[(1, 0)])], "charged": [_charged(eta=0.1)]}
    with pytest.raises(ValueError, match="past the end"):
        _reco_rows([event, {"charged": [_charged(eta=0.2)]}])


def test_events_with_no_jets_give_no_rows_and_keep_the_column_types():
    empty = _view([{}, {"charged": [_charged(eta=0.1)]}])
    full = _view(
        [
            {
                "jet": [_jet(constituents=[(0, 0)], ghosts=[0], tag=0)],
                "charged": [_charged(eta=0.1)],
                "track": [_track()],
                "tag": [{"score": 0.5}],
            }
        ],
        [[_truth_jet()]],
    )
    assert len(empty["truth"]) == len(empty["reco"]) == 0
    assert str(empty["reco"].type.content) == str(full["reco"].type.content)
    assert str(empty["truth"].type.content) == str(full["truth"].type.content)


# The truth side


def test_truth_rows_carry_constituents_only_with_their_flags_and_the_event_weight():
    truth = [[_truth_jet(eta=0.0, constituents=[1, 2]), _truth_jet(eta=3.0)]]
    particles = [
        [
            # Every particle sits within the cone; only those in constituent_index are members.
            {**_PROTOTYPE_PARTICLE, "eta": 0.1, "pdg_id": 1},
            {**_PROTOTYPE_PARTICLE, "eta": 0.2, "pdg_id": 2},
            {**_PROTOTYPE_PARTICLE, "eta": 0.3, "pdg_id": 3},
        ]
    ]
    rows = _view([{}], truth, particles)["truth"]
    assert rows.pair_id.tolist() == [0, 1]
    assert rows.jet_index.tolist() == [0, 1]
    assert rows.weight.tolist() == [2.0, 2.0]
    assert rows.seed.tolist() == [SEED, SEED]
    assert "constituent_index" not in rows.fields
    members = rows.particle[0]
    assert members.pdg_id.tolist() == [2, 3]
    assert members.is_constituent.tolist() == [True, True]
    assert members.associated_by_link.tolist() == [True, True]
    assert members.delta_eta.tolist() == pytest.approx([0.2, 0.3], abs=1e-6)
    assert "production_vertex_index" not in ak.fields(members)
    assert "raw" in ak.fields(members)
    assert len(rows.particle[1]) == 0


# views/jets.yaml


def test_the_packaged_config():
    config = load_jet_view_config()
    assert config.pairing_max_delta_r == 0.3
    assert config.association_delta_r == 0.4
    assert config.unmatched_reco_jet_pt_min == 20.0
    assert (config.truth_source, config.truth_particles) == ("hepmc3", "particle")
    atlas = config.reco["atlas_physlite"]
    assert atlas.records == {"btagging": ("btagging", "btagging")}
    # The target codes follow the `targets` of the schema's constituent link.
    assert atlas.lists["flow_element_charged"]["is_constituent"].target_code == 0
    assert atlas.lists["flow_element_neutral"]["is_constituent"].target_code == 1
    assert atlas.lists["track"]["is_ghost_associated"] == FlagLink("ghost_track")
    assert atlas.lists["track"]["is_constituent"] == FlagLink("constituent", "flow_element_charged", 0, "track_index")
    assert atlas.lists["topo_cluster"]["is_constituent"] == FlagLink(
        "constituent", "flow_element_neutral", 1, "topo_cluster_index"
    )
    cms = config.reco["cms_nano"]
    assert cms.records == {}
    assert cms.lists["pf_candidate"]["is_constituent"] == FlagLink("constituent")
    assert cms.lists["track"] == cms.lists["pf_cluster_hf"] == cms.lists["sv"] == {}


def test_the_view_code_names_no_experiment():
    source = (resources.files("colviews") / "views/jets.py").read_text(encoding="utf-8").lower()
    assert not any(word in source for word in ("atlas", "cms", "hepmc", "physlite", "nano", "flow_element", "pf_cand"))
