"""Tests of the ATLAS PHYSLITE reader on the test file, and of the shallow-copy fallback on a synthetic case."""

from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import awkward as ak
import numpy as np
import pytest
import uproot

from colviews.schema import SourceSchema, load_schema, parse_schema
from colviews.sources.atlas_physlite import (
    _codes_to_nan,
    _first_or_nan,
    _met_term,
    _shallow_copy_columns,
    handled_branches,
    member_branches,
    read_events,
)
from colviews.sources.uproot_common import is_numeric_branch, uncovered_branches

FLOAT32_EPSILON = float(np.finfo(np.float32).eps)
FLOAT32_RELATIVE_TOLERANCE = 1e-6  # generous bound for one float32 rounding on each side of a comparison


def static(container: str, member: str) -> str:
    """The uproot key of a static member."""
    return f"{container}Aux./{container}Aux.{member}"


@pytest.fixture(scope="module")
def schema() -> SourceSchema:
    return load_schema("atlas_physlite")


@pytest.fixture(scope="module")
def path(testdata: Path) -> str:
    return str(testdata / "atlas/DAOD_PHYSLITE.out.pool.root")


@pytest.fixture(scope="module")
def tree(path: str) -> Iterator[uproot.TTree]:
    with uproot.open(path) as file:
        yield file["CollectionTree"]


@pytest.fixture(scope="module")
def events(path: str, schema: SourceSchema) -> ak.Array:
    return ak.concatenate(list(read_events(path, schema, step_size=100)))


def raw(tree: uproot.TTree, branch: str) -> ak.Array:
    return tree[branch].array(library="ak")


def assert_close(actual: ak.Array, expected: ak.Array) -> None:
    """Equal per object up to float32 rounding, with the same jagged structure."""
    if actual.ndim > 1:
        assert ak.all(ak.num(actual, axis=1) == ak.num(expected, axis=1))
    assert_close_numpy(ak.to_numpy(ak.flatten(actual, axis=None)), ak.to_numpy(ak.flatten(expected, axis=None)))


def assert_close_numpy(actual: np.ndarray, expected: np.ndarray) -> None:
    assert np.allclose(actual, expected, rtol=FLOAT32_RELATIVE_TOLERANCE, atol=0)


# Coverage of the file


def test_every_branch_is_accounted_for(path: str, schema: SourceSchema) -> None:
    assert uncovered_branches(path, schema, member_branches, handled_branches(path, schema)) == []


def test_raw_keeps_every_numeric_member_without_a_canonical_field(
    tree: uproot.TTree, schema: SourceSchema, events: ak.Array
) -> None:
    # Guards against an ignore pattern that is broader than intended, which uncovered_branches cannot see.
    branches = dict(tree.items())
    for collection in (schema.event, *schema.collections):
        members = member_branches(list(branches), collection.container)
        numeric = {member for member, branch in members.items() if is_numeric_branch(branches[branch])}
        record = events[collection.name]
        kept = set(ak.fields(record.raw)) if "raw" in ak.fields(record) else set()
        expected_missing = {"N_BAD_CELLS"} if collection.name == "flow_element_neutral" else set()
        assert numeric - kept - {field.branch for field in collection.fields} == expected_missing, collection.name


def test_member_branches_finds_static_and_dynamic_members_but_not_split_link_halves() -> None:
    names = [
        "JetsAux./JetsAux.pt",
        "JetsAuxDyn.eta",
        "JetsAuxDyn.link",
        "JetsAuxDyn.link/JetsAuxDyn.link.m_persKey",
        "JetsAux.",
        "Jets",
        "OtherAuxDyn.pt",
    ]
    assert member_branches(names, "Jets") == {
        "pt": "JetsAux./JetsAux.pt",
        "eta": "JetsAuxDyn.eta",
        "link": "JetsAuxDyn.link",
    }
    assert member_branches(names, None) == {}


# Units


@pytest.mark.parametrize(
    ("collection", "field", "branch"),
    [
        ("jet", "pt", "AnalysisJetsAuxDyn.pt"),
        ("jet", "constit_scale_pt", "AnalysisJetsAuxDyn.JetConstitScaleMomentum_pt"),
        ("flow_element_charged", "pt", static("GlobalChargedParticleFlowObjects", "pt")),
        ("flow_element_charged", "chsg_pt", "CHSGChargedParticleFlowObjectsAuxDyn.pt"),
        ("flow_element_neutral", "cssk_pt", "CSSKGNeutralParticleFlowObjectsAuxDyn.pt"),
        ("truth_particle", "energy", static("TruthParticles", "e")),
        ("topo_cluster", "energy", static("CaloCalTopoClusters", "calE")),
    ],
)
def test_energies_are_the_raw_mev_times_1e_minus_3(
    events: ak.Array, tree: uproot.TTree, collection: str, field: str, branch: str
) -> None:
    assert_close(events[collection][field], raw(tree, branch) * 1e-3)


def test_q_over_p_is_in_inverse_gev(events: ak.Array, tree: uproot.TTree) -> None:
    assert_close(events.track.q_over_p, raw(tree, static("InDetTrackParticles", "qOverP")) * 1e3)


@pytest.mark.parametrize(
    ("collection", "field", "branch"),
    [
        ("track", "d0", static("InDetTrackParticles", "d0")),
        ("track", "vz", static("InDetTrackParticles", "vz")),
        ("truth_primary_vertex", "z", "TruthPrimaryVerticesAuxDyn.z"),
    ],
)
def test_lengths_are_unchanged(events: ak.Array, tree: uproot.TTree, collection: str, field: str, branch: str) -> None:
    assert ak.all(events[collection][field] == raw(tree, branch))


@pytest.mark.parametrize(
    ("column", "expected"),
    [
        (lambda e: e.track.pt, "float32"),
        (lambda e: e.track.eta, "float32"),
        (lambda e: e.track.charge, "float32"),
        (lambda e: e.flow_element_charged.pflow_weight, "float32"),
        (lambda e: e.flow_element_neutral.cssk_pt, "float32"),
        (lambda e: e.flow_element_charged.chsg_matched_to_pv, "int8"),
        (lambda e: e.event.rho, "float32"),
        (lambda e: e.event.reco_vertex_z, "float32"),
        (lambda e: e.event.truth_vertex_z, "float32"),
        (lambda e: e.event.met_truth_pt, "float32"),
        (lambda e: e.event.met_truth_phi, "float32"),
        (lambda e: e.flow_element_neutral.cssk_eta, "float32"),
        (lambda e: e.vertex.z, "float32"),
        (lambda e: e.event.n_vertices, "int32"),
    ],
)
def test_derived_columns_have_their_storage_type(events: ak.Array, column, expected: str) -> None:
    assert str(ak.type(column(events))).endswith(f"* {expected}")


# Shallow copies and the PFlow weight


def test_pflow_weight_equals_the_pfo_weight_file_per_object(events: ak.Array, testdata: Path) -> None:
    with uproot.open(testdata / "atlas/pfo_weight.root") as file:
        stored = file["CollectionTree"].arrays(["eventNumber", "GlobalChargedParticleFlowObjects_weight"], library="ak")
    entry_of_event = {int(number): entry for entry, number in enumerate(ak.to_numpy(stored.eventNumber))}
    entries = [entry_of_event[int(number)] for number in ak.to_numpy(events.event_number)]
    expected = stored.GlobalChargedParticleFlowObjects_weight[entries]
    weight = events.flow_element_charged.pflow_weight

    assert ak.all(ak.num(weight, axis=1) == ak.num(expected, axis=1))
    assert ak.max(np.abs(weight - expected)) <= FLOAT32_EPSILON
    assert ak.any(weight < 0.999)  # a weight stuck at 1 would otherwise pass


@pytest.mark.parametrize(
    ("collection", "prefix"),
    [("flow_element_charged", "chsg"), ("flow_element_neutral", "chsg"), ("flow_element_neutral", "cssk")],
)
@pytest.mark.parametrize("variable", ["pt", "eta", "phi", "mass"])
def test_shallow_copies_are_index_aligned_with_global(
    events: ak.Array, collection: str, prefix: str, variable: str
) -> None:
    record = events[collection]
    assert ak.all(ak.num(record[f"{prefix}_{variable}"], axis=1) == ak.num(record.pt, axis=1))


def test_chsg_matched_to_pv_equals_the_raw_flag(events: ak.Array, tree: uproot.TTree) -> None:
    flag = events.flow_element_charged.chsg_matched_to_pv
    assert ak.all(flag == raw(tree, "CHSGChargedParticleFlowObjectsAuxDyn.matchedToPV"))
    assert set(ak.to_list(ak.flatten(flag))) == {0, 1}


def test_cssk_weights_equal_the_raw_members(events: ak.Array, tree: uproot.TTree) -> None:
    neutral = events.flow_element_neutral
    assert ak.all(neutral.cssk_cs_weight == raw(tree, "CSSKGNeutralParticleFlowObjectsAuxDyn.CSWeight"))
    soft_killer_weight = raw(tree, "CSSKGNeutralParticleFlowObjectsAuxDyn.SoftKillerWeight")
    assert ak.all(neutral.cssk_soft_killer_weight == soft_killer_weight)


def test_objects_removed_by_cssk_have_zero_pt(events: ak.Array) -> None:
    neutral = events.flow_element_neutral
    removed = neutral.cssk_soft_killer_weight == 0
    assert ak.all((neutral.cssk_pt == 0) == removed)
    assert ak.all(neutral.cssk_pt[neutral.cssk_cs_weight == 0] == 0)
    assert 0 < ak.mean(removed) < 1


def test_cssk_direction_is_nan_only_for_objects_the_constituent_subtraction_removed(
    events: ak.Array, tree: uproot.TTree
) -> None:
    neutral = events.flow_element_neutral
    removed_by_cs = neutral.cssk_cs_weight == 0
    stored_eta = raw(tree, "CSSKGNeutralParticleFlowObjectsAuxDyn.eta")
    stored_phi = raw(tree, "CSSKGNeutralParticleFlowObjectsAuxDyn.phi")

    assert ak.sum(removed_by_cs) == 19322
    assert ak.all(np.isnan(neutral.cssk_eta) == removed_by_cs)
    assert ak.all(np.isnan(neutral.cssk_phi) == removed_by_cs)
    assert ak.all(neutral.cssk_eta[~removed_by_cs] == stored_eta[~removed_by_cs])
    assert ak.all((stored_eta[removed_by_cs] == 0) & (stored_phi[removed_by_cs] == 0))  # the code that NaN replaces


SYNTHETIC_SCHEMA = """\
source: synthetic
tree: CollectionTree
event_number: eventNumber
units: {energy: MeV, length: mm}
event:
  fields:
    mu: {branch: mu, unit: none}
collections:
  flow_element:
    container: Global
    fields:
      pt: {branch: pt, unit: energy}
      eta: {branch: eta, unit: none}
    shallow_copies:
      chsg:
        container: CHSG
        fields:
          pt: {branch: pt, unit: energy}
          eta: {branch: eta, unit: none}
          matched_to_pv: {branch: matchedToPV, unit: none}
"""


@pytest.fixture
def synthetic() -> tuple[SourceSchema, ak.Array]:
    """Three events with 2, 1 and 0 Global objects, in GeV."""
    schema = parse_schema(SYNTHETIC_SCHEMA, origin="test")
    pt = ak.values_astype(ak.Array([[10.0, 20.0], [30.0], []]), np.float32)
    eta = ak.values_astype(ak.Array([[0.5, 1.5], [-1.0], []]), np.float32)
    return schema, ak.zip({"pt": pt, "eta": eta}, depth_limit=2)


def copy_columns(schema: SourceSchema, record: ak.Array, extra: dict[str, list]) -> dict[str, ak.Array]:
    """The shallow-copy columns; matchedToPV, which has no Global counterpart, is always supplied unless overridden."""
    arrays = {"CHSGAuxDyn.matchedToPV": ak.Array([[1, 0], [1], []])} | {k: ak.Array(v) for k, v in extra.items()}
    return _shallow_copy_columns(record, schema.collections[0], arrays, schema)


def test_stored_shallow_copy_values_are_scaled_and_used(synthetic: tuple[SourceSchema, ak.Array]) -> None:
    schema, record = synthetic
    extra = {"CHSGAuxDyn.pt": [[5000.0, 6000.0], [7000.0], []], "CHSGAuxDyn.eta": [[0.25, 0.75], [-0.5], []]}

    columns = copy_columns(schema, record, extra)

    assert ak.to_list(ak.flatten(columns["chsg_pt"])) == pytest.approx([5.0, 6.0, 7.0], rel=1e-6)
    assert ak.to_list(columns["chsg_eta"]) == [[0.25, 0.75], [-0.5], []]
    assert ak.to_list(columns["chsg_matched_to_pv"]) == [[1, 0], [1], []]


def test_absent_shallow_copy_branch_takes_the_global_value(synthetic: tuple[SourceSchema, ak.Array]) -> None:
    schema, record = synthetic

    columns = copy_columns(schema, record, {"CHSGAuxDyn.pt": [[5000.0, 6000.0], [7000.0], []]})

    assert ak.to_list(columns["chsg_eta"]) == ak.to_list(record.eta)


def test_empty_shallow_copy_vector_takes_the_global_value_for_that_event_only(
    synthetic: tuple[SourceSchema, ak.Array]
) -> None:
    schema, record = synthetic

    extra = {"CHSGAuxDyn.pt": [[5000.0, 6000.0], [], []], "CHSGAuxDyn.eta": [[], [-0.5], []]}

    columns = copy_columns(schema, record, extra)

    assert ak.to_list(ak.flatten(columns["chsg_pt"])) == pytest.approx([5.0, 6.0, 30.0], rel=1e-6)
    assert ak.to_list(ak.num(columns["chsg_pt"], axis=1)) == [2, 1, 0]
    assert ak.to_list(columns["chsg_eta"]) == [[0.5, 1.5], [-0.5], []]


def test_non_empty_shallow_copy_of_the_wrong_length_raises(synthetic: tuple[SourceSchema, ak.Array]) -> None:
    schema, record = synthetic

    extra = {"CHSGAuxDyn.pt": [[5000.0], [7000.0], []], "CHSGAuxDyn.eta": [[0.25, 0.75], [-0.5], []]}

    with pytest.raises(ValueError, match="chsg_pt"):
        copy_columns(schema, record, extra)


@pytest.mark.parametrize("matched_to_pv", [None, [[1], [1], []]])
def test_shallow_copy_member_without_a_global_counterpart_cannot_fall_back(
    synthetic: tuple[SourceSchema, ak.Array], matched_to_pv: list | None
) -> None:
    schema, record = synthetic
    extra = {} if matched_to_pv is None else {"CHSGAuxDyn.matchedToPV": ak.Array(matched_to_pv)}

    with pytest.raises(ValueError, match="chsg_matched_to_pv"):
        _shallow_copy_columns(record, schema.collections[0], extra, schema)


# Physics facts of docs/BRIEF.md


def test_gn2v00_scores_equal_the_raw_branches_for_every_jet(events: ak.Array, tree: uproot.TTree) -> None:
    btagging = events.btagging
    for name in ("pb", "pc", "pu"):
        assert ak.all(btagging[f"gn2v00_{name}"] == raw(tree, f"BTagging_AntiKt4EMPFlowAuxDyn.GN2v00_{name}"))

    # That includes the jets sharing one identical triple, which stay as ATLAS stored them.
    triples = Counter(zip(*(ak.to_list(ak.flatten(btagging[f"gn2v00_{name}"])) for name in ("pb", "pc", "pu"))))
    assert triples.most_common(1)[0][1] == 118


JET_TAGGER_BRANCHES = {
    "f_jvt": "DFCommonJets_fJvt",
    "qg_n_tracks": "DFCommonJets_QGTagger_NTracks",
    "qg_tracks_width": "DFCommonJets_QGTagger_TracksWidth",
    "qg_tracks_c1": "DFCommonJets_QGTagger_TracksC1",
}


def test_quark_gluon_track_variables_are_nan_exactly_for_the_jets_with_no_tracks(
    events: ak.Array, tree: uproot.TTree
) -> None:
    """Keyed on qg_n_tracks == 0, the flag, not on the value; the file stores -1 there and no other negative value."""

    def stored_and_canonical(field: str) -> tuple[np.ndarray, np.ndarray]:
        stored = raw(tree, f"AnalysisJetsAuxDyn.{JET_TAGGER_BRANCHES[field]}")
        return ak.to_numpy(ak.flatten(stored)), ak.to_numpy(ak.flatten(events.jet[field]))

    stored_n_tracks, n_tracks = stored_and_canonical("qg_n_tracks")
    no_tracks = n_tracks == 0
    assert len(no_tracks) == 862
    assert no_tracks.sum() == 128
    assert np.array_equal(n_tracks, stored_n_tracks)
    for field in ("qg_tracks_width", "qg_tracks_c1"):
        stored, values = stored_and_canonical(field)
        assert np.array_equal(np.isnan(values), no_tracks), field
        assert np.all(stored[no_tracks] == -1), field  # the code that NaN replaces
        assert np.all(values[~no_tracks] >= 0), field
        assert np.array_equal(values[~no_tracks], stored[~no_tracks]), field
        assert values.dtype == np.float32, field
    assert n_tracks.dtype == np.int32


def test_quark_gluon_track_variables_follow_the_track_count_not_their_value() -> None:
    """On the test seed "no tracks" and "stored -1" are the same 128 jets, so made-up jets tell the rules apart: one
    with no tracks and a stored value, and one with tracks and a stored -1."""

    def per_object(values: list, dtype: type) -> ak.Array:
        return ak.values_astype(ak.Array([values]), dtype)

    columns = {
        "jet": ak.zip(
            {
                "qg_n_tracks": per_object([0, 3], np.int32),
                "qg_tracks_width": per_object([0.5, -1.0], np.float32),
                "qg_tracks_c1": per_object([0.2, -1.0], np.float32),
            },
            depth_limit=2,
        ),
        "flow_element_neutral": ak.zip(
            {name: per_object([1.0], np.float32) for name in ("cssk_cs_weight", "cssk_eta", "cssk_phi")}, depth_limit=2
        ),
        "vertex": ak.zip(
            {"vertex_type": per_object([1], np.int32), **{name: per_object([0.0], np.float32) for name in "xyz"}},
            depth_limit=2,
        ),
    }
    jet = _codes_to_nan(columns)["jet"]
    for field in ("qg_tracks_width", "qg_tracks_c1"):
        assert ak.to_list(ak.flatten(jet[field])) == pytest.approx([np.nan, -1.0], nan_ok=True), field
    assert ak.to_list(jet.qg_n_tracks) == [[0, 3]]


def test_forward_jvt_is_kept_as_stored_including_its_zeros(events: ak.Array, tree: uproot.TTree) -> None:
    """0 is the value of fJvt for most central jets, not a code."""
    f_jvt = ak.to_numpy(ak.flatten(events.jet.f_jvt))
    assert not np.isnan(f_jvt).any()
    assert np.count_nonzero(f_jvt == 0) == 787
    assert np.array_equal(f_jvt, ak.to_numpy(ak.flatten(raw(tree, "AnalysisJetsAuxDyn.DFCommonJets_fJvt"))))


def test_jet_tagger_fields_are_not_in_raw(events: ak.Array) -> None:
    assert set(JET_TAGGER_BRANCHES.values()) & set(ak.fields(events.jet.raw)) == set()


def test_no_charged_flow_element_above_100_gev(events: ak.Array) -> None:
    assert ak.max(events.flow_element_charged.pt) < 100


def test_no_muon_below_3_gev(events: ak.Array) -> None:
    assert ak.min(events.muon.pt) >= 3


def test_mu_is_the_raw_member_and_takes_two_values_fixed_per_lumi_block(events: ak.Array, tree: uproot.TTree) -> None:
    mu = ak.to_numpy(events.event.mu)
    lumi_block = ak.to_numpy(events.event.lumi_block)

    assert np.array_equal(mu, ak.to_numpy(raw(tree, "EventInfoAuxDyn.actualInteractionsPerCrossing")))
    assert Counter(mu.tolist()) == {15.5: 50, 31.5: 50}
    assert all(len(set(mu[lumi_block == block])) == 1 for block in np.unique(lumi_block))


def test_mu_average_is_the_raw_member(events: ak.Array, tree: uproot.TTree) -> None:
    assert ak.all(events.event.mu_average == raw(tree, "EventInfoAuxDyn.averageInteractionsPerCrossing"))


def test_event_numbers_are_1_to_100_out_of_order(events: ak.Array) -> None:
    numbers = ak.to_numpy(events.event_number)

    assert np.array_equal(np.sort(numbers), np.arange(1, 101))
    assert np.any(np.diff(numbers) < 0)


def test_positions_of_real_vertices_are_unchanged_and_the_dummy_vertex_has_none(
    events: ak.Array, tree: uproot.TTree
) -> None:
    vertex = events.vertex
    is_dummy = vertex.vertex_type == 0
    z = raw(tree, "PrimaryVerticesAuxDyn.z")

    assert ak.sum(is_dummy) == 100
    assert ak.all(vertex.z[~is_dummy] == z[~is_dummy])
    assert ak.all(np.isnan(vertex.x[is_dummy]) & np.isnan(vertex.y[is_dummy]) & np.isnan(vertex.z[is_dummy]))
    # The stored position of the dummy is a copy of the primary vertex, so it is no measurement.
    assert ak.all(ak.firsts(z[is_dummy]) == ak.firsts(z[vertex.vertex_type == 1]))


def test_exactly_one_primary_vertex_in_every_event(events: ak.Array) -> None:
    assert ak.all(ak.sum(events.vertex.vertex_type == 1, axis=1) == 1)


@pytest.mark.parametrize("coordinate", ["x", "y", "z"])
def test_reco_vertex_is_the_raw_vertex_of_type_1(events: ak.Array, tree: uproot.TTree, coordinate: str) -> None:
    values = raw(tree, f"PrimaryVerticesAuxDyn.{coordinate}")
    types = raw(tree, "PrimaryVerticesAuxDyn.vertexType")
    expected = [row[list(kind).index(1)] for row, kind in zip(ak.to_list(values), ak.to_list(types))]

    assert ak.to_list(events.event[f"reco_vertex_{coordinate}"]) == expected


def test_event_without_a_primary_vertex_has_nan_reco_vertex() -> None:
    # read_events derives reco_vertex_* this way; the test file has no such event.
    result = _first_or_nan(ak.Array([[1.5, 2.5], []]))
    assert result[0] == 1.5 and np.isnan(result[1])


@pytest.mark.parametrize("coordinate", ["x", "y", "z"])
def test_truth_vertex_is_the_only_truth_primary_vertex(events: ak.Array, tree: uproot.TTree, coordinate: str) -> None:
    values = raw(tree, f"TruthPrimaryVerticesAuxDyn.{coordinate}")

    assert ak.all(ak.num(values, axis=1) == 1)
    assert ak.to_list(events.event[f"truth_vertex_{coordinate}"]) == ak.to_list(ak.firsts(values))


def test_truth_hard_scatter_vertex_z_has_a_standard_deviation_of_38_mm(events: ak.Array) -> None:
    assert abs(np.std(ak.to_numpy(events.event.truth_vertex_z)) - 38) < 0.5


def test_truth_hard_scatter_vertex_is_also_the_first_truth_vertex(events: ak.Array) -> None:
    assert ak.all(ak.firsts(events.truth_vertex.z) == events.event.truth_vertex_z)


def test_n_vertices_counts_primary_and_pileup_vertices(events: ak.Array, tree: uproot.TTree) -> None:
    vertex_types = ak.to_list(raw(tree, "PrimaryVerticesAuxDyn.vertexType"))
    expected = [sum(kind in (1, 3) for kind in row) for row in vertex_types]

    assert ak.to_list(events.event.n_vertices) == expected


def test_rho_is_the_event_shape_density_in_gev(events: ak.Array, tree: uproot.TTree) -> None:
    assert_close(events.event.rho, raw(tree, "Kt4EMPFlowEventShapeAuxDyn.Density") * 1e-3)


@pytest.mark.parametrize(
    ("variant", "container", "term"),
    [
        ("truth", "MET_Truth", "NonInt"),
        ("truth_int", "MET_Truth", "Int"),
        ("truth_int_out", "MET_Truth", "IntOut"),
        ("truth_int_muons", "MET_Truth", "IntMuons"),
        ("soft_clus", "MET_Core_AnalysisMET", "SoftClusCore"),
        ("soft_trk", "MET_Core_AnalysisMET", "PVSoftTrkCore"),
    ],
)
def test_met_term_pt_and_phi_against_the_raw_members(
    events: ak.Array, tree: uproot.TTree, variant: str, container: str, term: str
) -> None:
    names, mpx, mpy = (ak.to_list(raw(tree, f"{container}AuxDyn.{member}")) for member in ("name", "mpx", "mpy"))
    positions = [row.index(term) for row in names]
    x = np.array([row[position] for row, position in zip(mpx, positions)], dtype=np.float64)
    y = np.array([row[position] for row, position in zip(mpy, positions)], dtype=np.float64)

    is_zero = (x == 0) & (y == 0)
    expected_phi = np.where(is_zero, np.nan, np.arctan2(y, x))

    assert_close_numpy(ak.to_numpy(events.event[f"met_{variant}_pt"]), np.hypot(x, y) * 1e-3)
    assert np.allclose(ak.to_numpy(events.event[f"met_{variant}_phi"]), expected_phi, rtol=0, atol=1e-6, equal_nan=True)


@pytest.mark.parametrize(("variant", "n_zero"), [("truth", 8), ("truth_int_muons", 56)])
def test_a_met_term_that_is_exactly_zero_has_no_direction(events: ak.Array, variant: str, n_zero: int) -> None:
    pt, phi = ak.to_numpy(events.event[f"met_{variant}_pt"]), ak.to_numpy(events.event[f"met_{variant}_phi"])

    assert np.isnan(phi).sum() == n_zero
    assert np.array_equal(np.isnan(phi), pt == 0)


def met_extra(names: list[list[str]], mpx: list[list[float]], mpy: list[list[float]]) -> dict[str, ak.Array]:
    """The raw members of a synthetic MET_Truth, in MeV."""
    return {
        "MET_TruthAuxDyn.name": ak.Array(names),
        "MET_TruthAuxDyn.mpx": ak.values_astype(ak.Array(mpx), np.float32),
        "MET_TruthAuxDyn.mpy": ak.values_astype(ak.Array(mpy), np.float32),
    }


def test_met_term_is_selected_by_name_not_by_position(schema: SourceSchema) -> None:
    extra = met_extra(
        [["NonInt", "Int"], ["Int", "NonInt"]],
        [[3000.0, 1000.0], [1000.0, 0.0]],
        [[4000.0, 1000.0], [1000.0, 5000.0]],
    )

    pt, phi = _met_term(extra, "MET_Truth", "NonInt", schema)

    assert ak.to_list(pt) == pytest.approx([5.0, 5.0], rel=1e-6)
    assert ak.to_list(phi) == pytest.approx([np.arctan2(4.0, 3.0), np.pi / 2], rel=1e-6)


@pytest.mark.parametrize("names", [["Int", "IntOut"], ["NonInt", "NonInt"]])
def test_a_term_not_stored_exactly_once_raises_naming_it(schema: SourceSchema, names: list[str]) -> None:
    extra = met_extra([["NonInt", "Int"], names], [[1.0, 2.0], [3.0, 4.0]], [[1.0, 2.0], [3.0, 4.0]])

    with pytest.raises(ValueError, match="NonInt"):
        _met_term(extra, "MET_Truth", "NonInt", schema)


def test_geant4_secondaries_lie_above_barcode_200000(events: ak.Array) -> None:
    barcode = events.truth_particle.barcode
    above = ak.sum(barcode > 200000)
    below = ak.sum(barcode < 200000)

    assert (below, above) == (158861, 5130)
    assert ak.sum(barcode == 200000) == 0
    event_1 = events.truth_particle[ak.to_numpy(events.event_number) == 1][0]
    assert ak.sum((event_1.status == 1) & (event_1.barcode < 200000)) == 570  # the HepMC status-1 count of event 1


@pytest.mark.parametrize(
    ("collections", "mean", "tolerance"),
    [
        (("flow_element_charged", "flow_element_neutral"), 650, 5),
        (("track",), 315, 0.5),
        (("topo_cluster",), 457, 0.5),
        (("truth_particle",), 1640, 5),
    ],
)
def test_mean_collection_size_per_event(
    events: ak.Array, collections: tuple[str, ...], mean: float, tolerance: float
) -> None:
    assert abs(sum(ak.mean(ak.num(events[name], axis=1)) for name in collections) - mean) < tolerance


def test_every_charged_flow_element_has_a_track_with_its_kinematics(events: ak.Array) -> None:
    # Tests the track pt, eta and charge derived from theta and q/p against independent stored values: a charged flow
    # element is a track, so the nearest track in (eta, phi) must carry the same pt and charge. Link columns are T6b's.
    delta_r_max = pt_deviation_max = 0.0
    for flow_element, track in zip(events.flow_element_charged, events.track):
        delta_eta = ak.to_numpy(flow_element.eta)[:, None] - ak.to_numpy(track.eta)[None, :]
        delta_phi = ak.to_numpy(flow_element.phi)[:, None] - ak.to_numpy(track.phi)[None, :]
        delta_phi = (delta_phi + np.pi) % (2 * np.pi) - np.pi
        delta_r = np.hypot(delta_eta, delta_phi)
        nearest = delta_r.argmin(axis=1)
        delta_r_max = max(delta_r_max, delta_r[np.arange(len(nearest)), nearest].max())
        pt_ratio = ak.to_numpy(flow_element.pt) / ak.to_numpy(track.pt)[nearest]
        pt_deviation_max = max(pt_deviation_max, np.abs(pt_ratio - 1).max())
        assert np.array_equal(ak.to_numpy(flow_element.charge), ak.to_numpy(track.charge)[nearest])

    assert delta_r_max < 3e-7
    assert pt_deviation_max < 1e-6


def test_chunks_concatenate_to_the_same_arrays_as_one_big_step(
    path: str, schema: SourceSchema, events: ak.Array
) -> None:
    pieces = list(read_events(path, schema, step_size=37))
    chunked = ak.concatenate(pieces)

    assert [len(piece) for piece in pieces] == [37, 37, 26]
    assert ak.array_equal(chunked, events, equal_nan=True)
    assert ak.type(chunked) == ak.type(events)
    assert ak.to_list(chunked.entry) == list(range(100))
