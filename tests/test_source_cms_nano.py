"""Tests of the NanoAOD reader on the staged test file. Quoted numbers are the verified facts of docs/BRIEF.md."""

import re
from collections.abc import Iterator

import awkward as ak
import numpy as np
import pytest
import uproot

from colviews.schema import SourceSchema, load_schema
from colviews.sources.cms_nano import handled_branches, member_branches, read_events
from colviews.sources.uproot_common import uncovered_branches

CM_TO_MM = 10.0

# The event fields ATLAS and CMS share: (canonical field, raw branch, factor to canonical units).
COMMON_EVENT_FIELDS = [
    ("reco_vertex_x", "PV_x", CM_TO_MM),
    ("reco_vertex_y", "PV_y", CM_TO_MM),
    ("reco_vertex_z", "PV_z", CM_TO_MM),
    ("truth_vertex_x", "GenVtx_x", CM_TO_MM),
    ("truth_vertex_y", "GenVtx_y", CM_TO_MM),
    ("truth_vertex_z", "GenVtx_z", CM_TO_MM),
    ("n_vertices", "PV_npvs", 1.0),
    ("rho", "fixedGridRhoFastjetAll", 1.0),
    ("mu", "Pileup_nTrueInt", 1.0),
]

MET_VARIANT_BRANCHES = {
    "pf": ("MET_pt", "MET_phi"),
    "puppi": ("PuppiMET_pt", "PuppiMET_phi"),
    "raw_pf": ("RawMET_pt", "RawMET_phi"),
    "raw_puppi": ("RawPuppiMET_pt", "RawPuppiMET_phi"),
    "calo": ("CaloMET_pt", "CaloMET_phi"),
    "chs": ("ChsMET_pt", "ChsMET_phi"),
    "tk": ("TkMET_pt", "TkMET_phi"),
    "deep_resolution": ("DeepMETResolutionTune_pt", "DeepMETResolutionTune_phi"),
    "deep_response": ("DeepMETResponseTune_pt", "DeepMETResponseTune_phi"),
    "gen": ("GenMET_pt", "GenMET_phi"),
    "fiducial_gen": ("MET_fiducialGenPt", "MET_fiducialGenPhi"),
}
MET_FIELDS = [
    (f"met_{variant}_{component}", branch, 1.0)
    for variant, branches in MET_VARIANT_BRANCHES.items()
    for component, branch in zip(("pt", "phi"), branches, strict=True)
]


@pytest.fixture(scope="module")
def nano_path(testdata) -> str:
    return str(testdata / "cms" / "step6_nano.root")


@pytest.fixture(scope="module")
def schema() -> SourceSchema:
    return load_schema("cms_nano")


@pytest.fixture(scope="module")
def tree(nano_path: str) -> Iterator[uproot.TTree]:
    with uproot.open(nano_path) as file:
        yield file["Events"]


@pytest.fixture(scope="module")
def raw(tree: uproot.TTree) -> dict[str, ak.Array]:
    """Every branch but the trigger decisions, as stored in the file."""
    return tree.arrays(filter_name=lambda name: not name.startswith(("HLT_", "L1_")), library="ak", how=dict)


@pytest.fixture(scope="module")
def events(nano_path: str, schema: SourceSchema) -> ak.Array:
    return next(read_events(nano_path, schema, step_size=1000))


def to_float64(column: ak.Array) -> np.ndarray:
    """All values of a column of any nesting, flat, in float64."""
    return ak.to_numpy(ak.flatten(column, axis=None)).astype(np.float64)


def constituents_per_jet(events: ak.Array, jets: str, candidates: str) -> ak.Array:
    """var * var * record: for each jet of each event, the linked candidates, through jets' constituent_index."""
    index = events[jets].constituent_index
    linked = events[candidates][ak.flatten(index, axis=2)]
    return ak.unflatten(linked, ak.flatten(ak.num(index, axis=2)), axis=1)


def delta_r(constituents: ak.Array, jets: ak.Array) -> ak.Array:
    delta_phi = (constituents.phi - jets.phi + np.pi) % (2 * np.pi) - np.pi
    return np.hypot(constituents.eta - jets.eta, delta_phi)


def vector_sum_pt(constituents: ak.Array) -> np.ndarray:
    """Per jet, the magnitude of the vector sum of its constituents' pT, in float64."""
    pt, phi = (ak.values_astype(constituents[name], np.float64) for name in ("pt", "phi"))
    return to_float64(np.hypot(ak.sum(pt * np.cos(phi), axis=2), ak.sum(pt * np.sin(phi), axis=2)))


def test_tree_has_the_expected_branch_count(tree: uproot.TTree) -> None:
    assert tree.name == "Events"
    assert len(tree.keys()) == 1589


def test_run_and_luminosity_block_are_one(events: ak.Array) -> None:
    assert ak.all(events.event.run == 1)
    assert ak.all(events.event.luminosity_block == 1)


def test_every_branch_is_covered(nano_path: str, schema: SourceSchema) -> None:
    assert uncovered_branches(nano_path, schema, member_branches, handled_branches(nano_path, schema)) == []


def test_event_number_and_entry(events: ak.Array, raw: dict[str, ak.Array]) -> None:
    assert ak.to_list(events.event_number) == ak.to_list(raw["event"])
    assert ak.to_list(events.entry) == list(range(100))


@pytest.mark.parametrize("field, branch, factor", COMMON_EVENT_FIELDS + MET_FIELDS)
def test_common_event_field_is_its_raw_branch(
    events: ak.Array, raw: dict[str, ak.Array], field: str, branch: str, factor: float
) -> None:
    assert np.allclose(to_float64(events.event[field]), to_float64(raw[branch]) * factor, rtol=1e-6, atol=0)


@pytest.mark.parametrize(
    "collection, field, branch, factor",
    [
        ("pf_candidate", "d0", "PFCands_d0", CM_TO_MM),
        ("pf_candidate", "dz", "PFCands_dz", CM_TO_MM),
        ("pf_candidate", "d0_err", "PFCands_d0Err", CM_TO_MM),
        ("pf_candidate", "dz_err", "PFCands_dzErr", CM_TO_MM),
        ("track", "vz", "Track_vz", CM_TO_MM),
        ("sv", "x", "SV_x", CM_TO_MM),
        ("other_pv", "z", "OtherPV_z", CM_TO_MM),
        ("pf_cluster_hf", "z", "PFClusterHF_z", CM_TO_MM),
        ("pf_candidate", "pt", "PFCands_pt", 1.0),
        ("pf_candidate", "trk_p", "PFCands_trkP", 1.0),
        ("jet", "mass", "Jet_mass", 1.0),
        ("pf_cluster_ecal", "energy", "PFClusterECAL_energy", 1.0),
    ],
)
def test_lengths_are_cm_times_ten_and_energies_unchanged(
    events: ak.Array, raw: dict[str, ak.Array], collection: str, field: str, branch: str, factor: float
) -> None:
    assert np.allclose(to_float64(events[collection][field]), to_float64(raw[branch]) * factor, rtol=1e-6, atol=0)


def test_every_canonical_field_follows_its_declared_unit(
    events: ak.Array, raw: dict[str, ak.Array], schema: SourceSchema
) -> None:
    factors = {"length": CM_TO_MM, "energy": 1.0, None: 1.0}
    records = [(events.event, schema.event, "")]
    records += [(events[collection.name], collection, f"{collection.container}_") for collection in schema.collections]
    wrong = [
        f"{spec.name}.{field.name}"
        for record, spec, prefix in records
        for field in spec.fields
        if not np.allclose(
            to_float64(record[field.name]),
            to_float64(raw[prefix + field.branch]) * factors[field.unit],
            rtol=1e-6,
            atol=0,
            equal_nan=True,
        )
    ]
    assert wrong == []


def test_every_branch_documented_in_cm_is_a_length_field(tree: uproot.TTree, schema: SourceSchema) -> None:
    """So that `raw` holds no value in cm. A significance is dimensionless, even where its title says "in cm"."""
    documented_in_cm = {
        branch.name
        for branch in tree.branches
        if re.search(r"\bcm\b", branch.title) and "significance" not in branch.title
    }
    assert len(documented_in_cm) > 30
    length_fields = {
        f"{collection.container}_{field.branch}"
        for collection in schema.collections
        for field in collection.fields
        if field.unit == "length"
    }
    assert documented_in_cm - length_fields == set()


def test_floats_are_float32_and_indices_int32(events: ak.Array) -> None:
    assert ak.flatten(events.pf_candidate.pt).layout.dtype == np.float32
    assert ak.flatten(events.jet.constituent_index, axis=None).layout.dtype == np.int32
    assert ak.flatten(events.gen_jet.constituent_index, axis=None).layout.dtype == np.int32


def test_member_lookup_separates_collections_from_scalars() -> None:
    names = [
        "event", "MET_pt", "HLT_IsoMu24", "nJet", "Jet_pt", "nJetPFCands", "JetPFCands_jetIdx",
        "nboostedTau", "boostedTau_pt", "nPSWeight", "PSWeight",
    ]  # fmt: skip
    assert member_branches(names, "Jet") == {"pt": "Jet_pt"}
    assert member_branches(names, None) == {"event": "event", "MET_pt": "MET_pt", "HLT_IsoMu24": "HLT_IsoMu24"}


def test_handled_branches_are_the_counters_and_the_link_columns(nano_path: str, schema: SourceSchema) -> None:
    handled = handled_branches(nano_path, schema)
    assert {"nJet", "nTrigObj", "nPSWeight", "nboostedTau"} <= handled
    assert {"JetPFCands_jetIdx", "JetPFCands_pFCandsIdx", "GenJetCands_jetIdx", "GenJetCands_pFCandsIdx"} <= handled
    assert "JetPFCands_pt" not in handled


def test_ignored_jet_constituent_pt_is_the_candidate_pt(raw: dict[str, ak.Array]) -> None:
    """The stated reason for ignoring JetPFCands_pt."""
    linked_pt = raw["PFCands_pt"][raw["JetPFCands_pFCandsIdx"]]
    assert ak.all(raw["JetPFCands_pt"] == linked_pt)


def test_ignored_parton_shower_weight_is_a_dummy(raw: dict[str, ak.Array]) -> None:
    """The stated reason for ignoring PSWeight."""
    assert ak.all(raw["PSWeight"] == 1.0)


def test_jet_pf_candidates_cover_every_jet(events: ak.Array, raw: dict[str, ak.Array]) -> None:
    assert ak.all(ak.num(events.jet.constituent_index, axis=2) >= 1)
    assert ak.all((raw["JetPFCands_jetIdx"] >= 0) & (raw["JetPFCands_jetIdx"] < ak.num(events.jet)))


def test_jet_constituent_index_points_into_pf_candidate(events: ak.Array) -> None:
    index = ak.flatten(events.jet.constituent_index, axis=2)
    assert ak.all((index >= 0) & (index < ak.num(events.pf_candidate)))


def test_jet_constituents_lie_within_the_cone(events: ak.Array) -> None:
    constituents = constituents_per_jet(events, "jet", "pf_candidate")
    largest = np.max(to_float64(delta_r(constituents, events.jet)))
    assert largest < 0.6
    assert round(largest, 2) == 0.57


def test_constituent_vector_sum_over_jet_pt_median(events: ak.Array) -> None:
    """All jets, vector sum (docs/DECISIONS.md, C3)."""
    constituents = constituents_per_jet(events, "jet", "pf_candidate")
    ratio = vector_sum_pt(constituents) / to_float64(events.jet.pt)
    assert round(float(np.median(ratio)), 2) == 0.96


def test_constituent_vector_sum_closes_on_the_uncorrected_jet_pt(events: ak.Array) -> None:
    """Jet_pt carries the jet energy corrections; pt * (1 - rawFactor) undoes them."""
    constituents = constituents_per_jet(events, "jet", "pf_candidate")
    raw_jet_pt = to_float64(events.jet.pt) * (1.0 - to_float64(events.jet.raw_factor))
    assert abs(float(np.median(vector_sum_pt(constituents) / raw_jet_pt)) - 1.0) < 1e-3


def test_gen_jet_constituent_index_points_into_gen_cand(events: ak.Array) -> None:
    index = ak.flatten(events.gen_jet.constituent_index, axis=2)
    assert ak.all((index >= 0) & (index < ak.num(events.gen_cand)))
    assert ak.all(ak.num(events.gen_jet.constituent_index, axis=2) >= 1)


def test_gen_jet_constituent_vector_sum_closes_on_gen_jet_pt(events: ak.Array) -> None:
    constituents = constituents_per_jet(events, "gen_jet", "gen_cand")
    ratio = vector_sum_pt(constituents) / to_float64(events.gen_jet.pt)
    assert abs(float(np.median(ratio)) - 1.0) < 1e-3


def charged_puppi_weights(events: ak.Array) -> np.ndarray:
    """PUPPI weights of the charged PF candidates: charge != 0, the same set as |pdgId| in 211, 11, 13."""
    return to_float64(events.pf_candidate[events.pf_candidate.charge != 0].puppi_weight)


def test_charged_puppi_weights_exactly_one(events: ak.Array) -> None:
    assert round(100 * float(np.mean(charged_puppi_weights(events) == 1))) == 15


def test_charged_puppi_weights_strictly_between_zero_and_one(events: ak.Array) -> None:
    # 5 %, not the brief's 4 %: measured 4.91 % (docs/DECISIONS.md, C5).
    weights = charged_puppi_weights(events)
    assert round(100 * float(np.mean((weights > 0) & (weights < 1)))) == 5


def test_other_pv_is_capped_but_the_vertex_count_is_not(events: ak.Array) -> None:
    assert ak.max(ak.num(events.other_pv)) <= 3
    assert ak.any(events.event.n_vertices > 3)


@pytest.mark.parametrize(
    "collections, expected, decimals",
    [
        (("pf_candidate",), 1495, 0),
        (("track",), 646, 0),
        (("pf_cluster_ecal", "pf_cluster_hcal", "pf_cluster_hf", "pf_cluster_ho"), 1300, -1),
        (("pf_cluster_hf",), 873, 0),
    ],
)
def test_mean_collection_size_per_event(
    events: ak.Array, collections: tuple[str, ...], expected: int, decimals: int
) -> None:
    total = sum(ak.to_numpy(ak.num(events[name])) for name in collections)
    assert round(float(np.mean(total)), decimals) == expected


def test_truth_vertex_z_spread_in_mm(events: ak.Array) -> None:
    assert round(float(np.std(to_float64(events.event.truth_vertex_z)))) == 33


def test_chunks_concatenate_to_one_big_step(nano_path: str, schema: SourceSchema, events: ak.Array) -> None:
    chunks = list(read_events(nano_path, schema, step_size=7))
    assert len(chunks) == 15
    assert ak.to_list(ak.concatenate([chunk.entry for chunk in chunks])) == list(range(100))
    assert "constituent_index" in chunks[0].jet.fields and "constituent_index" in chunks[0].gen_jet.fields
    # equal_nan: HTXS_Higgs_y is NaN in every event, as this sample has no Higgs boson.
    assert ak.array_equal(ak.concatenate(chunks), events, equal_nan=True)


@pytest.mark.parametrize(
    "jets, table, counter", [("jet", "JetPFCands", "nJet"), ("gen_jet", "GenJetCands", "nGenJet")]
)
def test_constituent_index_matches_a_loop_over_the_raw_table(
    events: ak.Array, raw: dict[str, ak.Array], jets: str, table: str, counter: str
) -> None:
    parents, children = ak.to_list(raw[f"{table}_jetIdx"]), ak.to_list(raw[f"{table}_pFCandsIdx"])
    for event, n_jets in enumerate(ak.to_list(raw[counter])):
        expected = [[] for _ in range(n_jets)]
        for parent, child in zip(parents[event], children[event], strict=True):
            expected[parent].append(child)
        assert ak.to_list(events[jets].constituent_index[event]) == expected
