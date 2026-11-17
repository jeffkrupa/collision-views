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

# Canonical floats the file codes as "no value" (docs/DECISIONS.md, D14):
# (collection, raw branch that is negative for those objects, canonical fields that are NaN there, how many objects).
PF_TRACK_DETAIL_FIELDS = (
    "d0", "d0_err", "dz", "dz_err", "trk_pt", "trk_eta", "trk_phi", "trk_p", "trk_chi2", "vtx_chi2",
)  # fmt: skip
NO_VALUE_CASES = [
    ("pf_candidate", "PFCands_d0Err", PF_TRACK_DETAIL_FIELDS, 113712),
    ("low_pt_electron", "LowPtElectron_convVtxRadius", ("conv_vtx_radius",), 84),
    ("fat_jet", "FatJet_msoftdrop", ("msoftdrop",), 11),
    ("pf_cluster_ecal", "PFClusterECAL_correctedEnergy", ("corrected_energy",), 0),
    ("pf_cluster_hcal", "PFClusterHCAL_correctedEnergy", ("corrected_energy",), 15993),
    ("pf_cluster_hf", "PFClusterHF_correctedEnergy", ("corrected_energy",), 87305),
    ("pf_cluster_ho", "PFClusterHO_correctedEnergy", ("corrected_energy",), 297),
]

# The jet taggers, which store their own code for "no value" (docs/DECISIONS.md, D14, D32): (canonical field, raw
# branch, the code or None, how many of the 770 jets of the test seed hold it).
TAGGER_CASES = [
    ("btag_csv_v2", "Jet_btagCSVV2", -10, 155),
    ("btag_deep_b", "Jet_btagDeepB", -1, 192),
    ("btag_deep_cvb", "Jet_btagDeepCvB", -1, 192),
    ("btag_deep_cvl", "Jet_btagDeepCvL", -1, 192),
    ("btag_deep_flav_b", "Jet_btagDeepFlavB", None, 0),
    ("btag_deep_flav_cvb", "Jet_btagDeepFlavCvB", None, 0),
    ("btag_deep_flav_cvl", "Jet_btagDeepFlavCvL", None, 0),
    ("btag_deep_flav_qg", "Jet_btagDeepFlavQG", None, 0),
    ("qgl", "Jet_qgl", -1, 167),
    ("pu_id_disc", "Jet_puIdDisc", -2, 0),  # -2 is seen in 18 of 15,586 jets of 20 prod_v2 ttbar seeds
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
    """Where a value exists: test_no_value_codes_are_nan_on_exactly_the_flagged_objects pins the NaN entries."""
    canonical, stored = to_float64(events[collection][field]), to_float64(raw[branch])
    has_value = ~np.isnan(canonical)
    assert has_value.any()
    assert np.allclose(canonical[has_value], stored[has_value] * factor, rtol=1e-6, atol=0)


def test_every_canonical_field_follows_its_declared_unit(
    events: ak.Array, raw: dict[str, ak.Array], schema: SourceSchema
) -> None:
    """Only the no-value fields may hold NaN, and only those are compared on their entries with a value."""
    factors = {"length": CM_TO_MM, "energy": 1.0, None: 1.0}
    may_be_nan = {(collection, field) for collection, _, fields, _ in NO_VALUE_CASES for field in fields}
    may_be_nan |= {("gen_part", "eta"), ("gen_part", "phi")}
    may_be_nan |= {("jet", field) for field, _, code, _ in TAGGER_CASES if code is not None}
    records = [(events.event, schema.event, "")]
    records += [(events[collection.name], collection, f"{collection.container}_") for collection in schema.collections]
    wrong = []
    for record, spec, prefix in records:
        for field in spec.fields:
            canonical, stored = to_float64(record[field.name]), to_float64(raw[prefix + field.branch])
            compared = ~np.isnan(canonical) if (spec.name, field.name) in may_be_nan else np.ones(len(canonical), bool)
            if not np.allclose(canonical[compared], stored[compared] * factors[field.unit], rtol=1e-6, atol=0):
                wrong.append(f"{spec.name}.{field.name}")
    assert wrong == []


@pytest.mark.parametrize("collection, flag_branch, fields, n_no_value", NO_VALUE_CASES)
def test_no_value_codes_are_nan_on_exactly_the_flagged_objects(
    events: ak.Array,
    raw: dict[str, ak.Array],
    collection: str,
    flag_branch: str,
    fields: tuple[str, ...],
    n_no_value: int,
) -> None:
    stored_flag = to_float64(raw[flag_branch])
    no_value = stored_flag < 0
    assert no_value.sum() == n_no_value
    assert np.all(stored_flag[no_value] == -1)  # one code, so NaN loses nothing (docs/DECISIONS.md, D14)
    for field in fields:
        assert np.array_equal(np.isnan(to_float64(events[collection][field])), no_value), field
        assert ak.flatten(events[collection][field]).layout.dtype == np.float32, field


@pytest.mark.parametrize("field, branch, code, n_no_value", TAGGER_CASES)
def test_a_tagger_is_nan_exactly_where_it_stores_its_code(
    events: ak.Array, raw: dict[str, ak.Array], field: str, branch: str, code: int | None, n_no_value: int
) -> None:
    canonical, stored = to_float64(events.jet[field]), to_float64(raw[branch])
    no_value = stored == code if code is not None else np.zeros(len(stored), dtype=bool)
    assert len(canonical) == 770
    assert np.isnan(canonical).sum() == no_value.sum() == n_no_value
    assert np.array_equal(np.isnan(canonical), no_value)
    assert np.array_equal(canonical[~no_value], stored[~no_value])
    assert ak.flatten(events.jet[field]).layout.dtype == np.float32


# A written file's jets, as stored -> as read: NaN only where a value equals its field's code, not where it is negative.
WRITTEN_TAGGERS = {
    ("puIdDisc", "pu_id_disc"): ([-2.0, -1.0, 0.5], [np.nan, -1.0, 0.5]),  # -1: the edge of the discriminant's range
    ("btagCSVV2", "btag_csv_v2"): ([-10.0, -1.0, 0.5], [np.nan, -1.0, 0.5]),  # -1: another tagger's code
    ("btagDeepB", "btag_deep_b"): ([-1.0, -0.5, 0.3], [np.nan, -0.5, 0.3]),
}


def test_a_tagger_is_nan_only_where_it_equals_its_code_in_a_written_file(tmp_path, schema: SourceSchema) -> None:
    """No jet of the test seed stores -2 in puIdDisc, nor a negative CSVv2 or DeepCSV score other than the code, so a
    one-event file with three jets holds them. Every collection but the jets is absent from the file."""
    jet_fields = next(collection for collection in schema.collections if collection.name == "jet").fields
    jets = {field.branch: ak.values_astype(ak.Array([[0.5, 0.5, 0.5]]), field.type) for field in jet_fields}
    for (branch, _), (stored, _) in WRITTEN_TAGGERS.items():
        jets[branch] = ak.values_astype(ak.Array([stored]), np.float32)
    data = {"event": np.array([1], dtype=np.uint64), "Jet": ak.zip(jets)}
    data |= {field.branch: np.zeros(1, dtype=np.float32) for field in schema.event.fields}
    path = tmp_path / "nano.root"
    with uproot.recreate(path) as file:
        types = {name: column.type if isinstance(column, ak.Array) else column.dtype for name, column in data.items()}
        file.mktree("Events", types)
        file["Events"].extend(data)
    events = next(read_events(str(path), schema, step_size=10))
    for (_, field), (_, expected) in WRITTEN_TAGGERS.items():
        assert to_float64(events.jet[field]).tolist() == pytest.approx(expected, nan_ok=True), field


def test_the_three_deep_csv_scores_have_no_value_on_the_same_jets(events: ak.Array) -> None:
    no_value = np.isnan(to_float64(events.jet.btag_deep_b))
    assert no_value.sum() == 192
    for field in ("btag_deep_cvb", "btag_deep_cvl"):
        assert np.array_equal(np.isnan(to_float64(events.jet[field])), no_value), field


def test_tagger_values_lie_in_their_ranges_and_none_stays_in_raw(events: ak.Array) -> None:
    """With the codes gone, no score is negative: what is left is a measurement. DeepJet scores are probabilities, and
    the pile-up discriminant lies in [-1, 1]."""
    jet = events.jet
    for field, _, _, _ in TAGGER_CASES:
        values = to_float64(jet[field])
        values = values[~np.isnan(values)]
        if field == "pu_id_disc":
            assert np.all((values >= -1) & (values <= 1)), field
            assert np.any(values < 0), field  # a negative discriminant is a value, not a code
        else:
            assert np.all(values >= 0), field
        if field.startswith("btag_deep_flav_"):
            assert np.all(values <= 1), field
    branches = {branch.removeprefix("Jet_") for _, branch, _, _ in TAGGER_CASES}
    assert len(branches) == 10
    assert branches & set(ak.fields(jet.raw)) == set()


def test_gen_part_direction_is_nan_exactly_where_pt_is_zero(events: ak.Array, raw: dict[str, ak.Array]) -> None:
    """The incoming partons: the stored eta is ROOT's flag for rho = 0, not an eta, and phi is exactly 0."""
    no_direction = to_float64(raw["GenPart_pt"]) == 0
    assert no_direction.sum() == 205
    assert set(to_float64(raw["GenPart_status"])[no_direction]) == {21, 31, 41}
    assert np.array_equal(np.abs(to_float64(raw["GenPart_eta"])) > 999, no_direction)
    assert np.all(to_float64(raw["GenPart_phi"])[no_direction] == 0)
    for field in ("eta", "phi"):
        assert np.array_equal(np.isnan(to_float64(events.gen_part[field])), no_direction), field
        assert ak.flatten(events.gen_part[field]).layout.dtype == np.float32, field


def test_every_pf_candidate_track_detail_code_marks_the_same_candidates(raw: dict[str, ak.Array]) -> None:
    """Masking every track-detail field on d0Err alone is exact: each carries its code on those candidates only."""
    no_details = to_float64(raw["PFCands_d0Err"]) < 0
    codes = {
        "d0": -1, "dz": -1, "dzErr": -1, "trkPt": -1, "trkP": -1, "trkChi2": -1, "vtxChi2": -1,
        "trkEta": -9, "trkPhi": -9,
    }  # fmt: skip
    for member, code in codes.items():
        assert np.array_equal(to_float64(raw[f"PFCands_{member}"]) == code, no_details), member


def test_missing_track_details_do_not_follow_charge(events: ak.Array) -> None:
    no_details = np.isnan(to_float64(events.pf_candidate.d0_err))
    charge = to_float64(events.pf_candidate.charge)
    assert np.sum(no_details & (charge != 0)) == 20653
    assert np.sum(~no_details & (charge == 0)) == 3


def test_fat_jet_without_soft_drop_mass_has_no_subjet(events: ak.Array, raw: dict[str, ak.Array]) -> None:
    """The missing mass goes with subJetIdx1 == -1, which `raw` keeps as stored."""
    assert np.array_equal(np.isnan(to_float64(events.fat_jet.msoftdrop)), to_float64(raw["FatJet_subJetIdx1"]) == -1)
    assert ak.to_list(events.fat_jet.raw.subJetIdx1) == ak.to_list(raw["FatJet_subJetIdx1"])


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


def test_constituent_links_declare_the_collection_their_indices_count(schema: SourceSchema) -> None:
    """The reader does not use `targets`, so only this holds the declaration to what the file's indices count."""
    targets = {collection.name: link.targets for collection in schema.collections for link in collection.links}
    assert targets == {"jet": {"PFCands": "pf_candidate"}, "gen_jet": {"GenCands": "gen_cand"}}


def test_jet_pf_candidates_cover_every_jet(events: ak.Array, raw: dict[str, ak.Array]) -> None:
    n_linked = ak.num(events.jet.constituent_index, axis=2)
    assert ak.all(n_linked >= 1)
    assert ak.all(n_linked == events.jet.n_constituents)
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
