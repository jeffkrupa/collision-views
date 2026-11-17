"""The paired-jet view on the test seed, read back from the files `colviews build jets` writes."""

from collections import Counter
from pathlib import Path

import awkward as ak
import numpy as np
import pyarrow.parquet as pq
import pytest

from colviews.views.jets import build_jet_view, load_jet_view_config

SAMPLE_NAME = "prod100k_v1_ttbar_13TeV"
SEED = 1001341
SIDES = ("truth", "atlas_physlite", "cms_nano")
RECO_SIDES = ("atlas_physlite", "cms_nano")
SOURCES = ("hepmc3", "atlas_physlite", "cms_nano")
ASSOCIATION_DELTA_R = 0.4
ATLAS_LISTS = ("flow_element_charged", "flow_element_neutral", "track", "topo_cluster")
CMS_DELTA_R_ONLY_LISTS = ("track", "pf_cluster_ecal", "pf_cluster_hcal", "pf_cluster_hf", "pf_cluster_ho", "sv")
ALL_LISTS = [
    *(("atlas_physlite", name) for name in ATLAS_LISTS),
    ("cms_nano", "pf_candidate"),
    *(("cms_nano", name) for name in CMS_DELTA_R_ONLY_LISTS),
]


@pytest.fixture(scope="module")
def sample_directory(jets_output: Path) -> Path:
    return jets_output / SAMPLE_NAME


@pytest.fixture(scope="module")
def rows(sample_directory: Path) -> dict[str, ak.Array]:
    return {side: ak.from_parquet(sample_directory / "views" / "jets" / side / f"seed{SEED}.parquet") for side in SIDES}


@pytest.fixture(scope="module")
def manifest_rows(sample_directory: Path) -> list[dict]:
    return pq.read_table(sample_directory / "manifest.parquet").to_pylist()


@pytest.fixture(scope="module")
def sources(sample_directory: Path, manifest_rows: list[dict]) -> dict[str, ak.Array]:
    """The converted events of each source, joined through the manifest: the same events in the same order."""
    return {
        source: ak.from_parquet(sample_directory / manifest_rows[0][f"{source}_file"])[
            [row[f"{source}_entry"] for row in manifest_rows]
        ]
        for source in SOURCES
    }


@pytest.fixture(scope="module")
def truth_jets(sample_directory: Path, manifest_rows: list[dict]) -> ak.Array:
    """The truth_jet column of the events of `sources`: var * record, per event."""
    truth = ak.from_parquet(sample_directory / "truth" / f"seed{SEED}.parquet")
    return truth.truth_jet[[row["hepmc3_entry"] for row in manifest_rows]]


def _event_positions(sources: dict[str, ak.Array], view: ak.Array) -> np.ndarray:
    """Per row of a side's table, the position of its event in `sources`."""
    position_of_number = {number: position for position, number in enumerate(sources["hepmc3"].event_number.tolist())}
    return np.array([position_of_number[number] for number in view.event_number.tolist()])


def _source_jets(events: ak.Array, event_positions: np.ndarray, jet_positions: np.ndarray, column: str) -> ak.Array:
    """The row's jet's `column` from the source: events.jet[column] at (event_positions, jet_positions), one per row."""
    return ak.Array([events.jet[column][int(e)][int(j)] for e, j in zip(event_positions, jet_positions, strict=True)])


def _delta_r(eta: ak.Array, phi: ak.Array, jet_eta: ak.Array, jet_phi: ak.Array) -> ak.Array:
    """delta R in float64, the arithmetic of the view's association cone, of var * values against one jet per row."""
    d_eta = ak.values_astype(eta, np.float64) - ak.values_astype(jet_eta, np.float64)
    d_phi = (ak.values_astype(phi, np.float64) - ak.values_astype(jet_phi, np.float64) + np.pi) % (2 * np.pi) - np.pi
    return np.hypot(d_eta, d_phi)


def test_rows_equal_a_build_from_the_sources(rows, sources, truth_jets):
    built = build_jet_view(sources, truth_jets, load_jet_view_config())
    for side in SIDES:
        assert str(rows[side].type) == str(built[side].type)
        # same_content_types=False: Parquet gives UnmaskedArray where the view has IndexedOptionArray (btagging).
        assert ak.array_equal(rows[side], built[side], equal_nan=True, same_content_types=False)


def test_no_link_column_survives_on_any_row_or_member(rows):
    def link_columns(names: list[str]) -> list[str]:
        return [name for name in names if name.endswith(("_index", "_target")) and name != "jet_index"]

    for side, view in rows.items():
        assert link_columns(ak.fields(view)) == [], side
        for field in ak.fields(view):
            if view[field].layout.purelist_depth == 2 and ak.fields(view[field]):  # a member list
                assert link_columns(ak.fields(view[field])) == [], f"{side}.{field}"


@pytest.mark.parametrize("side", RECO_SIDES)
def test_pair_id_is_unique_in_an_event_and_counts_the_truth_list(side, rows, sources, truth_jets):
    view = rows[side]
    event_position = _event_positions(sources, view)
    matched = ak.to_numpy(view.pair_id) >= 0
    keys = list(zip(event_position[matched].tolist(), ak.to_numpy(view.pair_id)[matched].tolist(), strict=True))
    assert len(set(keys)) == len(keys) > 0
    n_truth_jets = ak.to_numpy(ak.num(truth_jets))
    assert np.all(ak.to_numpy(view.pair_id)[matched] < n_truth_jets[event_position[matched]])
    assert np.all(ak.to_numpy(view.pair_id)[~matched] == -1)


def test_atlas_chsg_constituents_close_on_the_constituent_scale_pt(rows):
    """Through the rows: the CHSG vector sum of the is_constituent members over constit_scale_pt, to the brief's 1e-4.

    The transverse vector sum depends on chsg_pt and chsg_phi alone; chsg_eta and chsg_mass do not enter it.
    """
    atlas = rows["atlas_physlite"]
    px, py = 0.0, 0.0
    for collection in ("flow_element_charged", "flow_element_neutral"):
        members = atlas[collection]
        members = members[members.is_constituent]
        pt = ak.values_astype(members.chsg_pt, np.float64)
        phi = ak.values_astype(members.chsg_phi, np.float64)
        px, py = px + ak.sum(pt * np.cos(phi), axis=1), py + ak.sum(pt * np.sin(phi), axis=1)
    ratio = ak.to_numpy(np.hypot(px, py) / ak.values_astype(atlas.constit_scale_pt, np.float64))
    assert np.max(np.abs(ratio - 1)) < 1e-4


def test_cms_constituents_close_on_the_uncorrected_jet_pt(rows):
    """Through the rows: the vector sum of is_constituent PF candidates over pt * (1 - rawFactor), median 0.99996."""
    cms = rows["cms_nano"]
    constituents = cms.pf_candidate[cms.pf_candidate.is_constituent]
    pt = ak.values_astype(constituents.pt, np.float64)
    phi = ak.values_astype(constituents.phi, np.float64)
    vector_sum = np.hypot(ak.sum(pt * np.cos(phi), axis=1), ak.sum(pt * np.sin(phi), axis=1))
    raw_pt = ak.values_astype(cms.pt, np.float64) * (1.0 - ak.values_astype(cms.raw_factor, np.float64))
    assert round(float(np.median(ak.to_numpy(vector_sum / raw_pt))), 5) == 0.99996


def _constituent_lists_of_rows(
    view: ak.Array, sources: dict[str, ak.Array], side: str, truth_jets: ak.Array
) -> ak.Array:
    """The source's `constituent_index` list of each row's jet (var * int), in row order."""
    event_position = _event_positions(sources, view)
    jet_position = ak.to_numpy(view.jet_index)
    if side == "truth":
        index = truth_jets.constituent_index
        return ak.Array([index[int(e)][int(j)] for e, j in zip(event_position, jet_position, strict=True)])
    return _source_jets(sources[side], event_position, jet_position, "constituent_index")


def test_atlas_is_constituent_count_equals_the_link_list(rows, sources, truth_jets):
    atlas = rows["atlas_physlite"]
    link_lists = _constituent_lists_of_rows(atlas, sources, "atlas_physlite", truth_jets)
    assert ak.all(link_lists >= 0)  # no unresolved link on the test seed, so a count can equal the list length
    constituents = ak.sum(atlas.flow_element_charged.is_constituent, axis=1) + ak.sum(
        atlas.flow_element_neutral.is_constituent, axis=1
    )
    assert ak.all(constituents == ak.num(link_lists))


def test_cms_is_constituent_count_equals_the_link_list(rows, sources, truth_jets):
    cms = rows["cms_nano"]
    link_lists = _constituent_lists_of_rows(cms, sources, "cms_nano", truth_jets)
    assert ak.all(link_lists >= 0)
    assert ak.all(ak.sum(cms.pf_candidate.is_constituent, axis=1) == ak.num(link_lists))


def test_truth_is_constituent_count_equals_the_link_list(rows, sources, truth_jets):
    truth = rows["truth"]
    assert ak.all(ak.num(truth.particle) == ak.num(_constituent_lists_of_rows(truth, sources, "truth", truth_jets)))
    assert ak.all(truth.particle.is_constituent)
    assert ak.all(truth.particle.associated_by_link)


def _hop_count_per_row(
    atlas: ak.Array, sources: dict[str, ak.Array], flow_elements: str, hop: str, target: int
) -> list[int]:
    """Per row, the number of distinct objects reached from its flow-element constituents through column `hop`."""
    events = sources["atlas_physlite"]
    event_position = _event_positions(sources, atlas)
    hop_lists = events[flow_elements][hop].to_list()
    index_lists = events.jet.constituent_index.to_list()
    target_lists = events.jet.constituent_target.to_list()
    counts = []
    for event, jet in zip(event_position.tolist(), atlas.jet_index.tolist(), strict=True):
        reached = {
            hop_lists[event][index]
            for index, code in zip(index_lists[event][jet], target_lists[event][jet], strict=True)
            if code == target and hop_lists[event][index] >= 0
        }
        counts.append(len(reached))
    return counts


def test_atlas_track_and_topo_cluster_flags_count_the_objects_reached_through_constituents(rows, sources):
    atlas = rows["atlas_physlite"]
    tracks = ak.sum(atlas.track.is_constituent, axis=1).to_list()
    assert tracks == _hop_count_per_row(atlas, sources, "flow_element_charged", "track_index", 0)
    clusters = ak.sum(atlas.topo_cluster.is_constituent, axis=1).to_list()
    assert clusters == _hop_count_per_row(atlas, sources, "flow_element_neutral", "topo_cluster_index", 1)


def _linked_positions(side: str, collection: str, jet: dict, flow_tracks: list, flow_clusters: list) -> set[int]:
    """Positions of `collection` a flag reaches for one jet, from the source link columns (`jet`: to_list() record)."""
    if side == "cms_nano":
        return set(jet["constituent_index"]) if collection == "pf_candidate" else set()
    constituents = list(zip(jet["constituent_index"], jet["constituent_target"], strict=True))
    if collection == "flow_element_charged":
        return {index for index, target in constituents if target == 0}
    if collection == "flow_element_neutral":
        return {index for index, target in constituents if target == 1}
    if collection == "track":
        through_flow = {flow_tracks[index] for index, target in constituents if target == 0}
        return (set(jet["ghost_track_index"]) | through_flow) - {-1}
    return {flow_clusters[index] for index, target in constituents if target == 1} - {-1}


@pytest.mark.parametrize(("side", "collection"), ALL_LISTS)
def test_delta_r_only_members_are_strictly_inside_and_match_a_recount(side, collection, rows, sources):
    """Every member with associated_by_link false is strictly within delta R 0.4 of its jet, and their number per jet
    equals a recount from the source collections, independent of the view's code."""
    view = rows[side]
    members = view[collection]
    delta_r_only = members[~members.associated_by_link]
    assert ak.all(_delta_r(delta_r_only.eta, delta_r_only.phi, view.eta, view.phi) < ASSOCIATION_DELTA_R)

    events = sources[side]
    jet_fields = ["eta", "phi", *(name for name in ak.fields(events.jet) if name.endswith(("_index", "_target")))]
    jets_of_event = events.jet[jet_fields].to_list()
    object_eta = [np.array(values, dtype=np.float64) for values in events[collection].eta.to_list()]
    object_phi = [np.array(values, dtype=np.float64) for values in events[collection].phi.to_list()]
    flow_tracks, flow_clusters = (
        (events.flow_element_charged.track_index.to_list(), events.flow_element_neutral.topo_cluster_index.to_list())
        if side == "atlas_physlite"
        else (None, None)
    )

    expected = []
    event_position = _event_positions(sources, view)
    for event, jet in zip(event_position.tolist(), view.jet_index.tolist(), strict=True):
        record = jets_of_event[event][jet]
        d_phi = (object_phi[event] - record["phi"] + np.pi) % (2 * np.pi) - np.pi
        with np.errstate(invalid="ignore"):
            in_cone = np.hypot(object_eta[event] - record["eta"], d_phi) < ASSOCIATION_DELTA_R
        linked = _linked_positions(
            side,
            collection,
            record,
            flow_tracks[event] if flow_tracks else [],
            flow_clusters[event] if flow_clusters else [],
        )
        expected.append(sum(1 for position in np.flatnonzero(in_cone).tolist() if position not in linked))
    assert ak.sum(~members.associated_by_link, axis=1).to_list() == expected


@pytest.mark.parametrize("collection", CMS_DELTA_R_ONLY_LISTS)
def test_cms_tracks_and_pf_clusters_are_associated_by_delta_r_only(rows, collection):
    members = rows["cms_nano"][collection]
    assert ak.sum(ak.num(members)) > 0
    assert not ak.any(members.associated_by_link)


def test_cms_secondary_vertices_of_each_jet_are_those_in_its_cone(rows, sources):
    """Over every CMS jet of the source, by the vertex's own eta and phi: the number per jet, the one vertex in two
    cones, which is a member of both, and each row's list equal, field by field and in source order, to its jet's."""
    events = sources["cms_nano"]
    columns = (events.jet.eta, events.jet.phi, events.sv.eta, events.sv.phi)
    cones = []  # per event, per jet: the positions of the vertices strictly within delta R 0.4
    for jet_eta, jet_phi, sv_eta, sv_phi in zip(*(column.to_list() for column in columns), strict=True):
        jet_eta, jet_phi = np.array(jet_eta, dtype=np.float64)[:, None], np.array(jet_phi, dtype=np.float64)[:, None]
        d_phi = (np.array(sv_phi, dtype=np.float64) - jet_phi + np.pi) % (2 * np.pi) - np.pi
        distance = np.hypot(np.array(sv_eta, dtype=np.float64) - jet_eta, d_phi)
        cones.append([np.flatnonzero(of_jet < ASSOCIATION_DELTA_R) for of_jet in distance])
    assert Counter(len(cone) for event in cones for cone in event) == {0: 595, 1: 149, 2: 21, 3: 4, 4: 1}

    cms = rows["cms_nano"]
    sv_fields = ak.fields(events.sv)
    row_of_jet = {
        key: row
        for row, key in enumerate(zip(_event_positions(sources, cms).tolist(), cms.jet_index.tolist(), strict=True))
    }
    for (event, jet), row in row_of_jet.items():
        assert cms.sv[row][sv_fields].to_list() == events.sv[event][cones[event][jet]].to_list(), (event, jet)

    jets_of_vertex = Counter(
        (event, int(position)) for event, of_event in enumerate(cones) for cone in of_event for position in cone
    )
    shared = [vertex for vertex, n_jets in jets_of_vertex.items() if n_jets > 1]
    assert len(shared) == 1 and jets_of_vertex[shared[0]] == 2
    event, position = shared[0]
    for jet in (jet for jet, cone in enumerate(cones[event]) if position in cone):
        assert events.sv[event][position].to_list() in cms.sv[row_of_jet[(event, jet)]][sv_fields].to_list()
    assert not ak.any(cms.sv.associated_by_link)


def test_atlas_ghost_flag_count_equals_the_ghost_link_list(rows, sources, truth_jets):
    atlas = rows["atlas_physlite"]
    positions = _event_positions(sources, atlas), ak.to_numpy(atlas.jet_index)
    ghost_lists = _source_jets(sources["atlas_physlite"], *positions, "ghost_track_index")
    assert ak.sum(ak.num(ghost_lists)) > 0
    assert ak.all(ghost_lists >= 0)
    assert ak.all(ak.sum(atlas.track.is_ghost_associated, axis=1) == ak.num(ghost_lists))


@pytest.mark.parametrize("side", RECO_SIDES)
def test_truth_flavour_of_a_row_is_its_partner_truth_jets_labels(side, rows, sources, truth_jets):
    view = rows[side]
    event_position = _event_positions(sources, view)
    for label in ("ghost", "cone"):
        stored = ak.to_numpy(view[f"truth_flavour_{label}"])
        pair_id = ak.to_numpy(view.pair_id)
        assert np.all(stored[pair_id < 0] == -1)
        matched = np.flatnonzero(pair_id >= 0).tolist()
        partner = [
            int(truth_jets[int(event_position[row])][int(pair_id[row])][f"hadron_flavour_{label}"]) for row in matched
        ]
        assert stored[matched].tolist() == partner
