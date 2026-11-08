"""Tests of the ATLAS PHYSLITE links as index columns, against the physics of the test file."""

from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import awkward as ak
import numpy as np
import pytest
import uproot

from colviews.schema import SourceSchema, load_schema, parse_schema
from colviews.sources.atlas_eventformat import read_key_map
from colviews.sources.atlas_physlite import _link_branches, read_events

INVALID_ELEMENT_INDEX = 0xFFFFFFFF
BRUTE_FORCE_ENTRIES = 10
# Common neutral species in TruthParticles: neutrinos, photon, pi0, K0L, K0S, K0, n, Lambda, Sigma0, Xi0.
NEUTRAL_PDG_IDS = [12, 14, 16, 22, 111, 130, 310, 311, 2112, 3122, 3212, 3322]

JET_CONSTITUENT_TARGETS = {
    "CHSGChargedParticleFlowObjects": "flow_element_charged",
    "CHSGNeutralParticleFlowObjects": "flow_element_neutral",
}


def static(container: str, member: str) -> str:
    """The uproot key of a static member."""
    return f"{container}Aux./{container}Aux.{member}"


def dynamic(container: str, member: str) -> str:
    """The uproot key of a dynamic member."""
    return f"{container}AuxDyn.{member}"


class LinkCase(NamedTuple):
    owner: str  # canonical collection holding the columns
    link: str  # column stem
    branch: str  # uproot key of the raw member
    split: bool  # stored as .m_persKey and .m_persIndex sub-branches
    kind: str  # "one" link per object, a "list" per object, or the "first" entry of a list
    targets: dict[str, str]  # raw container -> canonical collection


TRACK_TARGET = {"InDetTrackParticles": "track"}
LINKS = [
    LinkCase("jet", "constituent", dynamic("AnalysisJets", "constituentLinks"), False, "list", JET_CONSTITUENT_TARGETS),
    LinkCase("jet", "ghost_track", dynamic("AnalysisJets", "GhostTrack"), False, "list", TRACK_TARGET),
    LinkCase(
        "jet", "btagging", dynamic("AnalysisJets", "btaggingLink"), True, "one", {"BTagging_AntiKt4EMPFlow": "btagging"}
    ),
    LinkCase(
        "flow_element_charged",
        "track",
        static("GlobalChargedParticleFlowObjects", "chargedObjectLinks"),
        False,
        "first",
        TRACK_TARGET,
    ),
    LinkCase(
        "flow_element_neutral",
        "topo_cluster",
        static("GlobalNeutralParticleFlowObjects", "otherObjectLinks"),
        False,
        "first",
        {"CaloCalTopoClusters": "topo_cluster"},
    ),
    LinkCase(
        "track",
        "truth_particle",
        dynamic("InDetTrackParticles", "truthParticleLink"),
        True,
        "one",
        {"TruthParticles": "truth_particle"},
    ),
    LinkCase("vertex", "track", dynamic("PrimaryVertices", "trackParticleLinks"), False, "list", TRACK_TARGET),
    LinkCase(
        "truth_jet",
        "constituent",
        static("AntiKt4TruthDressedWZJets", "constituentLinks"),
        False,
        "list",
        {"TruthParticles": "truth_particle"},
    ),
]
LINK_IDS = [f"{case.owner}.{case.link}" for case in LINKS]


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


def flat(column: ak.Array) -> np.ndarray:
    return ak.to_numpy(ak.flatten(column, axis=None))


def delta_r(eta_a: np.ndarray, phi_a: np.ndarray, eta_b: np.ndarray, phi_b: np.ndarray) -> np.ndarray:
    """ΔR in float64, so that float32 inputs do not round the difference."""
    eta_a, phi_a, eta_b, phi_b = (np.asarray(x, dtype=np.float64) for x in (eta_a, phi_a, eta_b, phi_b))
    return np.hypot(eta_a - eta_b, (phi_a - phi_b + np.pi) % (2 * np.pi) - np.pi)


def linked(target: ak.Array, index: ak.Array) -> ak.Array:
    """The target objects at `index` (var * int or var * var * int, without -1), in the jagged shape of `index`."""
    if index.ndim == 2:
        return target[index]
    inner_counts = ak.flatten(ak.num(index, axis=2))
    objects = ak.flatten(target[ak.flatten(index, axis=2)])
    return ak.unflatten(ak.unflatten(objects, inner_counts), ak.num(index))


def truth_eta_phi(truth: ak.Array) -> tuple[np.ndarray, np.ndarray]:
    """(eta, phi) of truth particles, computed from px, py, pz in float64."""
    px, py, pz = (np.asarray(flat(truth[name]), dtype=np.float64) for name in ("px", "py", "pz"))
    return np.arcsinh(pz / np.hypot(px, py)), np.arctan2(py, px)


def constituent_pt(jets: ak.Array, charged: ak.Array, neutral: ak.Array, charged_prefix: str) -> np.ndarray:
    """|Σ pT| [GeV] per jet of its constituents: CHSG neutrals, and charged objects with kinematics `charged_prefix`.

    charged_prefix is "chsg_" for the CHSG copy or "" for the Global values.
    """

    def components(objects: ak.Array, prefix: str) -> tuple[ak.Array, ak.Array]:
        pt = ak.values_astype(objects[f"{prefix}pt"], np.float64)
        phi = ak.values_astype(objects[f"{prefix}phi"], np.float64)
        return pt * np.cos(phi), pt * np.sin(phi)

    charged_px, charged_py = components(
        linked(charged, jets.constituent_index[jets.constituent_target == 0]), charged_prefix
    )
    neutral_px, neutral_py = components(
        linked(neutral, jets.constituent_index[jets.constituent_target == 1]), "chsg_"
    )
    px = flat(ak.sum(charged_px, axis=2) + ak.sum(neutral_px, axis=2))
    py = flat(ak.sum(charged_py, axis=2) + ak.sum(neutral_py, axis=2))
    return np.hypot(px, py)


# Every link


@pytest.mark.parametrize("case", LINKS, ids=LINK_IDS)
def test_every_resolved_index_is_within_its_target_collection(events: ak.Array, case: LinkCase) -> None:
    index = events[case.owner][f"{case.link}_index"]
    assert np.all(flat(index) >= -1)
    assert index.layout.purelist_depth == (3 if case.kind == "list" else 2)  # a list per object, or one link per object
    assert str(ak.type(index)).endswith("* int32")

    if len(case.targets) == 1:
        assert ak.all(index < ak.num(events[next(iter(case.targets.values()))]))
        return
    code = events[case.owner][f"{case.link}_target"]
    assert str(ak.type(code)).endswith("* int8")
    assert ak.all((code == -1) == (index == -1))
    for position, target in enumerate(case.targets.values()):
        assert ak.any(code == position)  # so that the check below cannot pass vacuously
        assert ak.all(index[code == position] < ak.num(events[target]))


@pytest.mark.parametrize("case", LINKS, ids=LINK_IDS)
def test_link_matches_a_brute_force_loop_over_the_raw_members(
    tree: uproot.TTree, path: str, events: ak.Array, case: LinkCase
) -> None:
    key_map = read_key_map(path)
    if case.split:
        keys = tree[f"{case.branch}/{case.branch}.m_persKey"].array(library="np", entry_stop=BRUTE_FORCE_ENTRIES)
        indices = tree[f"{case.branch}/{case.branch}.m_persIndex"].array(library="np", entry_stop=BRUTE_FORCE_ENTRIES)
    else:
        links = tree[case.branch].array(library="ak", entry_stop=BRUTE_FORCE_ENTRIES)
        keys, indices = links.m_persKey.tolist(), links.m_persIndex.tolist()

    def resolve(key: int, element_index: int) -> tuple[int, int]:
        """(position of the target, index) of one link, or (-1, -1) if it is unresolved."""
        name = key_map.get(key)
        if key == 0 or name not in case.targets or element_index == INVALID_ELEMENT_INDEX:
            return -1, -1
        return list(case.targets).index(name), element_index

    expected_code, expected_index = [], []
    for event_keys, event_indices in zip(keys, indices):
        event_code, event_index = [], []
        for object_keys, object_indices in zip(event_keys, event_indices):
            if case.kind == "one":
                code, index = resolve(int(object_keys), int(object_indices))
            elif case.kind == "first":
                code, index = resolve(object_keys[0], object_indices[0]) if len(object_keys) else (-1, -1)
            else:
                pairs = [resolve(key, element_index) for key, element_index in zip(object_keys, object_indices)]
                code, index = [pair[0] for pair in pairs], [pair[1] for pair in pairs]
            event_code.append(code)
            event_index.append(index)
        expected_code.append(event_code)
        expected_index.append(event_index)

    assert sum(len(event) for event in expected_index) > 0
    owners = events[case.owner][:BRUTE_FORCE_ENTRIES]
    assert owners[f"{case.link}_index"].tolist() == expected_index
    if len(case.targets) > 1:
        assert owners[f"{case.link}_target"].tolist() == expected_code


def test_chunks_concatenate_to_the_same_link_columns_as_one_big_step(
    path: str, schema: SourceSchema, events: ak.Array
) -> None:
    chunked = ak.concatenate(list(read_events(path, schema, step_size=37)))
    columns = [(case.owner, f"{case.link}_index") for case in LINKS] + [("jet", "constituent_target")]
    for owner, column in columns:
        assert ak.array_equal(chunked[owner][column], events[owner][column]), f"{owner}.{column}"
        assert ak.type(chunked[owner][column]) == ak.type(events[owner][column]), f"{owner}.{column}"


def test_a_link_whose_branch_is_not_in_the_tree_raises_naming_it() -> None:
    schema = parse_schema(
        """
        source: x
        tree: t
        event_number: e
        units: {energy: MeV, length: mm}
        event: {container: E, fields: {a: {branch: a, unit: none}}}
        collections:
          jet:
            container: J
            fields: {pt: {branch: pt, unit: energy}}
            links: {track: {kind: element_link, branch: nowhere, targets: {T: track}}}
          track: {container: T, fields: {pt: {branch: pt, unit: energy}}}
        """,
        origin="test",
    )
    with pytest.raises(ValueError, match="jet.track: branch 'nowhere' not found in the tree"):
        list(_link_branches(["JAuxDyn.pt"], schema))


# Physics of each link


def test_chsg_constituents_reproduce_the_constituent_scale_pt_of_every_jet(events: ak.Array) -> None:
    assert np.all(flat(events.jet.raw.constituentWeights) == 1)
    jets = events.jet
    ratio = constituent_pt(jets, events.flow_element_charged, events.flow_element_neutral, "chsg_") / flat(
        jets.constit_scale_pt
    )
    assert np.max(np.abs(ratio - 1)) < 1e-4


def test_using_global_charged_pt_instead_overshoots(events: ak.Array) -> None:
    jets = events.jet
    ratio = constituent_pt(jets, events.flow_element_charged, events.flow_element_neutral, "") / flat(
        jets.constit_scale_pt
    )
    # Global charged plus CHSG neutral vector sum, over constit_scale_pt; all 862 jets, no selection (DECISIONS.md, C6).
    assert np.percentile(ratio, 99) == pytest.approx(1.64, abs=0.005)


def test_ghost_tracks_are_resolved_and_near_their_jet(events: ak.Array) -> None:
    index = events.jet.ghost_track_index
    assert flat(index).size > 0
    assert np.all(flat(index) >= 0)

    tracks = linked(events.track, index)
    d_eta = events.jet.eta - tracks.eta
    d_phi = (events.jet.phi - tracks.phi + np.pi) % (2 * np.pi) - np.pi
    distance = flat(np.sqrt(d_eta**2 + d_phi**2))
    # A ghost-associated track lies inside the jet's catchment area, which for anti-kT R = 0.4 reaches past 0.4.
    assert distance.max() < 0.6
    assert np.median(distance) < 0.3


def test_every_jet_has_b_tagging_probabilities_that_follow_its_truth_flavour(events: ak.Array) -> None:
    index = events.jet.btagging_index
    assert flat(index).size == 862
    assert np.all(flat(index) >= 0)

    tag = events.btagging[index]
    for score in ("gn2v00_pb", "gn2v00_pc", "gn2v00_pu", "dl1dv01_pb", "dl1dv01_pc", "dl1dv01_pu"):
        values = flat(tag[score])
        assert np.all((values >= 0) & (values <= 1)), score

    # Only the right jet's scores separate the flavours: a shifted or reversed index gives about 0.3 for both.
    pb = flat(tag.gn2v00_pb)
    flavour = flat(events.jet.raw.HadronConeExclTruthLabelID)
    assert pb[flavour == 5].mean() > 0.7  # b-jets; measured 0.770
    assert pb[flavour == 0].mean() < 0.2  # light jets; measured 0.153


def test_charged_flow_element_has_the_kinematics_of_its_track(events: ak.Array) -> None:
    index = events.flow_element_charged.track_index
    assert np.all(flat(index) >= 0)
    track = events.track[index]
    flow = events.flow_element_charged
    distance = delta_r(flat(flow.eta), flat(flow.phi), flat(track.eta), flat(track.phi))
    assert distance.max() < 3e-7  # float32 rounding; measured 2.4e-7


def test_neutral_flow_element_lies_on_its_topo_cluster(events: ak.Array) -> None:
    flow = events.flow_element_neutral
    index = flow.topo_cluster_index
    assert int(ak.sum(index == -1)) == 4  # the 4 neutral flow elements stored with key 0, index 0
    resolved = index >= 0
    cluster = events.topo_cluster[index[resolved]]

    # Both are recorded in docs/DECISIONS.md, C2: the calibrated direction is close, the uncalibrated one is the link.
    calibrated = delta_r(flat(flow[resolved].eta), flat(flow[resolved].phi), flat(cluster.eta), flat(cluster.phi))
    assert np.median(calibrated) < 0.01
    assert calibrated.max() < 0.26  # measured 0.2580
    uncalibrated = delta_r(
        flat(flow[resolved].eta), flat(flow[resolved].phi), flat(cluster.raw.rawEta), flat(cluster.raw.rawPhi)
    )
    assert np.median(uncalibrated) < 5e-6  # 0.00000
    assert uncalibrated.max() < 0.26  # measured 0.2568
    assert np.mean(uncalibrated < 1e-5) > 0.87  # measured 0.880


def test_track_truth_links_are_unresolved_only_for_key_0_and_resolved_ones_are_near(
    events: ak.Array, tree: uproot.TTree
) -> None:
    branch = dynamic("InDetTrackParticles", "truthParticleLink")
    key = flat(tree[f"{branch}/{branch}.m_persKey"].array(library="ak"))
    element_index = flat(tree[f"{branch}/{branch}.m_persIndex"].array(library="ak"))
    index = flat(events.track.truth_particle_index)

    assert len(index) == 31534
    assert np.array_equal(index == -1, key == 0)
    assert (index == -1).sum() == 23876
    assert ((key == 0) & (element_index == 0)).sum() == 494  # must not resolve as "index 0"
    assert ((key == 0) & (element_index == INVALID_ELEMENT_INDEX)).sum() == 23382

    resolved = events.track.truth_particle_index >= 0
    truth = events.truth_particle[events.track.truth_particle_index[resolved]]
    truth_eta, truth_phi = truth_eta_phi(truth)
    track = events.track[resolved]
    distance = delta_r(flat(track.eta), flat(track.phi), truth_eta, truth_phi)
    assert np.median(distance) < 0.01
    assert np.quantile(distance, 0.99) < 0.1
    assert not np.isin(np.abs(flat(truth.pdg_id)), NEUTRAL_PDG_IDS).any()  # a track is left by a charged particle


def test_vertex_tracks_are_resolved_and_near_their_vertex(events: ak.Array) -> None:
    hard_scatter = events.vertex[events.vertex.vertex_type == 1]
    assert ak.all(ak.num(hard_scatter) == 1)
    assert ak.min(ak.num(hard_scatter.track_index, axis=2)) > 0

    # Hard-scatter and pile-up vertices; the dummy vertex (type 0) has no tracks and no position.
    vertices = events.vertex[(events.vertex.vertex_type == 1) | (events.vertex.vertex_type == 3)]
    assert np.all(flat(vertices.track_index) >= 0)
    tracks = linked(events.track, vertices.track_index)
    distance = flat(tracks.z0 + tracks.vz - vertices.z)
    assert np.abs(distance).max() < 5  # mm; a track of another vertex would be tens of mm away


def test_truth_jet_constituents_reproduce_the_truth_jet_pt(events: ak.Array) -> None:
    index = events.truth_jet.constituent_index
    assert np.all(flat(index) >= 0)
    truth = linked(events.truth_particle, index)
    px = flat(ak.sum(ak.values_astype(truth.px, np.float64), axis=2))
    py = flat(ak.sum(ak.values_astype(truth.py, np.float64), axis=2))
    ratio = np.hypot(px, py) / flat(events.truth_jet.pt)
    assert np.abs(ratio - 1).max() < 1e-6  # float32 rounding; measured 2.4e-7
