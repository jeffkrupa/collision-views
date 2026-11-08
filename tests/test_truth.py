"""The common truth jets of docs/DECISIONS.md, D19 and D21: synthetic events first, then the test seed."""

from pathlib import Path

import awkward as ak
import numpy as np
import pyarrow.parquet as pq
import pytest

from colviews.truth import (
    CONE_LABEL_MAX_DELTA_R,
    FLAVOUR_HADRON_PT_MIN,
    TRUTH_JET_PT_MIN,
    build_truth_jets,
    weakly_decaying_hadrons,
)

SAMPLE_NAME = "prod100k_v1_ttbar_13TeV"
SOURCES = ("hepmc3", "atlas_physlite", "cms_nano")

PION = 211
PHOTON = 22
MUON = 13
B_PLUS = 521
B_ZERO = 511
B_STAR = 513
D_ZERO = 421
D_STAR_PLUS = 413
BOTTOM_QUARK = 5
CHARM_QUARK = 4
BOTTOM_DIQUARK = 5101
KAON = 321
J_PSI = 443
PSI_2S = 100443
CHI_C1 = 20443
UPSILON = 553
B_C = 541
XI_CC = 4422
OMEGA_CCC = 4444

JET_TYPE = (
    "var * {pt: float32, eta: float32, phi: float32, mass: float32, hadron_flavour_ghost: int8, "
    "hadron_flavour_cone: int8, n_b_hadrons_ghost: int32, n_c_hadrons_ghost: int32, constituent_index: var * int32}"
)


def _particle(
    pdg_id: int, pt: float, eta: float, phi: float, *, status: int = 1, production: int = -1, end: int = -1
) -> dict:
    """A massless particle with the columns of the converted HepMC `particle` collection."""
    return {
        "pdg_id": pdg_id,
        "status": status,
        "px": pt * np.cos(phi),
        "py": pt * np.sin(phi),
        "pz": pt * np.sinh(eta),
        "energy": pt * np.cosh(eta),
        "pt": pt,
        "eta": eta,
        "phi": phi,
        "production_vertex_index": production,
        "end_vertex_index": end,
    }


def _hadron(pdg_id: int, pt: float, eta: float, phi: float, *, production: int = -1, end: int = -1) -> dict:
    """A decayed (status 2) hadron, the way the generator record holds one."""
    return _particle(pdg_id, pt, eta, phi, status=2, production=production, end=end)


def _events(*events: list[dict]) -> ak.Array:
    """var * record of the events' particles, with the column types of the converted HepMC files."""
    types = {
        "pdg_id": np.int32,
        "status": np.int32,
        "px": np.float32,
        "py": np.float32,
        "pz": np.float32,
        "energy": np.float32,
        "pt": np.float32,
        "eta": np.float32,
        "phi": np.float32,
        "production_vertex_index": np.int32,
        "end_vertex_index": np.int32,
    }
    rows = [particle for event in events for particle in event]
    flat = ak.zip({name: np.array([row[name] for row in rows], dtype=dtype) for name, dtype in types.items()})
    return ak.unflatten(flat, np.array([len(event) for event in events], dtype=np.int64))


def _single_jet(*constituents: dict) -> list[dict]:
    """A hard pion at eta 0, phi 1, which clusters into one jet with anything placed nearby."""
    return [_particle(PION, 40.0, 0.0, 1.0), *constituents]


@pytest.mark.parametrize(
    ("hadron_pt", "label"),
    [(FLAVOUR_HADRON_PT_MIN + 0.1, 5), (FLAVOUR_HADRON_PT_MIN - 0.1, 0)],
)
def test_only_a_flavour_hadron_above_the_pt_minimum_labels_a_jet(hadron_pt, label):
    jets = build_truth_jets(_events(_single_jet(_hadron(B_PLUS, hadron_pt, 0.02, 1.02))))
    assert jets.hadron_flavour_ghost.to_list() == [[label]]
    assert jets.hadron_flavour_cone.to_list() == [[label]]
    assert jets.n_b_hadrons_ghost.to_list() == [[int(label != 0)]]
    assert jets.n_c_hadrons_ghost.to_list() == [[0]]


def test_a_b_hadron_decaying_to_a_b_hadron_counts_once_as_the_last_one():
    """B* -> B gamma, B0 -> anti-B0, then anti-B0 -> D* X -> D0 X: one B and one C hadron, the last of each flavour."""
    chain = [
        _hadron(B_STAR, 100.0, 0.0, 1.0, production=0, end=1),
        _hadron(B_ZERO, 100.0, 0.0, 1.0, production=1, end=2),
        _particle(PHOTON, 1.0, 0.0, 1.0, production=1),
        _hadron(-B_ZERO, 100.0, 0.0, 1.0, production=2, end=3),  # the last B hadron
        _hadron(D_STAR_PLUS, 60.0, 0.0, 1.0, production=3, end=4),
        _hadron(D_ZERO, 60.0, 0.0, 1.0, production=4, end=5),  # the last C hadron
        _particle(PION, 1.0, 0.0, 1.0, production=4),
        _particle(PION, 40.0, 0.0, 1.0, production=5),
    ]
    is_b, is_c = weakly_decaying_hadrons(_events(chain))
    assert is_b.to_list() == [[False, False, False, True, False, False, False, False]]
    assert is_c.to_list() == [[False, False, False, False, False, True, False, False]]

    jets = build_truth_jets(_events(chain))
    assert jets.n_b_hadrons_ghost.to_list() == [[1]]
    assert jets.n_c_hadrons_ghost.to_list() == [[1]]


def test_a_vertex_number_in_one_event_does_not_touch_another_event():
    """Vertex positions restart in each event: a B hadron is only compared with the children in its own event."""
    first = [
        _hadron(B_ZERO, 30.0, 0.0, 1.0, production=0, end=1),
        _hadron(-B_ZERO, 30.0, 0.0, 1.0, production=1, end=2),
    ]
    second = [_hadron(B_ZERO, 30.0, 0.0, 1.0, production=5, end=1)]
    is_b, _ = weakly_decaying_hadrons(_events(first, second))
    assert is_b.to_list() == [[False, True], [True]]


def test_ghost_counts_stay_with_their_jet_when_an_event_starts_with_a_ghost_free_jet():
    """Each event's harder jet has no ghost: a jet with no selected values sits on the boundary to the next event."""
    event = [
        _particle(PION, 50.0, 0.0, 1.0),
        _particle(PION, 40.0, 0.0, -1.0),
        _hadron(B_ZERO, 10.0, 0.0, -1.0),
    ]
    jets = build_truth_jets(_events(event, event))
    assert jets.n_b_hadrons_ghost.to_list() == [[0, 1], [0, 1]]


def test_a_jet_with_a_b_and_a_c_hadron_is_5_only_c_is_4_and_neither_is_0():
    event = [
        _particle(PION, 50.0, 0.0, 1.0),
        _particle(PION, 40.0, 0.0, 3.0),
        _particle(PION, 30.0, 0.0, -1.0),
        _hadron(B_ZERO, 10.0, 0.0, 1.0),
        _hadron(D_ZERO, 10.0, 0.0, 1.0),
        _hadron(D_ZERO, 10.0, 0.0, 3.0),
    ]
    jets = build_truth_jets(_events(event))
    assert jets.hadron_flavour_ghost.to_list() == [[5, 4, 0]]
    assert jets.hadron_flavour_cone.to_list() == [[5, 4, 0]]
    assert jets.n_b_hadrons_ghost.to_list() == [[1, 0, 0]]
    assert jets.n_c_hadrons_ghost.to_list() == [[1, 1, 0]]


@pytest.mark.parametrize("parton", [BOTTOM_QUARK, CHARM_QUARK, BOTTOM_DIQUARK])
def test_a_quark_or_diquark_is_not_a_hadron_and_never_labels_a_jet(parton):
    event = _single_jet(_particle(parton, 60.0, 0.0, 1.0, status=23))
    is_b, is_c = weakly_decaying_hadrons(_events(event))
    assert ak.sum(is_b) == 0 and ak.sum(is_c) == 0
    jets = build_truth_jets(_events(event))
    assert jets.hadron_flavour_ghost.to_list() == [[0]]
    assert jets.hadron_flavour_cone.to_list() == [[0]]


@pytest.mark.parametrize("quarkonium", [J_PSI, PSI_2S, CHI_C1, UPSILON])
def test_a_quarkonium_above_the_pt_minimum_labels_nothing(quarkonium):
    """Mesons of a heavy quark and its own antiquark do not decay weakly (D21)."""
    event = _single_jet(_hadron(quarkonium, 30.0, 0.0, 1.0))
    is_b, is_c = weakly_decaying_hadrons(_events(event))
    assert ak.sum(is_b) == 0 and ak.sum(is_c) == 0
    jets = build_truth_jets(_events(event))
    assert jets.hadron_flavour_ghost.to_list() == [[0]]
    assert jets.hadron_flavour_cone.to_list() == [[0]]
    assert jets.n_b_hadrons_ghost.to_list() == [[0]]
    assert jets.n_c_hadrons_ghost.to_list() == [[0]]


@pytest.mark.parametrize(("pdg_id", "label", "n_b", "n_c"), [(B_C, 5, 1, 1), (XI_CC, 4, 0, 1), (OMEGA_CCC, 4, 0, 1)])
def test_open_flavour_hadrons_with_several_heavy_quarks_still_count(pdg_id, label, n_b, n_c):
    jets = build_truth_jets(_events(_single_jet(_hadron(pdg_id, 30.0, 0.0, 1.0))))
    assert jets.hadron_flavour_ghost.to_list() == [[label]]
    assert jets.hadron_flavour_cone.to_list() == [[label]]
    assert jets.n_b_hadrons_ghost.to_list() == [[n_b]]
    assert jets.n_c_hadrons_ghost.to_list() == [[n_c]]


def test_a_b_hadron_decaying_to_a_j_psi_is_still_the_last_b_hadron():
    chain = [
        _hadron(B_PLUS, 50.0, 0.0, 1.0, production=0, end=1),
        _hadron(J_PSI, 30.0, 0.0, 1.0, production=1, end=2),
        _particle(KAON, 20.0, 0.0, 1.0, production=1),
        _particle(MUON, 30.0, 0.0, 1.0, production=2),
    ]
    is_b, is_c = weakly_decaying_hadrons(_events(chain))
    assert is_b.to_list() == [[True, False, False, False]]
    assert is_c.to_list() == [[False, False, False, False]]
    jets = build_truth_jets(_events(chain))
    assert jets.hadron_flavour_ghost.to_list() == [[5]]
    assert jets.n_b_hadrons_ghost.to_list() == [[1]]
    assert jets.n_c_hadrons_ghost.to_list() == [[0]]


def test_ghost_hadrons_change_neither_the_jet_nor_its_constituents():
    constituents = [_particle(PION, 30.0, 0.0, 1.0), _particle(PION, 15.0, 0.1, 1.2), _particle(PHOTON, 8.0, -0.1, 0.9)]
    with_ghost = build_truth_jets(_events([*constituents, _hadron(B_PLUS, 20.0, 0.05, 1.05)]))
    without_ghost = build_truth_jets(_events(constituents))
    for field in ("pt", "eta", "phi", "mass", "constituent_index"):
        assert with_ghost[field].to_list() == without_ghost[field].to_list()
    assert with_ghost.constituent_index.to_list() == [[[0, 1, 2]]]  # the ghost's position (3) is not there
    assert with_ghost.n_b_hadrons_ghost.to_list() == [[1]]


def test_constituent_index_counts_positions_in_the_hepmc_particle_list():
    """A particle before the constituents shifts them: positions refer to the whole list, not the visible one."""
    event = [
        _hadron(B_PLUS, 20.0, 0.0, 1.0),
        _particle(PION, 30.0, 0.0, 1.0),
        _particle(12, 30.0, 0.0, 1.0),
        _particle(PION, 15.0, 0.1, 1.1),
    ]
    assert build_truth_jets(_events(event)).constituent_index.to_list() == [[[1, 3]]]


@pytest.mark.parametrize(("hadron_eta", "cone_labels"), [(0.2, [[5, 0]]), (0.25, [[0, 5]])])
def test_cone_label_goes_only_to_the_nearest_jet(hadron_eta, cone_labels):
    """Two jets 0.45 apart, both within 0.3 of the hadron: the nearer is labelled, whether or not it is the harder."""
    event = [
        _particle(PION, 50.0, 0.0, 1.0),
        _particle(PION, 40.0, 0.45, 1.0),
        _hadron(B_PLUS, 10.0, hadron_eta, 1.0),
    ]
    assert build_truth_jets(_events(event)).hadron_flavour_cone.to_list() == cone_labels


@pytest.mark.parametrize(
    ("hadron_eta", "cone_label"), [(CONE_LABEL_MAX_DELTA_R - 0.01, 5), (CONE_LABEL_MAX_DELTA_R + 0.01, 0)]
)
def test_cone_label_stops_at_delta_r_0p3(hadron_eta, cone_label):
    jets = build_truth_jets(_events(_single_jet(_hadron(B_PLUS, 10.0, hadron_eta, 1.0))))
    assert jets.hadron_flavour_cone.to_list() == [[cone_label]]


def test_cone_label_wraps_phi_around_plus_minus_pi():
    event = [_particle(PION, 40.0, 0.0, 3.1), _hadron(B_PLUS, 10.0, 0.0, -3.1)]
    assert build_truth_jets(_events(event)).hadron_flavour_cone.to_list() == [[5]]


def test_a_hadron_with_no_jet_at_all_labels_nothing():
    jets = build_truth_jets(_events([_hadron(B_PLUS, 10.0, 0.0, 1.0)], _single_jet()))
    assert jets.hadron_flavour_cone.to_list() == [[], [0]]


def test_neutrinos_and_particles_of_other_status_are_not_clustered_and_muons_are():
    event = [
        _particle(12, 30.0, 0.0, -3.0),
        _particle(-14, 30.0, 0.0, -2.0),
        _particle(16, 30.0, 0.0, -1.0),
        _particle(PION, 30.0, 0.0, 2.0, status=2),
        _particle(MUON, 30.0, 0.0, 1.0),
    ]
    assert build_truth_jets(_events(event)).constituent_index.to_list() == [[[4]]]


@pytest.mark.parametrize("pt", [TRUTH_JET_PT_MIN - 0.1, TRUTH_JET_PT_MIN + 0.1])
def test_only_jets_above_the_pt_minimum_are_stored(pt):
    jets = build_truth_jets(_events([_particle(PION, pt, 0.0, 1.0)]))
    assert jets.pt.to_list() == ([[pytest.approx(pt)]] if pt > TRUTH_JET_PT_MIN else [[]])


def test_jets_come_sorted_by_decreasing_pt_with_their_constituents():
    event = [_particle(PION, 30.0, 0.0, 1.0), _particle(PION, 60.0, 0.0, -1.0), _particle(PION, 45.0, 0.0, 3.0)]
    jets = build_truth_jets(_events(event))
    assert jets.pt.to_list() == [[pytest.approx(60.0), pytest.approx(45.0), pytest.approx(30.0)]]
    assert jets.constituent_index.to_list() == [[[1], [2], [0]]]


def test_a_jet_whose_energy_is_below_its_momentum_gets_zero_mass_not_nan():
    """E^2 - p^2 is negative for a nearly massless jet when rounding leaves E below |p|; the column stays a number."""
    jets = build_truth_jets(_events([{**_particle(PHOTON, 40.0, 0.0, 1.0), "energy": 39.9999}]))
    assert jets.mass.to_list() == [[0.0]]


def test_phi_of_a_jet_along_minus_x_is_at_minus_pi():
    """arctan2 gives +pi for py = +0 and px < 0; the column is defined on [-pi, pi)."""
    jets = build_truth_jets(_events([{**_particle(PION, 40.0, 0.0, np.pi), "py": 0.0}]))
    assert jets.phi[0, 0] == pytest.approx(-np.pi)


@pytest.mark.parametrize(
    "events",
    [
        ([], [_particle(PION, 1.0, 0.0, 1.0)]),  # no particles, and particles but no jet
        ([], []),  # no event holds a particle
        (),  # no events at all
    ],
)
def test_events_without_jets_give_empty_lists_of_the_documented_type(events):
    jets = build_truth_jets(_events(*events))
    assert jets.to_list() == [[] for _ in events]
    assert str(ak.type(jets)).endswith(JET_TYPE)


@pytest.fixture(scope="module")
def sources(sample_output: Path) -> dict[str, ak.Array]:
    """The three sources' converted events, the same events in the same order (joined through the manifest)."""
    sample_directory = sample_output / SAMPLE_NAME
    rows = pq.read_table(sample_directory / "manifest.parquet").to_pylist()
    return {
        source: ak.from_parquet(sample_directory / rows[0][f"{source}_file"])[[row[f"{source}_entry"] for row in rows]]
        for source in SOURCES
    }


@pytest.fixture(scope="module")
def particles(sources) -> ak.Array:
    return sources["hepmc3"].particle


@pytest.fixture(scope="module")
def truth_jets(particles) -> ak.Array:
    return build_truth_jets(particles)


@pytest.fixture(scope="module")
def central_jets(truth_jets) -> ak.Array:
    """Truth jets with pT > 30 GeV and |eta| < 2.5: the selection of the jet-level closure table of docs/BRIEF.md."""
    return truth_jets[(truth_jets.pt > 30.0) & (np.abs(truth_jets.eta) < 2.5)]


def test_truth_jets_have_the_documented_type(truth_jets):
    assert str(ak.type(truth_jets)).endswith(JET_TYPE)
    assert ak.sum(ak.num(truth_jets)) == 592


def test_constituents_are_visible_and_each_belongs_to_one_jet(truth_jets, particles):
    constituent_index = ak.flatten(truth_jets.constituent_index, axis=2)
    constituents = particles[constituent_index]
    assert ak.all(constituents.status == 1)
    assert not ak.any(np.isin(ak.to_numpy(ak.flatten(np.abs(constituents.pdg_id))), [12, 14, 16]))
    for event in constituent_index:
        assert len(np.unique(ak.to_numpy(event))) == len(event)


def test_jets_are_sorted_above_the_minimum_and_phi_is_in_range(truth_jets):
    assert np.all(np.abs(ak.to_numpy(ak.flatten(truth_jets.phi))) <= np.float32(np.pi))  # float32(pi) rounds up past pi
    assert not np.any(np.isnan(ak.to_numpy(ak.flatten(truth_jets.mass))))
    assert ak.all(truth_jets.pt >= TRUTH_JET_PT_MIN)
    assert ak.all(truth_jets.pt[:, :-1] >= truth_jets.pt[:, 1:])


def test_the_four_momentum_sum_of_the_constituents_reproduces_jet_pt_and_mass(truth_jets, particles):
    """Float32 rounding: at most 2^-23 relative for pT; mass with a floor where E^2 - p^2 is below double rounding."""
    for event_jets, event_particles in zip(truth_jets, particles):
        px, py, pz, energy = (
            ak.to_numpy(event_particles[name]).astype(np.float64) for name in ("px", "py", "pz", "energy")
        )
        for jet in event_jets:
            index = ak.to_numpy(jet.constituent_index)
            sum_px, sum_py, sum_pz, sum_energy = px[index].sum(), py[index].sum(), pz[index].sum(), energy[index].sum()
            assert float(jet.pt) == pytest.approx(np.hypot(sum_px, sum_py), rel=2**-23)
            mass = np.sqrt(max(sum_energy**2 - sum_px**2 - sum_py**2 - sum_pz**2, 0.0))
            assert float(jet.mass) == pytest.approx(mass, rel=2**-23, abs=1e-5)


def test_two_runs_give_identical_jets(truth_jets, particles):
    assert ak.array_equal(build_truth_jets(particles), truth_jets)


def _delta_r(eta1: ak.Array, phi1: ak.Array, eta2: ak.Array, phi2: ak.Array) -> ak.Array:
    return np.hypot(eta1 - eta2, (phi1 - phi2 + np.pi) % (2 * np.pi) - np.pi)


def _nearest_within(jets: ak.Array, others: ak.Array, delta_r_max: float) -> tuple[ak.Array, ak.Array]:
    """(position in `others` of the nearest partner of each jet that has one within delta_r_max, mask of those jets)."""
    pairs = ak.cartesian({"jet": jets[["eta", "phi"]], "other": others[["eta", "phi"]]}, nested=True)
    delta_r = _delta_r(pairs.jet.eta, pairs.jet.phi, pairs.other.eta, pairs.other.phi)
    nearest = ak.argmin(delta_r, axis=2, keepdims=True)
    matched = ak.fill_none(ak.firsts(delta_r[nearest], axis=2) < delta_r_max, False)
    return ak.drop_none(ak.firsts(nearest, axis=2)[matched]), matched


def test_truth_jets_reproduce_the_cms_gen_jets(central_jets, sources):
    """Same HepMC record, also without neutrinos: every jet with pT > 30 GeV and |eta| < 2.5 has a GenJet within 0.1.

    Measured: 425 of 425, median GenJet pT / truth-jet pT 1.0000000; the largest distance of a pair is 2.7e-4.
    """
    gen_jets = sources["cms_nano"].gen_jet
    partner, matched = _nearest_within(central_jets, gen_jets, 0.1)
    assert ak.sum(ak.num(central_jets)) == 425
    assert ak.sum(matched) == 425
    ratio = ak.to_numpy(ak.flatten(gen_jets.pt[partner] / central_jets.pt[matched]))
    assert np.median(ratio) == pytest.approx(1.0, abs=5e-7)


def test_ghost_label_agrees_with_cms_gen_jet_hadron_flavour(central_jets, sources):
    """Measured: 421 of the 425 matched jets agree. The other 4 are CMS 4 / ours 0: CMS counts hadrons of any pT."""
    gen_jets = sources["cms_nano"].gen_jet
    partner, matched = _nearest_within(central_jets, gen_jets, 0.1)
    ghost = ak.to_numpy(ak.flatten(central_jets.hadron_flavour_ghost[matched]))
    cms_flavour = ak.to_numpy(ak.flatten(gen_jets.hadron_flavour[partner]))
    assert len(ghost) == 425
    assert np.count_nonzero(ghost == cms_flavour) == 421
    assert np.mean(ghost == cms_flavour) == pytest.approx(0.9906, abs=5e-5)


def test_cone_label_agrees_with_atlas_truth_jet_hadron_cone_label(central_jets, sources):
    """Measured: 389 of the 392 jets within 0.1 of an AntiKt4TruthDressedWZ jet agree. The other 3 are ATLAS tau label
    15, for which this label has no value (0 here).
    """
    atlas_jets = sources["atlas_physlite"].truth_jet
    partner, matched = _nearest_within(central_jets, atlas_jets, 0.1)
    cone = ak.to_numpy(ak.flatten(central_jets.hadron_flavour_cone[matched]))
    atlas_flavour = ak.to_numpy(ak.flatten(atlas_jets.raw.HadronConeExclTruthLabelID[partner]))
    assert len(cone) == 392
    assert np.count_nonzero(cone == atlas_flavour) == 389
    assert np.mean(cone == atlas_flavour) == pytest.approx(0.9923, abs=5e-5)
    assert set(atlas_flavour[cone != atlas_flavour]) == {15}
