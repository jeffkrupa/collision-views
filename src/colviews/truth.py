"""Common truth computed once from the shared HepMC record: anti-kt truth jets with B/C flavour labels.

The definitions are docs/DECISIONS.md, D19 and D21. Momenta are in GeV and angles in rad. Every index stored here counts
positions in the event's HepMC `particle` list.
"""

from collections.abc import Callable

import awkward as ak
import fastjet
import numpy as np
from particle import pdgid

TRUTH_JET_RADIUS = 0.4
TRUTH_JET_PT_MIN = 20.0  # GeV
FLAVOUR_HADRON_PT_MIN = 5.0  # GeV
CONE_LABEL_MAX_DELTA_R = 0.3

_GHOST_MOMENTUM_SCALE = 1e-18  # a flavour hadron enters the clustering as a ghost, without changing the jets (D21)
_EVENT_KEY_SHIFT = 2**32  # turns (event, vertex position) into one integer; vertex positions are int32


def _event_unique_vertex(vertex_index: ak.Array, event: np.ndarray) -> np.ndarray:
    """Flat key of each particle's vertex, unique over all events; -1 where the particle has no such vertex."""
    positions = ak.to_numpy(ak.flatten(vertex_index)).astype(np.int64)
    return np.where(positions >= 0, event * _EVENT_KEY_SHIFT + positions, -1)


def _has_same_flavour_hadron_child(
    is_hadron_of_flavour: np.ndarray, production: np.ndarray, end: np.ndarray
) -> np.ndarray:
    """True where a particle's end vertex produced a hadron of the flavour. Takes flat masks and vertex keys."""
    vertices_producing_the_flavour = production[is_hadron_of_flavour & (production >= 0)]
    return (end >= 0) & np.isin(end, vertices_producing_the_flavour)


def _is_hadron_with_quark(pdg_ids: np.ndarray, has_quark: Callable[[int], bool]) -> np.ndarray:
    """Flat mask of PDG ids that are hadrons containing the quark (`pdgid.has_bottom` or `pdgid.has_charm`)."""
    flavoured = [pdg_id for pdg_id in np.unique(pdg_ids).tolist() if pdgid.is_hadron(pdg_id) and has_quark(pdg_id)]
    return np.isin(pdg_ids, flavoured)


def _is_quarkonium(pdg_id: int) -> bool:
    """A meson of a heavy quark and its own antiquark (J/psi, chi_c, h_c, Upsilon, ...), from its id's quark digits."""
    return pdgid.is_meson(pdg_id) and (abs(pdg_id) // 100 % 10, abs(pdg_id) // 10 % 10) in ((4, 4), (5, 5))


def weakly_decaying_hadrons(particles: ak.Array) -> tuple[ak.Array, ak.Array]:
    """(is_b, is_c): var * bool masks over the event's HepMC particles, True for a weakly decaying B (C) hadron.

    A hadron containing a bottom (charm) quark is weakly decaying when none of its direct children is a hadron of the
    same flavour (D21), so B* -> B gamma and B0 -> anti-B0 count once, as the last B hadron. Quarkonia do not decay
    weakly and are never marked. Open-flavour hadrons with two heavy quarks are: a B_c can be in both masks.

    particles needs pdg_id, production_vertex_index and end_vertex_index (positions in the event's vertex list, as the
    hepmc3 reader writes them, -1 for none). No momentum cut is applied here.
    """
    n_particles = ak.to_numpy(ak.num(particles.pdg_id))
    event = np.repeat(np.arange(len(n_particles), dtype=np.int64), n_particles)
    pdg_ids = ak.to_numpy(ak.flatten(particles.pdg_id))
    production = _event_unique_vertex(particles.production_vertex_index, event)
    end = _event_unique_vertex(particles.end_vertex_index, event)
    is_quarkonium = np.isin(pdg_ids, [pdg_id for pdg_id in np.unique(pdg_ids).tolist() if _is_quarkonium(pdg_id)])

    masks = []
    for has_quark in (pdgid.has_bottom, pdgid.has_charm):
        is_hadron_of_flavour = _is_hadron_with_quark(pdg_ids, has_quark)
        has_child = _has_same_flavour_hadron_child(is_hadron_of_flavour, production, end)
        masks.append(ak.unflatten(is_hadron_of_flavour & ~is_quarkonium & ~has_child, n_particles))
    return masks[0], masks[1]


def _is_visible(particles: ak.Array) -> ak.Array:
    """Status 1 except neutrinos (D21); muons are visible."""
    absolute_pdg_id = np.abs(particles.pdg_id)
    return (particles.status == 1) & (absolute_pdg_id != 12) & (absolute_pdg_id != 14) & (absolute_pdg_id != 16)


def _fastjet_inputs(particles: ak.Array, scale: float) -> ak.Array:
    """The particles as fastjet's {px, py, pz, E} records, float64 GeV, multiplied by `scale`."""
    return ak.zip(
        {
            "px": ak.values_astype(particles.px, np.float64) * scale,
            "py": ak.values_astype(particles.py, np.float64) * scale,
            "pz": ak.values_astype(particles.pz, np.float64) * scale,
            "E": ak.values_astype(particles.energy, np.float64) * scale,
        }
    )


def _take_per_jet(values: ak.Array, positions: ak.Array) -> ak.Array:
    """values[positions] for each jet: `values` is var * T (per event), `positions` var * var * int (per jet).

    Rebuilds the nesting from the flat list in two steps at axis=0: ak.unflatten at axis=1 cannot tell which event a
    jet with no selected values belongs to when it falls on an event boundary.
    """
    selected = ak.flatten(values[ak.flatten(positions, axis=2)])
    per_jet = ak.unflatten(selected, ak.flatten(ak.num(positions, axis=2)))
    return ak.unflatten(per_jet, ak.num(positions, axis=1))


def _delta_r(eta1: ak.Array, phi1: ak.Array, eta2: ak.Array, phi2: ak.Array) -> ak.Array:
    """Distance in (eta, phi), with delta phi wrapped into [-pi, pi)."""
    return np.hypot(eta1 - eta2, (phi1 - phi2 + np.pi) % (2 * np.pi) - np.pi)


def _nearest_jet_in_cone(hadrons: ak.Array, jets: ak.Array) -> ak.Array:
    """var * int for each hadron: the position of its nearest jet if that is within CONE_LABEL_MAX_DELTA_R, else -1."""
    pairs = ak.cartesian({"hadron": hadrons[["eta", "phi"]], "jet": jets[["eta", "phi"]]}, axis=1, nested=True)
    delta_r = _delta_r(pairs.hadron.eta, pairs.hadron.phi, pairs.jet.eta, pairs.jet.phi)
    nearest = ak.argmin(delta_r, axis=2, keepdims=True)
    in_cone = ak.fill_none(ak.firsts(delta_r[nearest], axis=2) < CONE_LABEL_MAX_DELTA_R, False)
    return ak.where(in_cone, ak.fill_none(ak.firsts(nearest, axis=2), -1), -1)


def _flavour_label(n_b_hadrons: ak.Array, n_c_hadrons: ak.Array) -> ak.Array:
    """int8: 5 if a jet has a B hadron, otherwise 4 if it has a C hadron, otherwise 0 (D21)."""
    return ak.values_astype(ak.where(n_b_hadrons > 0, 5, ak.where(n_c_hadrons > 0, 4, 0)), np.int8)


def build_truth_jets(particles: ak.Array) -> ak.Array:
    """var * record, one list per event, jets above TRUTH_JET_PT_MIN sorted by decreasing pT.

    particles: the `particle` collection of the converted HepMC events, in GeV.
    Fields: pt, eta, phi, mass (float32; GeV and rad, phi in [-pi, pi), E-scheme sum of the constituents);
    hadron_flavour_ghost, hadron_flavour_cone (int8: 5, 4 or 0);
    n_b_hadrons_ghost, n_c_hadrons_ghost (int32);
    constituent_index (var * int32: positions in the event's HepMC `particle` list, ascending; ghosts never appear).

    Clusters visible particles (status 1 except neutrinos) with anti-kt R = 0.4 (E-scheme), through fastjet's
    multi-event interface. The weakly decaying B and C hadrons above FLAVOUR_HADRON_PT_MIN enter as ghosts (D21).
    Flavour labels count those hadrons: the ghost label those clustered into a jet, the cone label those whose nearest
    stored jet is within CONE_LABEL_MAX_DELTA_R. "Stored" means above TRUTH_JET_PT_MIN.
    """
    is_b, is_c = weakly_decaying_hadrons(particles)
    above_pt_min = particles.pt > FLAVOUR_HADRON_PT_MIN
    is_b, is_c = is_b & above_pt_min, is_c & above_pt_min
    is_flavour_hadron = is_b | is_c
    flavour_hadrons = particles[is_flavour_hadron]
    hadron_is_b, hadron_is_c = is_b[is_flavour_hadron], is_c[is_flavour_hadron]

    visible = _is_visible(particles)
    visible_positions = ak.local_index(particles.pdg_id)[visible]
    n_visible = ak.num(visible_positions)
    inputs = ak.concatenate(
        [_fastjet_inputs(particles[visible], 1.0), _fastjet_inputs(flavour_hadrons, _GHOST_MOMENTUM_SCALE)], axis=1
    )

    sequence = fastjet.ClusterSequence(inputs, fastjet.JetDefinition(fastjet.antikt_algorithm, TRUTH_JET_RADIUS))
    jets = sequence.inclusive_jets(TRUTH_JET_PT_MIN)
    inputs_of_jet = sequence.constituent_index(TRUTH_JET_PT_MIN)

    pt = np.hypot(jets.px, jets.py)
    order = ak.argsort(pt, axis=1, ascending=False)
    jets, inputs_of_jet, pt = jets[order], inputs_of_jet[order], pt[order]
    eta = np.arcsinh(jets.pz / pt)
    phi = np.arctan2(jets.py, jets.px)
    phi = ak.where(phi == np.pi, -np.pi, phi)  # arctan2 gives +pi only for py = +0, px < 0
    mass = np.sqrt(np.maximum(jets.E**2 - jets.px**2 - jets.py**2 - jets.pz**2, 0.0))

    # Ghosts were appended after the visible particles, so a position past n_visible is a ghost.
    is_ghost = inputs_of_jet >= n_visible
    ghost_positions = inputs_of_jet[is_ghost] - n_visible
    n_b_ghost = ak.sum(_take_per_jet(hadron_is_b, ghost_positions), axis=2)
    n_c_ghost = ak.sum(_take_per_jet(hadron_is_c, ghost_positions), axis=2)
    constituent_index = ak.sort(_take_per_jet(visible_positions, inputs_of_jet[~is_ghost]), axis=2)

    jet_of_hadron = _nearest_jet_in_cone(flavour_hadrons, ak.zip({"eta": eta, "phi": phi}))
    jet_positions = ak.local_index(pt)
    n_b_cone = ak.sum(jet_of_hadron[hadron_is_b][:, np.newaxis] == jet_positions, axis=2)
    n_c_cone = ak.sum(jet_of_hadron[hadron_is_c][:, np.newaxis] == jet_positions, axis=2)

    return ak.zip(
        {
            "pt": ak.values_astype(pt, np.float32),
            "eta": ak.values_astype(eta, np.float32),
            "phi": ak.values_astype(phi, np.float32),
            "mass": ak.values_astype(mass, np.float32),
            "hadron_flavour_ghost": _flavour_label(n_b_ghost, n_c_ghost),
            "hadron_flavour_cone": _flavour_label(n_b_cone, n_c_cone),
            "n_b_hadrons_ghost": ak.values_astype(n_b_ghost, np.int32),
            "n_c_hadrons_ghost": ak.values_astype(n_c_ghost, np.int32),
            "constituent_index": ak.values_astype(constituent_index, np.int32),
        },
        depth_limit=2,
    )
