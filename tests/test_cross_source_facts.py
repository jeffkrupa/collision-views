"""The verified facts of docs/BRIEF.md that need more than one source: truth equality, pile-up independence, the
independent vertex smearing, and the round trip of the event view."""

from pathlib import Path

import awkward as ak
import numpy as np
import pyarrow.parquet as pq
import pytest

from colviews.links import match_by_pdg_id_and_values
from colviews.views.events import build_event_view, load_event_view_config

SAMPLE_NAME = "prod100k_v1_ttbar_13TeV"
SEED = 1001341
SOURCES = ("hepmc3", "atlas_physlite", "cms_nano")

# A relative tolerance on a signed quantity. asinh(x / s) = sign(x) ln(2|x| / s) for |x| >> s and passes through 0 at
# x = 0, so an absolute tolerance on it is a relative tolerance on x, for both signs and with exact zeros handled. s is
# far below every float32 value on the test seed (the smallest |p| component is 9e-14 GeV, the smallest pT 1.5e-13 GeV).
_SIGNED_LOG_SCALE_GEV = 1e-30
# Two float32 of the same value in different units: ATLAS stores float32 MeV, HepMC doubles in GeV. The canonical GeV
# float32 values differ by at most 1.9e-7 relative (up to two ulps), and at 3e-7 every particle is matched.
_TRUTH_RELATIVE_TOLERANCE = 3e-7
# CMS GenCands, at the reduced precision NanoAOD stores them (MiniAOD packs pT and rapidity as half-precision floats):
# pT is rounded to at most 2^-11 = 4.9e-4 relative; the packed rapidity and the 12-mantissa-bit NanoAOD eta are rounded
# to at most about 3e-3 around |eta| = 6 (tolerance 0.01; the match count is flat from 2e-3 to 5e-2).
_GEN_CAND_LOG_PT_TOLERANCE = 1e-3
_GEN_CAND_ETA_TOLERANCE = 0.01
_ATLAS_GENERATOR_BARCODE_LIMIT = 200_000  # Geant4 secondaries have larger barcodes


def _signed_log(values: ak.Array) -> ak.Array:
    return np.arcsinh(ak.values_astype(values, np.float64) / _SIGNED_LOG_SCALE_GEV)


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
def atlas_truth_status_1(sources) -> ak.Array:
    particles = sources["atlas_physlite"].truth_particle
    return particles[(particles.status == 1) & (particles.barcode < _ATLAS_GENERATOR_BARCODE_LIMIT)]


@pytest.fixture(scope="module")
def hepmc_status_1(sources) -> ak.Array:
    particles = sources["hepmc3"].particle
    return particles[particles.status == 1]


def _atlas_truth_to_hepmc(atlas_truth_status_1, hepmc_status_1) -> ak.Array:
    return match_by_pdg_id_and_values(
        atlas_truth_status_1.pdg_id,
        [_signed_log(atlas_truth_status_1[name]) for name in ("px", "py", "pz")],
        hepmc_status_1.pdg_id,
        [_signed_log(hepmc_status_1[name]) for name in ("px", "py", "pz")],
        [_TRUTH_RELATIVE_TOLERANCE] * 3,
    )


def test_atlas_truth_status_1_counts_equal_hepmc_status_1_in_every_event(sources, atlas_truth_status_1, hepmc_status_1):
    assert ak.all(ak.num(atlas_truth_status_1) == ak.num(hepmc_status_1))
    event_1 = sources["hepmc3"].event_number.to_list().index(1)
    assert len(atlas_truth_status_1[event_1]) == len(hepmc_status_1[event_1]) == 570


def test_atlas_truth_status_1_equals_hepmc_status_1_particle_by_particle(atlas_truth_status_1, hepmc_status_1):
    index = _atlas_truth_to_hepmc(atlas_truth_status_1, hepmc_status_1)
    assert ak.sum(index >= 0) == ak.sum(ak.num(index)) == 53966
    assert ak.all(hepmc_status_1[index].pdg_id == atlas_truth_status_1.pdg_id)


def test_atlas_truth_status_1_has_one_agreeing_hepmc_particle(atlas_truth_status_1, hepmc_status_1):
    """The match is unambiguous at this tolerance: no second HepMC particle agrees with an ATLAS particle."""
    for event in range(len(hepmc_status_1)):
        atlas_ids = np.asarray(atlas_truth_status_1.pdg_id[event])
        agrees = atlas_ids[:, None] == np.asarray(hepmc_status_1.pdg_id[event])[None, :]
        for name in ("px", "py", "pz"):
            atlas_values = np.asarray(_signed_log(atlas_truth_status_1[name][event]))
            hepmc_values = np.asarray(_signed_log(hepmc_status_1[name][event]))
            agrees &= np.abs(atlas_values[:, None] - hepmc_values[None, :]) <= _TRUTH_RELATIVE_TOLERANCE
        assert np.all(agrees.sum(axis=1) == 1)


@pytest.fixture(scope="module")
def gen_cands(sources) -> ak.Array:
    return sources["cms_nano"].gen_cand


def _gen_cand_values(particles: ak.Array) -> list[ak.Array]:
    return [_signed_log(particles.pt), ak.values_astype(particles.eta, np.float64)]


_GEN_CAND_TOLERANCES = [_GEN_CAND_LOG_PT_TOLERANCE, _GEN_CAND_ETA_TOLERANCE]


def test_cms_gen_cands_are_found_in_hepmc_status_1(gen_cands, hepmc_status_1):
    """docs/BRIEF.md: at least 94 % of GenCands matched by pdgId + pT + eta. Measured 99.96 %."""
    index = match_by_pdg_id_and_values(
        gen_cands.pdg_id, _gen_cand_values(gen_cands), hepmc_status_1.pdg_id, _gen_cand_values(hepmc_status_1),
        _GEN_CAND_TOLERANCES,
    )
    n_matched, n_gen_cands = ak.sum(index >= 0), ak.sum(ak.num(index))
    assert n_gen_cands == 51051
    assert n_matched == 51031
    assert n_matched / n_gen_cands >= 0.94


def test_hepmc_status_1_found_in_gen_cands_and_the_remainder_are_at_large_eta(gen_cands, hepmc_status_1):
    """The reverse direction: 94.56 % of HepMC status-1 particles have a GenCand, the 94 % of docs/BRIEF.md.

    Of the 2935 unmatched particles, 2915 have |eta| >= 6 (packedGenParticles stops at |y| = 6: multidetector-dataset
    scripts/compare_events.py, PATPackedGenParticleProducer maxRapidity) and the other 20 are photons below 60 keV pT,
    whose pT and eta did not survive the packing.
    """
    index = match_by_pdg_id_and_values(
        hepmc_status_1.pdg_id, _gen_cand_values(hepmc_status_1), gen_cands.pdg_id, _gen_cand_values(gen_cands),
        _GEN_CAND_TOLERANCES,
    )
    n_particles = ak.sum(ak.num(index))
    assert n_particles == 53966
    assert ak.sum(index >= 0) == 51031
    assert ak.sum(index >= 0) / n_particles == pytest.approx(0.94561, abs=1e-5)

    unmatched = ak.flatten(hepmc_status_1[index < 0])
    absolute_eta = ak.to_numpy(np.abs(unmatched.eta))
    assert len(unmatched) == 2935
    assert np.count_nonzero(absolute_eta >= 6.0) == 2915  # all the large-eta ones are beyond |eta| = 6
    assert np.count_nonzero((absolute_eta > 5.0) & (absolute_eta < 6.0)) == 0

    central = unmatched[absolute_eta <= 5.0]
    assert len(central) == 20
    assert ak.all(central.pdg_id == 22)
    assert ak.all(central.pt < 6e-5)


def test_pile_up_is_independent_between_atlas_and_cms(sources):
    """`mu` of ATLAS and of CMS are separate draws: never equal here, and uncorrelated within statistics (r = 0.084)."""
    atlas_mu = ak.to_numpy(sources["atlas_physlite"].event.mu)
    cms_mu = ak.to_numpy(sources["cms_nano"].event.mu)
    assert not np.any(atlas_mu == cms_mu)
    correlation = np.corrcoef(atlas_mu.astype(np.float64), cms_mu.astype(np.float64))[0, 1]
    assert correlation == pytest.approx(0.0839, abs=1e-3)


def test_truth_vertex_smearing_is_independent_between_atlas_and_cms(sources):
    """ATLAS truth vertex z - CMS truth vertex z: rms 46 mm (about the mean, as ROOT's RMS); sigma_z 38 mm and 33 mm."""
    atlas_z = ak.to_numpy(sources["atlas_physlite"].event.truth_vertex_z).astype(np.float64)
    cms_z = ak.to_numpy(sources["cms_nano"].event.truth_vertex_z).astype(np.float64)
    assert np.std(atlas_z - cms_z) == pytest.approx(46.0, abs=0.5)
    assert np.std(atlas_z) == pytest.approx(38.0, abs=0.5)
    assert np.std(cms_z) == pytest.approx(33.0, abs=0.5)


def test_event_view_round_trip(sources, sample_output):
    """The view read back from Parquet equals what build_event_view makes from the same joined sources."""
    config = load_event_view_config()
    written = ak.from_parquet(sample_output / SAMPLE_NAME / "views" / "events" / f"seed{SEED}.parquet")
    built = build_event_view(sources, config.object_lists, config.truth_source, config.truth_collection)
    assert ak.array_equal(written, built, equal_nan=True)
    assert str(written.type) == str(built.type)
