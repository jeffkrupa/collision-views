"""The HepMC3 reader on the test seed's gen/events.hepmc3.gz: verified facts of docs/BRIEF.md and reader behaviour."""

import dataclasses
import gzip
from fnmatch import fnmatch
from pathlib import Path

import awkward as ak
import numpy as np
import pyhepmc
import pytest

from colviews.schema import load_schema
from colviews.sources.hepmc3 import read_events

FLOAT32_EPSILON = float(np.finfo(np.float32).eps)
HARD_PROCESS_INCOMING_STATUS = 21  # Pythia's status code for the incoming partons of the hardest subprocess
BEAM_STATUS = 4


@pytest.fixture(scope="module")
def hepmc_path(testdata: Path) -> str:
    return str(testdata / "gen" / "events.hepmc3.gz")


@pytest.fixture(scope="module")
def schema():
    return load_schema("hepmc3")


@pytest.fixture(scope="module")
def events(hepmc_path, schema) -> ak.Array:
    """All 100 events, read in one chunk."""
    chunks = list(read_events(hepmc_path, schema, step_size=1000))
    assert len(chunks) == 1
    return chunks[0]


def _flat(array: ak.Array) -> np.ndarray:
    """A jagged numeric column as one float64 array, so that derived quantities do not add float32 rounding."""
    return ak.to_numpy(ak.flatten(array)).astype(np.float64)


# Verified facts.


def test_event_numbers_are_exactly_1_to_100(events):
    numbers = ak.to_numpy(events.event_number)
    assert len(numbers) == 100
    assert sorted(numbers.tolist()) == list(range(1, 101))


def test_file_units_are_gev_and_mm(hepmc_path, schema):
    assert (schema.energy_to_gev, schema.length_to_mm) == (1.0, 1.0)
    with pyhepmc.open(hepmc_path) as hepmc_file:
        units = {(event.momentum_unit, event.length_unit) for event in hepmc_file}
    assert units == {(pyhepmc.Units.GEV, pyhepmc.Units.MM)}


def test_hard_scatter_vertex_and_event_position_are_at_the_origin(events, hepmc_path):
    """The brief's "HepMC vertices are at the origin": the generator does not smear the primary interaction."""
    incoming = events.particle[events.particle.status == HARD_PROCESS_INCOMING_STATUS]
    assert ak.all(ak.num(incoming) == 2)
    hard_scatter_index = incoming.end_vertex_index
    assert ak.all(hard_scatter_index[:, 0] == hard_scatter_index[:, 1])  # one hard-scatter vertex per event
    assert ak.all(hard_scatter_index[:, 0] >= 0)

    hard_scatter = events.vertex[ak.singletons(hard_scatter_index[:, 0])]
    for coordinate in (hard_scatter.x, hard_scatter.y, hard_scatter.z, hard_scatter.t):
        assert ak.all(coordinate == 0.0)

    with pyhepmc.open(hepmc_path) as hepmc_file:
        positions = {tuple(event.event_pos()) for event in hepmc_file}
    assert positions == {(0.0, 0.0, 0.0, 0.0)}


def test_most_vertices_are_at_the_origin_but_not_all(events):
    """Over 70% are exactly at the origin and over 1000 are beyond 1 mm, so "at the origin" cannot mean every vertex."""
    x, y, z = _flat(events.vertex.x), _flat(events.vertex.y), _flat(events.vertex.z)
    radius = np.sqrt(x**2 + y**2 + z**2)
    assert (radius > 1.0).sum() > 1000
    assert (radius == 0.0).mean() > 0.7


def test_mean_particles_per_event(events):
    assert round(float(ak.mean(ak.num(events.particle))), -2) == 1700


def test_mean_status_1_particles_per_event(events):
    # 540, not the 570 first quoted in docs/BRIEF.md, which is event 1's count: docs/DECISIONS.md, C4.
    assert round(float(ak.mean(ak.sum(events.particle.status == 1, axis=1))), -1) == 540


def test_event_1_has_exactly_570_status_1_particles(events):
    first_event = events[events.event_number == 1]
    assert len(first_event) == 1
    assert ak.sum(first_event.particle.status == 1) == 570


# Reader behaviour.


def test_chunks_concatenate_to_one_big_step_and_entry_counts_file_position(events, hepmc_path, schema):
    chunks = list(read_events(hepmc_path, schema, step_size=7))
    assert [len(chunk) for chunk in chunks] == [7] * 14 + [2]
    joined = ak.concatenate(chunks)
    assert joined.type == events.type
    assert ak.array_equal(joined, events)
    assert ak.to_numpy(joined.entry).tolist() == list(range(100))


def test_column_types(events):
    assert events.event_number.type.content.primitive == "int64"
    assert events.entry.type.content.primitive == "int64"
    assert events.event.weight.type.content.primitive == "float32"
    particle_types = {
        name: events.particle[name].type.content.content.primitive for name in events.particle.fields if name != "raw"
    }
    for name in ("pdg_id", "status", "production_vertex_index", "end_vertex_index"):
        assert particle_types.pop(name) == "int32"
    assert set(particle_types.values()) == {"float32"}
    assert {events.vertex[name].type.content.content.primitive for name in ("x", "y", "z", "t")} == {"float32"}


def test_vertex_indices_reproduce_direct_pyhepmc_access(events, hepmc_path):
    """HepMC vertex ids are not positions in the vertex list; every link must land on the same vertex as pyhepmc's."""
    sample = (0, 49, 99)
    checked = 0
    with pyhepmc.open(hepmc_path) as hepmc_file:
        for entry, event in enumerate(hepmc_file):
            if entry not in sample:
                continue
            position_of_id = {vertex.id: position for position, vertex in enumerate(event.vertices)}
            read = events[entry]
            production = ak.to_numpy(read.particle.production_vertex_index)
            end = ak.to_numpy(read.particle.end_vertex_index)
            vertex_ids = ak.to_numpy(read.vertex.raw.id)
            coordinates = {name: ak.to_numpy(read.vertex[name]) for name in ("x", "y", "z", "t")}
            for position, particle in enumerate(event.particles):
                links = ((particle.production_vertex, production[position]), (particle.end_vertex, end[position]))
                for vertex, index in links:
                    if vertex is None or vertex.id == 0:  # none, or the implicit root vertex that the beams come from
                        assert index == -1
                    else:
                        assert index == position_of_id[vertex.id]
                        assert vertex_ids[index] == vertex.id
                        for name, values in coordinates.items():
                            assert values[index] == np.float32(getattr(vertex.position, name))
                        checked += 1
    assert checked > 1000


def test_vertex_list_is_not_in_id_order(events):
    """The reason ids must be translated: position != -id - 1 for some vertices in every event."""
    for vertex_ids in events.vertex.raw.id:
        vertex_ids = ak.to_numpy(vertex_ids)
        assert not np.array_equal(vertex_ids, -np.arange(1, len(vertex_ids) + 1))


def test_beam_particles_have_no_production_vertex_and_end_at_a_vertex(events):
    beams = events.particle[events.particle.status == BEAM_STATUS]
    assert ak.all(ak.num(beams) == 2)
    assert ak.all(beams.production_vertex_index == -1)
    assert ak.all(beams.end_vertex_index >= 0)


def test_particle_order_is_the_file_id_order(events, hepmc_path):
    for particle_ids in events.particle.raw.id:
        assert ak.to_numpy(particle_ids).tolist() == list(range(1, len(particle_ids) + 1))
    with pyhepmc.open(hepmc_path) as hepmc_file:
        first_event = hepmc_file.read()
    assert ak.to_numpy(events.particle.pdg_id[0]).tolist() == [particle.pid for particle in first_event.particles]


def test_pt_eta_phi_agree_with_the_momentum(events):
    px, py, pz = _flat(events.particle.px), _flat(events.particle.py), _flat(events.particle.pz)
    pt, eta, phi = _flat(events.particle.pt), _flat(events.particle.eta), _flat(events.particle.phi)

    expected_pt = np.hypot(px, py)
    nonzero = expected_pt > 0
    assert np.all(np.abs(pt[nonzero] / expected_pt[nonzero] - 1) < 4 * FLOAT32_EPSILON)
    eta_difference = np.abs(eta[nonzero] - np.arcsinh(pz[nonzero] / expected_pt[nonzero]))
    assert np.all(eta_difference < 8 * FLOAT32_EPSILON * np.maximum(1, np.abs(eta[nonzero])))
    phi_step = phi - np.arctan2(py, px)
    phi_difference = np.arctan2(np.sin(phi_step), np.cos(phi_step))
    assert np.all(np.abs(phi_difference) < 8 * FLOAT32_EPSILON)


def test_particles_with_zero_pt_keep_infinite_eta(events):
    beams = events.particle[events.particle.status == BEAM_STATUS]
    assert ak.all(beams.pt == 0)
    assert ak.all(np.isinf(beams.eta))
    assert ak.all(np.sign(beams.eta) == np.sign(beams.pz))


def test_energy_squared_minus_momentum_squared_is_the_mass_squared(events):
    """Holds to float32 precision of the energy (relative precision of E**2 is about 2.4e-7)."""
    not_beam = _flat(events.particle.status) != BEAM_STATUS
    energy, mass = _flat(events.particle.energy)[not_beam], _flat(events.particle.mass)[not_beam]
    px, py, pz = (_flat(events.particle[name])[not_beam] for name in ("px", "py", "pz"))
    residual = np.abs(energy**2 - px**2 - py**2 - pz**2 - mass**2)
    assert np.all(residual <= 4 * FLOAT32_EPSILON * energy**2)


def test_weight_is_the_first_event_weight(events):
    assert ak.all(events.event.weight == 1.0)


def test_event_raw_holds_the_numeric_attributes_under_hepmc_names(events, hepmc_path):
    with pyhepmc.open(hepmc_path) as hepmc_file:
        first_event = hepmc_file.read()
    raw = events.event.raw[0]
    assert raw.fields == [
        "GenCrossSection", "GenPdfInfo", "alphaQCD", "alphaQED", "cycles", "event_scale", "mpi", "signal_process_id",
    ]
    assert raw.alphaQCD == float(first_event.attributes["alphaQCD"].astype(str))
    assert raw.alphaQED == float(first_event.attributes["alphaQED"].astype(str))
    assert raw.event_scale == float(first_event.attributes["event_scale"].astype(str))
    assert raw.mpi == 9
    assert raw.signal_process_id == 602
    pdf_info = first_event.pdf_info
    assert raw.GenPdfInfo.parton_id1 == pdf_info.parton_id1
    assert raw.GenPdfInfo.x2 == pdf_info.x2
    assert raw.GenPdfInfo.scale == pdf_info.scale
    assert raw.GenCrossSection.cross_section == pytest.approx(17.627595)
    assert raw.GenCrossSection.accepted_events == -1


def test_every_attribute_and_numpy_column_is_mapped_raw_or_ignored(events, hepmc_path, schema):
    """docs/DECISIONS.md, D6: nothing in the input is dropped silently."""
    def is_ignored(name: str) -> bool:
        return any(fnmatch(name, rule.pattern) for rule in schema.ignore)

    event_attributes, object_attributes = set(), set()
    with pyhepmc.open(hepmc_path) as hepmc_file:
        for event in hepmc_file:
            data = pyhepmc.GenEventData()
            event.write_data(data)
            for owner_id, name in zip(data.attribute_id, data.attribute_name):
                (event_attributes if owner_id == 0 else object_attributes).add(name)
        numpy_view = {"particle": event.numpy.particles, "vertex": event.numpy.vertices}
    assert event_attributes
    assert object_attributes
    assert {name for name in event_attributes if not is_ignored(name)} == set(events.event.raw.fields)
    assert all(is_ignored(name) for name in object_attributes)

    for collection in schema.collections:
        columns = {name for name in dir(numpy_view[collection.name]) if not name.startswith("_")}
        unmapped = columns - {field.branch for field in collection.fields}
        assert {name for name in unmapped if not is_ignored(name)} == set(events[collection.name].raw.fields)


# A small event written in the test, for what the test seed cannot show.


def _write_two_particle_event(
    path: Path,
    momentum_unit,
    length_unit,
    event_attributes: dict[str, str] | None = None,
    photon_attributes: dict[str, float] | None = None,
    vertex_attributes: dict[str, float] | None = None,
) -> None:
    """Write one event with a single vertex: a beam particle going in and a final-state photon coming out."""
    event = pyhepmc.GenEvent(momentum_unit, length_unit)
    vertex = pyhepmc.GenVertex()
    photon = pyhepmc.GenParticle(pyhepmc.FourVector(0, 1, 0, 1), 22, 1)
    vertex.add_particle_in(pyhepmc.GenParticle(pyhepmc.FourVector(0, 0, 1, 1), 2212, BEAM_STATUS))
    vertex.add_particle_out(photon)
    event.add_vertex(vertex)
    event.weights = [2.5, 9.0]
    for owner, attributes in ((event, event_attributes), (photon, photon_attributes), (vertex, vertex_attributes)):
        for name, value in (attributes or {}).items():
            owner.attributes[name] = value
    with pyhepmc.open(path, "w") as hepmc_file:
        hepmc_file.write(event)


@pytest.mark.parametrize(
    "momentum_unit, length_unit",
    [
        (pyhepmc.Units.MEV, pyhepmc.Units.MM),
        (pyhepmc.Units.GEV, pyhepmc.Units.CM),
        (pyhepmc.Units.MEV, pyhepmc.Units.CM),
    ],
)
def test_file_in_other_units_raises(tmp_path, schema, momentum_unit, length_unit):
    path = tmp_path / "other_units.hepmc3"
    _write_two_particle_event(path, momentum_unit, length_unit)
    with pytest.raises(ValueError, match="differs from schema"):
        list(read_events(str(path), schema, step_size=10))


@pytest.mark.parametrize("changed_factor", [{"energy_to_gev": 1e-3}, {"length_to_mm": 10.0}])
def test_schema_in_other_units_raises(tmp_path, schema, changed_factor):
    path = tmp_path / "file_in_gev_mm.hepmc3"
    _write_two_particle_event(path, pyhepmc.Units.GEV, pyhepmc.Units.MM)
    with pytest.raises(ValueError, match="differs from schema"):
        list(read_events(str(path), dataclasses.replace(schema, **changed_factor), step_size=10))


def test_small_event_is_read(tmp_path, schema):
    """An event built by hand: the -1 of a missing vertex, the first weight, and a plain (not gzipped) file."""
    path = tmp_path / "small.hepmc3"
    _write_two_particle_event(path, pyhepmc.Units.GEV, pyhepmc.Units.MM)
    [chunk] = list(read_events(str(path), schema, step_size=10))
    assert chunk.event.weight.to_list() == [2.5]
    assert chunk.particle.production_vertex_index.to_list() == [[-1, 0]]
    assert chunk.particle.end_vertex_index.to_list() == [[0, -1]]


def test_non_numeric_event_attribute_raises_naming_it_unless_ignored(tmp_path, schema):
    path = tmp_path / "text_attribute.hepmc3"
    _write_two_particle_event(path, pyhepmc.Units.GEV, pyhepmc.Units.MM, event_attributes={"generator_tune": "Monash"})
    with pytest.raises(ValueError, match="generator_tune"):
        list(read_events(str(path), schema, step_size=10))

    rule = dataclasses.replace(schema.ignore[0], pattern="generator_tune")
    tolerant = dataclasses.replace(schema, ignore=(*schema.ignore, rule))
    [chunk] = list(read_events(str(path), tolerant, step_size=10))
    assert "generator_tune" not in chunk.event.raw.fields


@pytest.mark.parametrize("owner", ["photon_attributes", "vertex_attributes"])
def test_particle_or_vertex_attribute_raises_naming_it_unless_ignored(tmp_path, schema, owner):
    """docs/DECISIONS.md, D6: these attributes are not stored, so one that no rule matches must not vanish silently."""
    path = tmp_path / "object_attribute.hepmc3"
    _write_two_particle_event(path, pyhepmc.Units.GEV, pyhepmc.Units.MM, **{owner: {"theta": 0.5}})
    with pytest.raises(ValueError, match="theta"):
        list(read_events(str(path), schema, step_size=10))

    rule = dataclasses.replace(schema.ignore[0], pattern="theta")
    [chunk] = list(read_events(str(path), dataclasses.replace(schema, ignore=(*schema.ignore, rule)), step_size=10))
    assert len(chunk) == 1


def test_colour_flow_tags_are_skipped_only_through_the_ignore_rule(tmp_path, schema):
    path = tmp_path / "colour_flow.hepmc3"
    _write_two_particle_event(path, pyhepmc.Units.GEV, pyhepmc.Units.MM, photon_attributes={"flow1": 101})
    [chunk] = list(read_events(str(path), schema, step_size=10))
    assert len(chunk) == 1
    with pytest.raises(ValueError, match="flow1"):
        list(read_events(str(path), dataclasses.replace(schema, ignore=()), step_size=10))


# An input that did not end cleanly raises, instead of reading as a shorter file.

END_OF_LISTING = b"HepMC::Asciiv3-END_EVENT_LISTING"


def _complete_listing(tmp_path: Path) -> bytes:
    """The text of a complete one-event HepMC3 file, with its end-of-listing line, as pyhepmc writes it."""
    path = tmp_path / "complete.hepmc3"
    _write_two_particle_event(path, pyhepmc.Units.GEV, pyhepmc.Units.MM)
    listing = path.read_bytes()
    assert END_OF_LISTING in listing
    return listing


def _assert_rejected(path: Path, content: bytes, schema) -> None:
    path.write_bytes(content)
    with pytest.raises(ValueError, match="truncated or corrupt"):
        list(read_events(str(path), schema, step_size=10))


@pytest.mark.parametrize("n_bytes_kept", [100, 5_000, 4_000_000], ids=["in the header", "before an event", "mid-file"])
def test_truncated_gzip_raises(tmp_path, hepmc_path, schema, n_bytes_kept):
    _assert_rejected(tmp_path / "events.hepmc3.gz", Path(hepmc_path).read_bytes()[:n_bytes_kept], schema)


def test_complete_small_gzip_is_accepted(tmp_path, schema):
    path = tmp_path / "complete.hepmc3.gz"
    path.write_bytes(gzip.compress(_complete_listing(tmp_path)))
    assert len(next(read_events(str(path), schema, step_size=10))) == 1


def test_gzip_that_lost_only_its_trailer_raises(tmp_path, schema):
    complete = gzip.compress(_complete_listing(tmp_path))
    _assert_rejected(tmp_path / "events.hepmc3.gz", complete[:-1], schema)


def test_gzip_with_a_bad_checksum_raises(tmp_path, schema):
    complete = bytearray(gzip.compress(_complete_listing(tmp_path)))
    complete[-6] ^= 0xFF  # inside the CRC-32 of the trailer
    _assert_rejected(tmp_path / "events.hepmc3.gz", bytes(complete), schema)


def test_valid_gzip_of_a_cut_listing_raises(tmp_path, schema):
    """What `gzip -c` makes of a generator's output when the generator died: the gzip layer is perfectly valid."""
    listing = _complete_listing(tmp_path)
    cut_before_the_last_line = listing[: listing.rfind(END_OF_LISTING)]
    _assert_rejected(tmp_path / "events.hepmc3.gz", gzip.compress(cut_before_the_last_line), schema)


def test_plain_file_without_the_end_of_listing_line_raises(tmp_path, schema):
    listing = _complete_listing(tmp_path)
    _assert_rejected(tmp_path / "events.hepmc3", listing[: listing.rfind(END_OF_LISTING)], schema)
