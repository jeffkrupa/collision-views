"""Read HepMC3 generator records into the event array of docs/DESIGN.md.

pyhepmc parses the file. Columns come from each event's numpy view (`event.numpy`) and from its `GenEventData`, which
holds the particle-vertex graph that the numpy view lacks. Nothing is read through per-particle Python objects, which
would be far slower.
"""

import gzip
from collections.abc import Iterator
from fnmatch import fnmatch
from typing import Any, BinaryIO

import awkward as ak
import numpy as np
import pyhepmc

from colviews.schema import CollectionSpec, SourceSchema

_ENERGY_TO_GEV = {pyhepmc.Units.GEV: 1.0, pyhepmc.Units.MEV: 1e-3}
_LENGTH_TO_MM = {pyhepmc.Units.MM: 1.0, pyhepmc.Units.CM: 10.0}

_END_OF_LISTING = b"HepMC::Asciiv3-END_EVENT_LISTING"  # the last line of a complete HepMC3 file
_TAIL_LENGTH = len(_END_OF_LISTING) + 8  # enough for that line and the newlines after it

# HepMC keeps event attributes as text. They are typed by name, so that the type of a raw column never depends on how
# one event happened to print a number. Attributes not listed here are float64.
_INTEGER_ATTRIBUTES = ("cycles", "mpi", "signal_process_id")

# Attributes holding several numbers become nested records, with HepMC's member names, in the order of the text.
_STRUCTURED_ATTRIBUTES = {
    "GenCrossSection": (
        ("cross_section", float),
        ("cross_section_error", float),
        ("accepted_events", int),
        ("attempted_events", int),
    ),
    "GenPdfInfo": (
        ("parton_id1", int),
        ("parton_id2", int),
        ("x1", float),
        ("x2", float),
        ("scale", float),
        ("xf1", float),
        ("xf2", float),
        ("pdf_id1", int),
        ("pdf_id2", int),
    ),
}


class _TailKeepingStream:
    """The binary stream pyhepmc reads, keeping its last bytes in `tail`: pyhepmc reads it only through readinto1."""

    def __init__(self, stream: BinaryIO) -> None:
        self._stream = stream
        self.tail = b""

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)

    def readinto1(self, buffer: Any) -> int:
        n_read = self._stream.readinto1(buffer)
        self.tail = (self.tail + bytes(memoryview(buffer)[:n_read]))[-_TAIL_LENGTH:]
        return n_read


def _ended_cleanly(stream: _TailKeepingStream) -> bool:
    """True if the whole input was read, it ends with the end-of-listing line, and a gzip stream is intact.

    pyhepmc's C++ layer swallows read errors, so otherwise a damaged input just yields fewer events. The tail catches a
    cut listing, even inside a valid gzip file. The extra read catches what the tail cannot: a gzip stream that lost its
    trailer or fails its checksum raises EOFError again here, though the text may have arrived complete.
    """
    try:
        return not stream.read(1) and stream.tail.rstrip().endswith(_END_OF_LISTING)
    except EOFError:
        return False


def _check_units(event: pyhepmc.GenEvent, schema: SourceSchema, path: str) -> None:
    """Raise ValueError if the event's momentum or length unit differs from the schema's."""
    file_scales = (_ENERGY_TO_GEV[event.momentum_unit], _LENGTH_TO_MM[event.length_unit])
    if file_scales != (schema.energy_to_gev, schema.length_to_mm):
        raise ValueError(
            f"{path}: event {event.event_number} is in {event.momentum_unit.name} and {event.length_unit.name}, "
            f"which differs from schema {schema.source!r}"
        )


def _parse_attribute(name: str, text: str) -> int | float | dict[str, int | float]:
    """Convert the text of one event attribute to its number, or to a record of numbers."""
    if name in _STRUCTURED_ATTRIBUTES:
        members = _STRUCTURED_ATTRIBUTES[name]
        return {member: convert(token) for (member, convert), token in zip(members, text.split(), strict=True)}
    return int(text) if name in _INTEGER_ATTRIBUTES else float(text)


def _event_attributes(data: pyhepmc.GenEventData, schema: SourceSchema, path: str) -> dict[str, Any]:
    """Return the event-level attributes as numbers under their HepMC names, without those the schema ignores.

    Particle and vertex attributes are not stored, so each of them must match an ignore rule. Raises ValueError naming a
    particle or vertex attribute that no rule matches, or an event attribute that is neither numeric nor ignored.
    """
    names = data.attribute_name
    ignored = {name for name in set(names) if any(fnmatch(name, rule.pattern) for rule in schema.ignore)}
    attributes = {}
    for owner_id, name, text in zip(data.attribute_id, names, data.attribute_string):
        if name in ignored:
            continue
        if owner_id != 0:  # 0 is the event itself, a positive id a particle, a negative id a vertex
            raise ValueError(
                f"{path}: attribute {name!r} of HepMC object {owner_id} is not stored; list it under `ignore` in the "
                "schema"
            )
        try:
            attributes[name] = _parse_attribute(name, text)
        except ValueError as error:
            raise ValueError(
                f"{path}: event attribute {name!r} = {text!r} is not numeric; list it under `ignore` in the schema"
            ) from error
    return attributes


def _vertex_indices(
    links1: np.ndarray, links2: np.ndarray, vertex_ids: np.ndarray, n_particles: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return (production_vertex_index, end_vertex_index) of each particle: positions in the vertex list, -1 for none.

    Each link pairs a particle id (1-based, positive) with a vertex id (negative): (particle, vertex) when the particle
    enters the vertex and (vertex, particle) when it leaves it. Vertex ids are not positions in the event's vertex list,
    so they are translated through `vertex_ids`, the id of each listed vertex. Beam particles come from HepMC's implicit
    root vertex (id 0), which is not listed and has no link.
    """
    position_of_vertex = np.empty(len(vertex_ids), dtype=np.int32)
    position_of_vertex[-vertex_ids - 1] = np.arange(len(vertex_ids), dtype=np.int32)

    production_vertex = np.full(n_particles, -1, dtype=np.int32)
    end_vertex = np.full(n_particles, -1, dtype=np.int32)
    enters_vertex = links1 > 0
    end_vertex[links1[enters_vertex] - 1] = position_of_vertex[-links2[enters_vertex] - 1]
    production_vertex[links2[~enters_vertex] - 1] = position_of_vertex[-links1[~enters_vertex] - 1]
    return production_vertex, end_vertex


def _particle_columns(event: pyhepmc.GenEvent, data: pyhepmc.GenEventData) -> dict[str, np.ndarray]:
    """Return every particle column of one event, keyed by the `branch` names of schemas/hepmc3.yaml."""
    particles = event.numpy.particles
    px, py, pz = particles.px, particles.py, particles.pz
    pt = np.hypot(px, py)
    with np.errstate(divide="ignore"):  # pT 0 (beam and collinear incoming partons) gives eta = +-inf, which is kept
        eta = np.arcsinh(pz / pt)
    production_vertex, end_vertex = _vertex_indices(data.links1, data.links2, event.numpy.vertices.id, len(px))
    return {
        "id": particles.id,
        "pid": particles.pid,
        "status": particles.status,
        "px": px,
        "py": py,
        "pz": pz,
        "e": particles.e,
        "generated_mass": particles.generated_mass,
        "is_generated_mass_set": particles.is_generated_mass_set,
        "momentum.pt": pt,
        "momentum.eta": eta,
        "momentum.phi": np.arctan2(py, px),
        "production_vertex": production_vertex,
        "end_vertex": end_vertex,
    }


def _vertex_columns(event: pyhepmc.GenEvent) -> dict[str, np.ndarray]:
    """Return every vertex column of one event, keyed by the `branch` names of schemas/hepmc3.yaml."""
    vertices = event.numpy.vertices
    return {name: getattr(vertices, name) for name in ("id", "status", "x", "y", "z", "t", "has_set_position")}


def _canonical_and_raw(
    columns: dict[str, np.ndarray], spec: CollectionSpec, schema: SourceSchema
) -> dict[str, np.ndarray | dict[str, np.ndarray]]:
    """Return the canonical columns of `spec` (canonical units, floats as float32); the rest, as read, under "raw"."""
    selected: dict[str, Any] = {}
    for field in spec.fields:
        column = columns[field.branch]
        if column.dtype.kind == "f":
            column = (column * schema.scale(field.unit)).astype(np.float32)
        selected[field.name] = column
    mapped = {field.branch for field in spec.fields}
    selected["raw"] = {name: column for name, column in columns.items() if name not in mapped}
    return selected


def _flat_records(per_event: list[dict[str, Any]]) -> ak.Array:
    """Concatenate the columns of all events into one flat record array; a dict of columns becomes a nested record."""
    return ak.zip(
        {
            name: _flat_records([columns[name] for columns in per_event])
            if isinstance(first, dict)
            else np.concatenate([columns[name] for columns in per_event])
            for name, first in per_event[0].items()
        },
        depth_limit=1,
    )


def _jagged_records(per_event: list[dict[str, Any]]) -> ak.Array:
    """Return a var * record array, given for each event a dict of its columns of equal length."""
    counts = [len(next(iter(columns.values()))) for columns in per_event]
    return ak.unflatten(_flat_records(per_event), counts)


def _build_chunk(rows: list[dict[str, Any]]) -> ak.Array:
    """Assemble one chunk of the event array from the per-event dictionaries of `read_events`."""
    return ak.zip(
        {
            "event_number": np.array([row["event_number"] for row in rows], dtype=np.int64),
            "entry": np.array([row["entry"] for row in rows], dtype=np.int64),
            "event": ak.zip(
                {
                    "weight": np.array([row["weight"] for row in rows], dtype=np.float32),
                    "raw": ak.Array([row["raw"] for row in rows]),
                },
                depth_limit=1,
            ),
            "particle": _jagged_records([row["particle"] for row in rows]),
            "vertex": _jagged_records([row["vertex"] for row in rows]),
        },
        depth_limit=1,
    )


def read_events(path: str, schema: SourceSchema, step_size: int) -> Iterator[ak.Array]:
    """Yield chunks of at most step_size events, in file order, with the fields of docs/DESIGN.md.

    Momenta and masses in GeV, vertex positions in mm (the time component too, as c*t). production_vertex_index and
    end_vertex_index count positions in this event's `vertex` collection; -1 when the particle has none. `particle` is
    in HepMC id order (particle.raw.id is the position plus 1). `vertex` is in the order of pyhepmc's `event.vertices`,
    which is not HepMC id order; vertex.raw.id holds the HepMC id. `entry` is the 0-based position of the event in the
    file.

    `path` may be gzip-compressed. Raises ValueError if an event's momentum or length unit differs from the schema, if
    an event attribute is neither numeric nor ignored by the schema, if a particle or vertex attribute matches no
    ignore rule, since those are not stored, or, after the last complete chunk, if the input did not end cleanly
    (see _ended_cleanly), since a truncated file would otherwise pass for a shorter one.
    """
    collections = {collection.name: collection for collection in schema.collections}
    rows: list[dict[str, Any]] = []
    with gzip.open(path, "rb") if path.endswith(".gz") else open(path, "rb") as file:
        stream = _TailKeepingStream(file)
        with pyhepmc.open(stream, format="hepmc3") as hepmc_file:
            for entry, event in enumerate(hepmc_file):
                _check_units(event, schema, path)
                data = pyhepmc.GenEventData()  # write_data appends, so each event needs a fresh one
                event.write_data(data)
                rows.append(
                    {
                        "event_number": event.event_number,
                        "entry": entry,
                        "weight": data.weights[0],
                        "raw": _event_attributes(data, schema, path),
                        "particle": _canonical_and_raw(_particle_columns(event, data), collections["particle"], schema),
                        "vertex": _canonical_and_raw(_vertex_columns(event), collections["vertex"], schema),
                    }
                )
                if len(rows) == step_size:
                    yield _build_chunk(rows)
                    rows = []
            if not _ended_cleanly(stream):
                raise ValueError(f"{path}: truncated or corrupt input, not ending in {_END_OF_LISTING.decode()}")
    if rows:
        yield _build_chunk(rows)
