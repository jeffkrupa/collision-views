"""`colviews validate`: check a sample's output directory (docs/specs/T8-event-view.md).

The manifest must be complete, every file it references must exist with the row count the manifest implies, every
Parquet file must carry its provenance (docs/DESIGN.md), and the event view must hold physically plausible values in
the canonical GeV and mm, which is what catches a unit error. NaN is a legal value (docs/DECISIONS.md, D14) and is
skipped.
"""

from collections import Counter
from pathlib import Path

import awkward as ak
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from colviews.samples import SampleConfig
from colviews.views.events import EventViewConfig, load_event_view_config
from colviews.writers.parquet import read_file_metadata

_UNCOMMITTED_KEY = "colviews.generation_uncommitted"  # the only provenance value that may be empty: a clean tree
_MANIFEST_PROVENANCE_KEYS = (
    "colviews.production",
    "colviews.generation_commit",
    _UNCOMMITTED_KEY,
    "colviews.sample",
    "colviews.version",
)
_PER_SEED_PROVENANCE_KEYS = (*_MANIFEST_PROVENANCE_KEYS, "colviews.seed", "colviews.input_file")

_MAX_VERTEX_COORDINATE_MM = 300.0  # |x|, |y| and |z| of a reconstructed vertex: the beam spot's few cm, and then some
_VERTEX_COORDINATES = ("x", "y", "z")

# Plausible ranges of the canonical event-level fields common to the reco sources (docs/DESIGN.md). A value in the wrong
# unit leaves them: an energy density in MeV, a length 10 times too large.
_EVENT_FIELD_RANGES: dict[str, tuple[float, float]] = {
    "rho": (0.0, 100.0),  # GeV
    "mu": (0.0, 200.0),  # pile-up interactions
    "n_vertices": (0.0, 200.0),
    **{f"reco_vertex_{axis}": (-_MAX_VERTEX_COORDINATE_MM, _MAX_VERTEX_COORDINATE_MM) for axis in _VERTEX_COORDINATES},
}

# A vertex position left in cm is 10 times too small, so it stays inside the range above. The length of the luminous
# region shows it instead: the standard deviation of reco_vertex_z over the test seed is 37.9 mm (ATLAS) and 33.2 mm
# (CMS), and would be 3 to 4 in cm.
_VERTEX_Z_SPREAD_RANGE_MM = (10.0, 100.0)
_MIN_EVENTS_FOR_VERTEX_Z_SPREAD = 20  # fewer events do not measure a spread well enough to fail a file on


def _row_count_problems(path: Path, expected_rows: int) -> list[str]:
    """A problem naming `path` unless it exists, is a readable Parquet file, and has `expected_rows` rows."""
    if not path.exists():
        return [f"{path}: file is missing"]
    try:
        n_rows = pq.ParquetFile(path).metadata.num_rows
    except (OSError, pa.ArrowException) as error:
        return [f"{path}: not a readable Parquet file ({error})"]
    if n_rows != expected_rows:
        return [f"{path}: holds {n_rows} rows, the manifest implies {expected_rows}"]
    return []


def _provenance_problems(path: Path) -> list[str]:
    """A problem naming `path` and each provenance key that is absent or, other than the uncommitted changes, empty.

    The manifest spans seeds, so it has no colviews.seed or colviews.input_file (docs/DESIGN.md).
    """
    try:
        metadata = read_file_metadata(path)
    except (OSError, pa.ArrowException) as error:
        return [f"{path}: not a readable Parquet file ({error})"]
    required = _MANIFEST_PROVENANCE_KEYS if path.name == "manifest.parquet" else _PER_SEED_PROVENANCE_KEYS
    problems = [f"{path}: provenance key {key!r} is missing" for key in required if key not in metadata]
    problems += [
        f"{path}: provenance key {key!r} is empty"
        for key in required
        if key != _UNCOMMITTED_KEY and key in metadata and not metadata[key]
    ]
    return problems


def _outside_range_problem(path: Path, name: str, values: ak.Array, low: float, high: float) -> list[str]:
    """A problem naming the column if any value lies outside [low, high]; NaN values are skipped."""
    flat = ak.to_numpy(ak.flatten(values, axis=None)).astype(np.float64)
    outside = flat[(flat < low) | (flat > high)]
    if outside.size == 0:
        return []
    return [f"{path}: {name} has {outside.size} values outside the plausible range [{low}, {high}], e.g. {outside[0]}"]


def _vertex_z_spread_problem(path: Path, name: str, z: ak.Array) -> list[str]:
    """A problem naming the column if the standard deviation [mm] of its finite values, one per event of the seed, is
    outside _VERTEX_Z_SPREAD_RANGE_MM. Not checked with fewer than _MIN_EVENTS_FOR_VERTEX_Z_SPREAD finite values."""
    values = ak.to_numpy(z).astype(np.float64)
    finite = values[np.isfinite(values)]
    if finite.size < _MIN_EVENTS_FOR_VERTEX_Z_SPREAD:
        return []
    low, high = _VERTEX_Z_SPREAD_RANGE_MM
    spread = float(np.std(finite))
    if low <= spread <= high:
        return []
    return [f"{path}: {name} has standard deviation {spread:.3g} mm, outside [{low}, {high}] mm: wrong length unit?"]


def _event_view_range_problems(path: Path, view_config: EventViewConfig) -> list[str]:
    """Range problems of one event-view file (one seed): `rho`, `mu`, `n_vertices`, the reco vertex coordinates and the
    spread of reco_vertex_z of each reco source's event record, and the coordinates of every object list that has any
    (the reconstructed vertices). NaN is legal. A missing event field is a problem naming it."""
    view = ak.from_parquet(path)
    problems = []
    for source, collections in view_config.object_lists.items():
        event = view[source].event
        for field, (low, high) in _EVENT_FIELD_RANGES.items():
            if field not in ak.fields(event):
                problems.append(f"{path}: {source}.event has no field {field!r}")
                continue
            problems += _outside_range_problem(path, f"{source}.event.{field}", event[field], low, high)
        if "reco_vertex_z" in ak.fields(event):
            problems += _vertex_z_spread_problem(path, f"{source}.event.reco_vertex_z", event.reco_vertex_z)
        limit = _MAX_VERTEX_COORDINATE_MM
        for collection in collections:
            objects = view[source][collection]
            for coordinate in _VERTEX_COORDINATES:
                if coordinate in ak.fields(objects):
                    name = f"{source}.{collection}.{coordinate}"
                    problems += _outside_range_problem(path, name, objects[coordinate], -limit, limit)
    return problems


def validate_sample(sample_directory: Path, config: SampleConfig) -> list[str]:
    """Every problem found in the sample's output directory, each naming a file and what is wrong; empty when valid.

    Checks that manifest.parquet exists, has rows and every row is paired; every source file the manifest references
    exists, is readable and has one row per manifest row referencing it; views/events/seed<N>.parquet exists for each
    seed with paired rows and holds one row per paired row; every Parquet file under the directory has complete
    provenance (docs/DESIGN.md), and the event views have plausible values (see _event_view_range_problems).
    """
    manifest_path = sample_directory / "manifest.parquet"
    if not manifest_path.exists():
        return [f"{manifest_path}: file is missing (run `colviews pair`)"]
    try:
        rows = pq.read_table(manifest_path).to_pylist()
    except (OSError, pa.ArrowException) as error:
        return [f"{manifest_path}: not a readable Parquet file ({error})"]

    problems = [] if rows else [f"{manifest_path}: holds no rows"]
    unpaired = [(row["seed"], row["event_number"]) for row in rows if not row["paired"]]
    if unpaired:
        problems.append(f"{manifest_path}: {len(unpaired)} rows are not paired, e.g. keys {unpaired[:5]}")

    expected_rows = Counter(
        row[f"{source}_file"] for source in config.sources for row in rows if row[f"{source}_file"] is not None
    )
    for file, n_rows in expected_rows.items():
        problems += _row_count_problems(sample_directory / file, n_rows)

    view_config = load_event_view_config()
    rows_per_seed = Counter(row["seed"] for row in rows if row["paired"])
    for seed, n_rows in sorted(rows_per_seed.items()):
        view_path = sample_directory / "views" / "events" / f"seed{seed}.parquet"
        count_problems = _row_count_problems(view_path, n_rows)
        problems += count_problems
        if not count_problems:
            problems += _event_view_range_problems(view_path, view_config)

    for path in sorted(sample_directory.rglob("*.parquet")):
        problems += _provenance_problems(path)
    return problems
