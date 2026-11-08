"""`validate_sample` on a good output, and for each kind of problem it must find."""

import shutil
from pathlib import Path

import awkward as ak
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from colviews.samples import load_sample
from colviews.validate import validate_sample
from colviews.writers.parquet import read_file_metadata, write_chunks

SAMPLE_NAME = "prod100k_v1_ttbar_13TeV"
SEED = 1001341


@pytest.fixture
def sample_directory(sample_output: Path, tmp_path: Path) -> Path:
    """A private copy of the good output, which each test damages in its own way."""
    return shutil.copytree(sample_output / SAMPLE_NAME, tmp_path / SAMPLE_NAME)


def _validate(sample_directory: Path) -> list[str]:
    return validate_sample(sample_directory, load_sample(SAMPLE_NAME))


def _view_path(sample_directory: Path) -> Path:
    return sample_directory / "views" / "events" / f"seed{SEED}.parquet"


def _rewrite_view(sample_directory: Path, field: list[str], change) -> None:
    """Replace one field of the event view, keeping the provenance metadata."""
    path = _view_path(sample_directory)
    metadata = read_file_metadata(path)
    view = ak.from_parquet(path)
    write_chunks([ak.with_field(view, change(view[tuple(field)]), field)], path, metadata)


def test_good_output_has_no_problems(sample_output):
    assert validate_sample(sample_output / SAMPLE_NAME, load_sample(SAMPLE_NAME)) == []


def test_missing_manifest(sample_directory):
    (sample_directory / "manifest.parquet").unlink()
    problems = _validate(sample_directory)
    assert len(problems) == 1
    assert "manifest.parquet" in problems[0] and "missing" in problems[0]


def test_manifest_without_rows(sample_directory):
    path = sample_directory / "manifest.parquet"
    pq.write_table(pq.read_table(path).slice(0, 0), path, compression="zstd")
    assert any("manifest.parquet" in problem and "holds no rows" in problem for problem in _validate(sample_directory))


def test_unpaired_row(sample_directory):
    path = sample_directory / "manifest.parquet"
    manifest = pq.read_table(path)
    paired = manifest.column("paired").to_pylist()
    paired[3] = False
    manifest = manifest.set_column(manifest.schema.get_field_index("paired"), "paired", pa.array(paired, pa.bool_()))
    pq.write_table(manifest, path, compression="zstd")
    problems = _validate(sample_directory)
    assert any("not paired" in problem and "(1001341, 4)" in problem for problem in problems)


@pytest.mark.parametrize("relative_file", [f"cms_nano/seed{SEED}.parquet", f"views/events/seed{SEED}.parquet"])
def test_missing_file(sample_directory, relative_file):
    (sample_directory / relative_file).unlink()
    problems = _validate(sample_directory)
    assert any(relative_file in problem and "missing" in problem for problem in problems)


def test_source_file_with_a_wrong_row_count(sample_directory):
    path = sample_directory / "atlas_physlite" / f"seed{SEED}.parquet"
    table = pq.read_table(path)
    pq.write_table(table.slice(1), path, compression="zstd")
    problems = _validate(sample_directory)
    assert any("atlas_physlite" in problem and "99 rows" in problem and "100" in problem for problem in problems)


def test_unreadable_file(sample_directory):
    path = sample_directory / "hepmc3" / f"seed{SEED}.parquet"
    path.write_bytes(b"this is not a parquet file")
    problems = _validate(sample_directory)
    assert any("hepmc3" in problem and "not a readable Parquet file" in problem for problem in problems)


@pytest.mark.parametrize(
    "file_name",
    ["manifest.parquet", f"atlas_physlite/seed{SEED}.parquet", f"views/events/seed{SEED}.parquet"],
)
def test_missing_provenance(sample_directory, file_name):
    path = sample_directory / file_name
    table = pq.read_table(path)
    metadata = {key: value for key, value in table.schema.metadata.items() if key != b"colviews.production"}
    pq.write_table(table.replace_schema_metadata(metadata), path, compression="zstd")
    problems = _validate(sample_directory)
    assert any(file_name in problem and "colviews.production" in problem for problem in problems)


def test_per_seed_file_needs_seed_but_the_manifest_does_not(sample_directory):
    """DESIGN: colviews.seed only on per-seed files, so the good output has it on those and not on the manifest."""
    assert "colviews.seed" not in read_file_metadata(sample_directory / "manifest.parquet")
    assert read_file_metadata(_view_path(sample_directory))["colviews.seed"] == str(SEED)
    path = sample_directory / "cms_nano" / f"seed{SEED}.parquet"
    table = pq.read_table(path)
    metadata = {key: value for key, value in table.schema.metadata.items() if key != b"colviews.seed"}
    pq.write_table(table.replace_schema_metadata(metadata), path, compression="zstd")
    assert any("cms_nano" in problem and "colviews.seed" in problem for problem in _validate(sample_directory))


def test_empty_provenance_commit(sample_directory):
    path = sample_directory / f"views/events/seed{SEED}.parquet"
    table = pq.read_table(path)
    metadata = {**table.schema.metadata, b"colviews.generation_commit": b""}
    pq.write_table(table.replace_schema_metadata(metadata), path, compression="zstd")
    problems = _validate(sample_directory)
    assert any("colviews.generation_commit" in problem and "empty" in problem for problem in problems)


def test_empty_uncommitted_changes_are_valid(sample_output):
    """A clean generation tree has an empty colviews.generation_uncommitted: not a problem (the good output has it)."""
    metadata = read_file_metadata(sample_output / SAMPLE_NAME / "manifest.parquet")
    assert metadata["colviews.generation_uncommitted"] == ""
    assert validate_sample(sample_output / SAMPLE_NAME, load_sample(SAMPLE_NAME)) == []


@pytest.mark.parametrize(
    "field",
    [
        ["atlas_physlite", "event", "reco_vertex_z"],  # the event-level reconstructed vertex
        ["cms_nano", "event", "reco_vertex_z"],
        ["atlas_physlite", "vertex", "z"],  # the vertex collection, which holds the NaN dummy vertex of every event
        ["cms_nano", "other_pv", "z"],
    ],
)
def test_vertex_z_ten_times_too_large_is_outside_the_range(sample_directory, field):
    _rewrite_view(sample_directory, field, lambda z: z * 10.0)
    problems = _validate(sample_directory)
    name = ".".join(field)
    assert any(name in problem and "outside the plausible range" in problem for problem in problems), problems


@pytest.mark.parametrize("source", ["atlas_physlite", "cms_nano"])
@pytest.mark.parametrize("factor", [10.0, 0.1])
def test_reco_vertex_z_in_wrong_units_has_the_wrong_spread(sample_directory, source, factor):
    """A factor 0.1 is a vertex left in cm: it stays inside +-300 mm, so only the spread can show it."""
    field = [source, "event", "reco_vertex_z"]
    _rewrite_view(sample_directory, field, lambda z: z * factor)
    problems = _validate(sample_directory)
    assert any(".".join(field) in problem and "standard deviation" in problem for problem in problems), problems
    if factor < 1:
        assert len(problems) == 1, problems


def test_too_few_finite_vertices_to_measure_a_spread_are_not_a_problem(sample_directory):
    field = ["cms_nano", "event", "reco_vertex_z"]
    _rewrite_view(sample_directory, field, lambda z: ak.where(ak.local_index(z) < 90, np.nan, z / 10.0))
    assert _validate(sample_directory) == []


@pytest.mark.parametrize("coordinate", ["x", "y", "z"])
def test_missing_reco_vertex_field_is_named(sample_directory, coordinate):
    path = _view_path(sample_directory)
    metadata = read_file_metadata(path)
    field = ["atlas_physlite", "event", f"reco_vertex_{coordinate}"]
    write_chunks([ak.without_field(ak.from_parquet(path), field)], path, metadata)
    problems = _validate(sample_directory)
    expected = f"atlas_physlite.event has no field 'reco_vertex_{coordinate}'"
    assert any(expected in problem for problem in problems), problems


@pytest.mark.parametrize(
    "field",
    [["atlas_physlite", "event", "rho"], ["cms_nano", "event", "rho"]],
)
def test_rho_in_mev_is_found(sample_directory, field):
    _rewrite_view(sample_directory, field, lambda rho: rho * 1000.0)
    problems = _validate(sample_directory)
    assert any(".".join(field) in problem for problem in problems), problems


def test_nan_in_a_reconstructed_vertex_is_legal(sample_directory):
    """An event without a primary vertex has NaN reco_vertex_* (docs/DECISIONS.md, D14)."""
    field = ["atlas_physlite", "event", "reco_vertex_z"]
    _rewrite_view(sample_directory, field, lambda z: ak.where(ak.local_index(z) == 3, np.nan, z))
    assert _validate(sample_directory) == []
