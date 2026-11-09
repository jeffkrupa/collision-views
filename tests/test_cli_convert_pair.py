"""`colviews convert` and `colviews pair` on the test seed."""

import shutil
from pathlib import Path

import awkward as ak
import numpy as np
import pyarrow.parquet as pq
import pytest

from colviews import __version__
from colviews.cli import main
from colviews.samples import load_sample
from colviews.schema import load_schema
from colviews.sources import READERS, absent_in_file
from colviews.writers.parquet import read_file_metadata

SAMPLE_NAME = "prod100k_v1_ttbar_13TeV"
SEED = 1001341
PROVENANCE_COMMIT = "5823182a99ef6e00de611e7da8273e0ab038fc5a"  # from the test seed's PROVENANCE file
SOURCES = ("hepmc3", "atlas_physlite", "cms_nano")
SMALL_STEP = 3  # with 3 events, some chunks hold no object at all of a collection: see the premise test below

EMPTY_IN_A_WHOLE_SMALL_CHUNK = {"atlas_physlite": "electron", "cms_nano": "fsr_photon"}


def _output_file(out: Path, source: str) -> Path:
    return out / SAMPLE_NAME / source / f"seed{SEED}.parquet"


def _convert(testdata: Path, out: Path, *options: str) -> int:
    return main(["convert", SAMPLE_NAME, "--input-base", str(testdata.parent), "--out", str(out), *options])


@pytest.fixture(scope="module")
def reader_events(testdata: Path) -> dict[str, ak.Array]:
    """Each reader's output for the whole seed: the arrays the Parquet files must hold."""
    config = load_sample(SAMPLE_NAME)
    return {
        source: ak.concatenate(list(READERS[source](str(testdata / input_file), load_schema(source), 1000)))
        for source, input_file in config.sources.items()
    }


@pytest.fixture(scope="module")
def converted(testdata: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The output directory of `convert` with a large step size, every event in one chunk."""
    out = tmp_path_factory.mktemp("large_step")
    assert _convert(testdata, out, "--step-size", "1000") == 0
    return out


@pytest.fixture(scope="module")
def converted_in_small_steps(testdata: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("small_step")
    assert _convert(testdata, out, "--step-size", str(SMALL_STEP)) == 0
    return out


@pytest.fixture(scope="module")
def written(converted: Path) -> dict[str, ak.Array]:
    """Each source's output of the large-step conversion, read back."""
    return {source: ak.from_parquet(_output_file(converted, source)) for source in SOURCES}


@pytest.fixture(scope="module")
def written_in_small_steps(converted_in_small_steps: Path) -> dict[str, ak.Array]:
    """Each source's output of the small-step conversion, read back."""
    return {source: ak.from_parquet(_output_file(converted_in_small_steps, source)) for source in SOURCES}


@pytest.fixture(scope="module")
def manifest(converted: Path) -> list[dict]:
    """The manifest rows after `pair`, which must succeed on the test seed."""
    assert main(["pair", SAMPLE_NAME, "--out", str(converted)]) == 0
    return pq.read_table(converted / SAMPLE_NAME / "manifest.parquet").to_pylist()


def _assert_holds_the_reader_events(written: ak.Array, expected: ak.Array) -> None:
    """Value and type equal to the reader's output, with NaN equal to NaN."""
    without_seed = ak.without_field(written, "seed")
    assert ak.array_equal(without_seed, expected, equal_nan=True)
    assert str(without_seed.type) == str(expected.type)


def test_one_file_per_source(converted):
    found = sorted(path.relative_to(converted).as_posix() for path in converted.glob(f"{SAMPLE_NAME}/*/*.parquet"))
    assert found == sorted(f"{SAMPLE_NAME}/{source}/seed{SEED}.parquet" for source in SOURCES)


@pytest.mark.parametrize("source", SOURCES)
def test_output_equals_the_reader_output(written, reader_events, source):
    _assert_holds_the_reader_events(written[source], reader_events[source])
    assert written[source].seed.tolist() == [SEED] * 100
    assert written[source].seed.type.content.primitive == "int64"
    assert written[source].entry.tolist() == list(range(100))


@pytest.mark.parametrize("source", SOURCES)
def test_small_step_output_equals_the_reader_output(
    converted_in_small_steps, written_in_small_steps, reader_events, source
):
    assert pq.ParquetFile(_output_file(converted_in_small_steps, source)).num_row_groups == 34  # ceil(100 / 3)
    _assert_holds_the_reader_events(written_in_small_steps[source], reader_events[source])


@pytest.mark.parametrize(("source", "collection"), EMPTY_IN_A_WHOLE_SMALL_CHUNK.items())
def test_small_step_premise_some_chunk_has_every_list_empty(written_in_small_steps, source, collection):
    """Otherwise the small-step test above would not exercise chunks in which a list is empty everywhere."""
    objects_per_event = ak.to_numpy(ak.num(written_in_small_steps[source][collection]))
    objects_per_row_group = np.add.reduceat(objects_per_event, np.arange(0, 100, SMALL_STEP))
    assert np.any(objects_per_row_group == 0)


def test_hepmc_keeps_the_infinite_eta_and_nested_raw_records(written):
    hepmc = written["hepmc3"]
    assert np.sum(np.isinf(ak.to_numpy(ak.flatten(hepmc.particle.eta)))) > 0  # the beam particles
    assert ak.all(hepmc.event.raw.GenPdfInfo.x1 > 0)


def test_cms_keeps_nan_and_jagged_link_columns(written):
    cms = written["cms_nano"]
    assert np.sum(np.isnan(ak.to_numpy(ak.flatten(cms.pf_candidate.d0)))) > 0  # no track details (D14)
    assert str(cms.jet.constituent_index.type) == "100 * var * var * int32"
    assert ak.sum(ak.num(cms.jet.constituent_index, axis=2)) > 0


def test_atlas_keeps_link_columns_with_their_unresolved_value(written):
    atlas = written["atlas_physlite"]
    assert str(atlas.jet.constituent_target.type) == "100 * var * var * int8"
    assert str(atlas.track.truth_particle_index.type) == "100 * var * int32"
    assert ak.any(atlas.track.truth_particle_index == -1)


@pytest.mark.parametrize("source", SOURCES)
def test_on_the_test_seed_no_collection_is_absent(converted, testdata, source):
    """A misspelt container in a schema now reads as an absent collection: this test is what catches it."""
    config = load_sample(SAMPLE_NAME)
    assert absent_in_file(source, str(testdata / config.sources[source]), load_schema(source)) == []
    assert read_file_metadata(_output_file(converted, source))["colviews.absent_collections"] == ""


@pytest.mark.parametrize("source", SOURCES)
def test_provenance_metadata(converted, source):
    config = load_sample(SAMPLE_NAME)
    assert read_file_metadata(_output_file(converted, source)) == {
        "colviews.production": "prod100k_v1",
        "colviews.generation_commit": PROVENANCE_COMMIT,
        "colviews.generation_uncommitted": "",  # the test seed came from a clean tree
        "colviews.sample": "ttbar_13TeV",
        "colviews.seed": str(SEED),
        "colviews.version": __version__,
        "colviews.input_file": config.sources[source],
        "colviews.absent_collections": "",
    }


def test_manifest_provenance_metadata(converted, manifest):
    assert read_file_metadata(converted / SAMPLE_NAME / "manifest.parquet") == {
        "colviews.production": "prod100k_v1",
        "colviews.generation_commit": PROVENANCE_COMMIT,
        "colviews.generation_uncommitted": "",
        "colviews.sample": "ttbar_13TeV",
        "colviews.version": __version__,
    }


def test_seed_from_a_dirty_tree_is_recorded_on_every_file_and_on_the_manifest(testdata, tmp_path):
    """The real inputs, with a PROVENANCE file as multidetector-dataset's make_tarball.sh writes it for a dirty tree."""
    seed_directory = tmp_path / "input" / f"seed{SEED}"
    seed_directory.mkdir(parents=True)
    for name in ("gen", "atlas", "cms"):
        (seed_directory / name).symlink_to(testdata / name)
    (seed_directory / "PROVENANCE").write_text(
        f"commit: {PROVENANCE_COMMIT}\ndate: 2026-11-05T21:31:12Z\nuncommitted:\n M scripts/run.py\n?? notes.txt\n"
    )
    out = tmp_path / "out"

    assert main(["convert", SAMPLE_NAME, "--input-base", str(seed_directory.parent), "--out", str(out)]) == 0
    assert main(["pair", SAMPLE_NAME, "--out", str(out)]) == 0

    for source in SOURCES:
        metadata = read_file_metadata(_output_file(out, source))
        assert metadata["colviews.generation_uncommitted"] == " M scripts/run.py\n?? notes.txt"
    assert read_file_metadata(out / SAMPLE_NAME / "manifest.parquet")["colviews.generation_uncommitted"] == str(SEED)


def test_two_runs_give_byte_identical_files(testdata, converted, tmp_path):
    assert _convert(testdata, tmp_path, "--step-size", "1000", "--seeds", str(SEED)) == 0
    for source in SOURCES:
        assert _output_file(tmp_path, source).read_bytes() == _output_file(converted, source).read_bytes()


def test_rerun_skips_existing_files_and_says_so(testdata, converted, capsys):
    before = {source: _output_file(converted, source).stat().st_mtime_ns for source in SOURCES}
    capsys.readouterr()

    assert _convert(testdata, converted, "--step-size", "1000") == 0

    stderr = capsys.readouterr().err
    for source in SOURCES:
        assert f"skipped {_output_file(converted, source)}: already exists" in stderr
        assert _output_file(converted, source).stat().st_mtime_ns == before[source]


def test_interrupted_conversion_resumes_only_the_missing_file(testdata, converted, tmp_path, capsys):
    shutil.copytree(converted, tmp_path / "out")
    out = tmp_path / "out"
    _output_file(out, "cms_nano").unlink()
    capsys.readouterr()

    assert _convert(testdata, out, "--step-size", "1000") == 0

    stderr = capsys.readouterr().err
    assert f"wrote {_output_file(out, 'cms_nano')}: 100 events" in stderr
    assert f"skipped {_output_file(out, 'hepmc3')}" in stderr
    assert _output_file(out, "cms_nano").read_bytes() == _output_file(converted, "cms_nano").read_bytes()


def _convert_record(out: Path, seed: int) -> Path:
    return out / SAMPLE_NAME / "failed" / "convert" / f"seed{seed}.txt"


def test_a_seed_without_a_directory_is_left_out_and_recorded(testdata, tmp_path, capsys):
    capsys.readouterr()
    assert _convert(testdata, tmp_path, "--seeds", "999") == 1
    first_line = _convert_record(tmp_path, 999).read_text().splitlines()[0]
    assert first_line == f"ValueError: {testdata.parent}/seed999/PROVENANCE: provenance file is absent"
    assert f"seed 999: convert failed, left out: {first_line}" in capsys.readouterr().err
    assert list(tmp_path.glob(f"{SAMPLE_NAME}/*/seed999.parquet")) == []


def test_truncated_hepmc_input_fails_and_leaves_no_output_for_a_rerun_to_skip(testdata, tmp_path):
    seed_directory = tmp_path / "input" / f"seed{SEED}"
    (seed_directory / "gen").mkdir(parents=True)
    shutil.copy(testdata / "PROVENANCE", seed_directory)
    complete = (testdata / "gen" / "events.hepmc3.gz").read_bytes()
    (seed_directory / "gen" / "events.hepmc3.gz").write_bytes(complete[: len(complete) // 2])
    out = tmp_path / "out"

    arguments = ["convert", SAMPLE_NAME, "--input-base", str(seed_directory.parent), "--out", str(out)]
    # complete chunks have been written before the end is reached
    assert main([*arguments, "--step-size", "10"]) == 1

    assert "truncated or corrupt" in _convert_record(out, SEED).read_text().splitlines()[0]
    assert list((out / SAMPLE_NAME / "hepmc3").iterdir()) == []


def test_input_base_without_seeds_exits_non_zero(tmp_path, capsys):
    assert main(["convert", SAMPLE_NAME, "--input-base", str(tmp_path), "--out", str(tmp_path / "out")]) != 0
    assert "no seed directory" in capsys.readouterr().err


def test_pair_pairs_all_100_events(manifest):
    """HepMC event_number = ATLAS eventNumber = CMS event, for all 100 events of the test seed."""
    assert len(manifest) == 100
    assert all(row["paired"] for row in manifest)
    assert [row["event_number"] for row in manifest] == sorted(row["event_number"] for row in manifest)
    assert {row["seed"] for row in manifest} == {SEED}


def test_pair_exit_status_and_counts(converted, capsys):
    capsys.readouterr()
    assert main(["pair", SAMPLE_NAME, "--out", str(converted)]) == 0
    stderr = capsys.readouterr().err
    assert "100 of 100 events paired" in stderr
    for source in SOURCES:
        assert f"{source}: 100 events, 0 keys missing, 0 duplicated" in stderr


@pytest.mark.parametrize("source", SOURCES)
def test_manifest_entries_point_at_the_right_events(manifest, reader_events, source):
    """Each manifest row's entry holds, in that source's own file order, the event with the row's key."""
    entries = [row[f"{source}_entry"] for row in manifest]
    assert sorted(entries) == list(range(100))
    assert all(row[f"{source}_file"] == f"{source}/seed{SEED}.parquet" for row in manifest)
    assert reader_events[source].event_number[entries].tolist() == [row["event_number"] for row in manifest]


def test_file_order_differs_between_atlas_and_cms(manifest):
    atlas_entries = [row["atlas_physlite_entry"] for row in manifest]
    cms_entries = [row["cms_nano_entry"] for row in manifest]
    assert atlas_entries != cms_entries
