"""A seed that fails is left out and listed, and the others carry on (docs/specs/T16-failed-seeds.md)."""

import errno
import shutil
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import h5py
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import colviews.cli as cli
import colviews.failures as failures
import colviews.writers.h5 as h5_writer
from colviews.cli import main
from colviews.failures import EXIT_SEEDS_FAILED, STAGES, attempt_seed, failed_seeds, record_path
from colviews.samples import load_sample
from colviews.validate import summarise_sample, validate_sample
from colviews.writers.h5 import JetExportConfig, MemberListExport, MissingFeatureError, load_jet_export_config

SAMPLE_NAME = "prod100k_v1_ttbar_13TeV"
GOOD_SEED = 1001341  # the staged test seed
BAD_SEED = 1000000  # the same files under a smaller number, so that the seed which fails comes first in the order
SIDES = ("truth", "atlas_physlite", "cms_nano")
INPUT_ENTRIES = ("atlas", "cms", "gen", "PROVENANCE")

# What each stage writes for one seed, relative to the sample directory.
STAGE_OUTPUTS = {
    "convert": ["hepmc3/seed{seed}.parquet", "atlas_physlite/seed{seed}.parquet", "cms_nano/seed{seed}.parquet"],
    "build_truth": ["truth/seed{seed}.parquet"],
    "build_events": ["views/events/seed{seed}.parquet"],
    "build_jets": [f"views/jets/{side}/seed{{seed}}.parquet" for side in SIDES],
    "export_jets": ["export/jets/seed{seed}.h5"],
}
STAGE_COMMANDS = {
    "build_truth": ["build", "truth", SAMPLE_NAME],
    "build_events": ["build", "events", SAMPLE_NAME],
    "build_jets": ["build", "jets", SAMPLE_NAME],
    "export_jets": ["export", "jets", SAMPLE_NAME],
}
# What each stage after `convert` writes under the sample directory, removed from the copy so that the stage runs.
STAGE_OUTPUT_DIRECTORIES = {
    "build_truth": "truth",
    "build_events": "views/events",
    "build_jets": "views/jets",
    "export_jets": "export",
}


def _link_seed(seed_directory: Path, testdata: Path, left_out: tuple[str, ...] = ()) -> None:
    """A seed directory of symlinks to the test seed's input files, without those named in `left_out`."""
    seed_directory.mkdir(parents=True)
    for name in INPUT_ENTRIES:
        if name not in left_out:
            (seed_directory / name).symlink_to(testdata / name)


def _record(out: Path, stage: str, seed: int = BAD_SEED) -> Path:
    return record_path(out / SAMPLE_NAME, stage, seed)


def _first_line(record: Path) -> str:
    return record.read_text(encoding="utf-8").splitlines()[0]


@pytest.fixture(scope="module")
def two_seed_output(testdata: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The whole chain on two seeds holding the test seed's events (input under `input/` beside the returned path)."""
    root = tmp_path_factory.mktemp("two_seeds")
    for seed in (BAD_SEED, GOOD_SEED):
        _link_seed(root / "input" / f"seed{seed}", testdata)
    out = root / "out"
    arguments = [
        ["convert", SAMPLE_NAME, "--input-base", str(root / "input")],
        ["pair", SAMPLE_NAME],
        *STAGE_COMMANDS.values(),
    ]
    for command in arguments:
        assert main([*command, "--out", str(out)]) == 0
    return out


@pytest.fixture(scope="module")
def exported_output(jets_output: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The whole chain on the test seed alone: a run without the bad seed."""
    out = tmp_path_factory.mktemp("exported_output")
    shutil.copytree(jets_output / SAMPLE_NAME, out / SAMPLE_NAME)
    assert main(["export", "jets", SAMPLE_NAME, "--out", str(out)]) == 0
    return out


def _strip_provenance(path: Path) -> None:
    """Rewrite a Parquet file with no key-value metadata, so that reading its provenance fails."""
    pq.write_table(pq.read_table(path).replace_schema_metadata(None), path)


@dataclass
class _LeftOutRun:
    """A stage about to run on two seeds, of which BAD_SEED cannot be processed."""

    out: Path
    command: list[str]
    expected_first_line: str
    repair: Callable[[], None]


def _left_out_run(stage: str, two_seed_output: Path, testdata: Path, tmp_path: Path) -> _LeftOutRun:
    """Prepare the stage so that BAD_SEED fails at it, and how to repair that. Each stage's own kind of bad input."""
    out = tmp_path / "out"
    if stage == "convert":
        input_base = tmp_path / "input"
        _link_seed(input_base / f"seed{BAD_SEED}", testdata, left_out=("PROVENANCE",))
        _link_seed(input_base / f"seed{GOOD_SEED}", testdata)
        expected = f"ValueError: {input_base}/seed{BAD_SEED}/PROVENANCE: provenance file is absent"

        def repair() -> None:
            (input_base / f"seed{BAD_SEED}" / "PROVENANCE").symlink_to(testdata / "PROVENANCE")

        return _LeftOutRun(out, ["convert", SAMPLE_NAME, "--input-base", str(input_base)], expected, repair)

    sample = out / SAMPLE_NAME
    shutil.copytree(two_seed_output / SAMPLE_NAME, sample)
    shutil.rmtree(sample / STAGE_OUTPUT_DIRECTORIES[stage])
    bad_truth = sample / "truth" / f"seed{BAD_SEED}.parquet"
    bad_side = sample / "views" / "jets" / "cms_nano" / f"seed{BAD_SEED}.parquet"
    damaged, expected = {
        "build_truth": (sample / "hepmc3" / f"seed{BAD_SEED}.parquet", "KeyError: 'colviews.generation_commit'"),
        "build_events": (
            sample / "cms_nano" / f"seed{BAD_SEED}.parquet",
            f"FileNotFoundError: [Errno 2] Failed to open local file '{sample}/cms_nano/seed{BAD_SEED}.parquet'. "
            "Detail: [errno 2] No such file or directory",
        ),
        "build_jets": (bad_truth, f"FileNotFoundError: {bad_truth}: no truth jets; run `colviews build truth` first"),
        "export_jets": (bad_side, f"FileNotFoundError: {bad_side}: no jet view; run `colviews build jets` first"),
    }[stage]
    if stage == "build_truth":
        _strip_provenance(damaged)
    else:
        damaged.unlink()

    def repair() -> None:
        shutil.copy(two_seed_output / SAMPLE_NAME / damaged.relative_to(sample), damaged)

    return _LeftOutRun(out, STAGE_COMMANDS[stage], expected, repair)


@pytest.mark.parametrize("stage", STAGES)
def test_a_bad_seed_is_left_out_and_the_good_seed_carries_on(
    two_seed_output, exported_output, testdata, tmp_path, capsys, stage
):
    run = _left_out_run(stage, two_seed_output, testdata, tmp_path)
    capsys.readouterr()

    assert main([*run.command, "--out", str(run.out)]) == EXIT_SEEDS_FAILED

    logged = capsys.readouterr().err
    record = _record(run.out, stage)
    assert _first_line(record) == run.expected_first_line
    assert "Traceback (most recent call last)" in record.read_text(encoding="utf-8").splitlines()[1]
    assert f"seed {BAD_SEED}: {stage} failed, left out: {run.expected_first_line}" in logged
    assert logged.splitlines()[-1] == f"{stage}: seeds failed: 1 of 2 attempted ({BAD_SEED})"
    for template in STAGE_OUTPUTS[stage]:
        relative = template.format(seed=GOOD_SEED)
        written = (run.out / SAMPLE_NAME / relative).read_bytes()
        assert written == (exported_output / SAMPLE_NAME / relative).read_bytes(), relative
        assert not (run.out / SAMPLE_NAME / template.format(seed=BAD_SEED)).exists()


@pytest.mark.parametrize("stage", STAGES)
def test_a_rerun_after_the_input_is_repaired_removes_the_record(two_seed_output, testdata, tmp_path, stage):
    run = _left_out_run(stage, two_seed_output, testdata, tmp_path)
    assert main([*run.command, "--out", str(run.out)]) == EXIT_SEEDS_FAILED
    assert _record(run.out, stage).exists()

    run.repair()

    assert main([*run.command, "--out", str(run.out)]) == 0
    assert not _record(run.out, stage).exists()
    for template in STAGE_OUTPUTS[stage]:
        assert (run.out / SAMPLE_NAME / template.format(seed=BAD_SEED)).exists()


@pytest.mark.parametrize("stage", [stage for stage in STAGES if stage != "build_events"])  # that one always rewrites
def test_a_rerun_without_repair_finds_the_good_seed_complete_and_keeps_the_record(
    two_seed_output, testdata, tmp_path, capsys, stage
):
    run = _left_out_run(stage, two_seed_output, testdata, tmp_path)
    assert main([*run.command, "--out", str(run.out)]) == EXIT_SEEDS_FAILED
    capsys.readouterr()

    assert main([*run.command, "--out", str(run.out)]) == EXIT_SEEDS_FAILED

    logged = capsys.readouterr().err
    assert _first_line(_record(run.out, stage)) == run.expected_first_line
    complete = run.out / SAMPLE_NAME / STAGE_OUTPUTS[stage][0].format(seed=GOOD_SEED)
    assert f"skipped {complete}: already exists" in logged
    assert logged.splitlines()[-1] == f"{stage}: seeds failed: 1 of 2 attempted ({BAD_SEED})"


@pytest.mark.parametrize("stage", STAGES)
def test_a_rerun_of_a_seed_whose_outputs_exist_removes_the_record(two_seed_output, tmp_path, stage):
    out = tmp_path / "out"
    shutil.copytree(two_seed_output / SAMPLE_NAME, out / SAMPLE_NAME)
    record = _record(out, stage)
    record.parent.mkdir(parents=True)
    record.write_text("OSError: from an earlier run\n", encoding="utf-8")
    input_base = two_seed_output.parent / "input"
    command = STAGE_COMMANDS.get(stage, ["convert", SAMPLE_NAME, "--input-base", str(input_base)])

    assert main([*command, "--out", str(out)]) == 0

    assert not record.exists()


@pytest.mark.parametrize(
    ("stage", "damage"),
    [
        ("build_truth", lambda sample: _strip_provenance(sample / "hepmc3" / f"seed{GOOD_SEED}.parquet")),
        ("build_events", lambda sample: (sample / "cms_nano" / f"seed{GOOD_SEED}.parquet").unlink()),
    ],
)
def test_a_single_bad_seed_has_status_1_and_leaves_a_record_and_no_output(exported_output, tmp_path, stage, damage):
    """The other stages' single-seed cases are in test_cli_convert_pair, test_cli_build_jets and test_export_jets."""
    out = tmp_path / "out"
    shutil.copytree(exported_output / SAMPLE_NAME, out / SAMPLE_NAME)
    shutil.rmtree(out / SAMPLE_NAME / STAGE_OUTPUT_DIRECTORIES[stage])
    damage(out / SAMPLE_NAME)

    assert main([*STAGE_COMMANDS[stage], "--out", str(out)]) == 1

    assert _first_line(_record(out, stage, GOOD_SEED))
    assert not (out / SAMPLE_NAME / STAGE_OUTPUTS[stage][0].format(seed=GOOD_SEED)).exists()


def test_a_failed_write_of_the_record_raises_out_of_the_command(tmp_path, monkeypatch):
    (tmp_path / "input" / f"seed{BAD_SEED}").mkdir(parents=True)  # no PROVENANCE, so the seed fails

    def no_space(path: Path) -> None:
        raise OSError(errno.ENOSPC, "No space left on device", str(path))

    monkeypatch.setattr(failures, "atomic_output", no_space)
    with pytest.raises(OSError, match="No space left"):
        main(["convert", SAMPLE_NAME, "--input-base", str(tmp_path / "input"), "--out", str(tmp_path / "out")])


def _copy_without_export(exported_output: Path, out: Path) -> Path:
    shutil.copytree(exported_output / SAMPLE_NAME, out / SAMPLE_NAME)
    shutil.rmtree(out / SAMPLE_NAME / "export")
    return out


@pytest.mark.parametrize(
    ("change_truth_side", "message"),
    [
        pytest.param(lambda truth: replace(truth, jet=(*truth.jet, "no_such_field")), "no_such_field", id="feature"),
        pytest.param(
            lambda truth: replace(truth, lists={**truth.lists, "no_such_list": MemberListExport(1, ("log_pt",))}),
            "truth: no field 'no_such_list'",
            id="member_list",
        ),
        # The config names an event record only by listing its features, and truth rows have no event record.
        pytest.param(lambda truth: replace(truth, event=("rho",)), "truth: no field 'event'", id="event_block"),
    ],
)
def test_a_name_absent_from_the_rows_stops_export_jets_with_no_record(
    exported_output, tmp_path, monkeypatch, change_truth_side, message
):
    out = _copy_without_export(exported_output, tmp_path / "out")
    config = load_jet_export_config()
    truth = change_truth_side(config.sides["truth"])
    monkeypatch.setattr(cli, "load_jet_export_config", lambda: JetExportConfig({**config.sides, "truth": truth}))

    with pytest.raises(MissingFeatureError, match=message):
        main(["export", "jets", SAMPLE_NAME, "--out", str(out)])

    assert not (out / SAMPLE_NAME / "failed").exists()
    assert not (out / SAMPLE_NAME / "export" / "jets" / f"seed{GOOD_SEED}.h5").exists()


def test_a_bad_nullable_stops_export_jets_before_the_first_seed(exported_output, tmp_path, monkeypatch):
    out = _copy_without_export(exported_output, tmp_path / "out")
    document = {"truth": {"jet": ["pt"], "nullable": ["misspelt"], "lists": {}}}
    monkeypatch.setattr(h5_writer, "yaml", SimpleNamespace(safe_load=lambda _: document))

    with pytest.raises(ValueError, match="misspelt"):
        main(["export", "jets", SAMPLE_NAME, "--out", str(out)])

    assert not (out / SAMPLE_NAME / "failed").exists()
    assert not (out / SAMPLE_NAME / "export").exists()


def test_convert_with_an_unknown_schema_raises_before_the_first_seed(testdata, tmp_path, monkeypatch):
    config = load_sample(SAMPLE_NAME)
    unknown_source = replace(config, sources={**config.sources, "no_such_source": "some_file.root"})
    monkeypatch.setattr(cli, "load_sample", lambda name: unknown_source)

    with pytest.raises(FileNotFoundError):
        main(["convert", SAMPLE_NAME, "--input-base", str(testdata.parent), "--out", str(tmp_path / "out")])

    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("stage", "loader"),
    [
        ("build_events", "load_event_view_config"),
        ("build_jets", "load_jet_view_config"),
        ("export_jets", "load_jet_export_config"),
    ],
)
def test_a_bad_view_or_export_config_raises_before_the_first_seed(
    exported_output, tmp_path, monkeypatch, stage, loader
):
    out = tmp_path / "out"
    shutil.copytree(exported_output / SAMPLE_NAME, out / SAMPLE_NAME)
    shutil.rmtree(out / SAMPLE_NAME / STAGE_OUTPUT_DIRECTORIES[stage])

    def bad_config() -> None:
        raise ValueError("a mistake in the view config")

    monkeypatch.setattr(cli, loader, bad_config)
    with pytest.raises(ValueError, match="a mistake in the view config"):
        main([*STAGE_COMMANDS[stage], "--out", str(out)])

    assert not (out / SAMPLE_NAME / "failed").exists()
    assert not (out / SAMPLE_NAME / STAGE_OUTPUTS[stage][0].format(seed=GOOD_SEED)).exists()


def test_a_message_over_several_lines_becomes_one_line_and_a_success_removes_the_record(tmp_path):
    def fails(seed: int) -> None:
        raise ValueError(f"seed {seed}:\n  file not found\n\nand more")

    assert attempt_seed(tmp_path, "convert", 7, fails) == "ValueError: seed 7: file not found and more"
    assert failed_seeds(tmp_path, "convert") == [7]
    assert attempt_seed(tmp_path, "convert", 7, lambda seed: None) is None
    assert failed_seeds(tmp_path, "convert") == []


def test_missing_feature_error_stays_uncaught_with_no_record(tmp_path):
    def fails(seed: int) -> None:
        raise MissingFeatureError("truth/jet: no field 'x'")

    with pytest.raises(MissingFeatureError):
        attempt_seed(tmp_path, "export_jets", 7, fails)
    assert failed_seeds(tmp_path, "export_jets") == []


def test_at_most_max_keys_shown_seeds_are_listed(capsys):
    seeds = list(range(25))
    assert cli._finish_stage("convert", 30, seeds) == EXIT_SEEDS_FAILED
    assert capsys.readouterr().err.strip().endswith(f"(0, {', '.join(map(str, range(1, 20)))} (first 20 of 25))")


# ---- pair


def _pair_sample(two_seed_output: Path, out: Path) -> Path:
    """A private copy of the converted sources of the two seeds."""
    for source in ("hepmc3", "atlas_physlite", "cms_nano"):
        shutil.copytree(two_seed_output / SAMPLE_NAME / source, out / SAMPLE_NAME / source)
    return out / SAMPLE_NAME


def _write_convert_record(sample: Path, seed: int) -> None:
    path = record_path(sample, "convert", seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("FileNotFoundError: left out by convert\n", encoding="utf-8")


def test_pair_status_is_0_when_every_key_pairs(two_seed_output, tmp_path):
    _pair_sample(two_seed_output, tmp_path / "out")
    assert main(["pair", SAMPLE_NAME, "--out", str(tmp_path / "out")]) == 0


def test_pair_status_is_3_when_every_missing_key_belongs_to_a_seed_with_a_convert_record(
    two_seed_output, tmp_path, capsys
):
    sample = _pair_sample(two_seed_output, tmp_path / "out")
    (sample / "cms_nano" / f"seed{BAD_SEED}.parquet").unlink()
    _write_convert_record(sample, BAD_SEED)
    capsys.readouterr()

    assert main(["pair", SAMPLE_NAME, "--out", str(tmp_path / "out")]) == EXIT_SEEDS_FAILED

    logged = capsys.readouterr().err
    assert f"1 seeds left out by `convert` (failed/convert/): {BAD_SEED}" in logged
    assert "100 of 200 events paired" in logged


def test_pair_status_is_1_when_a_key_is_missing_from_a_seed_with_no_record(two_seed_output, tmp_path):
    sample = _pair_sample(two_seed_output, tmp_path / "out")
    (sample / "cms_nano" / f"seed{BAD_SEED}.parquet").unlink()
    assert main(["pair", SAMPLE_NAME, "--out", str(tmp_path / "out")]) == 1


def test_pair_status_is_1_when_no_event_is_paired_even_with_records(two_seed_output, tmp_path):
    sample = _pair_sample(two_seed_output, tmp_path / "out")
    for seed in (BAD_SEED, GOOD_SEED):
        (sample / "cms_nano" / f"seed{seed}.parquet").unlink()
        _write_convert_record(sample, seed)
    assert main(["pair", SAMPLE_NAME, "--out", str(tmp_path / "out")]) == 1


def test_pair_status_is_1_when_a_key_is_duplicated(two_seed_output, tmp_path):
    sample = _pair_sample(two_seed_output, tmp_path / "out")
    good_file = sample / "atlas_physlite" / f"seed{GOOD_SEED}.parquet"
    shutil.copy(good_file, good_file.with_name(f"seed{GOOD_SEED}_copy.parquet"))
    assert main(["pair", SAMPLE_NAME, "--out", str(tmp_path / "out")]) == 1


# ---- validate


@pytest.mark.parametrize("view", ["events", "jets"])
def test_validate_reports_the_test_seed_valid(exported_output, capsys, view):
    capsys.readouterr()
    assert main(["validate", SAMPLE_NAME, "--out", str(exported_output), "--view", view]) == 0
    logged = capsys.readouterr().err
    assert "1 seeds with paired rows" in logged
    assert f"{SAMPLE_NAME}: valid" in logged
    for stage in STAGES:
        assert f"{stage}: seeds failed: 0" in logged
    if view == "jets":
        assert "over the h5 files: none" in logged
        assert "absent from the input: none" in logged


def test_validate_default_view_is_events(exported_output, tmp_path):
    out = tmp_path / "out"
    shutil.copytree(exported_output / SAMPLE_NAME, out / SAMPLE_NAME)
    shutil.rmtree(out / SAMPLE_NAME / "views" / "jets")
    shutil.rmtree(out / SAMPLE_NAME / "export")
    assert main(["validate", SAMPLE_NAME, "--out", str(out)]) == 0
    (out / SAMPLE_NAME / "views" / "events" / f"seed{GOOD_SEED}.parquet").unlink()
    assert main(["validate", SAMPLE_NAME, "--out", str(out)]) == 1


# Each stage's outputs that its failure can leave missing, for the view that checks them.
_JET_OUTPUTS = [*STAGE_OUTPUTS["build_jets"], *STAGE_OUTPUTS["export_jets"]]
_LEFT_OUT_CASES = [
    ("events", "build_events", ["views/events/seed{seed}.parquet"]),
    ("jets", "build_truth", [*STAGE_OUTPUTS["build_truth"], *_JET_OUTPUTS]),
    ("jets", "build_jets", _JET_OUTPUTS),
    ("jets", "export_jets", STAGE_OUTPUTS["export_jets"]),
]


def _with_outputs_removed(exported_output: Path, out: Path, stage: str, removed: list[str]) -> Path:
    """A copy of the good output with `removed` deleted and a record of the seed's failure at `stage`."""
    sample = out / SAMPLE_NAME
    shutil.copytree(exported_output / SAMPLE_NAME, sample)
    for template in removed:
        (sample / template.format(seed=GOOD_SEED)).unlink()
    record = record_path(sample, stage, GOOD_SEED)
    record.parent.mkdir(parents=True)
    record.write_text("ValueError: left out\n", encoding="utf-8")
    return sample


@pytest.mark.parametrize(("view", "stage", "removed"), _LEFT_OUT_CASES)
def test_validate_counts_a_seed_left_out_with_a_record_and_exits_3(
    exported_output, tmp_path, capsys, view, stage, removed
):
    _with_outputs_removed(exported_output, tmp_path / "out", stage, removed)
    capsys.readouterr()

    status = main(["validate", SAMPLE_NAME, "--out", str(tmp_path / "out"), "--view", view])

    logged = capsys.readouterr().err
    assert status == EXIT_SEEDS_FAILED, logged
    assert f"{stage}: seeds failed: 1 ({GOOD_SEED})" in logged
    assert "problems found" not in logged


@pytest.mark.parametrize(("view", "stage", "removed"), _LEFT_OUT_CASES)
def test_validate_exits_1_and_names_the_file_when_the_record_is_deleted(
    exported_output, tmp_path, capsys, view, stage, removed
):
    sample = _with_outputs_removed(exported_output, tmp_path / "out", stage, removed)
    record_path(sample, stage, GOOD_SEED).unlink()
    capsys.readouterr()

    assert main(["validate", SAMPLE_NAME, "--out", str(tmp_path / "out"), "--view", view]) == 1

    logged = capsys.readouterr().err
    checked = "views/events" if view == "events" else "export/jets"
    assert f"{checked}/seed{GOOD_SEED}" in logged and "file is missing" in logged


def test_validate_summary_totals_the_counters_of_the_h5_files(exported_output, tmp_path, capsys):
    out = tmp_path / "out"
    shutil.copytree(exported_output / SAMPLE_NAME, out / SAMPLE_NAME)
    first = out / SAMPLE_NAME / "export" / "jets" / f"seed{GOOD_SEED}.h5"
    second = first.with_name("seed1.h5")
    shutil.copy(first, second)
    for path, unexpected, absent in (
        (first, '{"truth/jet/pt": 2, "cms_nano/track/d0": 1}', "cms_nano:pf_cluster,cms_nano:track"),
        (second, '{"truth/jet/pt": 5}', "cms_nano:track"),
    ):
        with h5py.File(path, "r+") as file:
            file.attrs["colviews.unexpected_missing"] = unexpected
            file.attrs["colviews.absent_collections"] = absent

    summary = summarise_sample(out / SAMPLE_NAME, "jets")

    assert summary.n_seeds_with_paired_rows == 1
    assert summary.unexpected_missing == {"cms_nano/track/d0": 1, "truth/jet/pt": 7}
    assert summary.seeds_per_absent_collection == {"cms_nano:pf_cluster": 1, "cms_nano:track": 2}
    capsys.readouterr()
    assert main(["validate", SAMPLE_NAME, "--out", str(out), "--view", "jets"]) == 0
    logged = capsys.readouterr().err
    assert "cms_nano/track/d0: 1, truth/jet/pt: 7" in logged
    assert "cms_nano:pf_cluster: 1, cms_nano:track: 2" in logged


@pytest.mark.parametrize("attribute", ["colviews.unexpected_missing", "colviews.absent_collections"])
def test_an_h5_file_without_a_counter_attribute_is_a_problem_naming_it(exported_output, tmp_path, capsys, attribute):
    out = tmp_path / "out"
    shutil.copytree(exported_output / SAMPLE_NAME, out / SAMPLE_NAME)
    path = out / SAMPLE_NAME / "export" / "jets" / f"seed{GOOD_SEED}.h5"
    with h5py.File(path, "r+") as file:
        del file.attrs[attribute]
    capsys.readouterr()

    assert main(["validate", SAMPLE_NAME, "--out", str(out), "--view", "jets"]) == 1

    assert f"{path}: attribute {attribute!r} is missing" in capsys.readouterr().err


def _strip_absent_key(path: Path) -> None:
    table = pq.read_table(path)
    metadata = {key: value for key, value in table.schema.metadata.items() if key != b"colviews.absent_collections"}
    pq.write_table(table.replace_schema_metadata(metadata), path, compression="zstd")


@pytest.mark.parametrize(
    "file_name",
    [
        f"atlas_physlite/seed{GOOD_SEED}.parquet",
        f"views/events/seed{GOOD_SEED}.parquet",
        f"views/jets/truth/seed{GOOD_SEED}.parquet",
        f"views/jets/cms_nano/seed{GOOD_SEED}.parquet",
    ],
)
def test_a_missing_absent_collections_key_is_a_problem(exported_output, tmp_path, file_name):
    out = tmp_path / "out"
    shutil.copytree(exported_output / SAMPLE_NAME, out / SAMPLE_NAME)
    _strip_absent_key(out / SAMPLE_NAME / file_name)

    problems = validate_sample(out / SAMPLE_NAME, load_sample(SAMPLE_NAME))

    assert any(file_name in problem and "colviews.absent_collections" in problem for problem in problems), problems


def test_an_empty_absent_collections_key_is_valid_and_a_truth_file_needs_none(exported_output, tmp_path):
    """The test seed stores every collection, so the key is empty on all its files; truth/ files never have it."""
    out = tmp_path / "out"
    shutil.copytree(exported_output / SAMPLE_NAME, out / SAMPLE_NAME)
    truth_file = out / SAMPLE_NAME / "truth" / f"seed{GOOD_SEED}.parquet"
    assert b"colviews.absent_collections" not in pq.read_table(truth_file).schema.metadata

    assert validate_sample(out / SAMPLE_NAME, load_sample(SAMPLE_NAME)) == []


def _mark_every_row_unpaired(sample: Path) -> None:
    """Set the manifest's rows to unpaired, as a source missing for the seed would leave them."""
    manifest_path = sample / "manifest.parquet"
    manifest = pq.read_table(manifest_path)
    column = manifest.schema.get_field_index("paired")
    manifest = manifest.set_column(column, "paired", pa.array([False] * manifest.num_rows, pa.bool_()))
    pq.write_table(manifest, manifest_path, compression="zstd")


@pytest.mark.parametrize("view", ["events", "jets"])
def test_an_unpaired_row_without_a_record_is_a_problem(exported_output, tmp_path, capsys, view):
    out = tmp_path / "out"
    shutil.copytree(exported_output / SAMPLE_NAME, out / SAMPLE_NAME)
    _mark_every_row_unpaired(out / SAMPLE_NAME)
    capsys.readouterr()

    assert main(["validate", SAMPLE_NAME, "--out", str(out), "--view", view]) == 1

    assert "rows are not paired" in capsys.readouterr().err


@pytest.mark.parametrize("view", ["events", "jets"])
def test_an_unpaired_row_of_a_seed_with_a_convert_record_is_counted(exported_output, tmp_path, capsys, view):
    out = tmp_path / "out"
    shutil.copytree(exported_output / SAMPLE_NAME, out / SAMPLE_NAME)
    _mark_every_row_unpaired(out / SAMPLE_NAME)
    _write_convert_record(out / SAMPLE_NAME, GOOD_SEED)
    capsys.readouterr()

    assert main(["validate", SAMPLE_NAME, "--out", str(out), "--view", view]) == EXIT_SEEDS_FAILED

    logged = capsys.readouterr().err
    assert "rows are not paired" not in logged
    assert f"convert: seeds failed: 1 ({GOOD_SEED})" in logged


def test_a_build_events_record_counts_under_the_jets_view_too(two_seed_output, tmp_path, capsys):
    """Every stage's records are listed and count as a failed seed, whichever view is validated: status 3, not 0."""
    out = tmp_path / "out"
    shutil.copytree(two_seed_output / SAMPLE_NAME, out / SAMPLE_NAME)
    record = record_path(out / SAMPLE_NAME, "build_events", BAD_SEED)
    record.parent.mkdir(parents=True)
    record.write_text("ValueError: left out\n", encoding="utf-8")
    capsys.readouterr()

    assert main(["validate", SAMPLE_NAME, "--out", str(out), "--view", "jets"]) == EXIT_SEEDS_FAILED

    assert f"build_events: seeds failed: 1 ({BAD_SEED})" in capsys.readouterr().err
