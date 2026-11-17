"""The batch scripts of the jet-level run on HTCondor (batch/htcondor/, docs/specs/T17-htcondor-batch.md), run here
without HTCondor or EOS: the venv stands for the LCG view (COLVIEWS_PYTHON), and local directories stand for EOS."""

import gzip
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tomllib
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from colviews.cli import main
from colviews.failures import record_path
from colviews.samples import load_sample

REPOSITORY = Path(__file__).resolve().parents[1]
BATCH = REPOSITORY / "batch" / "htcondor"
SAMPLE_NAME = "prod100k_v1_ttbar_13TeV"
GOOD_SEED = 1001341  # the staged test seed
SECOND_SEED = 1001342  # the test seed's files under another number: a second good seed
BAD_SEED = 1000000  # the test seed's files without PROVENANCE, under a smaller number, so that it comes first
OUTSIDE_SEED = 1009999  # a seed in no chunk
INPUT_ENTRIES = ("atlas", "cms", "gen", "PROVENANCE")
STAGES = ("convert", "pair", "build_truth", "build_jets", "export_jets")
# What a job delivers for a seed that succeeds, relative to <out>/<sample>/.
SEED_FILES = (
    "hepmc3/seed{seed}.parquet",
    "atlas_physlite/seed{seed}.parquet",
    "cms_nano/seed{seed}.parquet",
    "truth/seed{seed}.parquet",
    *(f"views/jets/{side}/seed{{seed}}.parquet" for side in ("truth", "atlas_physlite", "cms_nano")),
    "export/jets/seed{seed}.h5",
)


def _seed_files(seed: int) -> set[str]:
    return {template.format(seed=seed) for template in SEED_FILES}


def _files(directory: Path) -> set[str]:
    """Every file below `directory`, relative to it."""
    return {path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()}


def _run(
    command: list[str], root: Path, cwd: Path | None = None, **environment: str
) -> subprocess.CompletedProcess[str]:
    """Run a script with this interpreter as COLVIEWS_PYTHON (the venv, or the LCG view with its PYTHONPATH), its
    scratch under root/scratch, and nothing from HTCondor unless `environment` sets it. A script that hangs raises
    TimeoutExpired after 10 minutes."""
    scratch = root / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    inherited = {
        key: value
        for key, value in os.environ.items()
        if key not in ("_CONDOR_SCRATCH_DIR", "CDPATH", "COLVIEWS_CODE_TARBALL")
    }
    full = {**inherited, "COLVIEWS_PYTHON": sys.executable, "TMPDIR": str(scratch), **environment}
    return subprocess.run(command, env=full, cwd=cwd, capture_output=True, text=True, check=False, timeout=600)


def _with_pythonpath(directory: Path) -> str:
    """PYTHONPATH with `directory` in front of the inherited entries."""
    return os.pathsep.join([str(directory), *filter(None, [os.environ.get("PYTHONPATH")])])


def _link_seed(seed_directory: Path, testdata: Path, left_out: tuple[str, ...] = ()) -> None:
    """A seed directory of symlinks to the test seed's input files, without those named in `left_out`."""
    seed_directory.mkdir(parents=True)
    for name in INPUT_ENTRIES:
        if name not in left_out:
            (seed_directory / name).symlink_to(testdata / name)


def _write_record(sample: Path, stage: str, seed: int) -> Path:
    path = record_path(sample, stage, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("ValueError: from an earlier run\n", encoding="utf-8")
    return path


def _first_line(path: Path) -> str:
    return path.read_text(encoding="utf-8").splitlines()[0]


@dataclass(frozen=True)
class _JobRun:
    """A run of job.sh, and <out>/<sample>/ after it."""

    result: subprocess.CompletedProcess[str]
    sample: Path


def _job(root: Path, out: Path, seeds: list[int] | list[str], **environment: str) -> _JobRun:
    """job.sh on `seeds` of the input base root/input, delivering to `out`."""
    command = [str(BATCH / "job.sh"), SAMPLE_NAME, str(root / "input"), str(out), ",".join(map(str, seeds))]
    return _JobRun(_run(command, root, **environment), out / SAMPLE_NAME)


def _finish(root: Path, out: Path) -> subprocess.CompletedProcess[str]:
    return _run([str(BATCH / "finish.sh"), SAMPLE_NAME, str(out)], root)


def _pin(name: str) -> str:
    """The version pinned for distribution `name` in pyproject.toml."""
    requirements = tomllib.loads((REPOSITORY / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    return next(entry.partition("==")[2] for entry in requirements if entry.partition("==")[0] == name)


def _stub_package(directory: Path, name: str, body: str, version: str | None = None) -> None:
    """A package `name` in `directory` whose __init__.py is `body`; with `version`, also its distribution metadata."""
    (directory / name).mkdir(parents=True)
    (directory / name / "__init__.py").write_text(body, encoding="utf-8")
    if version is not None:
        info = directory / f"{name}-{version}.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n", encoding="utf-8")
        (info / "RECORD").write_text(f"{name}/__init__.py,,\n", encoding="utf-8")


def _submission_record(commit: str, repository: Path, arguments: str, jobs: Path, job_list: str) -> str:
    """The text of <out>/_batch/submission-<ClusterId>.txt, as submit.sh writes it."""
    command = f"command, in {repository}: condor_submit {arguments}"
    return f"colviews commit: {commit}\n{command}\njob list, {jobs}:\n{job_list}"


def _write_submission(out: Path, name: str, seeds: list[int]) -> None:
    """<out>/_batch/submission-<name>.txt: one chunk per seed of the sample, then one chunk of another sample's seed."""
    job_list = "".join(f"{SAMPLE_NAME} /input {seed}\n" for seed in seeds)
    job_list += f"prod100k_v1_zee_13TeV /zee {OUTSIDE_SEED}\n"
    path = out / "_batch" / f"submission-{name}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_submission_record("0" * 40, REPOSITORY, "...", path.with_name("jobs.txt"), job_list), "utf-8")


# ---- make_jobs.py

CHUNK = 3


@pytest.fixture
def input_root(tmp_path: Path) -> dict[str, list[int]]:
    """Seed directories under tmp_path/input for each prod100k_v1 sample: CHUNK and CHUNK + 1 seeds, alternately, each
    sample its own. Returns each sample's seeds, sorted."""
    names = sorted(path.stem for path in (REPOSITORY / "src" / "colviews" / "samples").glob("prod100k_v1_*.yaml"))
    seeds = {}
    for index, name in enumerate(names):
        seeds[name] = [1000 * (index + 1) + offset for offset in range(CHUNK + index % 2)]
        for seed in reversed(seeds[name]):
            (tmp_path / "input" / load_sample(name).sample / f"seed{seed}").mkdir(parents=True)
    return seeds


def _make_jobs(tmp_path: Path, production: str) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, str(BATCH / "make_jobs.py"), "--production", production]
    command += ["--input-root", str(tmp_path / "input"), "--chunk", str(CHUNK)]
    return _run(command, tmp_path, PYTHONPATH=_with_pythonpath(REPOSITORY / "src"))


def test_make_jobs_chunks_each_samples_seeds_on_their_own_for_all_seven_samples(input_root, tmp_path):
    result = _make_jobs(tmp_path, "prod100k_v1")
    assert result.returncode == 0, result.stderr

    lines = [line.split(" ") for line in result.stdout.splitlines()]
    assert len(input_root) == 7
    # every sample, in name order, its lines together: one for CHUNK seeds, two for CHUNK + 1
    assert [name for name, _, _ in lines] == [
        name for name, seeds in input_root.items() for _ in range(1 if len(seeds) == CHUNK else 2)
    ]
    chunks: dict[str, list[tuple[str, list[int]]]] = {}
    for name, input_base, seeds in lines:
        chunks.setdefault(name, []).append((input_base, [int(seed) for seed in seeds.split(",")]))
    for name, seeds in input_root.items():
        assert {base for base, _ in chunks[name]} == {str(tmp_path / "input" / load_sample(name).sample)}
        assert [len(chunk) for _, chunk in chunks[name]] == ([CHUNK] if len(seeds) == CHUNK else [CHUNK, 1])
        assert [seed for _, chunk in chunks[name] for seed in chunk] == seeds


def test_make_jobs_lists_prod_v2_as_prod100k_v1_under_its_own_sample_names(input_root, tmp_path):
    """The two productions share the cards, so on one input root their job lists differ only in the sample names."""
    prod100k_v1, prod_v2 = _make_jobs(tmp_path, "prod100k_v1"), _make_jobs(tmp_path, "prod_v2")
    assert prod100k_v1.returncode == prod_v2.returncode == 0, prod_v2.stderr
    lines = prod100k_v1.stdout.splitlines()
    assert lines and all(line.startswith("prod100k_v1_") for line in lines)
    assert prod_v2.stdout.splitlines() == ["prod_v2_" + line.removeprefix("prod100k_v1_") for line in lines]


def test_make_jobs_lists_prod10M_as_the_ttbar_13TeV_of_prod_v2_under_its_own_sample_name(input_root, tmp_path):
    """prod10M has the tt̄ card alone, so on one input root its job list is prod_v2's tt̄ lines under its own name."""
    prod_v2, prod10M = _make_jobs(tmp_path, "prod_v2"), _make_jobs(tmp_path, "prod10M")
    assert prod_v2.returncode == prod10M.returncode == 0, prod10M.stderr
    ttbar = [line for line in prod_v2.stdout.splitlines() if line.startswith("prod_v2_ttbar_13TeV ")]
    assert ttbar
    assert prod10M.stdout.splitlines() == ["prod10M_" + line.removeprefix("prod_v2_") for line in ttbar]


def test_make_jobs_rejects_a_production_without_configs_naming_those_with(input_root, tmp_path):
    result = _make_jobs(tmp_path, "no_such_production")
    assert result.returncode == 2
    assert result.stdout == ""
    for production in ("no_such_production", "prod100k_v1", "prod_v2", "prod10M"):
        assert production in result.stderr


def test_make_jobs_writes_byte_identical_output_from_two_runs(input_root, tmp_path):
    first, second = _make_jobs(tmp_path, "prod100k_v1"), _make_jobs(tmp_path, "prod100k_v1")
    assert first.returncode == second.returncode == 0
    assert first.stdout and first.stdout == second.stdout


# ---- job.sh


@pytest.fixture(scope="module")
def direct_output(testdata: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """<out>/<sample>/ after the five commands of a job, run directly on the test seed."""
    out = tmp_path_factory.mktemp("direct")
    for arguments in (
        ["convert", SAMPLE_NAME, "--input-base", str(testdata.parent), "--seeds", str(GOOD_SEED)],
        ["pair", SAMPLE_NAME],
        ["build", "truth", SAMPLE_NAME],
        ["build", "jets", SAMPLE_NAME],
        ["export", "jets", SAMPLE_NAME],
    ):
        assert main([*arguments, "--out", str(out)]) == 0
    return out / SAMPLE_NAME


@pytest.fixture(scope="module")
def good_run(testdata: Path, tmp_path_factory: pytest.TempPathFactory) -> _JobRun:
    """job.sh on a chunk of the good seed alone, into an empty <out>."""
    root = tmp_path_factory.mktemp("good_run")
    _link_seed(root / "input" / f"seed{GOOD_SEED}", testdata)
    return _job(root, root / "out", [GOOD_SEED])


@pytest.fixture(scope="module")
def mixed_run(testdata: Path, tmp_path_factory: pytest.TempPathFactory) -> _JobRun:
    """job.sh on a chunk of the bad seed, first, and the good seed."""
    root = tmp_path_factory.mktemp("mixed_run")
    _link_seed(root / "input" / f"seed{BAD_SEED}", testdata, left_out=("PROVENANCE",))
    _link_seed(root / "input" / f"seed{GOOD_SEED}", testdata)
    return _job(root, root / "out", [BAD_SEED, GOOD_SEED])


REPLACED_FILE = f"truth/seed{GOOD_SEED}.parquet"  # a delivered file that the repaired run finds with other content


@pytest.fixture(scope="module")
def repaired_run(mixed_run: _JobRun, testdata: Path, tmp_path_factory: pytest.TempPathFactory) -> _JobRun:
    """job.sh on the mixed chunk again, once the bad seed has its PROVENANCE, into a copy of the mixed run's <out> to
    which a stale record of the good seed and a record of a seed outside the chunk were added, and in which one of the
    good seed's files was overwritten."""
    root = tmp_path_factory.mktemp("repaired_run")
    for seed in (BAD_SEED, GOOD_SEED):
        _link_seed(root / "input" / f"seed{seed}", testdata)
    shutil.copytree(mixed_run.sample, root / "out" / SAMPLE_NAME)
    _write_record(root / "out" / SAMPLE_NAME, "build_jets", GOOD_SEED)
    _write_record(root / "out" / SAMPLE_NAME, "convert", OUTSIDE_SEED)
    (root / "out" / SAMPLE_NAME / REPLACED_FILE).write_bytes(b"not the truth jets")
    return _job(root, root / "out", [BAD_SEED, GOOD_SEED])


SHORT_SEED = 1001343  # the test seed's files, but HepMC holds only its first 50 events


def _first_events(source: Path, destination: Path, n_events: int) -> None:
    """A copy of a gzipped HepMC3 file holding only its first `n_events` events."""
    lines = gzip.decompress(source.read_bytes()).decode().splitlines(keepends=True)
    starts = [index for index, line in enumerate(lines) if line.startswith("E ")]
    end = next(index for index, line in enumerate(lines) if line.startswith("HepMC::Asciiv3-END_EVENT_LISTING"))
    destination.parent.mkdir(parents=True)
    destination.write_bytes(gzip.compress("".join(lines[: starts[n_events]] + lines[end:]).encode()))


@pytest.fixture(scope="module")
def unpaired_run(testdata: Path, tmp_path_factory: pytest.TempPathFactory) -> _JobRun:
    """job.sh on a chunk of the bad seed and a seed whose HepMC lacks events 51 to 100, which `pair` cannot pair and
    no record explains."""
    root = tmp_path_factory.mktemp("unpaired_run")
    _link_seed(root / "input" / f"seed{BAD_SEED}", testdata, left_out=("PROVENANCE",))
    _link_seed(root / "input" / f"seed{SHORT_SEED}", testdata, left_out=("gen",))
    hepmc = Path("gen") / "events.hepmc3.gz"
    _first_events(testdata / hepmc, root / "input" / f"seed{SHORT_SEED}" / hepmc, 50)
    return _job(root, root / "out", [BAD_SEED, SHORT_SEED])


def test_a_good_seed_exits_0_and_delivers_exactly_its_files(good_run):
    assert good_run.result.returncode == 0, good_run.result.stderr
    assert _files(good_run.sample) == _seed_files(GOOD_SEED)
    assert not (good_run.sample / "manifest.parquet").exists()
    assert not (good_run.sample / "pairing_report.json").exists()
    assert not list(good_run.sample.rglob("*.tmp"))


def test_each_delivered_file_is_byte_identical_to_running_the_commands_directly(good_run, direct_output):
    for relative in sorted(_seed_files(GOOD_SEED)):
        assert (good_run.sample / relative).read_bytes() == (direct_output / relative).read_bytes(), relative


def test_the_job_logs_each_stages_status_and_seconds(good_run):
    logged = re.findall(r"^\[job\] stage=(\w+) status=(\d+) seconds=\d+$", good_run.result.stdout, re.MULTILINE)
    assert logged == [(stage, "0") for stage in STAGES]


def test_a_chunk_with_a_bad_seed_exits_3_and_delivers_its_record_and_the_good_seeds_files(mixed_run, direct_output):
    assert mixed_run.result.returncode == 3, mixed_run.result.stderr
    record = record_path(mixed_run.sample, "convert", BAD_SEED)
    assert _files(mixed_run.sample) == _seed_files(GOOD_SEED) | {record.relative_to(mixed_run.sample).as_posix()}
    assert _first_line(record).startswith("ValueError: ")
    assert _first_line(record).endswith(f"seed{BAD_SEED}/PROVENANCE: provenance file is absent")
    for relative in sorted(_seed_files(GOOD_SEED)):
        assert (mixed_run.sample / relative).read_bytes() == (direct_output / relative).read_bytes(), relative


def test_a_rerun_after_the_repair_exits_0_and_removes_the_delivered_record(repaired_run):
    assert repaired_run.result.returncode == 0, repaired_run.result.stderr
    assert not record_path(repaired_run.sample, "convert", BAD_SEED).exists()
    assert _seed_files(BAD_SEED) | _seed_files(GOOD_SEED) <= _files(repaired_run.sample)
    assert not list(repaired_run.sample.rglob("*.tmp"))


def test_a_stage_that_finished_removes_its_stale_record_of_a_chunk_seed_and_keeps_another_seeds(repaired_run):
    assert not record_path(repaired_run.sample, "build_jets", GOOD_SEED).exists()
    assert _first_line(record_path(repaired_run.sample, "convert", OUTSIDE_SEED)) == "ValueError: from an earlier run"


def test_a_rerun_replaces_a_file_that_exists_in_out(repaired_run, direct_output):
    assert (repaired_run.sample / REPLACED_FILE).read_bytes() == (direct_output / REPLACED_FILE).read_bytes()


@pytest.fixture(scope="module")
def failed_run(testdata: Path, tmp_path_factory: pytest.TempPathFactory) -> _JobRun:
    """job.sh on a chunk whose every seed lacks its PROVENANCE, into an <out> holding a record of one of them for
    `build_jets`, a stage the job never reaches."""
    root = tmp_path_factory.mktemp("failed_run")
    for seed in (BAD_SEED, BAD_SEED + 1):
        _link_seed(root / "input" / f"seed{seed}", testdata, left_out=("PROVENANCE",))
    _write_record(root / "out" / SAMPLE_NAME, "build_jets", BAD_SEED)
    return _job(root, root / "out", [BAD_SEED, BAD_SEED + 1])


def test_a_chunk_whose_every_seed_fails_exits_1_skips_the_later_stages_and_delivers_the_records(failed_run):
    assert failed_run.result.returncode == 1, failed_run.result.stderr
    assert re.search(r"^\[job\] stage=convert status=1 seconds=\d+$", failed_run.result.stdout, re.MULTILINE)
    for stage in STAGES[1:]:
        assert f"[job] stage={stage} skipped after convert" in failed_run.result.stdout
    delivered = {f"failed/convert/seed{seed}.txt" for seed in (BAD_SEED, BAD_SEED + 1)}
    assert _files(failed_run.sample) == delivered | {f"failed/build_jets/seed{BAD_SEED}.txt"}
    for record in delivered:
        assert _first_line(failed_run.sample / record).endswith("PROVENANCE: provenance file is absent")


def test_a_stage_that_did_not_run_leaves_the_records_of_it_alone(failed_run):
    record = record_path(failed_run.sample, "build_jets", BAD_SEED)
    assert _first_line(record) == "ValueError: from an earlier run"


def test_a_job_that_fails_before_convert_removes_and_delivers_nothing(testdata, tmp_path):
    _link_seed(tmp_path / "input" / f"seed{GOOD_SEED}", testdata)
    sample = tmp_path / "out" / SAMPLE_NAME
    records = [_write_record(sample, stage, GOOD_SEED) for stage in ("convert", "build_jets")]
    # env.sh's check fails on an h5py at a wrong version, so the job stops before its first stage
    _stub_package(tmp_path / "stub", "h5py", '__version__ = "0.0.1"\n')

    run = _job(tmp_path, tmp_path / "out", [GOOD_SEED], PYTHONPATH=_with_pythonpath(tmp_path / "stub"))

    assert run.result.returncode == 1
    assert "env.sh: h5py: found 0.0.1" in run.result.stderr
    assert "stage=" not in run.result.stdout
    assert _files(sample) == {record.relative_to(sample).as_posix() for record in records}
    assert all(_first_line(record) == "ValueError: from an earlier run" for record in records)


def test_a_delivery_into_an_unwritable_out_adds_100_to_the_status(testdata, tmp_path):
    _link_seed(tmp_path / "input" / f"seed{BAD_SEED}", testdata, left_out=("PROVENANCE",))
    out = tmp_path / "out"
    out.mkdir()
    out.chmod(0o555)
    try:
        run = _job(tmp_path, out, [BAD_SEED])
    finally:
        out.chmod(0o755)

    assert run.result.returncode == 101, run.result.stdout  # 1 from convert, whose one seed failed, plus 100
    assert f"[job] delivery to {run.sample} FAILED" in run.result.stdout
    assert not list(out.iterdir())


def test_a_relative_out_is_refused_before_anything_runs(tmp_path):
    run = _job(tmp_path, Path("out"), [GOOD_SEED])
    assert run.result.returncode == 1
    assert "<out> must be an absolute path" in run.result.stderr
    assert not list((tmp_path / "scratch").iterdir())


def test_pair_status_1_counts_but_does_not_end_the_chain(unpaired_run):
    logged = re.findall(r"^\[job\] stage=(\w+) status=(\d+) seconds=\d+$", unpaired_run.result.stdout, re.MULTILINE)
    assert logged == [("convert", "3"), ("pair", "1"), ("build_truth", "0"), ("build_jets", "0"), ("export_jets", "0")]
    assert unpaired_run.result.returncode == 1  # 1 from pair, not 3 from convert
    assert _seed_files(SHORT_SEED) | {f"failed/convert/seed{BAD_SEED}.txt"} == _files(unpaired_run.sample)


def test_a_chain_ending_status_other_than_1_counts_as_1(testdata, tmp_path):
    _link_seed(tmp_path / "input" / f"seed{GOOD_SEED}", testdata)

    run = _job(tmp_path, tmp_path / "out", ["not_a_seed"])  # `convert` rejects the argument: status 2 (argparse)

    assert re.search(r"^\[job\] stage=convert status=2 seconds=\d+$", run.result.stdout, re.MULTILINE)
    assert run.result.returncode == 1


def test_a_later_status_3_does_not_lower_the_1_of_pair(tmp_path):
    """With an interpreter that passes the version check to this one and gives `pair` status 1 and `build truth` 3."""
    interpreter = tmp_path / "python"
    interpreter.write_text(
        "#!/bin/bash\n"
        f'[ "$1" = -m ] || exec "{sys.executable}" "$@"\n'
        'case "$3 ${4:-}" in "pair "*) exit 1 ;; "build truth") exit 3 ;; esac\n',
        encoding="utf-8",
    )
    interpreter.chmod(0o755)

    run = _job(tmp_path, tmp_path / "out", [GOOD_SEED], COLVIEWS_PYTHON=str(interpreter))

    logged = re.findall(r"^\[job\] stage=(\w+) status=(\d+) seconds=\d+$", run.result.stdout, re.MULTILINE)
    assert logged == [("convert", "0"), ("pair", "1"), ("build_truth", "3"), ("build_jets", "0"), ("export_jets", "0")]
    assert run.result.returncode == 1


def _code_tarball(directory: Path, change_job_sh: str = "") -> tuple[str, Path]:
    """code-<commit>.tar.gz in `directory`, made as submit.sh does from a repository holding this one's code, with
    `change_job_sh` added to its job.sh after the line sourcing env.sh. Returns the commit and the tarball."""
    repository = directory / "repository"
    ignored = shutil.ignore_patterns("__pycache__", "*.tar.gz", "logs", "overlay")
    for name in ("src", "batch"):
        shutil.copytree(REPOSITORY / name, repository / name, ignore=ignored)
    for name in ("pyproject.toml", ".gitignore"):
        shutil.copy(REPOSITORY / name, repository / name)
    job_sh = repository / "batch" / "htcondor" / "job.sh"
    source_line = 'source "$here/env.sh"\n'
    job_sh.write_text(job_sh.read_text(encoding="utf-8").replace(source_line, source_line + change_job_sh))
    _git(repository, "init", "-q")
    _git(repository, "add", ".")
    _git(repository, "commit", "-q", "-m", "code")
    commit = _git(repository, "rev-parse", "HEAD").strip()
    tarball = directory / f"code-{commit}.tar.gz"
    _git(repository, "archive", "--format=tar.gz", "-o", str(tarball), "HEAD")
    return commit, tarball


def _launch(condor_scratch: Path, root: Path, seeds: str) -> subprocess.CompletedProcess[str]:
    """launch.sh as HTCondor runs it: copied into the job's scratch directory as condor_exec.exe, and started there."""
    shutil.copy(BATCH / "launch.sh", condor_scratch / "condor_exec.exe")
    command = [str(condor_scratch / "condor_exec.exe"), SAMPLE_NAME, str(root / "input"), str(root / "out"), seeds]
    return _run(command, root, cwd=condor_scratch, _CONDOR_SCRATCH_DIR=str(condor_scratch))


def test_launch_runs_the_shipped_job_sh_and_it_logs_the_shipped_commit(testdata, tmp_path):
    """The clone's job.sh is this repository's; the submitted commit's prints one more line."""
    condor_scratch = tmp_path / "condor_scratch"
    condor_scratch.mkdir()
    commit, _ = _code_tarball(condor_scratch, 'echo "[job] this is the shipped job.sh"\n')
    _link_seed(tmp_path / "input" / f"seed{BAD_SEED}", testdata, left_out=("PROVENANCE",))

    result = _launch(condor_scratch, tmp_path, str(BAD_SEED))

    assert result.returncode == 1, result.stderr  # the one seed fails at `convert`
    assert "[job] this is the shipped job.sh" in result.stdout.splitlines()
    assert f"[job] code commit={commit} from code-{commit}.tar.gz" in result.stdout.splitlines()


@pytest.mark.parametrize("n_tarballs", [0, 2])
def test_launch_refuses_unless_exactly_one_code_tarball_is_in_scratch(tmp_path, n_tarballs):
    condor_scratch = tmp_path / "condor_scratch"
    condor_scratch.mkdir()
    for index in range(n_tarballs):
        (condor_scratch / f"code-{index}.tar.gz").write_bytes(b"")

    result = _launch(condor_scratch, tmp_path, str(GOOD_SEED))

    assert result.returncode == 1
    assert f"[launch] expected one code-*.tar.gz in {condor_scratch}" in result.stderr
    assert sorted(path.name for path in condor_scratch.iterdir()) == sorted(
        ["condor_exec.exe", *(f"code-{index}.tar.gz" for index in range(n_tarballs))]
    )


# ---- finish.sh


@pytest.fixture(scope="module")
def two_chunks_out(good_run: _JobRun, testdata: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """<out> after two job.sh runs: the good run's chunk, copied, and then a chunk of the second good seed."""
    root = tmp_path_factory.mktemp("two_chunks")
    shutil.copytree(good_run.sample, root / "out" / SAMPLE_NAME)
    _link_seed(root / "input" / f"seed{SECOND_SEED}", testdata)
    assert _job(root, root / "out", [SECOND_SEED]).result.returncode == 0
    return root / "out"


def test_finish_after_two_chunks_makes_a_manifest_of_both_and_validates_with_status_0(two_chunks_out, tmp_path):
    out = tmp_path / "out"
    shutil.copytree(two_chunks_out, out)
    _write_submission(out, "4242", [GOOD_SEED])
    _write_submission(out, "pending-20261110T120000Z-7", [SECOND_SEED])  # one whose cluster id was not read

    result = _finish(tmp_path, out)

    assert result.returncode == 0, result.stderr
    assert "[finish] pair status=0" in result.stdout
    assert f"[finish] 2 seeds submitted for {SAMPLE_NAME}" in result.stdout
    manifest = pq.read_table(out / SAMPLE_NAME / "manifest.parquet", columns=["seed", "paired"]).to_pylist()
    assert len(manifest) == 200 and all(row["paired"] for row in manifest)
    assert sorted({row["seed"] for row in manifest}) == [GOOD_SEED, SECOND_SEED]


def test_finish_exits_3_when_a_chunk_had_a_bad_seed(two_chunks_out, testdata, tmp_path):
    out = tmp_path / "out"
    shutil.copytree(two_chunks_out, out)
    _link_seed(tmp_path / "input" / f"seed{BAD_SEED}", testdata, left_out=("PROVENANCE",))
    assert _job(tmp_path, out, [BAD_SEED]).result.returncode == 1
    _write_submission(out, "4242", [GOOD_SEED, SECOND_SEED, BAD_SEED])  # BAD_SEED has no row, but its convert record

    result = _finish(tmp_path, out)

    assert result.returncode == 3, result.stderr
    assert f"convert: seeds failed: 1 ({BAD_SEED})" in result.stderr
    assert f"{SAMPLE_NAME}: valid, with seeds left out" in result.stderr


def test_finish_exits_1_naming_submitted_seeds_that_left_no_trace(two_chunks_out, tmp_path):
    out = tmp_path / "out"
    shutil.copytree(two_chunks_out, out)
    untraced = list(range(2000001, 2000022))  # 21 seeds whose jobs delivered nothing
    _write_submission(out, "4242", [GOOD_SEED])
    _write_submission(out, "4243", [SECOND_SEED, *untraced])

    result = _finish(tmp_path, out)

    assert result.returncode == 1
    assert "[finish] validate status=0" in result.stdout  # the sample is valid as far as its outputs show
    shown = ", ".join(map(str, untraced[:20]))
    expected = f"[finish] 21 submitted seeds have no manifest row and no convert record: {shown} (first 20 of 21)"
    assert expected in result.stderr.splitlines()


def test_finish_exits_1_when_no_submission_lists_the_sample(two_chunks_out, tmp_path):
    out = tmp_path / "out"
    shutil.copytree(two_chunks_out, out)
    _write_submission(out, "4242", [])  # another sample's chunk only

    result = _finish(tmp_path, out)

    assert result.returncode == 1
    assert f"[finish] no {out}/_batch/submission-*.txt lists {SAMPLE_NAME}" in result.stderr.splitlines()


# ---- env.sh


def _source_env_sh(tmp_path: Path) -> subprocess.CompletedProcess[str]:
    """Source env.sh with tmp_path/stub in front of PYTHONPATH."""
    command = ["bash", "-c", f'source "{BATCH / "env.sh"}"']
    return _run(command, tmp_path, PYTHONPATH=_with_pythonpath(tmp_path / "stub"))


@pytest.mark.parametrize("with_metadata", [True, False], ids=["distribution", "package_alone"])
def test_env_sh_fails_naming_a_package_at_a_wrong_version_on_pythonpath(tmp_path, with_metadata):
    _stub_package(tmp_path / "stub", "h5py", '__version__ = "0.0.1"\n', "0.0.1" if with_metadata else None)

    result = _source_env_sh(tmp_path)

    assert result.returncode == 1
    problems = [line for line in result.stderr.splitlines() if line.startswith("env.sh: h5py: found 0.0.1")]
    assert len(problems) == 1 and problems[0].endswith(f"pinned {_pin('h5py')}"), result.stderr
    assert "1 of 12 pinned packages fail" in result.stderr


def test_env_sh_fails_naming_a_pyarrow_at_its_pin_without_zstd(tmp_path):
    """As LCG_110's pyarrow 24.0.0, which was built without the codec (docs/DECISIONS.md, D15)."""
    without_zstd = "class Codec:\n    @staticmethod\n    def is_available(name):\n        return name != 'zstd'\n"
    _stub_package(tmp_path / "stub", "pyarrow", f'__version__ = "{_pin("pyarrow")}"\n{without_zstd}')

    result = _source_env_sh(tmp_path)

    assert result.returncode == 1
    expected = f"env.sh: pyarrow: found {_pin('pyarrow')}, but without the zstd codec that colviews writes Parquet with"
    assert expected in result.stderr.splitlines(), result.stderr


def test_env_sh_sourced_by_a_relative_path_works_with_cdpath_set(tmp_path):
    """With CDPATH set, `cd` to a relative path prints the directory, which a $(cd ... && pwd) would take in too."""
    command = ["bash", "-c", "source batch/htcondor/env.sh"]
    result = _run(command, tmp_path, cwd=REPOSITORY, CDPATH=".")
    assert result.returncode == 0, result.stderr


# ---- submit.sh


def _git(repository: Path, *arguments: str) -> str:
    identity = ["-c", "user.name=T17", "-c", "user.email=t17@example.invalid", "-c", "commit.gpgsign=false"]
    command = ["git", "-C", str(repository), *identity, *arguments]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


@pytest.fixture
def clone(tmp_path: Path) -> Path:
    """A repository holding these batch scripts and the .gitignore, committed, with an overlay tarball."""
    repository = tmp_path / "clone"
    ignored = shutil.ignore_patterns("*.tar.gz", "logs", "overlay", "__pycache__")
    shutil.copytree(BATCH, repository / "batch" / "htcondor", ignore=ignored)
    shutil.copy(REPOSITORY / ".gitignore", repository / ".gitignore")
    _git(repository, "init", "-q")
    _git(repository, "add", ".")
    _git(repository, "commit", "-q", "-m", "batch scripts")
    (repository / "batch" / "htcondor" / "overlay.tar.gz").write_bytes(b"")  # submit.sh only checks that it exists
    return repository


@pytest.fixture
def condor_submit(tmp_path: Path) -> Path:
    """A directory holding a stub condor_submit. It appends its working directory and arguments to calls.txt beside
    it, lists <out>/_batch as it finds it in batch_at_submit.txt, prints a new cluster id, 4241 plus the number of
    calls, as condor_submit does, or $STUB_OUTPUT if set, and exits with $STUB_EXIT, 0 if unset."""
    directory = tmp_path / "bin"
    directory.mkdir()
    stub = directory / "condor_submit"
    stub.write_text(
        "#!/bin/bash\n"
        'here="$(dirname "$0")"\n'
        'echo "$PWD $*" >> "$here/calls.txt"\n'
        'for argument in "$@"; do\n'
        '  case "$argument" in out=*) ls "${argument#out=}/_batch" > "$here/batch_at_submit.txt" ;; esac\n'
        "done\n"
        'cluster=$((4241 + $(wc -l < "$here/calls.txt")))\n'
        'echo "Submitting job(s).."\n'
        'echo "${STUB_OUTPUT:-2 job(s) submitted to cluster $cluster.}"\n'
        'exit "${STUB_EXIT:-0}"\n',
        encoding="utf-8",
    )
    stub.chmod(0o755)
    return directory


JOB_LIST = f"{SAMPLE_NAME} /input/ttbar_13TeV 1,2\n{SAMPLE_NAME} /input/ttbar_13TeV 3\n"


def _submit(
    clone: Path, condor_submit: Path, tmp_path: Path, job_list: str | None = JOB_LIST, **environment: str
) -> subprocess.CompletedProcess[str]:
    """submit.sh on tmp_path/jobs.txt holding `job_list` (none if None), into tmp_path/out."""
    jobs = tmp_path / "jobs.txt"
    if job_list is not None:
        jobs.write_text(job_list, encoding="utf-8")
    submit = clone / "batch" / "htcondor" / "submit.sh"
    command = [str(submit), str(jobs), str(tmp_path / "out"), str(tmp_path / "logs")]
    return _run(command, tmp_path, PATH=f"{condor_submit}{os.pathsep}{os.environ['PATH']}", **environment)


def _arguments(commit: str, tmp_path: Path) -> str:
    """What submit.sh gives condor_submit for the commit, with _submit's paths."""
    paths = f"jobs={tmp_path / 'jobs.txt'} out={tmp_path / 'out'} logdir={tmp_path / 'logs'}"
    return f"code=batch/htcondor/code-{commit}.tar.gz {paths} batch/htcondor/colviews.sub"


def _change_readme(clone: Path) -> None:
    (clone / "batch" / "htcondor" / "README.md").write_text("changed\n", encoding="utf-8")


@pytest.mark.parametrize(
    ("change", "job_list", "message"),
    [
        pytest.param(_change_readme, JOB_LIST, "uncommitted changes", id="dirty_tree"),
        pytest.param(
            lambda clone: (clone / "batch" / "htcondor" / "overlay.tar.gz").unlink(),
            JOB_LIST,
            "no batch/htcondor/overlay.tar.gz",
            id="no_overlay",
        ),
        pytest.param(None, None, "is missing or empty", id="no_job_list"),
        pytest.param(None, "", "is missing or empty", id="empty_job_list"),
        # HTCondor queues a blank line as a copy of the job before it, and a `#` line as a job
        pytest.param(None, JOB_LIST.replace("\n", "\n\n", 1), "\n2: \n", id="blank_line"),
        pytest.param(None, f"#{SAMPLE_NAME} /input 4\n{JOB_LIST}", f"\n1: #{SAMPLE_NAME}", id="hash_line"),
        pytest.param(None, f"{SAMPLE_NAME} 1,2\n", "\n1: ", id="two_fields"),
        pytest.param(None, f"{SAMPLE_NAME} /input 1,x\n", "\n1: ", id="seed_not_an_integer"),
        # check_submitted.py splits a line on single spaces, and HTCondor also splits at a comma
        pytest.param(None, f"{SAMPLE_NAME}\t/input 1\n", "\n1: ", id="tab"),
        pytest.param(None, f"{SAMPLE_NAME}  /input 1\n", "\n1: ", id="double_space"),
        pytest.param(None, f" {SAMPLE_NAME} /input 1\n", "\n1: ", id="leading_space"),
        pytest.param(None, f"{SAMPLE_NAME},x /input 1\n", "\n1: ", id="comma_in_the_sample"),
    ],
)
def test_submit_refuses_and_submits_nothing(clone, condor_submit, tmp_path, change, job_list, message):
    if change is not None:
        change(clone)

    result = _submit(clone, condor_submit, tmp_path, job_list)

    assert result.returncode == 1
    assert message in result.stderr
    assert not (condor_submit / "calls.txt").exists()
    assert not list((clone / "batch" / "htcondor").glob("code-*"))
    assert not (tmp_path / "out").exists()


def test_submit_packs_head_records_then_submits_from_the_clone(clone, condor_submit, tmp_path):
    result = _submit(clone, condor_submit, tmp_path)

    assert result.returncode == 0, result.stderr
    head = _git(clone, "rev-parse", "HEAD").strip()
    tarball = clone / "batch" / "htcondor" / f"code-{head}.tar.gz"
    tar = gzip.decompress(tarball.read_bytes())
    assert subprocess.run(["git", "get-tar-commit-id"], input=tar, capture_output=True).stdout.decode().strip() == head
    with tarfile.open(tarball) as archive:
        packed = sorted(member.name for member in archive.getmembers() if member.isfile())
    assert packed == sorted(_git(clone, "ls-files").splitlines())

    arguments = _arguments(head, tmp_path)
    assert (condor_submit / "calls.txt").read_text(encoding="utf-8") == f"{clone} {arguments}\n"
    assert re.fullmatch(r"submission-pending-\S+\.txt\n", (condor_submit / "batch_at_submit.txt").read_text())
    assert [path.name for path in (tmp_path / "out" / "_batch").iterdir()] == ["submission-4242.txt"]
    record = (tmp_path / "out" / "_batch" / "submission-4242.txt").read_text(encoding="utf-8")
    assert record == _submission_record(head, clone, arguments, tmp_path / "jobs.txt", JOB_LIST)
    assert (tmp_path / "logs").is_dir()


def test_two_submissions_at_different_commits_keep_both_tarballs(clone, condor_submit, tmp_path):
    first = _git(clone, "rev-parse", "HEAD").strip()
    assert _submit(clone, condor_submit, tmp_path).returncode == 0
    _change_readme(clone)
    _git(clone, "commit", "-q", "-a", "-m", "a later commit")
    second = _git(clone, "rev-parse", "HEAD").strip()

    assert _submit(clone, condor_submit, tmp_path).returncode == 0

    for commit, cluster in ((first, 4242), (second, 4243)):
        tarball = clone / "batch" / "htcondor" / f"code-{commit}.tar.gz"
        with tarfile.open(tarball) as archive:
            assert archive.pax_headers["comment"] == commit
        record = (tmp_path / "out" / "_batch" / f"submission-{cluster}.txt").read_text(encoding="utf-8")
        arguments = _arguments(commit, tmp_path)
        assert record == _submission_record(commit, clone, arguments, tmp_path / "jobs.txt", JOB_LIST)


def test_submit_without_a_cluster_id_says_the_jobs_were_submitted_and_names_the_pending_record(
    clone, condor_submit, tmp_path
):
    result = _submit(clone, condor_submit, tmp_path, STUB_OUTPUT="no id here")

    assert result.returncode == 1
    pending = list((tmp_path / "out" / "_batch").glob("submission-pending-*.txt"))
    assert len(pending) == 1
    message = f"the jobs were submitted, but the record could not be named by its cluster id; it is {pending[0]}"
    assert message in result.stderr
    head = _git(clone, "rev-parse", "HEAD").strip()
    expected = _submission_record(head, clone, _arguments(head, tmp_path), tmp_path / "jobs.txt", JOB_LIST)
    assert pending[0].read_text(encoding="utf-8") == expected


def test_a_failed_condor_submit_keeps_the_pending_record_and_says_when_to_delete_it(clone, condor_submit, tmp_path):
    failure = "ERROR: Failed to connect to local queue manager"
    result = _submit(clone, condor_submit, tmp_path, STUB_OUTPUT=failure, STUB_EXIT="1")

    assert result.returncode == 1
    assert failure in result.stdout
    pending = list((tmp_path / "out" / "_batch").glob("submission-pending-*.txt"))
    assert len(pending) == 1
    assert f"submit.sh: condor_submit failed. If it queued no jobs (condor_q), delete {pending[0]}" in result.stderr
    head = _git(clone, "rev-parse", "HEAD").strip()
    expected = _submission_record(head, clone, _arguments(head, tmp_path), tmp_path / "jobs.txt", JOB_LIST)
    assert pending[0].read_text(encoding="utf-8") == expected


