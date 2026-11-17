"""Sample configs, seed discovery and the PROVENANCE reader."""

from dataclasses import replace
from pathlib import Path

import pytest

from colviews import samples
from colviews.samples import GenerationProvenance, SampleConfig, find_seeds, load_sample, read_generation_provenance

SAMPLE_NAME = "prod100k_v1_ttbar_13TeV"
TEST_SEED = 1001341
# The commit in the test seed's PROVENANCE file, read by eye.
TEST_SEED_COMMIT = "5823182a99ef6e00de611e7da8273e0ab038fc5a"
# The seven cards of each production.
CARDS = (
    "ttbar_13TeV",
    "zee_13TeV",
    "zmumu_13TeV",
    "qcd_dijet_13TeV_pthat80to120",
    "qcd_dijet_13TeV_pthat170to300",
    "qcd_dijet_13TeV_pthat470to600",
    "qcd_dijet_13TeV_pthat1800to2400",
)

GOOD_CONFIG = """
name: {name}
sample: ttbar_13TeV
production: prod100k_v1
seed_directory: "seed{{seed}}"
provenance_file: PROVENANCE
sources:
  hepmc3: gen/events.hepmc3.gz
"""


@pytest.fixture()
def config() -> SampleConfig:
    return load_sample(SAMPLE_NAME)


def _install_config(monkeypatch: pytest.MonkeyPatch, directory: Path, file_name: str, text: str) -> None:
    """Make `load_sample` read `text` as the packaged samples/<file_name>.yaml."""
    (directory / "samples").mkdir()
    (directory / "samples" / f"{file_name}.yaml").write_text(text, encoding="utf-8")
    monkeypatch.setattr(samples.resources, "files", lambda package: directory)


def test_packaged_sample_has_the_three_source_files(config):
    assert config == SampleConfig(
        name=SAMPLE_NAME,
        sample="ttbar_13TeV",
        production="prod100k_v1",
        seed_directory="seed{seed}",
        provenance_file="PROVENANCE",
        sources={
            "hepmc3": "gen/events.hepmc3.gz",
            "atlas_physlite": "atlas/DAOD_PHYSLITE.out.pool.root",
            "cms_nano": "cms/step6_nano.root",
        },
    )


@pytest.mark.parametrize("card", CARDS)
def test_the_seven_samples_load_and_differ_only_in_name_and_sample(config, card):
    other = load_sample(f"prod100k_v1_{card}")
    assert other.name == f"prod100k_v1_{card}"
    assert other.sample == card
    assert replace(other, name=config.name, sample=config.sample) == config


@pytest.mark.parametrize("card", CARDS)
def test_each_prod_v2_sample_is_that_of_prod100k_v1_under_its_own_name_and_production(card):
    prod_v2 = load_sample(f"prod_v2_{card}")
    assert prod_v2.production == "prod_v2"
    assert prod_v2 == replace(load_sample(f"prod100k_v1_{card}"), name=f"prod_v2_{card}", production="prod_v2")


def test_the_prod10M_sample_is_the_ttbar_13TeV_of_prod_v2_under_its_own_name_and_production():
    prod10M = load_sample("prod10M_ttbar_13TeV")
    assert prod10M.production == "prod10M"
    assert prod10M == replace(load_sample("prod_v2_ttbar_13TeV"), name="prod10M_ttbar_13TeV", production="prod10M")


def test_unknown_sample_raises():
    with pytest.raises(FileNotFoundError):
        load_sample("no_such_sample")


def test_config_is_accepted_when_it_names_its_own_file(monkeypatch, tmp_path):
    _install_config(monkeypatch, tmp_path, "my_sample", GOOD_CONFIG.format(name="my_sample"))
    assert load_sample("my_sample").name == "my_sample"


def test_name_must_equal_the_file_name(monkeypatch, tmp_path):
    _install_config(monkeypatch, tmp_path, "my_sample", GOOD_CONFIG.format(name="another_name"))
    with pytest.raises(ValueError, match="must equal the file name"):
        load_sample("my_sample")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (GOOD_CONFIG.format(name="my_sample") + "typo: 1\n", "expected exactly the keys"),
        (GOOD_CONFIG.format(name="my_sample").replace("production: prod100k_v1\n", ""), "expected exactly the keys"),
        (GOOD_CONFIG.format(name="my_sample").replace('"seed{seed}"', "seeds"), "lacks"),
        (GOOD_CONFIG.format(name="my_sample").replace("  hepmc3: gen/events.hepmc3.gz\n", "  {}\n"), "sources must"),
        (GOOD_CONFIG.format(name="my_sample").replace("gen/events.hepmc3.gz", "[1, 2]"), "sources must"),
    ],
)
def test_malformed_config_raises(monkeypatch, tmp_path, text, message):
    _install_config(monkeypatch, tmp_path, "my_sample", text)
    with pytest.raises(ValueError, match=message):
        load_sample("my_sample")


def test_find_seeds_on_the_test_data(testdata, config):
    assert find_seeds(testdata.parent, config) == [TEST_SEED]


def test_find_seeds_returns_integer_seeds_sorted_numerically(tmp_path, config):
    for name in ("seed10", "seed2", "seed1001341"):
        (tmp_path / name).mkdir()
    (tmp_path / "seed7").write_text("a file, not a seed directory")
    (tmp_path / "seedling").mkdir()
    assert find_seeds(tmp_path, config) == [2, 10, 1001341]


def test_find_seeds_follows_the_config_pattern(tmp_path, config):
    (tmp_path / "run.5_out").mkdir()
    (tmp_path / "runX5_out").mkdir()  # the dot of the pattern is a literal dot
    (tmp_path / "seed8").mkdir()
    assert find_seeds(tmp_path, replace(config, seed_directory="run.{seed}_out")) == [5]


def test_generation_provenance_of_the_test_seed_is_clean(testdata, config):
    assert read_generation_provenance(testdata, config) == GenerationProvenance(TEST_SEED_COMMIT, "")


def test_uncommitted_changes_are_read_as_written(tmp_path, config):
    """The layout of multidetector-dataset/condor/make_tarball.sh (5823182): `git status --short` after the key."""
    (tmp_path / config.provenance_file).write_text(
        "commit: abc123\ndate: 2026-11-05T21:31:12Z\nuncommitted:\n M scripts/run.py\n?? notes.txt\n\n",
        encoding="utf-8",
    )
    assert read_generation_provenance(tmp_path, config) == GenerationProvenance(
        "abc123", " M scripts/run.py\n?? notes.txt"
    )


def test_missing_provenance_raises_value_error(tmp_path, config):
    with pytest.raises(ValueError, match="absent"):
        read_generation_provenance(tmp_path, config)


@pytest.mark.parametrize(
    "text",
    ["date: 2026-11-05T21:31:12Z\nuncommitted:\n", "commit:\nuncommitted:\n", "commit: not a hash\nuncommitted:\n"],
)
def test_provenance_without_a_commit_raises_value_error(tmp_path, config, text):
    (tmp_path / config.provenance_file).write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="no 'commit: <hash>' line"):
        read_generation_provenance(tmp_path, config)


def test_provenance_without_the_uncommitted_field_raises_rather_than_looking_clean(tmp_path, config):
    (tmp_path / config.provenance_file).write_text("commit: abc123\ndate: 2026-11-05T21:31:12Z\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no 'uncommitted:' line"):
        read_generation_provenance(tmp_path, config)
