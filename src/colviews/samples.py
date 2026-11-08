"""Sample configs: where each source's file sits inside a seed directory (samples/<name>.yaml, docs/DESIGN.md)."""

import re
from dataclasses import dataclass, fields
from importlib import resources
from pathlib import Path

import yaml


@dataclass(frozen=True)
class SampleConfig:
    """One sample of one production. Every path is relative, so nothing here depends on where the data is staged."""

    name: str  # equals the config's file name; names the output directory
    sample: str  # e.g. ttbar_13TeV
    production: str  # e.g. prod100k_v1
    seed_directory: str  # directory of one seed under the input base, with {seed} standing for the seed number
    provenance_file: str  # the file recording the code that generated the seed, relative to a seed directory
    sources: dict[str, str]  # source name -> file path relative to a seed directory


@dataclass(frozen=True)
class GenerationProvenance:
    """The multidetector-dataset code that generated a seed, as its PROVENANCE file records it."""

    commit: str
    uncommitted: str  # the `git status --short` lines of the generating checkout, newline-joined; empty when clean


def load_sample(name: str) -> SampleConfig:
    """Load the packaged samples/<name>.yaml.

    Raises FileNotFoundError if no such config is packaged, and ValueError, naming the file, if its keys are not exactly
    the fields of SampleConfig, its `name` differs from the file name, `seed_directory` lacks {seed}, or `sources` is
    not a non-empty mapping of names to paths.
    """
    relative_path = f"samples/{name}.yaml"
    document = yaml.safe_load((resources.files("colviews") / relative_path).read_text(encoding="utf-8"))

    expected_keys = sorted(field.name for field in fields(SampleConfig))
    if not isinstance(document, dict) or sorted(document) != expected_keys:
        raise ValueError(f"{relative_path}: expected exactly the keys {expected_keys}")
    if document["name"] != name:
        raise ValueError(f"{relative_path}: name is {document['name']!r}, which must equal the file name {name!r}")
    if "{seed}" not in document["seed_directory"]:
        raise ValueError(f"{relative_path}: seed_directory {document['seed_directory']!r} lacks {{seed}}")
    sources = document["sources"]
    if not isinstance(sources, dict) or not sources or not all(isinstance(path, str) for path in sources.values()):
        raise ValueError(f"{relative_path}: sources must map each source name to a file path, got {sources!r}")
    return SampleConfig(**document)


def find_seeds(input_base: Path, config: SampleConfig) -> list[int]:
    """Seeds present under input_base, sorted: the directories named `seed_directory` with a number for {seed}."""
    pattern = re.compile(re.escape(config.seed_directory).replace(re.escape("{seed}"), r"(\d+)"))
    matches = ((entry, pattern.fullmatch(entry.name)) for entry in input_base.iterdir())
    return sorted(int(match[1]) for entry, match in matches if match and entry.is_dir())


def read_generation_provenance(seed_directory: Path, config: SampleConfig) -> GenerationProvenance:
    """The multidetector-dataset commit and uncommitted changes from the seed's PROVENANCE file.

    The `uncommitted:` field is every non-blank line after it, kept as written: the leading space of a `git status
    --short` code is part of the code. A seed whose field is absent would look clean, so that is an error. Raises
    ValueError if the file is absent or has no `commit: <hash>` line or no `uncommitted:` line.
    """
    path = seed_directory / config.provenance_file
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as error:
        raise ValueError(f"{path}: provenance file is absent") from error
    commit = re.search(r"^commit:\s*([0-9a-f]+)\s*$", text, re.MULTILINE)
    if commit is None:
        raise ValueError(f"{path}: no 'commit: <hash>' line")
    lines = text.splitlines()
    if "uncommitted:" not in lines:
        raise ValueError(f"{path}: no 'uncommitted:' line")
    changes = [line for line in lines[lines.index("uncommitted:") + 1 :] if line.strip()]
    return GenerationProvenance(commit[1], "\n".join(changes))
