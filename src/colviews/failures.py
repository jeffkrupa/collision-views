"""A seed that cannot be processed is left out and listed, and the others carry on (docs/DECISIONS.md, D27 and D28).

A failed seed leaves one file per stage, <sample directory>/failed/<stage>/seed<N>.txt. One file per seed, not one
shared list, because the batch step runs seeds of a sample concurrently. Its first line is `<ExceptionType>: <message>`,
on one line, and the traceback follows.
"""

import traceback
from collections.abc import Callable
from pathlib import Path

from colviews.writers.h5 import MissingFeatureError
from colviews.writers.parquet import atomic_output

STAGES = ("convert", "build_truth", "build_events", "build_jets", "export_jets")
EXIT_SEEDS_FAILED = 3  # exit status of a stage that finished with some seeds left out and some not


def record_path(sample_directory: Path, stage: str, seed: int) -> Path:
    """Where the record of one seed's failure at one stage is written."""
    return sample_directory / "failed" / stage / f"seed{seed}.txt"


def failed_seeds(sample_directory: Path, stage: str) -> list[int]:
    """The seeds with a record for `stage`, sorted. The temporary names of atomic_output end in .tmp, so no match."""
    records = (sample_directory / "failed" / stage).glob("seed*.txt")
    return sorted(int(path.stem.removeprefix("seed")) for path in records)


def _write_record(sample_directory: Path, stage: str, seed: int, failure: Exception) -> str:
    """Write the seed's record through atomic_output and return its first line."""
    first_line = f"{type(failure).__name__}: {' '.join(str(failure).split())}"  # a message can span lines (uproot's do)
    path = record_path(sample_directory, stage, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(path) as temporary:
        temporary.write_text("".join([first_line, "\n", *traceback.format_exception(failure)]), encoding="utf-8")
    return first_line


def attempt_seed(sample_directory: Path, stage: str, seed: int, work: Callable[[int], None]) -> str | None:
    """Run `work(seed)`, the seed's whole share of a stage. On success remove the seed's record for that stage, and
    return None; if `work` raises, write the record and return its first line.

    MissingFeatureError is a mistake in the export config, which only data can show, so it stops the run. The record is
    written after the `try`, so that an output disk which is full stops the run rather than listing every seed.
    """
    failure: Exception | None = None
    try:
        work(seed)
    except MissingFeatureError:
        raise
    except Exception as error:
        failure = error
    if failure is None:
        record_path(sample_directory, stage, seed).unlink(missing_ok=True)
        return None
    return _write_record(sample_directory, stage, seed, failure)
