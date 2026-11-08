#!/usr/bin/env python
"""M1 measurements for the lead's report (docs/specs/T8-event-view.md), on the test seed.

Throughput: events/s on one core, read only and read + write, per source and summed over the three sources. Each
measurement is a fresh process pinned with taskset to one CPU, timing only the reading and writing (not interpreter
start-up and imports). Each run is repeated --runs times; the median is quoted with min and max as the spread.

Size per event, in bytes: per source and per collection, compressed and uncompressed (from the Parquet metadata), for
the full conversion and for the what-if variants of the spec. The variants are for measurement only: they are not
options of `colviews convert`. Filtering does not renumber link columns, which does not change their stored width.

Output: a markdown table on stdout, and the same numbers as JSON at --json. Says which machine and load it ran on.

Usage:
    PYTHONPATH=src python scripts/measure_m1.py --seed-directory <seed dir> --work-directory <dir> --json <file>
"""

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import awkward as ak
import numpy as np
import pyarrow.parquet as pq

from colviews.cli import main as colviews_main
from colviews.samples import load_sample
from colviews.schema import load_schema
from colviews.sources import READERS
from colviews.writers.parquet import write_chunks

DEFAULT_SAMPLE = "prod100k_v1_ttbar_13TeV"
STEP_SIZE = 1000  # the default of `colviews convert`: the whole test seed is one chunk
MODES = ("read_only", "read_write")
VARIANTS = ("full", "pv_charged", "pv_charged_suppressed_neutrals", "no_raw", "float16")
VARIANT_TITLES = {
    "full": "full",
    "pv_charged": "PV-associated charged",
    "pv_charged_suppressed_neutrals": "PV-associated charged, suppressed neutrals",
    "no_raw": "no raw",
    "float16": "float16 (what-if)",
}


def _most_idle_allowed_cpu() -> int:
    """The CPU this process may run on with the lowest load over a one-second sample of /proc/stat."""
    allowed = os.sched_getaffinity(0)

    def busy_and_total() -> dict[int, tuple[int, int]]:
        counters = {}
        for line in Path("/proc/stat").read_text().splitlines():
            label, *fields = line.split()
            if label.startswith("cpu") and label != "cpu" and int(label[3:]) in allowed:
                values = list(map(int, fields))
                idle = values[3] + values[4]  # idle + iowait
                counters[int(label[3:])] = (sum(values) - idle, sum(values))
        return counters

    before = busy_and_total()
    time.sleep(1.0)
    after = busy_and_total()
    return min(allowed, key=lambda cpu: (after[cpu][0] - before[cpu][0]) / max(1, after[cpu][1] - before[cpu][1]))


def _machine_description(cpu: int) -> dict[str, str]:
    cpuinfo = Path("/proc/cpuinfo").read_text().splitlines()
    model = next((line.split(":", 1)[1].strip() for line in cpuinfo if "model name" in line), "unknown")
    return {
        "host": platform.node(),
        "cpu_model": model,
        "cpu_pinned": str(cpu),
        "logical_cpus_allowed": str(len(os.sched_getaffinity(0))),
        "loadavg_at_start": Path("/proc/loadavg").read_text().strip(),
    }


def _measure_worker(source: str, mode: str, input_path: Path, output_path: Path) -> None:
    """Runs in a pinned process: prints the elapsed seconds of reading (and writing) one source as JSON."""
    schema = load_schema(source)
    start = time.perf_counter()
    if mode == "read_only":
        n_events = sum(len(chunk) for chunk in READERS[source](str(input_path), schema, STEP_SIZE))
    else:
        n_events = write_chunks(READERS[source](str(input_path), schema, STEP_SIZE), output_path, {})
    print(json.dumps({"seconds": time.perf_counter() - start, "n_events": n_events}))


def _run_worker(cpu: int, source: str, mode: str, input_path: Path, output_path: Path) -> dict[str, float]:
    command = [
        "taskset", "-c", str(cpu),
        sys.executable, __file__, "--worker", source, mode, str(input_path), str(output_path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=True)
    return json.loads(completed.stdout.strip().splitlines()[-1])


def _measure_throughput(
    sample: str, seed_directory: Path, work_directory: Path, cpu: int, n_runs: int
) -> dict[str, dict[str, dict[str, float]]]:
    """Per source and mode, median, min and max events/s of n_runs; the same for the sum over the three sources."""
    config = load_sample(sample)
    temporary = work_directory / "throughput"
    temporary.mkdir(parents=True, exist_ok=True)

    seconds: dict[str, dict[str, list[float]]] = {source: {mode: [] for mode in MODES} for source in config.sources}
    n_events = {}
    for _ in range(n_runs):
        for source, input_file in config.sources.items():
            for mode in MODES:
                output = temporary / f"{source}.{mode}.parquet"
                result = _run_worker(cpu, source, mode, seed_directory / input_file, output)
                seconds[source][mode].append(result["seconds"])
                n_events[source] = result["n_events"]
                output.unlink(missing_ok=True)

    def summary(events: int, per_run_seconds: list[float]) -> dict[str, float]:
        rates = sorted(events / elapsed for elapsed in per_run_seconds)
        median = statistics.median(rates)
        return {"median": median, "min": rates[0], "max": rates[-1], "relative_spread": (rates[-1] - rates[0]) / median}

    result: dict[str, dict[str, dict[str, float]]] = {}
    for source in config.sources:
        result[source] = {mode: summary(n_events[source], seconds[source][mode]) for mode in MODES}
        for mode in MODES:
            result[source][mode]["median_seconds"] = statistics.median(seconds[source][mode])
    result["total_one_seed"] = {}
    for mode in MODES:
        per_run_totals = [sum(seconds[source][mode][run] for source in config.sources) for run in range(n_runs)]
        one_seed_events = max(n_events.values())  # the three sources hold the same events of the seed
        result["total_one_seed"][mode] = summary(one_seed_events, per_run_totals)
        result["total_one_seed"][mode]["median_seconds"] = statistics.median(per_run_totals)
    return result


def _column_sizes(path: Path) -> tuple[dict[str, dict[str, int]], int]:
    """(per top-level field: compressed and uncompressed bytes, summed over row groups and columns; number of rows)."""
    metadata = pq.ParquetFile(path).metadata
    sizes: dict[str, dict[str, int]] = defaultdict(lambda: {"compressed": 0, "uncompressed": 0})
    for group in range(metadata.num_row_groups):
        row_group = metadata.row_group(group)
        for index in range(row_group.num_columns):
            column = row_group.column(index)
            field = column.path_in_schema.split(".")[0]
            sizes[field]["compressed"] += column.total_compressed_size
            sizes[field]["uncompressed"] += column.total_uncompressed_size
    return dict(sizes), metadata.num_rows


def _pv_charged_only(events: ak.Array, source: str) -> ak.Array:
    """Charged candidates kept only when PV-associated (ATLAS: chsg_matched_to_pv; CMS: PUPPI weight > 0); neutrals
    kept."""
    if source == "atlas_physlite":
        charged = events.flow_element_charged
        return ak.with_field(events, charged[charged.chsg_matched_to_pv != 0], "flow_element_charged")
    if source == "cms_nano":
        candidates = events.pf_candidate
        keep = (candidates.charge == 0) | (candidates.puppi_weight > 0)
        return ak.with_field(events, candidates[keep], "pf_candidate")
    return events  # HepMC has no reconstructed candidates


def _pv_charged_suppressed_neutrals(events: ak.Array, source: str) -> ak.Array:
    """As _pv_charged_only, and neutrals kept only when suppressed (ATLAS: cssk_pt > 0; CMS: PUPPI weight > 0)."""
    events = _pv_charged_only(events, source)
    if source == "atlas_physlite":
        neutral = events.flow_element_neutral
        return ak.with_field(events, neutral[neutral.cssk_pt > 0], "flow_element_neutral")
    if source == "cms_nano":
        candidates = events.pf_candidate
        return ak.with_field(events, candidates[candidates.puppi_weight > 0], "pf_candidate")
    return events


def _without_raw(events: ak.Array) -> ak.Array:
    """`events` with the `raw` record of every collection and of `event` removed."""
    for field in ak.fields(events):
        if "raw" in ak.fields(events[field]):
            events = ak.with_field(events, ak.without_field(events[field], "raw"), field)
    return events


def _float32_canonical_fields_as_float16(events: ak.Array) -> ak.Array:
    """`events` with the float32 canonical fields of `event` and of every collection as float16; `raw` is unchanged."""

    def is_float32(values: ak.Array) -> bool:
        return ak.flatten(values, axis=None).layout.dtype == np.dtype("float32")

    def as_float16(values: ak.Array) -> ak.Array:
        with np.errstate(over="ignore"):  # |value| > 65504 becomes inf: one ATLAS truth_vertex.t on the test seed
            return ak.values_astype(values, np.float16)

    for field in ak.fields(events):
        record = events[field]
        if not ak.fields(record):  # a top-level scalar: seed, event_number, entry
            continue
        columns = {
            name: as_float16(record[name]) if name != "raw" and is_float32(record[name]) else record[name]
            for name in ak.fields(record)
        }
        events = ak.with_field(events, ak.zip(columns, depth_limit=record.ndim), field)
    return events


VARIANT_TRANSFORMS = {
    "pv_charged": _pv_charged_only,
    "pv_charged_suppressed_neutrals": _pv_charged_suppressed_neutrals,
    "no_raw": lambda events, _source: _without_raw(events),
    "float16": lambda events, _source: _float32_canonical_fields_as_float16(events),
}


def _measure_sizes(
    sample: str, work_directory: Path, converted_directory: Path
) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    """Variant -> source -> field (or _total) -> compressed and uncompressed bytes per event."""
    config = load_sample(sample)
    result: dict[str, dict[str, dict[str, dict[str, float]]]] = {variant: {} for variant in VARIANTS}
    variant_directory = work_directory / "size_variants"
    variant_directory.mkdir(parents=True, exist_ok=True)
    for source in config.sources:
        converted = next((converted_directory / sample / source).glob("seed*.parquet"))
        events = ak.from_parquet(converted)
        for variant in VARIANTS:
            if variant == "full":
                path = converted
            else:
                path = variant_directory / f"{source}.{variant}.parquet"
                write_chunks([VARIANT_TRANSFORMS[variant](events, source)], path, {})
            sizes, n_events = _column_sizes(path)
            per_event = {
                field: {kind: value / n_events for kind, value in by_kind.items()} for field, by_kind in sizes.items()
            }
            per_event["_total"] = {
                kind: sum(by_field[kind] for by_field in per_event.values()) for kind in ("compressed", "uncompressed")
            }
            result[variant][source] = per_event
            if variant != "full":
                path.unlink(missing_ok=True)
    return result


def _markdown_report(machine: dict[str, str], throughput: dict, sizes: dict, n_runs: int) -> str:
    def rate(entry: dict[str, float]) -> str:
        spread = f"spread {entry['relative_spread']:.0%}"
        return f"{entry['median']:.1f} ({entry['min']:.1f} to {entry['max']:.1f}, {spread})"

    lines = [
        "## Machine and load",
        "",
        *[f"- {key}: {value}" for key, value in machine.items()],
        "",
        f"## Throughput: events/s on one core (median and range of {n_runs} runs; taskset to one CPU)",
        "",
        "Interpreter start-up and imports are excluded. Parquet is written to the work directory (Lustre scratch).",
        "",
        "| source | read only | read + write |",
        "|---|---|---|",
    ]
    for source in [key for key in throughput if key != "total_one_seed"] + ["total_one_seed"]:
        name = "total one seed (3 sources)" if source == "total_one_seed" else source
        lines.append(f"| {name} | {rate(throughput[source]['read_only'])} | {rate(throughput[source]['read_write'])} |")

    lines += ["", "Median seconds for the whole seed:", ""]
    lines += [
        f"- {source} read only {throughput[source]['read_only']['median_seconds']:.3f} s, "
        f"read + write {throughput[source]['read_write']['median_seconds']:.3f} s"
        for source in throughput
    ]

    lines += ["", "## Size per event in bytes (compressed / uncompressed)", ""]
    sources = list(sizes["full"])
    for source in sources:
        fields = sorted({field for variant in VARIANTS for field in sizes[variant][source] if field != "_total"})
        lines += [f"### {source}", "", "| collection | " + " | ".join(VARIANT_TITLES[v] for v in VARIANTS) + " |"]
        lines.append("|---|" + "---|" * len(VARIANTS))
        for field in [*fields, "_total"]:
            cells = []
            for variant in VARIANTS:
                entry = sizes[variant][source].get(field)
                cells.append(f"{entry['compressed']:.0f} / {entry['uncompressed']:.0f}" if entry else "-")
            name = "**total**" if field == "_total" else field
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        source, mode, input_path, output_path = sys.argv[2:]
        _measure_worker(source, mode, Path(input_path), Path(output_path))
        return 0

    parser = argparse.ArgumentParser(description="M1 throughput and size measurements on the test seed.")
    parser.add_argument("--seed-directory", type=Path, required=True, help="the staged test seed directory")
    parser.add_argument("--work-directory", type=Path, required=True, help="for converted and temporary files")
    parser.add_argument("--json", type=Path, required=True, help="where to write the results as JSON")
    parser.add_argument("--sample", default=DEFAULT_SAMPLE, help="sample config name")
    parser.add_argument("--runs", type=int, default=5, help="runs per measurement, at least 3 (default 5)")
    parser.add_argument("--cpu", type=int, help="CPU to pin to (default: the most idle CPU this process may use)")
    args = parser.parse_args()
    if args.runs < 3:
        parser.error("--runs must be at least 3")

    cpu = args.cpu if args.cpu is not None else _most_idle_allowed_cpu()
    machine = _machine_description(cpu)
    args.work_directory.mkdir(parents=True, exist_ok=True)

    converted = args.work_directory / "converted"
    arguments = [
        "convert", args.sample, "--input-base", str(args.seed_directory.parent),
        "--seeds", args.seed_directory.name.removeprefix("seed"), "--out", str(converted),
    ]
    if colviews_main(arguments) != 0:
        raise RuntimeError("colviews convert failed")

    throughput = _measure_throughput(args.sample, args.seed_directory, args.work_directory, cpu, args.runs)
    sizes = _measure_sizes(args.sample, args.work_directory, converted)
    machine["loadavg_at_end"] = Path("/proc/loadavg").read_text().strip()
    report = _markdown_report(machine, throughput, sizes, args.runs)
    print(report)
    results = {"machine": machine, "runs": args.runs, "throughput": throughput, "sizes": sizes}
    args.json.write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
