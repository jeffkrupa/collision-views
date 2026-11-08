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
from colviews.writers.parquet import read_file_metadata, write_chunks

DEFAULT_SAMPLE = "prod100k_v1_ttbar_13TeV"
STEP_SIZE = 1000  # the default of `colviews convert`: the whole test seed is one chunk
MODES = ("read_only", "read_write")
EVENTS_FOR_GB_PROJECTION = 500_000
BYTES_PER_GB = 1e9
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


def _float32_canonical_fields(record: ak.Array) -> list[str]:
    """The float32 canonical fields of a record (`event` or a collection); `raw` is not canonical."""
    return [
        name
        for name in ak.fields(record)
        if name != "raw" and ak.flatten(record[name], axis=None).layout.dtype == np.dtype("float32")
    ]


def _as_float16(values: ak.Array) -> ak.Array:
    """float16 of `values`. Rounding reaches inf at |value| >= 65520 (the largest finite float16 is 65504), silently:
    _float16_lost_values counts it."""
    with np.errstate(over="ignore"):
        return ak.values_astype(values, np.float16)


def _float16_lost_values(events: ak.Array) -> dict[str, int]:
    """How many float32 canonical values float16 cannot hold: finite ones that become inf, and non-zero ones that are
    flushed to 0 (|value| <= 2**-25)."""
    became_inf = flushed_to_zero = 0
    for field in ak.fields(events):
        for name in _float32_canonical_fields(events[field]):
            values = ak.to_numpy(ak.flatten(events[field][name], axis=None))
            converted = ak.to_numpy(ak.flatten(_as_float16(events[field][name]), axis=None))
            became_inf += int(np.count_nonzero(np.isinf(converted) & np.isfinite(values)))
            flushed_to_zero += int(np.count_nonzero((converted == 0) & (values != 0)))
    return {"became_inf": became_inf, "flushed_to_zero": flushed_to_zero}


def _float32_canonical_fields_as_float16(events: ak.Array) -> ak.Array:
    """`events` with the float32 canonical fields of `event` and of every collection as float16; `raw` is unchanged."""
    for field in ak.fields(events):
        record = events[field]
        if not ak.fields(record):  # a top-level scalar: seed, event_number, entry
            continue
        columns = {name: record[name] for name in ak.fields(record)}
        columns |= {name: _as_float16(record[name]) for name in _float32_canonical_fields(record)}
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
) -> tuple[dict[str, dict[str, dict]], dict[str, dict[str, int]]]:
    """(variant -> source -> sizes in bytes per event, source -> _float16_lost_values).

    The sizes are `collections` (field -> compressed and uncompressed column chunks), `column_chunks` (their sum, which
    excludes the Parquet footer), `file_size` (of the whole file on disk, with footer and magic) and `events_in_file`.
    Every variant is written with the full file's provenance, so that the footers are comparable.
    """
    config = load_sample(sample)
    sizes: dict[str, dict[str, dict]] = {variant: {} for variant in VARIANTS}
    float16_lost = {}
    variant_directory = work_directory / "size_variants"
    variant_directory.mkdir(parents=True, exist_ok=True)
    for source in config.sources:
        converted = next((converted_directory / sample / source).glob("seed*.parquet"))
        events = ak.from_parquet(converted)
        float16_lost[source] = _float16_lost_values(events)
        for variant in VARIANTS:
            if variant == "full":
                path = converted
            else:
                path = variant_directory / f"{source}.{variant}.parquet"
                write_chunks([VARIANT_TRANSFORMS[variant](events, source)], path, read_file_metadata(converted))
            columns, n_events = _column_sizes(path)
            collections = {
                field: {kind: value / n_events for kind, value in by_kind.items()} for field, by_kind in columns.items()
            }
            sizes[variant][source] = {
                "collections": collections,
                "column_chunks": {
                    kind: sum(by_field[kind] for by_field in collections.values())
                    for kind in ("compressed", "uncompressed")
                },
                "file_size": path.stat().st_size / n_events,
                "events_in_file": n_events,
            }
            if variant != "full":
                path.unlink(missing_ok=True)
    return sizes, float16_lost


def _grand_totals(sizes: dict[str, dict[str, dict]]) -> dict[str, dict[str, dict[str, float]]]:
    """Variant -> the sizes summed over the sources, in bytes per event and in GB (1e9 bytes) per 500k events."""
    totals = {}
    for variant in VARIANTS:
        per_source = sizes[variant].values()
        bytes_per_event = {
            "file_size": sum(entry["file_size"] for entry in per_source),
            "column_chunks_compressed": sum(entry["column_chunks"]["compressed"] for entry in per_source),
            "column_chunks_uncompressed": sum(entry["column_chunks"]["uncompressed"] for entry in per_source),
        }
        totals[variant] = {
            "bytes_per_event": bytes_per_event,
            "gb_per_500k_events": {
                kind: value * EVENTS_FOR_GB_PROJECTION / BYTES_PER_GB for kind, value in bytes_per_event.items()
            },
        }
    return totals


def _markdown_report(
    machine: dict[str, str],
    throughput: dict,
    sizes: dict,
    float16_lost: dict[str, dict[str, int]],
    n_runs: int,
    work_directory: Path,
) -> str:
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
        f"Interpreter start-up and imports are excluded. Parquet is written to {work_directory}.",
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

    def pair(entry: dict[str, float]) -> str:
        return f"{entry['compressed']:.0f} / {entry['uncompressed']:.0f}"

    sources = list(sizes["full"])
    events_in_file = sizes["full"][sources[0]]["events_in_file"]
    lines += [
        "",
        "## Size per event in bytes (compressed / uncompressed)",
        "",
        "The file size includes the Parquet footer and magic, which grow with the columns and row groups and not with",
        f"the events: its per-event value holds for files of {events_in_file} events, as here.",
        "",
    ]
    for source in sources:
        by_variant = [sizes[variant][source] for variant in VARIANTS]
        fields = sorted({field for entry in by_variant for field in entry["collections"]})
        lines += [f"### {source}", "", "| collection | " + " | ".join(VARIANT_TITLES[v] for v in VARIANTS) + " |"]
        lines.append("|---|" + "---|" * len(VARIANTS))
        for field in fields:
            lines.append(f"| {field} | " + " | ".join(pair(entry["collections"][field]) for entry in by_variant) + " |")
        column_chunks = " | ".join(pair(entry["column_chunks"]) for entry in by_variant)
        lines.append(f"| **total, column chunks, excluding footer** | {column_chunks} |")
        file_size = " | ".join(f"{entry['file_size']:.0f}" for entry in by_variant)
        lines.append(f"| **file size on disk, including footer** | {file_size} |")
        lines.append("")

    lines += [
        "## Grand total across the three sources, per variant",
        "",
        f"GB is 1e9 bytes, projected to {EVENTS_FOR_GB_PROJECTION} events from the per-event values.",
        "",
        "| variant | file size: bytes/event | GB per 500k | column chunks compressed: bytes/event | GB per 500k "
        "| column chunks uncompressed: bytes/event | GB per 500k |",
        "|---|---|---|---|---|---|---|",
    ]
    for variant, total in _grand_totals(sizes).items():
        cells = [
            f"{total['bytes_per_event'][kind]:.0f} | {total['gb_per_500k_events'][kind]:.1f}"
            for kind in ("file_size", "column_chunks_compressed", "column_chunks_uncompressed")
        ]
        lines.append(f"| {VARIANT_TITLES[variant]} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## float16 what-if: values float16 cannot hold",
        "",
        "Counted on the float32 canonical fields, the ones the variant converts. `raw` is unchanged.",
        "",
        "| source | finite values that became inf | non-zero values flushed to 0 |",
        "|---|---|---|",
    ]
    for source, lost in float16_lost.items():
        lines.append(f"| {source} | {lost['became_inf']} | {lost['flushed_to_zero']} |")
    total_inf = sum(lost["became_inf"] for lost in float16_lost.values())
    total_flushed = sum(lost["flushed_to_zero"] for lost in float16_lost.values())
    lines += [f"| **total** | {total_inf} | {total_flushed} |", ""]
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
    sizes, float16_lost = _measure_sizes(args.sample, args.work_directory, converted)
    machine["loadavg_at_end"] = Path("/proc/loadavg").read_text().strip()
    print(_markdown_report(machine, throughput, sizes, float16_lost, args.runs, args.work_directory))
    results = {
        "machine": machine,
        "runs": args.runs,
        "throughput": throughput,
        "sizes": sizes,
        "grand_total": _grand_totals(sizes),
        "float16_lost_values": float16_lost,
    }
    args.json.write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
