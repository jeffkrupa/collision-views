"""scripts/measure_m1.py: the float16 loss counts, the grand totals, and the sizes measured on the test seed."""

import importlib.util
from pathlib import Path

import awkward as ak
import numpy as np
import pytest

SAMPLE_NAME = "prod100k_v1_ttbar_13TeV"
SEED = 1001341
SOURCES = ("hepmc3", "atlas_physlite", "cms_nano")

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "measure_m1.py"
_spec = importlib.util.spec_from_file_location("measure_m1", _SCRIPT)
measure_m1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(measure_m1)


def _float32(*values: float) -> np.ndarray:
    return np.array(values, dtype=np.float32)


def _events(particle_pt: np.ndarray, rho: np.ndarray) -> ak.Array:
    """Two events, the last particle in the second one. Every `raw` value and the float64 event field are ones float16
    could not hold, and must not be counted."""
    n_particles = len(particle_pt)
    counts = [n_particles - 1, 1]
    raw_pt = np.tile(_float32(7e4, 1e-9), n_particles // 2 + 1)[:n_particles]
    return ak.zip(
        {
            "event_number": np.array([1, 2], dtype=np.int64),
            "event": ak.zip(
                {
                    "rho": rho,
                    "weight": np.array([7e4, 1e-9], dtype=np.float64),
                    "raw": ak.zip({"native": _float32(7e4, 1e-9)}),
                },
                depth_limit=1,
            ),
            "particle": ak.zip(
                {"pt": ak.unflatten(particle_pt, counts), "raw": ak.zip({"native": ak.unflatten(raw_pt, counts)})},
                depth_limit=2,
            ),
        },
        depth_limit=1,
    )


def test_float16_lost_values_counts_inf_and_flushed_values_of_every_record():
    events = _events(_float32(7e4, 1e-9, np.nan, 0.0, np.inf, 1.0), rho=_float32(7e4, 1e-9))
    assert measure_m1._float16_lost_values(events) == {"became_inf": 2, "flushed_to_zero": 2}


def test_float16_lost_values_does_not_count_nan_zero_infinite_ordinary_or_raw_values():
    events = _events(_float32(np.nan, 0.0, np.inf, 1.0), rho=_float32(1.0, 2.0))
    assert measure_m1._float16_lost_values(events) == {"became_inf": 0, "flushed_to_zero": 0}


@pytest.mark.parametrize(
    ("value", "became_inf", "flushed_to_zero"),
    [
        (7e4, 1, 0),
        (-7e4, 1, 0),
        (65520.0, 1, 0),  # exactly halfway to the next power of two, which rounds to inf
        (65519.0, 0, 0),
        (65504.0, 0, 0),  # the largest finite float16
        (1e-9, 0, 1),
        (-1e-9, 0, 1),
        (2.0**-25, 0, 1),  # exactly halfway to the smallest float16, which rounds to 0
        (2.0**-24, 0, 0),  # the smallest float16
    ],
)
def test_float16_lost_values_thresholds(value, became_inf, flushed_to_zero):
    events = _events(_float32(value, 1.0), rho=_float32(1.0, 2.0))
    assert measure_m1._float16_lost_values(events) == {"became_inf": became_inf, "flushed_to_zero": flushed_to_zero}


def _size_entry(file_size: float, compressed: float, uncompressed: float) -> dict:
    return {"file_size": file_size, "column_chunks": {"compressed": compressed, "uncompressed": uncompressed}}


def test_grand_totals_sum_the_sources_per_variant_and_project_to_500k_events():
    sizes = {
        variant: {"first": _size_entry(1000.0, 900.0, 3000.0), "second": _size_entry(200.0, 150.0, 500.0)}
        for variant in measure_m1.VARIANTS
    }
    sizes["no_raw"]["first"] = _size_entry(10.0, 8.0, 20.0)

    totals = measure_m1._grand_totals(sizes)

    assert set(totals) == set(measure_m1.VARIANTS)
    assert totals["full"]["bytes_per_event"] == {
        "file_size": 1200.0,
        "column_chunks_compressed": 1050.0,
        "column_chunks_uncompressed": 3500.0,
    }
    assert totals["full"]["gb_per_500k_events"] == pytest.approx(
        {"file_size": 0.6, "column_chunks_compressed": 0.525, "column_chunks_uncompressed": 1.75}
    )
    assert totals["no_raw"]["bytes_per_event"] == {
        "file_size": 210.0,
        "column_chunks_compressed": 158.0,
        "column_chunks_uncompressed": 520.0,
    }
    assert totals["no_raw"]["gb_per_500k_events"] == pytest.approx(
        {"file_size": 0.105, "column_chunks_compressed": 0.079, "column_chunks_uncompressed": 0.26}
    )


@pytest.fixture(scope="module")
def measured(sample_output: Path, tmp_path_factory: pytest.TempPathFactory) -> tuple[dict, dict]:
    """(sizes, float16 losses) of the test seed's converted files."""
    return measure_m1._measure_sizes(SAMPLE_NAME, tmp_path_factory.mktemp("measure_sizes"), sample_output)


@pytest.mark.parametrize("source", SOURCES)
def test_measured_file_size_is_the_size_of_the_file_on_disk(measured, sample_output, source):
    sizes, _ = measured
    entry = sizes["full"][source]
    st_size = (sample_output / SAMPLE_NAME / source / f"seed{SEED}.parquet").stat().st_size
    assert entry["events_in_file"] == 100
    assert entry["file_size"] * entry["events_in_file"] == pytest.approx(st_size, abs=1e-6)


def test_measured_float16_losses_of_atlas(measured):
    _, float16_lost = measured
    assert float16_lost["atlas_physlite"] == {"became_inf": 1, "flushed_to_zero": 32114}
