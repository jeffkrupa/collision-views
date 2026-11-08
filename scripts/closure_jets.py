#!/usr/bin/env python
"""Physics closure of the jet table against the lead's numbers on the test seed (docs/BRIEF.md, "Physics closure").

Prints a markdown table of each number as measured, beside the brief's value and the definition giving it. The input
is a sample's output directory after `colviews convert`, `pair`, `build truth` and `build jets`. pT in GeV.

A matched jet has a truth partner with pT > 30 GeV and |eta| < 2.5, by one of two definitions:
- the jet table's pairs: views/jets rows joined on (seed, event_number, pair_id), one-to-one within delta R < 0.3 (D20);
- nearest reco jet: for each such truth jet, its nearest jet in the source file's full jet list within delta R < 0.3.
  A reco jet can then serve two truth jets.
Only the CMS response depends on the choice, through one CMS jet that is nearest to two truth jets: nearest matching
reproduces the brief's 1.017 and the jet table's own pairs give 1.015. Both rows are printed.

Usage:
    PYTHONPATH=src python scripts/closure_jets.py <sample output directory>
"""

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import awkward as ak
import numpy as np

from colviews.links import delta_r_match

SEED = 1001341  # the brief's numbers are measured on this seed only
TRUTH_PT_MIN = 30.0  # GeV
TRUTH_ABS_ETA_MAX = 2.5
NEAREST_MATCH_MAX_DELTA_R = 0.3  # the brief's pairing distance
CONSTITUENT_LISTS = {"atlas_physlite": ("flow_element_charged", "flow_element_neutral"), "cms_nano": ("pf_candidate",)}


@dataclass(frozen=True)
class Measurement:
    """One number of the closure table beside the brief's value."""

    quantity: str
    definition: str
    measured: float
    brief: float
    decimals: int  # of the brief's quoted value
    n: int  # jets or events behind the number

    @property
    def reproduced(self) -> bool:
        """True when the measured value rounds to the brief's at the brief's precision."""
        return round(self.measured, self.decimals) == self.brief


def _float64(column: ak.Array) -> np.ndarray:
    return np.asarray(ak.to_numpy(column, allow_missing=False), dtype=np.float64)


def _jet_rows(sample_directory: Path, side: str) -> ak.Array:
    """The views/jets rows of the test seed for one side: 'truth' or a reco source name."""
    return ak.from_parquet(sample_directory / "views" / "jets" / side / f"seed{SEED}.parquet")


def _events_by_number(sample_directory: Path, source: str) -> ak.Array:
    """One converted file of the test seed, in increasing event number: each source's file order differs."""
    events = ak.from_parquet(sample_directory / source / f"seed{SEED}.parquet")
    return events[ak.argsort(events.event_number)]


def _is_selected(truth_jets: ak.Array) -> ak.Array:
    """True for truth jets with pT > 30 GeV and |eta| < 2.5, of the same shape as the jets' columns."""
    return (truth_jets.pt > TRUTH_PT_MIN) & (np.abs(truth_jets.eta) < TRUTH_ABS_ETA_MAX)


def _matched_rows(truth_rows: ak.Array, reco_rows: ak.Array) -> tuple[ak.Array, ak.Array]:
    """(reco rows, their truth rows), row by row, for reco rows paired with a selected truth jet in the jet table.

    The join key is (seed, event_number, pair_id), docs/DECISIONS.md D20; pair_id -1 means no truth partner.
    """
    def keys(rows: ak.Array) -> zip:
        return zip(rows.seed.tolist(), rows.event_number.tolist(), rows.pair_id.tolist(), strict=True)

    truth_row_of_key = {key: row for row, key in enumerate(keys(truth_rows))}
    paired = reco_rows[reco_rows.pair_id >= 0]
    partners = truth_rows[np.array([truth_row_of_key[key] for key in keys(paired)], dtype=np.int64)]
    is_selected = _is_selected(partners)
    return paired[is_selected], partners[is_selected]


def _mean_response(reco_rows: ak.Array, truth_rows: ak.Array) -> float:
    """Mean of reco pt / truth pt, row by row."""
    return float(np.mean(_float64(reco_rows.pt) / _float64(truth_rows.pt)))


def _mean_constituents(reco_rows: ak.Array, lists: tuple[str, ...]) -> float:
    """Mean per jet of the members with is_constituent true, counted over the given lists of that jet."""
    return float(np.mean(sum(ak.to_numpy(ak.sum(reco_rows[name].is_constituent, axis=1)) for name in lists)))


def _nearest_jet_response(truth_jets: ak.Array, jets: ak.Array) -> tuple[float, int]:
    """(mean reco pt / truth pt, number of truth jets) when each selected truth jet takes its nearest jet in `jets`.

    Both are var * record, one list per event, in the same event order. Jets are matched strictly within delta R < 0.3
    of the truth jet; the same reco jet can be the nearest for several truth jets.
    """
    position, _ = delta_r_match(truth_jets.eta, truth_jets.phi, jets.eta, jets.phi, NEAREST_MATCH_MAX_DELTA_R)
    matched = _is_selected(truth_jets) & (position >= 0)
    reco_pt = ak.flatten(jets.pt[position[matched]])
    truth_pt = ak.flatten(truth_jets.pt[matched])
    return float(np.mean(_float64(reco_pt) / _float64(truth_pt))), len(truth_pt)


def _leading_jet_pt(jets: ak.Array) -> np.ndarray:
    """The highest jet pT of each event; PHYSLITE jets are not stored in pT order. Every event must hold a jet."""
    return _float64(ak.max(jets.pt, axis=1))


def measure_closure(sample_directory: Path) -> dict[str, Measurement]:
    """The closure table for a sample's output directory on the test seed, keyed by a short name per quantity."""
    truth_rows = _jet_rows(sample_directory, "truth")
    atlas_rows, atlas_partners = _matched_rows(truth_rows, _jet_rows(sample_directory, "atlas_physlite"))
    cms_rows, cms_partners = _matched_rows(truth_rows, _jet_rows(sample_directory, "cms_nano"))

    truth_events = _events_by_number(sample_directory, "truth")
    atlas_jets = _events_by_number(sample_directory, "atlas_physlite").jet
    cms_events = _events_by_number(sample_directory, "cms_nano")
    if not ak.all(truth_events.event_number == cms_events.event_number):
        raise ValueError("the truth and CMS files do not hold the same events")
    cms_nearest, n_cms_nearest = _nearest_jet_response(truth_events.truth_jet, cms_events.jet)

    selected_truth_rows = truth_rows[_is_selected(truth_rows)]
    table_pairs = "views/jets rows, one-to-one pairs (seed, event_number, pair_id)"
    atlas_lists, cms_lists = CONSTITUENT_LISTS["atlas_physlite"], CONSTITUENT_LISTS["cms_nano"]
    constituents = "mean count of is_constituent true, over "
    return {
        "atlas_response": Measurement(
            "ATLAS matched-jet response", f"mean reco pt / truth pt, {table_pairs}",
            _mean_response(atlas_rows, atlas_partners), 0.969, 3, len(atlas_rows),
        ),
        "cms_response_nearest_source_jet": Measurement(
            "CMS matched-jet response, nearest source jet (not the jet table's pairs)",
            "mean reco pt / truth pt, nearest reco jet of the source list, dR < 0.3",
            cms_nearest, 1.017, 3, n_cms_nearest,
        ),
        "cms_response_jet_table": Measurement(
            "CMS matched-jet response, the jet table's own pairs", f"mean reco pt / truth pt, {table_pairs}",
            _mean_response(cms_rows, cms_partners), 1.017, 3, len(cms_rows),
        ),
        "atlas_constituents": Measurement(
            "ATLAS mean constituents per matched jet", constituents + ", ".join(atlas_lists),
            _mean_constituents(atlas_rows, atlas_lists), 17.9, 1, len(atlas_rows),
        ),
        "cms_constituents": Measurement(
            "CMS mean constituents per matched jet", constituents + ", ".join(cms_lists),
            _mean_constituents(cms_rows, cms_lists), 21.4, 1, len(cms_rows),
        ),
        "truth_constituents": Measurement(
            "Truth mean constituents", "mean length of `particle`, over all selected truth jets, matched or not",
            float(np.mean(ak.to_numpy(ak.num(selected_truth_rows.particle)))), 18.3, 1, len(selected_truth_rows),
        ),
        "leading_jet_correlation": Measurement(
            "Leading-jet pT correlation, ATLAS vs CMS", "Pearson r over the events, full jet lists of the source files",
            float(np.corrcoef(_leading_jet_pt(atlas_jets), _leading_jet_pt(cms_events.jet))[0, 1]), 0.95, 2,
            len(cms_events),
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Closure of the jet table against the lead's numbers.")
    parser.add_argument("sample_directory", type=Path, help="<out>/<sample>, after pair, build truth and build jets")
    args = parser.parse_args(argv)

    print("| Quantity | Measured | Brief | Reproduced | n | Definition |")
    print("|---|---|---|---|---|---|")
    for row in measure_closure(args.sample_directory).values():
        status = "yes" if row.reproduced else "no"
        print(f"| {row.quantity} | {row.measured:.4f} | {row.brief} | {status} | {row.n} | {row.definition} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
