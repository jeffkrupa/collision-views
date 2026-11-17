"""The padded h5 export of the jet table: fixed-size arrays with masks, for training (docs/DECISIONS.md, D18, D20).

One file per seed, derived from the Parquet jet table, which stays the store:

    /<side>/key/{seed, event_number, pair_id, jet_index}    shape (n_rows,)
    /<side>/jet/<feature>                                   shape (n_rows,)
    /<side>/event/<feature>                                 shape (n_rows,); reco sides only
    /<side>/<list>/<feature>                                shape (n_rows, max_members)
    /<side>/<list>/mask                                     bool, same shape; True where a member is present
    /<side>/<list>/n_total                                  int32, shape (n_rows,); members before truncation

Root attributes: the provenance keys of docs/DESIGN.md, n_paired (int64) and colviews.unexpected_missing (below). A
dotted feature name is a path into nested records; in the file its dots become underscores.

A missing value never stops the run (docs/DECISIONS.md, D27). A NaN or null in a feature declared nullable is written
as 0, with False in its companion bool `<feature>_valid` of the same shape. In any other feature, shifted and
significances included, it is also written as 0, with no companion, and counted: the root attribute
colviews.unexpected_missing is a JSON object, with sorted keys, from `<side>/<list or jet or event>/<feature>` (the
feature as named in the file) to the number of such entries in the file, and `{}` when there are none. Mistakes in the
configuration or in the structure of the input still raise: a feature that does not exist in the rows (as
MissingFeatureError), a key on two rows of a side; and load_jet_export_config raises for a `nullable` entry that names
no exported feature.

Row order is the pairing. On every side the first n_paired rows are the complete triplets, a truth jet with a partner on
every reconstruction side, and row i < n_paired of every side is the same triplet, ordered by (event_number, pair_id).
Each side's other rows follow, ordered by (event_number, jet_index). So [:n_paired] is the paired dataset, [:] of one
side is single-detector use, and permuting one side's first n_paired rows is the shuffled-partner ablation.

Everything experiment-specific is in views/jets_export.yaml.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import awkward as ak
import h5py
import numpy as np
import yaml

from colviews.writers.parquet import ABSENT_COLLECTIONS_KEY, atomic_output

_KEY_FIELDS = ("seed", "event_number", "pair_id", "jet_index")
_SORT_FIELD = "log_pt"  # every member list of the jet view has it
_ROWS_PER_CHUNK = 256
UNEXPECTED_MISSING_ATTRIBUTE = "colviews.unexpected_missing"


class MissingFeatureError(ValueError):
    """A feature of views/jets_export.yaml is not in the rows. A mistake in the configuration, which only data can show,
    so it stops the run rather than leaving a seed out (docs/DECISIONS.md, D28)."""


@dataclass(frozen=True)
class Shifted:
    """A float32 feature of a member list: value + add - event.<subtract_event>, from its jet row's event record, or
    value - event.<subtract_event> when `add` is None."""

    value: str  # a member feature
    add: str | None  # a member feature, in the units of `value`; None adds nothing
    subtract_event: str  # a field of the row's event record, in the units of `value`


@dataclass(frozen=True)
class Significance:
    """A float32 feature of a member list: value / error, or value / sqrt(variance[position])."""

    value: str  # the member feature divided, or a `shifted` entry of the same list
    error: str | None = None  # the member feature holding its uncertainty, in the units of `value`
    variance: str | None = None  # or a per-member vector whose entry `position` is the uncertainty squared
    position: int | None = None


@dataclass(frozen=True)
class MemberListExport:
    """One member list of a side."""

    max_members: int
    features: tuple[str, ...]
    nullable: frozenset[str] = frozenset()  # features, shifted and significances that may have no value (NaN or null)
    shifted: Mapping[str, Shifted] = field(default_factory=dict)  # computed first, so a significance can use one
    significances: Mapping[str, Significance] = field(default_factory=dict)


@dataclass(frozen=True)
class SideExport:
    """What one side exports. `event` is empty for the truth side, whose rows have no event record."""

    jet: tuple[str, ...]
    event: tuple[str, ...]
    lists: Mapping[str, MemberListExport]
    nullable: frozenset[str] = frozenset()  # jet and event features that may have no value (NaN or null)


@dataclass(frozen=True)
class JetExportConfig:
    """What views/jets_export.yaml declares: side (truth or a reco source name) -> what it exports."""

    sides: Mapping[str, SideExport]


def _parse_significance(name: str, entry: Mapping[str, Any]) -> Significance:
    if ("error" in entry) == ("variance" in entry):
        raise ValueError(f"views/jets_export.yaml: significance {name!r} needs exactly one of `error` and `variance`")
    if "variance" in entry:
        return Significance(entry["value"], variance=entry["variance"], position=entry["position"])
    return Significance(entry["value"], error=entry["error"])


def _parse_member_list(block: Mapping[str, Any]) -> MemberListExport:
    return MemberListExport(
        max_members=block["max_members"],
        features=tuple(block["features"]),
        nullable=frozenset(block.get("nullable", ())),
        shifted={
            name: Shifted(entry["value"], entry.get("add"), entry["subtract_event"])
            for name, entry in block.get("shifted", {}).items()
        },
        significances={
            name: _parse_significance(name, entry) for name, entry in block.get("significances", {}).items()
        },
    )


def load_jet_export_config() -> JetExportConfig:
    """Load the packaged views/jets_export.yaml. Raises ValueError if a key is missing or, naming side, list and name,
    if a `nullable` entry is not exported by its list or side."""
    document = yaml.safe_load((resources.files("colviews") / "views/jets_export.yaml").read_text(encoding="utf-8"))
    try:
        config = JetExportConfig(
            {
                side: SideExport(
                    jet=tuple(block["jet"]),
                    event=tuple(block.get("event", ())),
                    lists={name: _parse_member_list(entry) for name, entry in block["lists"].items()},
                    nullable=frozenset(block.get("nullable", ())),
                )
                for side, block in document.items()
            }
        )
    except (KeyError, TypeError) as error:
        raise ValueError(f"views/jets_export.yaml: missing {error}") from error
    _check_nullable_names(config)
    return config


def _check_nullable_names(config: JetExportConfig) -> None:
    """Raises ValueError naming side, list and name if a `nullable` entry is not exported by its list or side.

    A misspelt entry must not pass as a feature with no `_valid` flag, whose missing values are only counted.
    """
    for side, side_config in config.sides.items():
        unknown = sorted(side_config.nullable - {*side_config.jet, *side_config.event})
        if unknown:
            raise ValueError(f"{side}: nullable names {unknown}, not among its jet and event features")
        for name, member_list in side_config.lists.items():
            exported = {*member_list.features, *member_list.shifted, *member_list.significances}
            unknown = sorted(member_list.nullable - exported)
            if unknown:
                raise ValueError(f"{side}/{name}: nullable names {unknown}, not among its features")


def _row_order(rows: Mapping[str, ak.Array]) -> tuple[dict[str, np.ndarray], int]:
    """(side -> int64 positions of its rows in file order, n_paired), for the row order of the module docstring.

    A row belongs to a triplet through (seed, event_number, pair_id); a pair_id of -1 has no partner and never does.
    Raises ValueError if one side has a key twice, which would make the pairing ambiguous.
    """
    row_of_key: dict[str, dict[tuple[int, int, int], int]] = {}
    for side, side_rows in rows.items():
        keys = list(zip(side_rows.seed.tolist(), side_rows.event_number.tolist(), side_rows.pair_id.tolist()))
        row_of_key[side] = {key: row for row, key in enumerate(keys) if key[2] >= 0}
        if len(row_of_key[side]) != sum(key[2] >= 0 for key in keys):
            raise ValueError(f"{side}: a (seed, event_number, pair_id) appears on two rows")

    complete = sorted(set.intersection(*(set(of_side) for of_side in row_of_key.values())))
    order = {}
    for side, side_rows in rows.items():
        paired = np.array([row_of_key[side][key] for key in complete], dtype=np.int64)
        others = np.setdiff1d(np.arange(len(side_rows), dtype=np.int64), paired)
        others = others[
            np.lexsort(
                (
                    ak.to_numpy(side_rows.jet_index)[others],
                    ak.to_numpy(side_rows.event_number)[others],
                    ak.to_numpy(side_rows.seed)[others],
                )
            )
        ]
        order[side] = np.concatenate((paired, others))
    return order, len(complete)


def _column(records: ak.Array, name: str, where: str) -> ak.Array:
    """The field `name` of `records`, following dots into nested records. Raises MissingFeatureError naming `where` and
    `name`."""
    column = records
    for part in name.split("."):
        if part not in ak.fields(column):
            raise MissingFeatureError(f"{where}: no field {name!r}")
        column = column[part]
    return column


def _values_and_presence(column: ak.Array | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A one-dimensional column as (values, has_value), values in the column's own dtype and 0 where there is no value,
    which is a null or a NaN."""
    stored = ak.to_numpy(column, allow_missing=True)
    has_value = ~np.ma.getmaskarray(stored)
    values = np.array(np.ma.filled(stored, 0))
    if np.issubdtype(values.dtype, np.floating):
        has_value &= ~np.isnan(values)
        values[~has_value] = 0
    return values, has_value


def _counted_missing(where: str, name: str, has_value: np.ndarray) -> dict[str, int]:
    """{`where`/`name` as named in the file: the entries with no value}, or nothing if every entry has one."""
    n_missing = int(np.count_nonzero(~has_value))
    return {f"{where}/{name.replace('.', '_')}": n_missing} if n_missing else {}


def _float64(column: ak.Array) -> np.ndarray:
    """A one-dimensional column as float64, NaN where it is null."""
    return np.ma.filled(ak.to_numpy(column, allow_missing=True).astype(np.float64), np.nan)


def _shifted(rows: ak.Array, members: ak.Array, entry: Shifted, where: str) -> np.ndarray:
    """value + add - event.<subtract_event> of every member (without `add`, value - event.<subtract_event>), float64, in
    ak.flatten order; NaN if any input has none.

    rows: one per jet, each with its `event` record; members: var * record, the list of those rows.
    """
    value = _float64(ak.flatten(_column(members, entry.value, where)))
    if entry.add is not None:
        value = value + _float64(ak.flatten(_column(members, entry.add, where)))
    of_event = _float64(_column(rows, f"event.{entry.subtract_event}", where))
    return value - np.repeat(of_event, ak.to_numpy(ak.num(members)))


def _significance(
    members: ak.Array, entry: Significance, shifted: Mapping[str, np.ndarray], where: str,
) -> np.ndarray:
    """value / uncertainty of every member, float32, in ak.flatten order; NaN where the uncertainty is zero or not
    finite. Value and uncertainty must be in the same units, as views/jets_export.yaml declares. shifted: name -> flat
    float64 values of the list's `shifted` entries, any of which can be the value."""
    if entry.value in shifted:
        value = shifted[entry.value]
    else:
        value = _float64(ak.flatten(_column(members, entry.value, where)))
    if entry.error is not None:
        error = _float64(ak.flatten(_column(members, entry.error, where)))
    else:
        with np.errstate(invalid="ignore"):  # a negative variance gives NaN, an undefined uncertainty like a zero one
            error = np.sqrt(_float64(ak.flatten(_column(members, entry.variance, where))[:, entry.position]))
    significance = np.full(len(value), np.nan, dtype=np.float32)
    defined = np.isfinite(error) & (error != 0)
    significance[defined] = value[defined] / error[defined]
    return significance


def _write_dataset(group: h5py.Group, name: str, data: np.ndarray) -> None:
    """One gzip-compressed dataset, chunked along the rows. The first axis is resizable only so that a chunk can exist
    for zero rows. h5py stores no timestamp with track_times False, which byte-identical reruns need."""
    chunks = (max(min(len(data), _ROWS_PER_CHUNK), 1), *data.shape[1:])
    group.create_dataset(
        name.replace(".", "_"),
        data=data,
        chunks=chunks,
        maxshape=(None, *data.shape[1:]),
        compression="gzip",
        compression_opts=4,
        shuffle=True,
        track_times=False,
    )


def _write_one_per_row(
    group: h5py.Group, records: ak.Array, names: Sequence[str], nullable: frozenset[str], where: str,
) -> dict[str, int]:
    """The jet or event features: one value per row. Returns the counts of colviews.unexpected_missing."""
    unexpected_missing: dict[str, int] = {}
    for name in names:
        values, has_value = _values_and_presence(_column(records, name, where))
        _write_dataset(group, name, values)
        if name in nullable:
            _write_dataset(group, f"{name}_valid", has_value)
        else:
            unexpected_missing |= _counted_missing(where, name, has_value)
    return unexpected_missing


def _write_member_list(
    group: h5py.Group, rows: ak.Array, list_name: str, config: MemberListExport, side: str,
) -> dict[str, int]:
    """One list: members sorted by decreasing log_pt (NaN or null last, ties in source order), truncated to max_members.

    rows: the side's rows in file order. Padding is 0, and False for bools. A member's position in the padded row is its
    rank in the sort. Returns the counts of colviews.unexpected_missing, over the members kept in the file.
    """
    where = f"{side}/{list_name}"
    members = _column(rows, list_name, side)
    n_total = ak.to_numpy(ak.num(members)).astype(np.int32)
    row = np.repeat(np.arange(len(n_total), dtype=np.int64), n_total)
    # lexsort is stable, and numpy sorts NaN last, so -log_pt is decreasing pT with ties in source order.
    order = np.lexsort((-_float64(ak.flatten(_column(members, _SORT_FIELD, where))), row))
    rank = np.arange(len(row), dtype=np.int64) - (np.cumsum(n_total) - n_total)[row]
    kept = rank < config.max_members
    filled = (row[kept], rank[kept])
    shape = (len(n_total), config.max_members)

    def padded(values: np.ndarray) -> np.ndarray:
        result = np.zeros(shape, dtype=values.dtype)
        result[filled] = values[order][kept]
        return result

    shifted = {name: _shifted(rows, members, entry, where) for name, entry in config.shifted.items()}
    flat_features: dict[str, ak.Array | np.ndarray] = {
        name: ak.flatten(_column(members, name, where)) for name in config.features
    }
    flat_features |= {name: values.astype(np.float32) for name, values in shifted.items()}
    flat_features |= {
        name: _significance(members, entry, shifted, where) for name, entry in config.significances.items()
    }
    unexpected_missing: dict[str, int] = {}
    for name, flat in flat_features.items():
        values, has_value = _values_and_presence(flat)
        _write_dataset(group, name, padded(values))
        if name in config.nullable:
            _write_dataset(group, f"{name}_valid", padded(has_value))
        else:
            unexpected_missing |= _counted_missing(where, name, has_value[order][kept])

    mask = np.zeros(shape, dtype=bool)
    mask[filled] = True
    _write_dataset(group, "mask", mask)
    _write_dataset(group, "n_total", n_total)
    return unexpected_missing


def _write_side(group: h5py.Group, rows: ak.Array, config: SideExport, side: str) -> dict[str, int]:
    """All datasets of one side, from its rows in file order. Returns its counts of colviews.unexpected_missing."""
    key = group.create_group("key")
    for name in _KEY_FIELDS:
        _write_dataset(key, name, ak.to_numpy(rows[name]))
    unexpected_missing = _write_one_per_row(group.create_group("jet"), rows, config.jet, config.nullable, f"{side}/jet")
    if config.event:
        unexpected_missing |= _write_one_per_row(
            group.create_group("event"), _column(rows, "event", side), config.event, config.nullable, f"{side}/event"
        )
    for name, member_list in config.lists.items():
        unexpected_missing |= _write_member_list(group.create_group(name), rows, name, member_list, side)
    return unexpected_missing


def write_jet_export(
    rows: Mapping[str, ak.Array], config: JetExportConfig, path: Path, metadata: Mapping[str, str],
) -> int:
    """Write the padded file of one seed and return n_paired. Writes to a temporary name and renames (atomic_output).

    rows: side -> the jet rows of views.jets.build_jet_view; units are theirs (GeV, mm, rad; `raw` keeps native units).
    metadata: the provenance keys of docs/DESIGN.md. A NaN or null is written as the module docstring says. Raises
    ValueError, leaving `path` untouched, if a key appears on two rows of a side, and MissingFeatureError, naming side,
    list and feature, if a declared field is absent.
    """
    order, n_paired = _row_order({side: rows[side] for side in config.sides})
    unexpected_missing: dict[str, int] = {}
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(path) as temporary, h5py.File(temporary, "w") as file:
        for name, value in sorted(metadata.items()):
            file.attrs[name] = value
        file.attrs["n_paired"] = np.int64(n_paired)
        for side, side_config in config.sides.items():
            unexpected_missing |= _write_side(file.create_group(side), rows[side][order[side]], side_config, side)
        file.attrs[UNEXPECTED_MISSING_ATTRIBUTE] = json.dumps(unexpected_missing, sort_keys=True)
    return n_paired


def read_unexpected_missing(path: Path) -> dict[str, int]:
    """The colviews.unexpected_missing counts of a file written by write_jet_export, in the module docstring's form."""
    with h5py.File(path, "r") as file:
        return json.loads(file.attrs[UNEXPECTED_MISSING_ATTRIBUTE])


def read_absent_collections(path: Path) -> list[str]:
    """The colviews.absent_collections of a file written by write_jet_export: <source>:<collection> names, sorted."""
    with h5py.File(path, "r") as file:
        return [name for name in file.attrs[ABSENT_COLLECTIONS_KEY].split(",") if name]
