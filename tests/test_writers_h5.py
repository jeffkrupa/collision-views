"""The padded h5 export on small synthetic jet rows: no experiment knowledge and no data files."""

import json
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import awkward as ak
import h5py
import numpy as np
import pytest

import colviews.writers.h5 as h5_writer
from colviews.writers.h5 import (
    JetExportConfig,
    MemberListExport,
    Shifted,
    SideExport,
    Significance,
    load_jet_export_config,
    read_unexpected_missing,
    write_jet_export,
)

SEED = 1001
NAN = float("nan")

_MEMBER = MemberListExport(max_members=3, features=("log_pt", "charge", "is_kept", "value"))
_SIDE = SideExport(jet=("pt", "flavour"), event=("rho",), lists={"member": _MEMBER})
_TRUTH = SideExport(jet=("pt",), event=(), lists={"member": _MEMBER})
CONFIG = JetExportConfig({"truth": _TRUTH, "reco_a": _SIDE, "reco_b": _SIDE})


def _member(log_pt: float, charge: int = 1, is_kept: bool = True, value: float = 1.0, **extra: Any) -> dict[str, Any]:
    return {
        "log_pt": log_pt,
        "charge": charge,
        "is_kept": is_kept,
        "value": value,
        "error": 1.0,
        "cov": [1.0, 4.0],
        "raw": {"stored": 7.0},
        **extra,
    }


def _row(event_number: int, pair_id: int, jet_index: int, members: tuple = (), **extra: Any) -> dict[str, Any]:
    return {
        "seed": SEED,
        "event_number": event_number,
        "pair_id": pair_id,
        "jet_index": jet_index,
        "pt": 30.0,
        "flavour": 5,
        "event": {"rho": 20.0},
        "btagging": {"score": 0.5},
        "member": list(members),
        **extra,
    }


def _rows(records: list[dict[str, Any]]) -> ak.Array:
    """Rows in the jet view's types, built column by column so that the types hold even with no members at all."""

    def column(name: str, dtype: Any) -> np.ndarray:
        return np.array([record[name] for record in records], dtype=dtype)

    members = [member for record in records for member in record["member"]]
    n_members = np.array([len(record["member"]) for record in records], dtype=np.int64)
    n_covariance = np.array([len(member["cov"]) for member in members], dtype=np.int64)

    def member_column(name: str, dtype: Any) -> ak.Array:
        return ak.unflatten(np.array([member[name] for member in members], dtype=dtype), n_members)

    covariance = np.array([value for member in members for value in member["cov"]], dtype=np.float32)
    has_btagging = [record["btagging"] is not None for record in records]
    scores = [0.0 if record["btagging"] is None else record["btagging"]["score"] for record in records]
    stored = np.array([member["raw"]["stored"] for member in members], dtype=np.float32)
    return ak.zip(
        {
            "seed": column("seed", np.int64),
            "event_number": column("event_number", np.int64),
            "pair_id": column("pair_id", np.int32),
            "jet_index": column("jet_index", np.int32),
            "pt": column("pt", np.float32),
            "flavour": column("flavour", np.int8),
            "event": ak.zip({"rho": np.array([record["event"]["rho"] for record in records], dtype=np.float32)}),
            "btagging": ak.mask(ak.zip({"score": np.array(scores, dtype=np.float32)}), has_btagging),
            "member": ak.zip(
                {
                    "log_pt": member_column("log_pt", np.float32),
                    "charge": member_column("charge", np.int32),
                    "is_kept": member_column("is_kept", np.bool_),
                    "value": member_column("value", np.float32),
                    "error": member_column("error", np.float32),
                    "cov": ak.unflatten(ak.unflatten(covariance, n_covariance), n_members),
                    "raw": ak.unflatten(ak.zip({"stored": stored}), n_members),
                },
                depth_limit=2,
            ),
        },
        depth_limit=1,
    )


def _three_sides(rows: list[dict[str, Any]]) -> dict[str, ak.Array]:
    """The same rows on every side: every row with pair_id >= 0 is a complete triplet."""
    return {side: _rows(rows) for side in CONFIG.sides}


def _write(tmp_path: Path, rows: dict[str, ak.Array], config: JetExportConfig = CONFIG, name: str = "out.h5") -> Path:
    path = tmp_path / name
    write_jet_export(rows, config, path, {"colviews.seed": str(SEED), "colviews.production": "prod"})
    return path


def _with_list(member: MemberListExport) -> JetExportConfig:
    side = replace(_SIDE, lists={"member": member})
    return JetExportConfig({"truth": replace(_TRUTH, lists={"member": member}), "reco_a": side, "reco_b": side})


def _unexpected_missing(file: h5py.File) -> dict[str, int]:
    return json.loads(file.attrs["colviews.unexpected_missing"])


def _with_nulls(rows: dict[str, ak.Array], field: str, keep: list[list[bool]]) -> dict[str, ak.Array]:
    """`rows` with the member feature `field` null, on every side, where `keep` is False."""
    return {
        side: ak.with_field(array, ak.mask(array["member", field], keep), ["member", field])
        for side, array in rows.items()
    }


# ---- row order


def _keys(file: h5py.File, side: str) -> list[tuple[int, int, int]]:
    key = file[side]["key"]
    return list(zip(key["event_number"][()].tolist(), key["pair_id"][()].tolist(), key["jet_index"][()].tolist()))


@pytest.fixture
def mixed_rows() -> dict[str, ak.Array]:
    """Truth jets (event, pair_id): (1,0) (1,1) (2,0) (2,1). Complete on both reco sides: (1,1) and (2,1).

    (1,0) has a partner on reco_a only, (2,0) on reco_b only. Each reco side also has jets without a partner. Rows are
    deliberately out of order.
    """
    return {
        "truth": _rows([_row(2, 1, 1), _row(1, 0, 0), _row(2, 0, 0), _row(1, 1, 1)]),
        "reco_a": _rows([_row(2, 1, 4), _row(1, -1, 3), _row(1, 1, 2), _row(1, 0, 0), _row(2, -1, 1), _row(1, -1, 1)]),
        "reco_b": _rows([_row(2, -1, 9), _row(2, 0, 0), _row(1, 1, 5), _row(2, 1, 2)]),
    }


def test_complete_triplets_first_and_aligned_on_every_side(tmp_path, mixed_rows):
    path = _write(tmp_path, mixed_rows)
    with h5py.File(path) as file:
        assert file.attrs["n_paired"] == 2
        assert _keys(file, "truth")[:2] == [(1, 1, 1), (2, 1, 1)]
        assert _keys(file, "reco_a")[:2] == [(1, 1, 2), (2, 1, 4)]
        assert _keys(file, "reco_b")[:2] == [(1, 1, 5), (2, 1, 2)]


def test_returns_n_paired(tmp_path, mixed_rows):
    assert write_jet_export(mixed_rows, CONFIG, tmp_path / "out.h5", {}) == 2


def test_rows_outside_a_triplet_follow_in_event_and_jet_order(tmp_path, mixed_rows):
    path = _write(tmp_path, mixed_rows)
    with h5py.File(path) as file:
        assert _keys(file, "truth")[2:] == [(1, 0, 0), (2, 0, 0)]
        assert _keys(file, "reco_a")[2:] == [(1, 0, 0), (1, -1, 1), (1, -1, 3), (2, -1, 1)]
        assert _keys(file, "reco_b")[2:] == [(2, 0, 0), (2, -1, 9)]


def test_a_partner_on_one_side_only_is_after_n_paired_there_and_absent_elsewhere(tmp_path, mixed_rows):
    path = _write(tmp_path, mixed_rows)
    with h5py.File(path) as file:
        n_paired = file.attrs["n_paired"]
        assert (1, 0, 0) in _keys(file, "reco_a")[n_paired:]
        assert not any(event == 1 and pair_id == 0 for event, pair_id, _ in _keys(file, "reco_b"))


def test_pair_id_minus_one_is_never_paired(tmp_path):
    """The same (event, -1) on every side would be a triplet to a join on the key alone."""
    rows = {side: _rows([_row(1, -1, 5), _row(1, 0, 0)]) for side in CONFIG.sides}
    path = _write(tmp_path, rows)
    with h5py.File(path) as file:
        assert file.attrs["n_paired"] == 1
        for side in rows:
            assert _keys(file, side) == [(1, 0, 0), (1, -1, 5)]


def test_a_key_on_two_rows_of_a_side_raises(tmp_path):
    rows = _three_sides([_row(1, 0, 0)])
    rows["reco_a"] = _rows([_row(1, 0, 0), _row(1, 0, 1)])
    with pytest.raises(ValueError, match="reco_a"):
        _write(tmp_path, rows)


# ---- padding, truncation, sort


def test_padding_mask_and_n_total(tmp_path):
    members = (_member(1.0, charge=-1, value=2.0), _member(3.0, charge=1, is_kept=False, value=4.0))
    path = _write(tmp_path, _three_sides([_row(1, 0, 0, members), _row(1, 1, 1)]))
    with h5py.File(path) as file:
        group = file["reco_a/member"]
        assert group["log_pt"].shape == (2, 3)
        assert group["log_pt"][0].tolist() == [3.0, 1.0, 0.0]
        assert group["charge"][0].tolist() == [1, -1, 0]
        assert group["is_kept"][0].tolist() == [False, True, False]
        assert group["value"][0].tolist() == [4.0, 2.0, 0.0]
        assert group["mask"][0].tolist() == [True, True, False]
        assert group["mask"][1].tolist() == [False, False, False]
        assert group["n_total"][()].tolist() == [2, 0]
        assert group["mask"].dtype == bool
        assert group["n_total"].dtype == np.int32


def test_truncation_keeps_the_highest_pt_members_and_n_total_counts_all(tmp_path):
    members = tuple(_member(log_pt, value=log_pt * 10) for log_pt in (1.0, 5.0, 2.0, 4.0, 3.0))
    path = _write(tmp_path, _three_sides([_row(1, 0, 0, members)]))
    with h5py.File(path) as file:
        group = file["reco_a/member"]
        assert group["log_pt"][0].tolist() == [5.0, 4.0, 3.0]
        assert group["value"][0].tolist() == [50.0, 40.0, 30.0]
        assert group["n_total"][()].tolist() == [5]
        assert group["mask"][0].tolist() == [True, True, True]


def test_nan_log_pt_sorts_last_and_ties_keep_the_original_order(tmp_path):
    members = (
        _member(NAN, value=1.0),
        _member(2.0, value=2.0),
        _member(2.0, value=3.0),
        _member(NAN, value=4.0),
        _member(9.0, value=5.0),
    )
    config = _with_list(MemberListExport(5, ("log_pt", "value"), nullable=frozenset({"log_pt"})))
    path = _write(tmp_path, _three_sides([_row(1, 0, 0, members)]), config)
    with h5py.File(path) as file:
        group = file["reco_a/member"]
        assert group["value"][0].tolist() == [5.0, 2.0, 3.0, 1.0, 4.0]
        assert group["log_pt_valid"][0].tolist() == [True, True, True, False, False]


# ---- nullable


def test_a_member_with_no_log_pt_keeps_its_row_in_the_list(tmp_path):
    members = (_member(NAN, value=5.0), _member(2.0, value=7.0))
    config = _with_list(replace(_MEMBER, nullable=frozenset({"log_pt"})))
    with h5py.File(_write(tmp_path, _three_sides([_row(1, 0, 0, members)]), config)) as file:
        group = file["reco_a/member"]
        assert group["mask"][0].tolist() == [True, True, False]
        assert group["log_pt"][0].tolist() == [2.0, 0.0, 0.0]
        assert group["log_pt_valid"][0].tolist() == [True, False, False]
        assert group["value"][0].tolist() == [7.0, 5.0, 0.0]
        assert group["n_total"][()].tolist() == [2]


def test_nullable_nan_becomes_zero_with_a_false_valid(tmp_path):
    members = (_member(2.0, value=NAN), _member(1.0, value=7.0))
    config = _with_list(replace(_MEMBER, nullable=frozenset({"value"})))
    path = _write(tmp_path, _three_sides([_row(1, 0, 0, members)]), config)
    with h5py.File(path) as file:
        group = file["reco_a/member"]
        assert group["value"][0].tolist() == [0.0, 7.0, 0.0]
        assert group["value_valid"][0].tolist() == [False, True, False]
        assert group["value_valid"].dtype == bool
        assert group["value_valid"].shape == group["value"].shape
        assert _unexpected_missing(file) == {}


def test_nan_in_a_non_nullable_member_feature_is_zero_and_counted(tmp_path):
    rows = _three_sides([_row(1, 0, 0, (_member(1.0),))])
    rows["reco_b"] = _rows([_row(1, 0, 0, (_member(1.0, value=NAN),))])
    with h5py.File(_write(tmp_path, rows)) as file:
        group = file["reco_b/member"]
        assert group["value"][0].tolist() == [0.0, 0.0, 0.0]
        assert group["mask"][0].tolist() == [True, False, False]
        assert "value_valid" not in group
        assert _unexpected_missing(file) == {"reco_b/member/value": 1}


def test_null_member_values_are_zero_and_counted(tmp_path):
    """A null, not a NaN, in a float feature and in an integer one, which cannot hold a NaN."""
    rows = _three_sides([_row(1, 0, 0, (_member(2.0, charge=-1, value=3.0), _member(1.0)))])
    rows = _with_nulls(_with_nulls(rows, "charge", [[False, True]]), "value", [[False, True]])
    with h5py.File(_write(tmp_path, rows)) as file:
        group = file["reco_a/member"]
        assert group["charge"][0].tolist() == [0, 1, 0]
        assert group["charge"].dtype == np.int32
        assert group["value"][0].tolist() == [0.0, 1.0, 0.0]
        assert "charge_valid" not in group and "value_valid" not in group
        assert _unexpected_missing(file) == {
            f"{side}/member/{name}": 1 for side in CONFIG.sides for name in ("charge", "value")
        }


def test_a_null_log_pt_sorts_last_and_is_counted(tmp_path):
    members = (_member(1.0, value=1.0), _member(2.0, value=2.0), _member(3.0, value=3.0))
    rows = _with_nulls(_three_sides([_row(1, 0, 0, members)]), "log_pt", [[True, False, True]])
    with h5py.File(_write(tmp_path, rows)) as file:
        assert file["reco_a/member/value"][0].tolist() == [3.0, 1.0, 2.0]
        assert file["reco_a/member/log_pt"][0].tolist() == [3.0, 1.0, 0.0]
        assert _unexpected_missing(file) == {f"{side}/member/log_pt": 1 for side in CONFIG.sides}


def test_a_missing_value_beyond_max_members_is_not_counted(tmp_path):
    """The count is of entries in the file, and a member truncated away is not one."""
    members = (_member(1.0, value=NAN), _member(4.0), _member(3.0), _member(2.0))
    with h5py.File(_write(tmp_path, _three_sides([_row(1, 0, 0, members)]))) as file:
        assert file["reco_a/member/log_pt"][0].tolist() == [4.0, 3.0, 2.0]
        assert file["reco_a/member/n_total"][()].tolist() == [4]
        assert _unexpected_missing(file) == {}


def test_nan_in_a_jet_or_event_feature_is_zero_and_counted(tmp_path):
    rows = _three_sides([_row(1, 0, 0)])
    rows["reco_a"] = _rows([_row(1, 0, 0, pt=NAN, event={"rho": NAN})])
    with h5py.File(_write(tmp_path, rows)) as file:
        assert file["reco_a/jet/pt"][()].tolist() == [0.0]
        assert file["reco_a/event/rho"][()].tolist() == [0.0]
        assert "pt_valid" not in file["reco_a/jet"]
        assert "rho_valid" not in file["reco_a/event"]
        assert _unexpected_missing(file) == {"reco_a/event/rho": 1, "reco_a/jet/pt": 1}


def test_nullable_jet_feature_gets_a_valid_array(tmp_path):
    config = JetExportConfig({**CONFIG.sides, "reco_a": replace(_SIDE, nullable=frozenset({"pt"}))})
    rows = _three_sides([_row(1, 0, 0)])
    rows["reco_a"] = _rows([_row(1, 0, 0, pt=NAN)])
    with h5py.File(_write(tmp_path, rows, config)) as file:
        assert file["reco_a/jet/pt"][()].tolist() == [0.0]
        assert file["reco_a/jet/pt_valid"][()].tolist() == [False]
        assert _unexpected_missing(file) == {}


def test_nullable_event_feature_gets_a_valid_array(tmp_path):
    config = JetExportConfig({**CONFIG.sides, "reco_a": replace(_SIDE, nullable=frozenset({"rho"}))})
    rows = _three_sides([_row(1, 0, 0)])
    rows["reco_a"] = _rows([_row(1, 0, 0, event={"rho": NAN})])
    with h5py.File(_write(tmp_path, rows, config)) as file:
        assert file["reco_a/event/rho"][()].tolist() == [0.0]
        assert file["reco_a/event/rho_valid"][()].tolist() == [False]
        assert _unexpected_missing(file) == {}


def _load_export_config_with(monkeypatch: pytest.MonkeyPatch, side: str, block: dict) -> JetExportConfig:
    monkeypatch.setattr(h5_writer.yaml, "safe_load", lambda _: {side: block})
    return load_jet_export_config()


def test_a_nullable_name_not_exported_by_its_list_raises_naming_side_list_and_name(monkeypatch):
    block = {"jet": ["pt"], "lists": {"member": {"max_members": 3, "features": ["value"], "nullable": ["valu"]}}}
    with pytest.raises(ValueError, match="truth/member.*valu"):
        _load_export_config_with(monkeypatch, "truth", block)


def test_a_nullable_name_not_exported_by_its_side_raises_naming_side_and_name(monkeypatch):
    block = {"jet": ["pt"], "nullable": ["ptt"], "lists": {}}
    with pytest.raises(ValueError, match="reco_a.*ptt"):
        _load_export_config_with(monkeypatch, "reco_a", block)


def test_a_missing_field_raises_naming_it(tmp_path):
    config = _with_list(replace(_MEMBER, features=("log_pt", "not_a_field")))
    with pytest.raises(ValueError, match="truth/member.*not_a_field"):
        _write(tmp_path, _three_sides([_row(1, 0, 0, (_member(1.0),))]), config)


# ---- significances


def _significance_config(entry: Significance, nullable: bool) -> JetExportConfig:
    return _with_list(
        replace(_MEMBER, significances={"sig": entry}, nullable=frozenset({"sig"}) if nullable else frozenset())
    )


def test_significance_value_over_error(tmp_path):
    members = (_member(2.0, value=3.0, error=2.0), _member(1.0, value=-8.0, error=4.0))
    entry = Significance("value", error="error")
    path = _write(tmp_path, _three_sides([_row(1, 0, 0, members)]), _significance_config(entry, False))
    with h5py.File(path) as file:
        assert file["reco_a/member/sig"][0].tolist() == [1.5, -2.0, 0.0]
        assert file["reco_a/member/sig"].dtype == np.float32


def test_significance_value_over_root_of_variance_entry(tmp_path):
    members = (_member(2.0, value=6.0, cov=[9.0, 4.0]), _member(1.0, value=-6.0, cov=[1.0, 16.0]))
    entry = Significance("value", variance="cov", position=1)
    path = _write(tmp_path, _three_sides([_row(1, 0, 0, members)]), _significance_config(entry, False))
    with h5py.File(path) as file:
        assert file["reco_a/member/sig"][0].tolist() == [3.0, -1.5, 0.0]


@pytest.mark.parametrize("bad_error", [0.0, NAN, float("inf")])
def test_zero_or_not_finite_error_gives_nan(tmp_path, bad_error):
    members = (_member(2.0, value=3.0, error=bad_error), _member(1.0, value=4.0, error=2.0))
    entry = Significance("value", error="error")
    with h5py.File(_write(tmp_path, _three_sides([_row(1, 0, 0, members)]), _significance_config(entry, True))) as file:
        assert file["reco_a/member/sig"][0].tolist() == [0.0, 2.0, 0.0]
        assert file["reco_a/member/sig_valid"][0].tolist() == [False, True, False]


@pytest.mark.parametrize("bad_variance", [0.0, -1.0])
def test_zero_or_negative_variance_gives_nan(tmp_path, bad_variance):
    members = (_member(2.0, value=3.0, cov=[bad_variance, 1.0]), _member(1.0, value=4.0, cov=[4.0, 1.0]))
    entry = Significance("value", variance="cov", position=0)
    with h5py.File(_write(tmp_path, _three_sides([_row(1, 0, 0, members)]), _significance_config(entry, True))) as file:
        assert file["reco_a/member/sig"][0].tolist() == [0.0, 2.0, 0.0]
        assert file["reco_a/member/sig_valid"][0].tolist() == [False, True, False]


def test_zero_error_in_a_non_nullable_significance_is_zero_and_counted(tmp_path):
    entry = Significance("value", error="error")
    rows = _three_sides([_row(1, 0, 0, (_member(1.0, value=1.0, error=0.0),))])
    with h5py.File(_write(tmp_path, rows, _significance_config(entry, False))) as file:
        assert file["truth/member/sig"][0].tolist() == [0.0, 0.0, 0.0]
        assert "sig_valid" not in file["truth/member"]
        assert _unexpected_missing(file) == {f"{side}/member/sig": 1 for side in CONFIG.sides}


def test_a_null_integer_input_of_a_significance_is_zero_and_counted(tmp_path):
    """An integer column has no NaN, so its null must not reach the division as the fill value under the mask."""
    members = (_member(2.0, charge=2, value=4.0), _member(1.0, charge=2, value=4.0))
    rows = _with_nulls(_three_sides([_row(1, 0, 0, members)]), "charge", [[False, True]])
    significances = {"sig": Significance("value", error="charge")}
    config = _with_list(replace(_MEMBER, features=("log_pt",), significances=significances))
    with h5py.File(_write(tmp_path, rows, config)) as file:
        assert file["truth/member/sig"][0].tolist() == [0.0, 2.0, 0.0]
        assert _unexpected_missing(file) == {f"{side}/member/sig": 1 for side in CONFIG.sides}


# ---- shifted features


_SHIFT = Shifted("value", add="error", subtract_event="rho")


def _shift_config(
    significances: dict[str, Significance] | None = None, nullable: frozenset[str] = frozenset(),
) -> JetExportConfig:
    """Every side has the list with the entry `moved` = value + error - event.rho, and exports no event feature, so
    that a NaN rho is reported through `moved`."""
    member = replace(_MEMBER, shifted={"moved": _SHIFT}, significances=significances or {}, nullable=nullable)
    side = replace(_SIDE, event=(), lists={"member": member})
    return JetExportConfig({"truth": side, "reco_a": side, "reco_b": side})


def test_shifted_is_value_plus_add_minus_the_event_value_of_each_row(tmp_path):
    """Rows of different length with different event values, passed out of file order, so that a value applied to the
    wrong row, or repeated by the wrong count, gives a different number."""
    first = (_member(2.0, value=10.0, error=1.0), _member(1.0, value=20.0, error=2.0))
    second = (_member(1.0, value=30.0, error=3.0),)
    rows = _three_sides(
        [
            _row(2, 0, 0, second, event={"rho": 5.0}),
            _row(1, 0, 0, first, event={"rho": 1.5}),
            _row(3, 0, 0, (), event={"rho": 100.0}),
        ]
    )
    with h5py.File(_write(tmp_path, rows, _shift_config())) as file:
        group = file["reco_a/member"]
        assert group["moved"][()].tolist() == [[9.5, 20.5, 0.0], [28.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        assert group["moved"].dtype == np.float32
        assert group["value"][()].tolist() == [[10.0, 20.0, 0.0], [30.0, 0.0, 0.0], [0.0, 0.0, 0.0]]


def test_shifted_without_add_is_value_minus_the_event_value(tmp_path):
    """Every member has a non-zero `error`, so that adding it, or any other member feature, would show."""
    first = (_member(2.0, value=10.0, error=1.0), _member(1.0, value=20.0, error=2.0))
    second = (_member(1.0, value=30.0, error=3.0),)
    rows = _three_sides([_row(2, 0, 0, second, event={"rho": 5.0}), _row(1, 0, 0, first, event={"rho": 1.5})])
    member = replace(_MEMBER, shifted={"moved": Shifted("value", None, "rho")})
    config = JetExportConfig({side: replace(_SIDE, event=(), lists={"member": member}) for side in CONFIG.sides})
    with h5py.File(_write(tmp_path, rows, config)) as file:
        assert file["reco_a/member/moved"][()].tolist() == [[8.5, 18.5, 0.0], [25.0, 0.0, 0.0]]
        assert file["reco_a/member/moved"].dtype == np.float32


def test_shifted_can_be_the_value_of_a_significance(tmp_path):
    members = (_member(2.0, value=9.0, error=1.0, cov=[100.0, 4.0]),)
    significances = {"sig": Significance("moved", variance="cov", position=1)}
    rows = _three_sides([_row(1, 0, 0, members, event={"rho": 4.0})])
    with h5py.File(_write(tmp_path, rows, _shift_config(significances))) as file:
        assert file["reco_a/member/moved"][0].tolist() == [6.0, 0.0, 0.0]
        assert file["reco_a/member/sig"][0].tolist() == [3.0, 0.0, 0.0]


@pytest.mark.parametrize(
    ("member_fields", "rho"),
    [({"value": NAN}, 1.0), ({"error": NAN}, 1.0), ({}, NAN)],
    ids=["value", "add", "event"],
)
def test_nan_in_any_input_propagates_to_shifted_and_its_significance(tmp_path, member_fields, rho):
    members = (_member(2.0, **{"value": 3.0, "error": 1.0, **member_fields}), _member(1.0, value=5.0, error=1.0))
    significances = {"sig": Significance("moved", error="error")}
    rows = _three_sides([_row(1, 0, 0, members, event={"rho": rho})])
    config = _shift_config(significances, frozenset({"moved", "sig", "value"}))
    with h5py.File(_write(tmp_path, rows, config)) as file:
        group = file["reco_a/member"]
        assert group["moved_valid"][0].tolist()[0] is False
        assert group["moved"][0, 0] == 0.0
        assert group["sig_valid"][0].tolist()[0] is False
        assert group["moved_valid"][0].tolist()[1] is (not math.isnan(rho))


def test_nan_in_a_non_nullable_shifted_is_zero_and_counted(tmp_path):
    rows = _three_sides([_row(1, 0, 0, (_member(1.0),), event={"rho": NAN})])
    with h5py.File(_write(tmp_path, rows, _shift_config())) as file:
        assert file["truth/member/moved"][0].tolist() == [0.0, 0.0, 0.0]
        assert "moved_valid" not in file["truth/member"]
        assert _unexpected_missing(file) == {f"{side}/member/moved": 1 for side in CONFIG.sides}


def test_a_null_event_record_is_no_value_in_shifted(tmp_path):
    rows = _three_sides([_row(1, 0, 0, (_member(1.0, value=3.0, error=1.0),))])
    rows = {side: ak.with_field(array, ak.mask(array.event, [False]), "event") for side, array in rows.items()}
    with h5py.File(_write(tmp_path, rows, _shift_config(nullable=frozenset({"moved"})))) as file:
        assert file["reco_a/member/moved_valid"][0].tolist() == [False, False, False]


@pytest.mark.parametrize(
    ("shift", "missing"),
    [
        (Shifted("value", "error", "not_in_event"), "event.not_in_event"),
        (Shifted("value", "not_a_field", "rho"), "not_a_field"),
    ],
)
def test_a_missing_input_of_shifted_raises_naming_it(tmp_path, shift, missing):
    member = replace(_MEMBER, shifted={"moved": shift})
    config = JetExportConfig({"truth": replace(_TRUTH, lists={"member": member}), "reco_a": _SIDE, "reco_b": _SIDE})
    with pytest.raises(ValueError, match=f"truth/member.*{missing}"):
        _write(tmp_path, _three_sides([_row(1, 0, 0, (_member(1.0),))]), config)


def test_shifted_on_rows_without_an_event_record_raises_naming_it(tmp_path):
    rows = _three_sides([_row(1, 0, 0, (_member(1.0),))])
    rows["truth"] = ak.without_field(rows["truth"], "event")
    member = replace(_MEMBER, shifted={"moved": _SHIFT})
    config = JetExportConfig({"truth": replace(_TRUTH, lists={"member": member}), "reco_a": _SIDE, "reco_b": _SIDE})
    with pytest.raises(ValueError, match="truth/member.*event.rho"):
        _write(tmp_path, rows, config)


# ---- dotted names and null records


def test_dotted_names_reach_nested_records_and_lose_their_dots_in_the_file(tmp_path):
    config = JetExportConfig(
        {
            "truth": replace(_TRUTH, lists={"member": replace(_MEMBER, features=("log_pt", "raw.stored"))}),
            "reco_a": replace(_SIDE, jet=("pt", "btagging.score")),
            "reco_b": _SIDE,
        }
    )
    with h5py.File(_write(tmp_path, _three_sides([_row(1, 0, 0, (_member(1.0),))]), config)) as file:
        assert file["reco_a/jet/btagging_score"][()].tolist() == [0.5]
        assert file["reco_a/jet/btagging_score"].dtype == np.float32
        assert "btagging.score" not in file["reco_a/jet"]
        assert file["truth/member/raw_stored"][0].tolist() == [7.0, 0.0, 0.0]


def test_null_record_in_a_nullable_feature_is_zero_and_not_valid(tmp_path):
    config = JetExportConfig(
        {**CONFIG.sides, "reco_a": replace(_SIDE, jet=("pt", "btagging.score"), nullable=frozenset({"btagging.score"}))}
    )
    rows = _three_sides([_row(1, 0, 0)])
    rows["reco_a"] = _rows([_row(1, 0, 0, btagging=None)])
    with h5py.File(_write(tmp_path, rows, config)) as file:
        assert file["reco_a/jet/btagging_score"][()].tolist() == [0.0]
        assert file["reco_a/jet/btagging_score_valid"][()].tolist() == [False]
        assert file["reco_a/jet/btagging_score"].dtype == np.float32


def test_null_record_in_a_non_nullable_feature_is_zero_and_counted_under_the_name_in_the_file(tmp_path):
    config = JetExportConfig({**CONFIG.sides, "reco_a": replace(_SIDE, jet=("pt", "btagging.score"))})
    rows = _three_sides([_row(1, 0, 0)])
    rows["reco_a"] = _rows([_row(1, 0, 0, btagging=None)])
    with h5py.File(_write(tmp_path, rows, config)) as file:
        assert file["reco_a/jet/btagging_score"][()].tolist() == [0.0]
        assert "btagging_score_valid" not in file["reco_a/jet"]
        assert _unexpected_missing(file) == {"reco_a/jet/btagging_score": 1}


# ---- empty side


def test_empty_side_has_every_dataset_at_shape_zero_with_the_right_types(tmp_path):
    rows = _three_sides([_row(1, 0, 0, (_member(1.0),))])
    rows["reco_b"] = rows["reco_b"][:0]
    config = JetExportConfig(
        {
            "truth": _TRUTH,
            "reco_a": _SIDE,
            "reco_b": replace(
                _SIDE,
                lists={
                    "member": replace(
                        _MEMBER,
                        features=("log_pt", "charge", "is_kept", "value"),
                        shifted={"moved": Shifted("value", "error", "rho")},
                        significances={"sig": Significance("moved", error="error")},
                        nullable=frozenset({"value", "sig"}),
                    )
                },
            ),
        }
    )
    with h5py.File(_write(tmp_path, rows, config)) as file:
        assert file.attrs["n_paired"] == 0
        assert file["reco_b/key/seed"].shape == (0,)
        assert file["reco_b/key/seed"].dtype == np.int64
        assert file["reco_b/key/pair_id"].dtype == np.int32
        assert file["reco_b/jet/pt"].shape == (0,)
        assert file["reco_b/jet/pt"].dtype == np.float32
        assert file["reco_b/jet/flavour"].dtype == np.int8
        assert file["reco_b/event/rho"].shape == (0,)
        group = file["reco_b/member"]
        assert group["log_pt"].shape == (0, 3)
        assert group["log_pt"].dtype == np.float32
        assert group["charge"].dtype == np.int32
        assert group["is_kept"].dtype == bool
        assert group["value_valid"].dtype == bool
        assert group["sig"].dtype == np.float32
        assert group["sig_valid"].shape == (0, 3)
        assert group["moved"].shape == (0, 3)
        assert group["moved"].dtype == np.float32
        assert group["mask"].dtype == bool
        assert group["n_total"].shape == (0,)
        assert group["n_total"].dtype == np.int32
        # The other sides keep their rows, after a paired part of length zero.
        assert file["truth/key/seed"].shape == (1,)


# ---- the file itself


def test_root_attributes_are_the_metadata_and_n_paired(tmp_path):
    path = tmp_path / "out.h5"
    write_jet_export(_three_sides([_row(1, 0, 0)]), CONFIG, path, {"colviews.seed": "7", "colviews.production": "prod"})
    with h5py.File(path) as file:
        assert dict(file.attrs) == {
            "colviews.seed": "7",
            "colviews.production": "prod",
            "colviews.unexpected_missing": "{}",
            "n_paired": 1,
        }
        assert file.attrs["n_paired"].dtype == np.int64


def test_datasets_are_gzip_shuffle_and_chunked_along_the_rows(tmp_path):
    with h5py.File(_write(tmp_path, _three_sides([_row(1, 0, 0, (_member(1.0),))]))) as file:
        for name in ("reco_a/member/log_pt", "reco_a/jet/pt", "reco_a/key/seed", "reco_a/member/mask"):
            dataset = file[name]
            assert (dataset.compression, dataset.compression_opts, dataset.shuffle) == ("gzip", 4, True)
            assert dataset.chunks[1:] == dataset.shape[1:]


def test_two_writes_are_byte_identical_across_a_clock_tick(tmp_path):
    """A timestamp in the file would differ between writes more than a second apart. h5py's dataset creation property
    list cannot be read back to check this, because it reports times as tracked for every reopened dataset."""
    rows = _three_sides([_row(1, 0, 0, (_member(1.0),)), _row(1, -1, 1)])
    first = _write(tmp_path, rows, name="first.h5").read_bytes()
    time.sleep(1.1)
    assert _write(tmp_path, rows, name="second.h5").read_bytes() == first


def test_a_failed_write_keeps_the_existing_file(tmp_path):
    rows = _three_sides([_row(1, 0, 0, (_member(1.0),))])
    path = _write(tmp_path, rows)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="not_a_field"):
        write_jet_export(rows, _with_list(replace(_MEMBER, features=("log_pt", "not_a_field"))), path, {})
    assert path.read_bytes() == before
    assert [entry.name for entry in tmp_path.iterdir()] == [path.name]


# ---- colviews.unexpected_missing


def _rows_with_missing_values() -> dict[str, ak.Array]:
    return {
        "truth": _rows([_row(1, 0, 0, (_member(1.0, value=NAN),))]),
        "reco_a": _rows([_row(1, 0, 0, pt=NAN, event={"rho": NAN})]),
        "reco_b": _rows([_row(1, 0, 0, (_member(1.0, value=NAN), _member(0.5, value=NAN)))]),
    }


def test_unexpected_missing_is_an_empty_object_when_nothing_is_missing(tmp_path):
    with h5py.File(_write(tmp_path, _three_sides([_row(1, 0, 0, (_member(1.0),))]))) as file:
        assert file.attrs["colviews.unexpected_missing"] == "{}"


def test_unexpected_missing_is_read_back_by_its_reader(tmp_path):
    path = _write(tmp_path, _rows_with_missing_values())
    assert read_unexpected_missing(path) == {
        "reco_a/event/rho": 1,
        "reco_a/jet/pt": 1,
        "reco_b/member/value": 2,
        "truth/member/value": 1,
    }


def test_unexpected_missing_keys_are_sorted(tmp_path):
    """Written in the order of the sides and blocks, truth first and jet before event, which is not sorted."""
    with h5py.File(_write(tmp_path, _rows_with_missing_values())) as file:
        keys = list(_unexpected_missing(file))
    assert keys == sorted(keys)
    assert keys[0] == "reco_a/event/rho"


def test_two_writes_with_missing_values_are_byte_identical(tmp_path):
    rows = _rows_with_missing_values()
    first = _write(tmp_path, rows, name="first.h5").read_bytes()
    time.sleep(1.1)  # so that a timestamp in the file would differ
    assert _write(tmp_path, rows, name="second.h5").read_bytes() == first


# ---- the configuration


def test_load_jet_export_config_reads_the_declared_shape():
    config = load_jet_export_config()
    assert set(config.sides) == {"truth", "atlas_physlite", "cms_nano"}
    assert config.sides["truth"].event == ()
    track = config.sides["atlas_physlite"].lists["track"]
    assert track.significances["d0_significance"] == Significance(
        "d0", variance="raw.definingParametersCovMatrixDiag", position=0
    )
    assert track.shifted == {"z0_wrt_pv": Shifted("z0", add="vz", subtract_event="reco_vertex_z")}
    assert track.significances["z0_significance"] == Significance(
        "z0_wrt_pv", variance="raw.definingParametersCovMatrixDiag", position=1
    )
    assert "z0" in track.features
    pf_candidate = config.sides["cms_nano"].lists["pf_candidate"]
    assert pf_candidate.significances["dz_significance"] == Significance("dz", error="dz_err")
    assert pf_candidate.nullable == {"d0", "dz", "trk_chi2", "d0_significance", "dz_significance"}
    # A `shifted` entry without `add` adds nothing.
    assert config.sides["cms_nano"].lists["sv"].shifted == {
        f"{coordinate}_wrt_pv": Shifted(coordinate, None, f"reco_vertex_{coordinate}") for coordinate in "xyz"
    }


def test_a_missing_config_key_raises(monkeypatch):
    monkeypatch.setattr(h5_writer.yaml, "safe_load", lambda _: {"truth": {"jet": ["pt"]}})
    with pytest.raises(ValueError, match="lists"):
        load_jet_export_config()


@pytest.mark.parametrize("entry", [{"value": "d0"}, {"value": "d0", "error": "e", "variance": "v", "position": 0}])
def test_a_significance_needs_exactly_one_of_error_and_variance(monkeypatch, entry):
    block = {"jet": ["pt"], "lists": {"l": {"max_members": 1, "features": ["x"], "significances": {"s": entry}}}}
    monkeypatch.setattr(h5_writer.yaml, "safe_load", lambda _: {"truth": block})
    with pytest.raises(ValueError, match="needs exactly one"):
        load_jet_export_config()
