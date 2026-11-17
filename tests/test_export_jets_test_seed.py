"""`colviews export jets` on the test seed, checked against the Parquet jet table and the raw ATLAS branches."""

import math
import shutil
import time
from pathlib import Path

import awkward as ak
import h5py
import numpy as np
import pytest
import uproot

from colviews import __version__
from colviews.cli import main
from colviews.writers.h5 import MemberListExport, Shifted, load_jet_export_config
from colviews.writers.parquet import read_file_metadata, write_chunks

SAMPLE_NAME = "prod100k_v1_ttbar_13TeV"
SEED = 1001341
SIDES = ("truth", "atlas_physlite", "cms_nano")
RECO_SIDES = ("atlas_physlite", "cms_nano")
CONFIG = load_jet_export_config()
ALL_LISTS = [(side, name) for side, block in CONFIG.sides.items() for name in block.lists]
PROVENANCE_COMMIT = "5823182a99ef6e00de611e7da8273e0ab038fc5a"  # from the test seed's PROVENANCE file
N_TRUTH_JETS_WITH_BOTH_PARTNERS = 559  # D20
TRACK_BRANCH = "InDetTrackParticlesAux./InDetTrackParticlesAux.{}"


def _output_path(sample_directory: Path, seed: int = SEED) -> Path:
    return sample_directory / "export" / "jets" / f"seed{seed}.h5"


def _view_path(sample_directory: Path, side: str, seed: int = SEED) -> Path:
    return sample_directory / "views" / "jets" / side / f"seed{seed}.parquet"


@pytest.fixture(scope="module")
def sample_directory(jets_output: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("export_output")
    shutil.copytree(jets_output / SAMPLE_NAME, out / SAMPLE_NAME)
    assert main(["export", "jets", SAMPLE_NAME, "--out", str(out)]) == 0
    return out / SAMPLE_NAME


@pytest.fixture(scope="module")
def rows(sample_directory: Path) -> dict[str, ak.Array]:
    return {side: ak.from_parquet(_view_path(sample_directory, side)) for side in SIDES}


@pytest.fixture(scope="module")
def file(sample_directory: Path):
    with h5py.File(_output_path(sample_directory)) as handle:
        yield handle


def _copy_of_views(sample_directory: Path, out: Path) -> Path:
    """A copy of the sample directory with the jet view but no export, so that the export can be written again."""
    shutil.copytree(sample_directory, out / SAMPLE_NAME)
    shutil.rmtree(out / SAMPLE_NAME / "export")
    return out


def _field(records: ak.Array, name: str) -> ak.Array:
    for part in name.split("."):
        records = records[part]
    return records


def _file_keys(file: h5py.File, side: str) -> list[tuple[int, int, int]]:
    key = file[side]["key"]
    return list(zip(key["seed"][()].tolist(), key["event_number"][()].tolist(), key["pair_id"][()].tolist()))


def _parquet_row_of_file_row(file: h5py.File, rows: dict[str, ak.Array], side: str) -> np.ndarray:
    """For each row of the file, its position in the Parquet rows, through (seed, event_number, jet_index)."""
    position = {
        key: row
        for row, key in enumerate(
            zip(rows[side].seed.tolist(), rows[side].event_number.tolist(), rows[side].jet_index.tolist())
        )
    }
    key = file[side]["key"]
    return np.array(
        [
            position[(seed, event_number, jet_index)]
            for seed, event_number, jet_index in zip(
                key["seed"][()].tolist(), key["event_number"][()].tolist(), key["jet_index"][()].tolist()
            )
        ]
    )


def _expected_member_order(log_pt: np.ndarray) -> list[int]:
    """Decreasing pT, NaN last, ties in source order: written out here independently of the writer."""
    def rank(i: int) -> tuple[bool, float, int]:
        return (math.isnan(log_pt[i]), 0.0 if math.isnan(log_pt[i]) else -log_pt[i], i)

    return sorted(range(len(log_pt)), key=rank)


def _assert_stored(
    stored: np.ndarray, valid: np.ndarray | None, expected: np.ndarray, max_members: int, where: str
) -> None:
    """A padded row equals the expected values: NaN stored as 0 with valid False, zero padding after them."""
    n_members = len(expected)
    has_value = ~np.isnan(expected) if np.issubdtype(expected.dtype, np.floating) else np.ones(n_members, dtype=bool)
    if valid is not None:
        assert np.array_equal(valid[:n_members], has_value), where
        assert not valid[n_members:].any(), where
    assert np.array_equal(stored[:n_members], np.where(has_value, expected, 0).astype(stored.dtype)), where
    assert stored.size == max_members, where
    assert not stored[n_members:].any(), where


def _shifted_expected(side_rows: ak.Array, list_name: str, entry: Shifted) -> np.ndarray:
    """value + add - event.<subtract_event>, with no add if None, float64, flat, in the order of the rows' members."""
    members = ak.flatten(side_rows[list_name])
    n_members = ak.to_numpy(ak.num(side_rows[list_name]))
    of_event = np.repeat(ak.to_numpy(side_rows["event"][entry.subtract_event]).astype(np.float64), n_members)
    value = ak.to_numpy(_field(members, entry.value)).astype(np.float64)
    if entry.add is not None:
        value = value + ak.to_numpy(_field(members, entry.add)).astype(np.float64)
    return value - of_event


def _significance_expected(side: str, list_name: str, name: str, side_rows: ak.Array) -> np.ndarray:
    """A significance, recomputed from the same Parquet rows for the feature's own definition in the YAML."""
    config = CONFIG.sides[side].lists[list_name]
    entry = config.significances[name]
    members = ak.flatten(side_rows[list_name])
    if entry.value in config.shifted:
        value = _shifted_expected(side_rows, list_name, config.shifted[entry.value])
    else:
        value = ak.to_numpy(_field(members, entry.value)).astype(np.float64)
    if entry.error is not None:
        error = ak.to_numpy(_field(members, entry.error)).astype(np.float64)
    else:
        error = np.sqrt(ak.to_numpy(_field(members, entry.variance)[:, entry.position]).astype(np.float64))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (value / error).astype(np.float32)


@pytest.mark.parametrize(("side", "list_name"), ALL_LISTS)
def test_round_trip_of_every_list(file, rows, side, list_name):
    """Unpadded, every feature equals the Parquet rows' values, member by member, in the sort order and untruncated."""
    config: MemberListExport = CONFIG.sides[side].lists[list_name]
    group = file[side][list_name]
    parquet_rows = _parquet_row_of_file_row(file, rows, side)
    members = rows[side][list_name]
    n_members = ak.to_numpy(ak.num(members))
    first = np.cumsum(n_members) - n_members
    flat = ak.flatten(members)
    flat_values = {name: ak.to_numpy(_field(flat, name)) for name in config.features}
    for name, entry in config.shifted.items():
        flat_values[name] = _shifted_expected(rows[side], list_name, entry).astype(np.float32)
    flat_values |= {name: _significance_expected(side, list_name, name, rows[side]) for name in config.significances}
    for name, values in flat_values.items():
        assert group[name.replace(".", "_")].dtype == values.dtype, f"{side}/{list_name}/{name}"
    assert np.array_equal(group["n_total"][()], n_members[parquet_rows])
    assert np.array_equal(np.count_nonzero(group["mask"][()], axis=1), n_members[parquet_rows])
    assert (n_members <= config.max_members).all(), "the export would truncate jets on the test seed"

    log_pt = ak.to_numpy(flat.log_pt)
    for file_row, parquet_row in enumerate(parquet_rows):
        start, stop = first[parquet_row], first[parquet_row] + n_members[parquet_row]
        order = _expected_member_order(log_pt[start:stop])
        for name, values in flat_values.items():
            file_name = name.replace(".", "_")
            stored = group[file_name][file_row]
            valid = group[f"{file_name}_valid"][file_row] if name in config.nullable else None
            where = f"{side}/{list_name}/{name}/{file_row}"
            _assert_stored(stored, valid, values[start:stop][order], config.max_members, where)


@pytest.mark.parametrize("side", SIDES)
def test_round_trip_of_jet_and_event_features(file, rows, side):
    """Equal to the Parquet rows, a nullable feature's NaN stored as 0 with False in its `_valid`."""
    side_config = CONFIG.sides[side]
    parquet_rows = _parquet_row_of_file_row(file, rows, side)
    for block, names, records in (("jet", side_config.jet, rows[side]), ("event", side_config.event, None)):
        for name in names:
            source = rows[side]["event"] if records is None else records
            expected = ak.to_numpy(_field(source, name))[parquet_rows]
            group, file_name, where = file[side][block], name.replace(".", "_"), f"{side}/{block}/{name}"
            stored = group[file_name][()]
            if name in side_config.nullable:
                has_value = ~np.isnan(expected)
                assert np.array_equal(group[f"{file_name}_valid"][()], has_value), where
                expected = np.where(has_value, expected, 0).astype(expected.dtype)
            assert np.array_equal(stored, expected), where
            assert stored.dtype == expected.dtype, where


# The tagger features of docs/DECISIONS.md D32, and those with a code for "no value" on the test seed's jets (D14).
NEW_JET_FEATURES = {
    "atlas_physlite": ("f_jvt", "qg_n_tracks", "qg_tracks_width", "qg_tracks_c1"),
    "cms_nano": (
        "pu_id", "btag_csv_v2", "btag_deep_b", "btag_deep_cvb", "btag_deep_cvl", "btag_deep_flav_b",
        "btag_deep_flav_cvb", "btag_deep_flav_cvl", "btag_deep_flav_qg", "qgl", "pu_id_disc",
    ),
}  # fmt: skip
# Of the file's rows, how many have no value (`_valid` False) in each nullable jet feature.
NULLABLE_JET_FEATURES = {
    "atlas_physlite": {"qg_tracks_width": 71, "qg_tracks_c1": 71},
    "cms_nano": {
        "btag_csv_v2": 94, "btag_deep_b": 112, "btag_deep_cvb": 112, "btag_deep_cvl": 112, "qgl": 41, "pu_id_disc": 0,
    },  # fmt: skip
}


@pytest.mark.parametrize("side", RECO_SIDES)
def test_tagger_features_have_valid_flags_exactly_for_the_nullable_ones(file, rows, side):
    """Every tagger is exported, a `_valid` companion exists for the features with a code and for no other jet feature,
    and it is False exactly where the jet view holds NaN."""
    jet = file[side]["jet"]
    assert set(NEW_JET_FEATURES[side]) <= set(jet)
    assert CONFIG.sides[side].nullable == set(NULLABLE_JET_FEATURES[side])
    valid_flags = {name for name in jet if name.endswith("_valid")}
    assert valid_flags == {f"{name}_valid" for name in NULLABLE_JET_FEATURES[side]}
    parquet_rows = _parquet_row_of_file_row(file, rows, side)
    for name in NEW_JET_FEATURES[side]:
        values = ak.to_numpy(rows[side][name])[parquet_rows]
        if name in NULLABLE_JET_FEATURES[side]:
            assert np.array_equal(jet[f"{name}_valid"][()], ~np.isnan(values)), name
        else:
            assert not np.isnan(values.astype(np.float64)).any(), name
    n_no_value = {name: np.count_nonzero(~jet[f"{name}_valid"][()]) for name in NULLABLE_JET_FEATURES[side]}
    assert n_no_value == NULLABLE_JET_FEATURES[side]


def test_cms_secondary_vertices_are_padded_to_20_with_their_position_relative_to_the_primary_vertex(file, rows):
    """x_wrt_pv, y_wrt_pv, z_wrt_pv [mm]: the vertex position minus the row's reco_vertex_x, y, z, member by member in
    decreasing pT, recomputed here from the Parquet rows."""
    group = file["cms_nano/sv"]
    n_rows = len(file["cms_nano/key/seed"])
    expected_names = {
        "delta_eta", "delta_phi", "log_pt", "log_energy", "mass", "charge", "dlen", "dlen_sig", "dxy", "dxy_sig",
        "p_angle", "chi2", "ndof", "n_tracks", "x_wrt_pv", "y_wrt_pv", "z_wrt_pv", "mask", "n_total",
    }  # fmt: skip
    assert set(group) == expected_names
    for name in expected_names - {"n_total"}:
        assert group[name].shape == (n_rows, 20), name

    parquet_rows = _parquet_row_of_file_row(file, rows, "cms_nano")
    cms = rows["cms_nano"][parquet_rows]
    assert np.array_equal(group["n_total"][()], ak.to_numpy(ak.num(cms.sv)))
    assert ak.sum(ak.num(cms.sv)) > 0
    for coordinate in ("x", "y", "z"):
        stored = group[f"{coordinate}_wrt_pv"][()]
        vertex = cms["event"][f"reco_vertex_{coordinate}"].to_list()
        positions = cms.sv[coordinate].to_list()
        for row, (members, log_pt) in enumerate(zip(positions, cms.sv.log_pt.to_list(), strict=True)):
            order = _expected_member_order(np.array(log_pt))
            expected = np.array([members[i] - vertex[row] for i in order], dtype=np.float32)
            assert np.array_equal(stored[row, : len(expected)], expected), (coordinate, row)
            assert not stored[row, len(expected) :].any(), (coordinate, row)


def test_no_jet_is_truncated_on_the_test_seed(file):
    for side, list_name in ALL_LISTS:
        group = file[side][list_name]
        assert group["n_total"][()].max() <= group["mask"].shape[1], f"{side}/{list_name}"


def test_truth_particles_are_padded_to_120(file):
    """A decision (D27), not the rule of the largest count on the test seed."""
    assert CONFIG.sides["truth"].lists["particle"].max_members == 120
    assert file["truth/particle/log_pt"].shape[1] == 120


def test_max_members_are_the_stated_rule_of_the_largest_count_on_the_test_seed(rows):
    for side, list_name in ALL_LISTS:
        if (side, list_name) == ("truth", "particle"):
            continue
        largest = int(ak.max(ak.num(rows[side][list_name])))
        no_truncation = math.ceil(largest / 10) * 10
        expected = math.ceil(no_truncation * 3 / 20) * 10
        assert CONFIG.sides[side].lists[list_name].max_members == expected, f"{side}/{list_name}: largest {largest}"


def test_n_paired_counts_truth_jets_with_a_partner_on_both_reco_sides(file, rows):
    keys = {side: set(zip(rows[side].event_number.tolist(), rows[side].pair_id.tolist())) for side in RECO_SIDES}
    with_both = [
        key
        for key in zip(rows["truth"].event_number.tolist(), rows["truth"].pair_id.tolist())
        if all(key in keys[side] for side in RECO_SIDES)
    ]
    assert file.attrs["n_paired"] == len(with_both) == N_TRUTH_JETS_WITH_BOTH_PARTNERS


def test_row_i_below_n_paired_is_the_same_triplet_on_every_side(file):
    n_paired = int(file.attrs["n_paired"])
    keys = {side: _file_keys(file, side) for side in SIDES}
    assert all(keys[side][:n_paired] == keys["truth"][:n_paired] for side in SIDES)
    assert all(pair_id >= 0 for _, _, pair_id in keys["truth"][:n_paired])
    assert keys["truth"][:n_paired] == sorted(keys["truth"][:n_paired])


def test_rows_after_n_paired_are_in_event_and_jet_order(file):
    n_paired = int(file.attrs["n_paired"])
    for side in SIDES:
        key = file[side]["key"]
        rest = list(zip(key["event_number"][n_paired:].tolist(), key["jet_index"][n_paired:].tolist()))
        assert rest == sorted(rest), side


@pytest.fixture(scope="module")
def raw_tracks(testdata: Path) -> dict[int, tuple[float, list[tuple[float, float, float, list[float]]]]]:
    """event_number -> (z of the primary vertex, then (d0, z0, vz, diagonal of the covariance) of each
    InDetTrackParticle), all from the PHYSLITE file's own branches. The primary vertex is the one of vertexType 1."""
    with uproot.open(testdata / "atlas/DAOD_PHYSLITE.out.pool.root") as root_file:
        stored = root_file["CollectionTree"].arrays(
            [
                "EventInfoAuxDyn.eventNumber",
                "PrimaryVerticesAuxDyn.z",
                "PrimaryVerticesAuxDyn.vertexType",
                TRACK_BRANCH.format("d0"),
                TRACK_BRANCH.format("z0"),
                TRACK_BRANCH.format("vz"),
                TRACK_BRANCH.format("definingParametersCovMatrixDiag"),
            ],
            library="ak",
        )
    primary_z = ak.firsts(stored["PrimaryVerticesAuxDyn.z"][stored["PrimaryVerticesAuxDyn.vertexType"] == 1])
    return {
        int(number): (vertex_z, list(zip(d0, z0, vz, cov)))
        for number, vertex_z, d0, z0, vz, cov in zip(
            stored["EventInfoAuxDyn.eventNumber"].tolist(),
            primary_z.tolist(),
            stored[TRACK_BRANCH.format("d0")].tolist(),
            stored[TRACK_BRANCH.format("z0")].tolist(),
            stored[TRACK_BRANCH.format("vz")].tolist(),
            stored[TRACK_BRANCH.format("definingParametersCovMatrixDiag")].tolist(),
        )
    }


def test_atlas_significances_are_recomputed_from_the_raw_branch(file, raw_tracks):
    """d0 over the square root of the first covariance entry (mm over sqrt(mm^2)), and z0 + vz - z of the primary vertex
    over the second, for many tracks matched by their exact stored d0 and z0."""
    group = file["atlas_physlite/track"]
    event_numbers = file["atlas_physlite/key/event_number"][()]
    mask = group["mask"][()]
    d0, z0 = group["d0"][()], group["z0"][()]
    z0_wrt_pv = group["z0_wrt_pv"][()]
    d0_significance, z0_significance = group["d0_significance"][()], group["z0_significance"][()]
    n_checked = 0
    for row in range(len(mask)):
        vertex_z, tracks = raw_tracks[int(event_numbers[row])]
        for position in np.flatnonzero(mask[row]):
            track_d0, track_z0 = float(d0[row, position]), float(z0[row, position])
            matches = [track for track in tracks if track[0] == track_d0 and track[1] == track_z0]
            assert len(matches) == 1, f"row {row}: no unique raw track for d0 {track_d0}"
            _, _, track_vz, covariance = matches[0]
            shifted_z0 = track_z0 + track_vz - vertex_z
            assert z0_wrt_pv[row, position] == pytest.approx(shifted_z0, rel=1e-4, abs=1e-5)
            assert d0_significance[row, position] == pytest.approx(track_d0 / math.sqrt(covariance[0]), rel=1e-5)
            assert z0_significance[row, position] == pytest.approx(
                shifted_z0 / math.sqrt(covariance[1]), rel=1e-4, abs=1e-4
            )
            n_checked += 1
    assert n_checked > 1000


def test_atlas_charged_constituent_tracks_have_z0_significance_of_order_one(file):
    """Tracks from the primary vertex: z0 relative to it is compatible with its uncertainty, which z0 alone is not."""
    group = file["atlas_physlite/track"]
    constituent = group["mask"][()] & group["is_constituent"][()]
    assert np.count_nonzero(constituent) > 1000
    assert np.median(np.abs(group["z0_significance"][()][constituent])) < 1


@pytest.mark.parametrize("list_name", ["flow_element_neutral", "topo_cluster"])
@pytest.mark.parametrize("feature", ["log_pt", "log_energy"])
def test_atlas_members_that_can_have_negative_energy_have_valid_flags(file, list_name, feature):
    group = file["atlas_physlite"][list_name]
    assert group[f"{feature}_valid"].dtype == bool
    assert group[f"{feature}_valid"].shape == group[feature].shape


def test_cms_pf_candidate_track_detail_features_are_valid_together(file):
    """The no-track-details objects are the same for every declared nullable feature (D14)."""
    group = file["cms_nano/pf_candidate"]
    no_track_details = group["mask"][()] & ~group["d0_valid"][()]
    assert np.count_nonzero(no_track_details) == 8631
    for name in ("dz_valid", "trk_chi2_valid", "d0_significance_valid", "dz_significance_valid"):
        assert np.array_equal(group[name][()], group["d0_valid"][()]), name


# ---- provenance and the command line


def test_records_provenance(file):
    expected_inputs = ",".join(sorted(f"views/jets/{side}/seed{SEED}.parquet" for side in SIDES))
    assert dict(file.attrs) == {
        "colviews.production": "prod100k_v1",
        "colviews.generation_commit": PROVENANCE_COMMIT,
        "colviews.generation_uncommitted": "",
        "colviews.sample": "ttbar_13TeV",
        "colviews.seed": str(SEED),
        "colviews.version": __version__,
        "colviews.input_file": expected_inputs,
        "colviews.absent_collections": "",
        "colviews.unexpected_missing": "{}",
        "n_paired": file.attrs["n_paired"],
    }
    assert file.attrs["n_paired"].dtype == np.int64


def test_two_runs_are_byte_identical(sample_directory, tmp_path):
    out = _copy_of_views(sample_directory, tmp_path / "out")
    time.sleep(1.1)  # so that a timestamp in the file would differ
    assert main(["export", "jets", SAMPLE_NAME, "--out", str(out)]) == 0
    assert _output_path(out / SAMPLE_NAME).read_bytes() == _output_path(sample_directory).read_bytes()


def test_a_seed_with_nothing_unexpected_missing_logs_no_such_line(sample_directory, tmp_path, capsys):
    out = _copy_of_views(sample_directory, tmp_path / "out")
    capsys.readouterr()
    assert main(["export", "jets", SAMPLE_NAME, "--out", str(out)]) == 0
    assert "written as 0" not in capsys.readouterr().err


def test_unexpected_missing_is_logged_naming_the_file_and_feature_after_every_wrote_line(
    sample_directory, tmp_path, capsys
):
    """Two seeds, the first exported with a NaN put into one jet of its view and the second clean: the command goes on,
    the first file counts it, and the log says so after the second seed's `wrote` line."""
    out = _copy_of_views(sample_directory, tmp_path / "out")
    sample = out / SAMPLE_NAME
    for side in SIDES:
        shutil.copy(_view_path(sample, side), _view_path(sample, side, SEED + 1))
    view = _view_path(sample, "atlas_physlite")
    rows = ak.from_parquet(view)
    pt = ak.to_numpy(rows.pt).copy()
    pt[0] = np.nan
    write_chunks([ak.with_field(rows, pt, "pt")], view, read_file_metadata(view))

    capsys.readouterr()
    assert main(["export", "jets", SAMPLE_NAME, "--out", str(out)]) == 0
    logged = capsys.readouterr().err.splitlines()
    assert len(logged) == 3
    output = _output_path(sample)
    assert logged[0].startswith(f"wrote {output}:")
    assert logged[1].startswith(f"wrote {_output_path(sample, SEED + 1)}:")
    assert logged[2].startswith(f"{output}:")
    assert "atlas_physlite/jet/pt: 1" in logged[2]
    with h5py.File(_output_path(sample, SEED + 1)) as handle:
        assert handle.attrs["colviews.unexpected_missing"] == "{}"
    with h5py.File(output) as handle:
        assert handle.attrs["colviews.unexpected_missing"] == '{"atlas_physlite/jet/pt": 1}'
        assert np.count_nonzero(handle["atlas_physlite/jet/pt"][()] == 0) == 1


def test_rerun_skips_an_existing_output(sample_directory, tmp_path, capsys):
    out = tmp_path / "out"
    shutil.copytree(sample_directory, out / SAMPLE_NAME)
    capsys.readouterr()
    assert main(["export", "jets", SAMPLE_NAME, "--out", str(out)]) == 0
    logged = capsys.readouterr().err
    assert f"skipped {_output_path(out / SAMPLE_NAME)}: already exists" in logged
    assert _output_path(out / SAMPLE_NAME).read_bytes() == _output_path(sample_directory).read_bytes()


def test_missing_jet_view_says_which_command_to_run(sample_directory, tmp_path, capsys):
    out = _copy_of_views(sample_directory, tmp_path / "out")
    shutil.rmtree(out / SAMPLE_NAME / "views" / "jets")
    capsys.readouterr()
    assert main(["export", "jets", SAMPLE_NAME, "--out", str(out)]) == 1
    assert "run `colviews build jets` first" in capsys.readouterr().err
    assert not (out / SAMPLE_NAME / "export").exists()


def test_a_side_missing_for_a_seed_says_which_command_to_run_and_writes_nothing(sample_directory, tmp_path, capsys):
    out = _copy_of_views(sample_directory, tmp_path / "out")
    _view_path(out / SAMPLE_NAME, "cms_nano").unlink()
    capsys.readouterr()
    assert main(["export", "jets", SAMPLE_NAME, "--out", str(out)]) == 1
    message = capsys.readouterr().err
    assert "run `colviews build jets` first" in message
    assert "cms_nano" in message
    assert not _output_path(out / SAMPLE_NAME).exists()
    first_line = (out / SAMPLE_NAME / "failed" / "export_jets" / f"seed{SEED}.txt").read_text().splitlines()[0]
    missing = _view_path(out / SAMPLE_NAME, "cms_nano")
    assert first_line == f"FileNotFoundError: {missing}: no jet view; run `colviews build jets` first"
