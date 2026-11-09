"""A collection a file does not store: every reader, the links into it, and the provenance (docs/specs/T14).

PHYSLITE links are split ElementLinks, which uproot cannot write, so the ATLAS cases read the test file with the
member lookup told to hide containers: everything else, the real links and key map included, is as in production.
"""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import awkward as ak
import numpy as np
import pytest
import uproot

from colviews.cli import _absent_in_sources, _convert_seed, _export_seed_jets
from colviews.samples import load_sample
from colviews.schema import CollectionSpec, SourceSchema, load_schema
from colviews.sources import READERS, atlas_physlite
from colviews.writers.h5 import JetExportConfig
from colviews.writers.parquet import ABSENT_COLLECTIONS_KEY, read_file_metadata, write_chunks

SAMPLE_NAME = "prod100k_v1_ttbar_13TeV"
SEED = 1001341
ATLAS_FILE = "atlas/DAOD_PHYSLITE.out.pool.root"
CMS_FILE = "cms/step6_nano.root"
INPUT_FILES = {"atlas_physlite": ATLAS_FILE, "cms_nano": CMS_FILE}
JETS_PER_EVENT = [2, 0, 1]


def _collection(schema: SourceSchema, name: str) -> CollectionSpec:
    return next(collection for collection in schema.collections if collection.name == name)


def _read_all(source: str, path: str, step_size: int = 37) -> ak.Array:
    return ak.concatenate(list(READERS[source](path, load_schema(source), step_size)))


def _element_type(column: ak.Array) -> str:
    """The type of one element of a per-event column, without the event count."""
    return str(ak.type(column)).split(" * ", 1)[1]


# ---- every canonical field is declared with the type the file holds


@pytest.fixture(scope="module")
def test_seed_events(testdata: Path) -> dict[str, ak.Array]:
    return {source: _read_all(source, str(testdata / path)) for source, path in INPUT_FILES.items()}


@pytest.mark.parametrize("source", INPUT_FILES)
def test_every_declared_type_is_the_type_the_file_holds(test_seed_events, source):
    """A wrong `type`, or a forgotten one on an integer field (which then reads float32), fails here."""
    events = test_seed_events[source]
    for collection in load_schema(source).collections:
        record = events[collection.name]
        for field in collection.fields:
            assert _element_type(record[field.name]) == f"var * {field.type}", f"{collection.name}.{field.name}"
        for shallow_copy in collection.shallow_copies:
            for field in shallow_copy.fields:
                column = f"{shallow_copy.prefix}_{field.name}"
                assert _element_type(record[column]) == f"var * {field.type}", f"{collection.name}.{column}"


# ---- an absent collection has the columns of a file that stores it


def _hide_containers(monkeypatch, containers: Sequence[str]) -> None:
    """Make `atlas_physlite` see the given containers as not stored in the file."""
    real_lookup = atlas_physlite.member_branches

    def lookup(all_branches: Sequence[str], container: str | None) -> dict[str, str]:
        return {} if container in containers else real_lookup(all_branches, container)

    monkeypatch.setattr(atlas_physlite, "member_branches", lookup)


def _write_nano(path: Path, schema: SourceSchema, *, jets: bool, table: bool, candidates: bool = False) -> None:
    """A three-event NanoAOD: the event record, optionally the jets (2, 0 and 1 of them), their JetPFCands table and the
    PF candidates (one per event), and nothing else, so that every other collection of the real schema is absent."""
    numbers = np.array([11, 12, 13], dtype=np.uint64)
    data: dict[str, np.ndarray | ak.Array] = {"event": numbers}
    data |= {field.branch: np.zeros(3, dtype=np.float32) for field in schema.event.fields}
    if jets:
        values = ak.unflatten(np.arange(3.0, dtype=np.float32), JETS_PER_EVENT)
        data["Jet"] = ak.zip(
            {field.branch: ak.values_astype(values, field.type) for field in _collection(schema, "jet").fields}
        )
    if candidates:
        data["PFCands"] = ak.zip(
            {
                field.branch: ak.values_astype(ak.Array([[1.0], [1.0], [1.0]]), field.type)
                for field in _collection(schema, "pf_candidate").fields
            }
        )
    if table:
        data["JetPFCands"] = ak.zip(
            {
                "jetIdx": ak.values_astype(ak.Array([[0, 0, 1], [], [0]]), np.int32),
                "pFCandsIdx": ak.values_astype(ak.Array([[5, 6, 7], [], [2]]), np.int32),
            }
        )
    with uproot.recreate(path) as file:
        types = {name: column.type if isinstance(column, ak.Array) else column.dtype for name, column in data.items()}
        file.mktree("Events", types)
        file["Events"].extend(data)


@pytest.fixture
def nano_with_jets_only(tmp_path: Path) -> str:
    path = tmp_path / "nano.root"
    _write_nano(path, load_schema("cms_nano"), jets=True, table=True)
    return str(path)


def _assert_same_columns_as_stored(absent_record: ak.Array, stored_record: ak.Array, name: str) -> None:
    """The record has the columns of one read from a file storing the collection, in the same order, without `raw`."""
    stored_fields = [field for field in ak.fields(stored_record) if field != "raw"]
    assert ak.fields(absent_record) == stored_fields, name
    for field in stored_fields:
        assert _element_type(absent_record[field]) == _element_type(stored_record[field]), f"{name}.{field}"


def test_every_atlas_collection_can_be_absent_with_the_stored_columns(monkeypatch, testdata, test_seed_events):
    schema = load_schema("atlas_physlite")
    _hide_containers(monkeypatch, [collection.container for collection in schema.collections])

    events = _read_all("atlas_physlite", str(testdata / ATLAS_FILE))

    assert len(events) == 100
    for collection in schema.collections:
        assert ak.all(ak.num(events[collection.name]) == 0), collection.name
        _assert_same_columns_as_stored(
            events[collection.name], test_seed_events["atlas_physlite"][collection.name], collection.name
        )


def test_every_cms_collection_can_be_absent_with_the_stored_columns(tmp_path, test_seed_events):
    schema = load_schema("cms_nano")
    path = tmp_path / "nano.root"
    _write_nano(path, schema, jets=False, table=False)

    events = _read_all("cms_nano", str(path), step_size=2)

    assert len(events) == 3
    for collection in schema.collections:
        assert ak.all(ak.num(events[collection.name]) == 0), collection.name
        _assert_same_columns_as_stored(
            events[collection.name], test_seed_events["cms_nano"][collection.name], collection.name
        )


def test_an_atlas_file_missing_a_collection_keeps_the_other_collections(monkeypatch, testdata, test_seed_events):
    _hide_containers(monkeypatch, ["AnalysisMuons", "AnalysisLargeRJets"])
    events = _read_all("atlas_physlite", str(testdata / ATLAS_FILE))

    assert ak.to_list(ak.num(events.muon)) == [0] * 100
    stored = test_seed_events["atlas_physlite"]
    assert ak.array_equal(events.jet.pt, stored.jet.pt)
    assert ak.array_equal(events.electron.pt, stored.electron.pt)


# ---- links


@pytest.fixture(scope="module")
def stored_links(test_seed_events) -> ak.Array:
    return test_seed_events["atlas_physlite"]


def test_an_atlas_link_into_an_absent_target_is_unresolved(monkeypatch, testdata, stored_links):
    """The key map still names the absent container, so only filtering the key map leaves the link at -1."""
    assert ak.all(stored_links.jet.btagging_index >= 0)  # so that the -1 below is the absent target and nothing else
    _hide_containers(monkeypatch, ["BTagging_AntiKt4EMPFlow"])
    events = _read_all("atlas_physlite", str(testdata / ATLAS_FILE))

    assert ak.all(ak.num(events.btagging) == 0)
    assert ak.all(events.jet.btagging_index == -1)
    assert ak.all(ak.num(events.jet.btagging_index) == ak.num(stored_links.jet.btagging_index))


def test_an_atlas_link_to_several_targets_with_one_absent_keeps_the_codes_of_the_others(
    monkeypatch, testdata, stored_links
):
    _hide_containers(monkeypatch, ["GlobalNeutralParticleFlowObjects"])
    events = _read_all("atlas_physlite", str(testdata / ATLAS_FILE))

    stored_target, stored_index = stored_links.jet.constituent_target, stored_links.jet.constituent_index
    assert ak.any(stored_target == 1)  # the neutral target, absent here
    target, index = events.jet.constituent_target, events.jet.constituent_index
    assert ak.all(target[stored_target == 0] == 0)
    assert ak.all(index[stored_target == 0] == stored_index[stored_target == 0])
    assert ak.all(target[stored_target == 1] == -1)
    assert ak.all(index[stored_target == 1] == -1)


def test_a_cms_link_into_an_absent_target_is_unresolved_row_by_row(nano_with_jets_only):
    events = _read_all("cms_nano", nano_with_jets_only, step_size=2)

    assert ak.all(ak.num(events.pf_candidate) == 0)
    assert ak.to_list(events.jet.constituent_index) == [[[-1, -1], [-1]], [], [[-1]]]


def test_a_cms_link_table_gone_with_its_target_gives_each_jet_an_empty_list(tmp_path):
    path = tmp_path / "nano.root"
    _write_nano(path, load_schema("cms_nano"), jets=True, table=False)

    events = _read_all("cms_nano", str(path))

    assert ak.to_list(events.jet.constituent_index) == [[[], []], [], [[]]]


def test_a_cms_link_table_missing_with_its_target_stored_raises(tmp_path):
    path = tmp_path / "nano.root"
    _write_nano(path, load_schema("cms_nano"), jets=True, table=False, candidates=True)

    with pytest.raises(ValueError, match="JetPFCands"):
        _read_all("cms_nano", str(path))


def test_cms_absent_owner_has_an_empty_link_column_of_the_right_depth(nano_with_jets_only):
    """GenJet is absent, and with it the table GenJetCands, which is not read."""
    events = _read_all("cms_nano", nano_with_jets_only, step_size=2)

    assert ak.to_list(events.gen_jet) == [[], [], []]
    assert _element_type(events.gen_jet.constituent_index) == "var * var * int32"


def test_a_cms_absent_owner_with_its_target_stored_does_not_need_the_link_table(tmp_path):
    """Jet is absent but PFCands is stored, so only the owner being absent excuses the missing table JetPFCands."""
    path = tmp_path / "nano.root"
    _write_nano(path, load_schema("cms_nano"), jets=False, table=False, candidates=True)

    events = _read_all("cms_nano", str(path))

    assert ak.to_list(events.jet.constituent_index) == [[], [], []]
    assert _element_type(events.jet.constituent_index) == "var * var * int32"


# ---- provenance


def test_convert_names_the_absent_collections_in_the_metadata_and_keeps_their_columns(tmp_path, testdata):
    schema = load_schema("cms_nano")
    seed_directory = tmp_path / "input" / f"seed{SEED}"
    (seed_directory / "cms").mkdir(parents=True)
    (seed_directory / "PROVENANCE").write_bytes((testdata / "PROVENANCE").read_bytes())
    _write_nano(seed_directory / CMS_FILE, schema, jets=True, table=True)
    config = replace(load_sample(SAMPLE_NAME), sources={"cms_nano": CMS_FILE})
    out = tmp_path / "out"

    _convert_seed(config, {"cms_nano": schema}, SEED, seed_directory.parent, out, step_size=2)

    output = out / SAMPLE_NAME / "cms_nano" / f"seed{SEED}.parquet"
    expected = sorted(collection.name for collection in schema.collections if collection.name != "jet")
    assert read_file_metadata(output)[ABSENT_COLLECTIONS_KEY] == ",".join(expected)
    written = ak.from_parquet(output)
    assert ak.to_list(written.pf_candidate) == [[], [], []]
    assert ak.all(ak.num(written.jet) == ak.Array(JETS_PER_EVENT))
    assert _element_type(written.pf_candidate.pdg_id) == "var * int32"


def _write_with_absent(path: Path, absent: str) -> None:
    metadata = {
        ABSENT_COLLECTIONS_KEY: absent,
        "colviews.generation_commit": "abc",
        "colviews.generation_uncommitted": "",
    }
    write_chunks([ak.Array({"x": [1.0]})], path, metadata)


def test_the_union_over_a_seeds_sources_is_sorted_and_names_the_source(tmp_path):
    for source, absent in (("cms_nano", "track,pf_cluster_ecal"), ("atlas_physlite", "muon"), ("hepmc3", "")):
        (tmp_path / source).mkdir()
        _write_with_absent(tmp_path / source / "seed1.parquet", absent)
    rows = [{f"{source}_file": f"{source}/seed1.parquet" for source in ("cms_nano", "atlas_physlite", "hepmc3")}]

    assert _absent_in_sources(tmp_path, rows, ("cms_nano", "atlas_physlite", "hepmc3")) == (
        "atlas_physlite:muon,cms_nano:pf_cluster_ecal,cms_nano:track"
    )


def test_the_union_is_empty_when_no_source_lacks_a_collection(tmp_path):
    (tmp_path / "hepmc3").mkdir()
    _write_with_absent(tmp_path / "hepmc3" / "seed1.parquet", "")
    assert _absent_in_sources(tmp_path, [{"hepmc3_file": "hepmc3/seed1.parquet"}], ("hepmc3",)) == ""


def test_the_h5_export_records_the_union_of_its_jet_views(monkeypatch, tmp_path):
    views = {}
    for side, absent in (("truth", "cms_nano:track"), ("cms_nano", "atlas_physlite:muon,cms_nano:track")):
        path = tmp_path / "views" / "jets" / side / "seed1.parquet"
        path.parent.mkdir(parents=True)
        _write_with_absent(path, absent)
        views[side] = path
    captured = {}

    def fake_write(rows, export_config, output, metadata):
        captured.update(metadata)
        return 0

    monkeypatch.setattr("colviews.cli.write_jet_export", fake_write)
    config = load_sample(SAMPLE_NAME)
    _export_seed_jets(config, JetExportConfig(dict.fromkeys(views)), tmp_path, 1)

    assert captured[ABSENT_COLLECTIONS_KEY] == "atlas_physlite:muon,cms_nano:track"
