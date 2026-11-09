"""Tests of the schema-driven ROOT reading, on a small tree written here and on the real test files."""

from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import awkward as ak
import numpy as np
import pytest
import uproot

from colviews.schema import SourceSchema, parse_schema
from colviews.sources.uproot_common import absent_collections, is_numeric_branch, iterate_tree, uncovered_branches

# Five events out of file order, one of them without jets. Energies in MeV, lengths in mm.
EVENT = np.array([503, 501, 505, 502, 504], dtype=np.uint64)
RHO = np.array([1500.0, 2500.0, 3500.0, 4500.0, 5500.0], dtype=np.float64)
JET_PT = [[40000.0, 20000.0], [], [75000.0], [31000.0, 25000.0, 15000.0], [52000.0]]
JET_VZ = [[1.5, 1.5], [], [-2.5], [3.5, 3.5, 3.5], [0.5]]
JET_HITS = [[7, 8], [], [9], [10, 11, 12], [13]]
JET_AREA = [[0.5, 0.25], [], [0.75], [0.5, 0.5, 0.25], [0.125]]
JET_RAW_FACTOR = [[0.1, 0.2], [], [0.3], [0.1, 0.7, 0.9], [0.4]]  # not exact in float32, so a cast changes the values

HEADER = """\
source: demo
tree: Events
event_number: event
units: {energy: MeV, length: mm}
event:
  fields:
    rho: {branch: rho, unit: energy}
"""

SCHEMA = (
    HEADER
    + """\
collections:
  jet:
    container: Jet
    fields:
      pt: {branch: pt, unit: energy}
      vz: {branch: vz, unit: length}
      hits: {branch: hits, unit: none}
"""
)


def with_ignore_rule(pattern: str, text: str = SCHEMA) -> str:
    return text + f'ignore:\n  - {{pattern: "{pattern}", reason: "not used by any view"}}\n'


def cms_members(names: Sequence[str], container: str | None) -> dict[str, str]:
    """CMS-style lookup: <C>_<v> for a collection; event, run and rho for the event record."""
    if container is None:
        return {name: name for name in names if name in ("event", "run", "rho")}
    prefix = f"{container}_"
    return {name.removeprefix(prefix): name for name in names if name.startswith(prefix)}


def jagged(values: list, dtype: type) -> ak.Array:
    return ak.values_astype(ak.Array(values), dtype)


def jet_columns() -> dict[str, ak.Array]:
    """The jet members that have a canonical field in SCHEMA."""
    return {"pt": jagged(JET_PT, np.float32), "vz": jagged(JET_VZ, np.float64), "hits": jagged(JET_HITS, np.int16)}


@pytest.fixture
def tree_path(tmp_path: Path) -> str:
    """A NanoAOD-style tree with the counter branch nJet, the event-level run and rho, and a branch of no collection."""
    data = {
        "event": EVENT,
        "run": np.ones(5, dtype=np.int32),
        "rho": RHO,
        "stray": np.zeros(5, dtype=np.float32),
        "Jet": ak.zip(
            {**jet_columns(), "area": jagged(JET_AREA, np.float32), "rawFactor": jagged(JET_RAW_FACTOR, np.float64)}
        ),
    }
    return _write_tree(tmp_path, data)


def _write_tree(directory: Path, data: dict) -> str:
    path = str(directory / "tree.root")
    with uproot.recreate(path) as file:
        file.mktree("Events", {name: _branch_type(column) for name, column in data.items()})
        file["Events"].extend(data)
    return path


def _branch_type(column: np.ndarray | ak.Array) -> np.dtype | ak.types.Type:
    return column.dtype if isinstance(column, np.ndarray) else column.type


def schema_of(text: str = SCHEMA) -> SourceSchema:
    return parse_schema(text, origin="test")


def read_all(path: str, schema: SourceSchema, step_size: int = 100, extra: Sequence[str] = ()) -> ak.Array:
    return ak.concatenate([events for events, _ in iterate_tree(path, schema, step_size, cms_members, extra)])


def type_of(column: ak.Array) -> str:
    return str(ak.type(column))


def test_fields_are_scaled_and_cast_to_float32(tree_path: str) -> None:
    events = read_all(tree_path, schema_of())

    assert type_of(events.jet.pt) == "5 * var * float32"
    assert ak.to_list(ak.flatten(events.jet.pt)) == pytest.approx([v * 1e-3 for row in JET_PT for v in row], rel=1e-6)
    assert type_of(events.event.rho) == "5 * float32"
    assert ak.to_list(events.event.rho) == pytest.approx([1.5, 2.5, 3.5, 4.5, 5.5], rel=1e-6)


def test_field_in_canonical_units_is_only_cast(tree_path: str) -> None:
    events = read_all(tree_path, schema_of())

    assert type_of(events.jet.vz) == "5 * var * float32"
    assert ak.to_list(events.jet.vz) == JET_VZ


def test_integer_field_keeps_its_type(tree_path: str) -> None:
    events = read_all(tree_path, schema_of())

    assert type_of(events.jet.hits) == "5 * var * int16"
    assert ak.to_list(events.jet.hits) == JET_HITS


def test_integer_field_with_a_scale_becomes_float32(tmp_path: Path) -> None:
    data = {"event": EVENT, "rho": np.array([1000, 2000, 3000, 4000, 5000], dtype=np.int32)}

    events = read_all(_write_tree(tmp_path, data), schema_of(HEADER + "collections: {}\n"))

    assert type_of(events.event.rho) == "5 * float32"
    assert ak.to_list(events.event.rho) == pytest.approx([1.0, 2.0, 3.0, 4.0, 5.0], rel=1e-6)


def test_raw_keeps_native_units_and_types(tree_path: str) -> None:
    events = read_all(tree_path, schema_of())

    assert ak.fields(events.jet.raw) == ["area", "rawFactor"]
    assert type_of(events.jet.raw.area) == "5 * var * float32"
    assert ak.to_list(events.jet.raw.area) == JET_AREA
    assert type_of(events.jet.raw.rawFactor) == "5 * var * float64"
    assert ak.to_list(events.jet.raw.rawFactor) == JET_RAW_FACTOR
    assert type_of(events.event.raw.run) == "5 * int32"


def test_event_number_is_also_in_raw_when_it_is_an_event_member(tree_path: str) -> None:
    events = read_all(tree_path, schema_of())

    assert type_of(events.event_number) == "5 * int64"
    assert type_of(events.event.raw.event) == "5 * uint64"
    assert ak.to_list(events.event.raw.event) == EVENT.tolist()


def test_raw_is_omitted_when_every_member_has_a_field(tmp_path: Path) -> None:
    data = {"event": EVENT, "rho": RHO, "Jet": ak.zip({"pt": jagged(JET_PT, np.float32)})}
    jet_pt_only = "collections:\n  jet:\n    container: Jet\n    fields:\n      pt: {branch: pt, unit: energy}\n"
    schema = schema_of(HEADER + jet_pt_only)

    def members(names: Sequence[str], container: str | None) -> dict[str, str]:
        return {"rho": "rho"} if container is None else cms_members(names, container)

    events = next(iterate_tree(_write_tree(tmp_path, data), schema, 100, members))[0]

    assert ak.fields(events.jet) == ["pt"]
    assert ak.fields(events.event) == ["rho"]


def test_event_fields_are_in_the_order_of_the_design_table(tree_path: str) -> None:
    events = read_all(tree_path, schema_of())

    assert ak.fields(events) == ["event_number", "entry", "event", "jet"]
    assert type_of(events.jet.pt).startswith("5 * var *")


def test_event_number_and_entry_are_correct_across_chunk_boundaries(tree_path: str) -> None:
    chunks = [events for events, _ in iterate_tree(tree_path, schema_of(), 2, cms_members)]

    assert [len(chunk) for chunk in chunks] == [2, 2, 1]
    assert [ak.to_list(chunk.entry) for chunk in chunks] == [[0, 1], [2, 3], [4]]
    assert [ak.to_list(chunk.event_number) for chunk in chunks] == [[503, 501], [505, 502], [504]]
    assert all(type_of(chunk.entry).endswith("* int64") for chunk in chunks)
    assert all(type_of(chunk.event_number).endswith("* int64") for chunk in chunks)


def test_chunks_concatenate_to_one_big_step(tree_path: str) -> None:
    whole = read_all(tree_path, schema_of(), step_size=100)
    pieces = read_all(tree_path, schema_of(), step_size=2)

    assert ak.to_list(pieces) == ak.to_list(whole)
    assert ak.type(pieces) == ak.type(whole)


@pytest.fixture
def mismatched_tree_path(tmp_path: Path) -> str:
    """The tree of `tree_path`, plus Jet_bad, whose own counter disagrees with nJet."""
    data = {
        "event": EVENT,
        "rho": RHO,
        "Jet": ak.zip(jet_columns()),
        "Jet_bad": jagged([[1.0], [2.0], [3.0], [4.0], [5.0]], np.float32),
    }
    return _write_tree(tmp_path, data)


def test_mismatched_member_raises_naming_it(mismatched_tree_path: str) -> None:
    with pytest.raises(ValueError, match="Jet_bad"):
        read_all(mismatched_tree_path, schema_of())


def test_mismatch_blames_the_odd_member_even_when_it_comes_first(tmp_path: Path) -> None:
    data = {
        "event": EVENT,
        "rho": RHO,
        "Jet": ak.zip({"vz": jagged(JET_VZ, np.float64), "hits": jagged(JET_HITS, np.int16)}),
        "Jet_pt": jagged([[1.0], [2.0], [3.0], [4.0], [5.0]], np.float32),  # `pt` is the first field in SCHEMA
    }
    with pytest.raises(ValueError, match=r"\['Jet_pt'\] disagrees"):
        read_all(_write_tree(tmp_path, data), schema_of())


def test_ignored_member_is_not_read(mismatched_tree_path: str) -> None:
    # Reading Jet_bad would raise, as in the test above.
    assert "raw" not in ak.fields(read_all(mismatched_tree_path, schema_of(with_ignore_rule("Jet_bad"))).jet)


def test_member_with_one_value_per_event_raises_naming_it(tmp_path: Path) -> None:
    data = {
        "event": EVENT,
        "rho": RHO,
        "Jet": ak.zip(jet_columns()),
        "Jet_flat": np.zeros(5, dtype=np.float32),
    }
    with pytest.raises(ValueError, match="Jet_flat"):
        read_all(_write_tree(tmp_path, data), schema_of())


def test_missing_field_branch_raises_naming_it(tree_path: str) -> None:
    schema = schema_of(SCHEMA.replace("{branch: pt, unit: energy}", "{branch: ptNotThere, unit: energy}"))

    with pytest.raises(ValueError, match="ptNotThere"):
        read_all(tree_path, schema)


def test_missing_event_number_branch_raises_naming_it(tree_path: str) -> None:
    schema = schema_of(SCHEMA.replace("event_number: event", "event_number: eventNotThere"))

    with pytest.raises(ValueError, match="eventNotThere"):
        read_all(tree_path, schema)


def test_collection_with_nothing_to_read_raises_naming_it(tree_path: str) -> None:
    schema = schema_of(HEADER + "collections:\n  muon:\n    container: Muon\n    fields: {}\n")

    with pytest.raises(ValueError, match="Muon"):
        read_all(tree_path, schema)


# A collection absent from the file (docs/specs/T14-absent-collections.md)

WITH_ABSENT_MUON = (
    SCHEMA
    + """\
  muon:
    container: Muon
    fields:
      pt: {branch: pt, unit: energy}
      pdg_id: {branch: pdgId, unit: none, type: int32}
      hits: {branch: hits, unit: none, type: uint8}
      is_loose: {branch: looseId, unit: none, type: bool}
"""
)
ABSENT_MUON_TYPE = "var * {pt: float32, pdg_id: int32, hits: uint8, is_loose: bool}"


def test_absent_collection_is_empty_in_every_event_of_every_chunk(tree_path: str) -> None:
    chunks = [events for events, _ in iterate_tree(tree_path, schema_of(WITH_ABSENT_MUON), 2, cms_members)]

    assert [len(chunk) for chunk in chunks] == [2, 2, 1]
    for chunk in chunks:
        assert ak.to_list(chunk.muon) == [[]] * len(chunk)
        assert str(ak.type(chunk.muon)) == f"{len(chunk)} * {ABSENT_MUON_TYPE}"
    assert ak.fields(chunks[0]) == ["event_number", "entry", "event", "jet", "muon"]
    assert "raw" not in ak.fields(chunks[0].muon)


def test_absent_collection_leaves_the_other_collections_as_they_were(tree_path: str) -> None:
    with_muon = read_all(tree_path, schema_of(WITH_ABSENT_MUON))
    without = read_all(tree_path, schema_of())

    assert ak.to_list(with_muon.jet) == ak.to_list(without.jet)
    assert ak.to_list(with_muon.event) == ak.to_list(without.event)


def test_absent_collections_lists_the_names_sorted(tree_path: str) -> None:
    schema = schema_of(
        WITH_ABSENT_MUON
        + "  electron:\n    container: Electron\n    fields:\n      pt: {branch: pt, unit: energy}\n"
    )
    with uproot.open(tree_path) as file:
        names = file["Events"].keys()

    assert absent_collections(names, schema, cms_members) == ["electron", "muon"]


def test_a_collection_with_any_member_and_a_declared_field_missing_still_raises(tmp_path: Path) -> None:
    data = {
        "event": EVENT,
        "rho": RHO,
        "Jet": ak.zip(jet_columns()),
        "Muon": ak.zip({"pt": jagged(JET_PT, np.float32)}),  # the schema also declares pdgId, hits and looseId
    }
    with pytest.raises(ValueError, match="pdgId"):
        read_all(_write_tree(tmp_path, data), schema_of(WITH_ABSENT_MUON))


def test_event_record_with_no_member_in_the_file_still_raises(tmp_path: Path) -> None:
    """cms_members finds nothing for the event record here (no event, run or rho): it is never an absent collection."""
    schema = schema_of(SCHEMA.replace("event_number: event", "event_number: other"))
    data = {"other": EVENT, "Jet": ak.zip(jet_columns())}

    with pytest.raises(ValueError, match="rho"):
        read_all(_write_tree(tmp_path, data), schema)


def test_missing_extra_branch_still_raises(tree_path: str) -> None:
    with pytest.raises(ValueError, match="notThere"):
        list(iterate_tree(tree_path, schema_of(), 100, cms_members, extra_branches=["notThere"]))


def test_ignore_rule_excludes_a_member_from_raw(tree_path: str) -> None:
    events = read_all(tree_path, schema_of(with_ignore_rule("Jet_area")))

    assert ak.fields(events.jet.raw) == ["rawFactor"]


def test_ignore_rule_does_not_remove_a_canonical_field(tree_path: str) -> None:
    assert "pt" in ak.fields(read_all(tree_path, schema_of(with_ignore_rule("Jet_*"))).jet)


def test_ignore_rule_excludes_a_branch_from_uncovered(tree_path: str) -> None:
    assert "stray" in uncovered_branches(tree_path, schema_of(), cms_members)
    assert "stray" not in uncovered_branches(tree_path, schema_of(with_ignore_rule("str*")), cms_members)


def test_uncovered_branches_lists_a_branch_of_nothing(tree_path: str) -> None:
    assert uncovered_branches(tree_path, schema_of(), cms_members) == ["stray", "nJet"]


def test_uncovered_branches_skips_those_in_handled(tree_path: str) -> None:
    assert uncovered_branches(tree_path, schema_of(), cms_members, handled=["nJet"]) == ["stray"]


def test_extra_branches_are_aligned_with_the_events_and_unscaled(tree_path: str) -> None:
    chunks = list(iterate_tree(tree_path, schema_of(), 2, cms_members, extra_branches=["nJet", "Jet_pt"]))

    assert [ak.to_list(extra["nJet"]) for _, extra in chunks] == [[2, 0], [1, 3], [1]]
    assert sum((ak.to_list(extra["Jet_pt"]) for _, extra in chunks), []) == JET_PT


@pytest.mark.parametrize(
    ("interpretation", "numeric"),
    [
        (uproot.AsDtype(">f4"), True),
        (uproot.AsDtype("bool"), True),
        (uproot.AsDtype((">i4", (3,))), True),  # a fixed-size array per event
        (uproot.AsDouble32(0, 1, 16), True),
        (uproot.AsJagged(uproot.AsDtype(">u2")), True),
        (uproot.AsObjects(uproot.AsVector(True, uproot.AsVector(False, np.dtype(">f4")))), True),
        (uproot.AsObjects(uproot.AsVector(True, uproot.AsString(False))), False),
        (uproot.AsDtype([("m_persKey", ">u4"), ("m_persIndex", ">u4")]), False),
    ],
)
def test_is_numeric_branch_by_interpretation(interpretation: object, numeric: bool) -> None:
    assert is_numeric_branch(SimpleNamespace(interpretation=interpretation)) is numeric


@pytest.mark.parametrize("name", ["PFCands_pt", "nPFCands", "HLT_IsoMu24"])
def test_is_numeric_branch_true_in_nanoaod(testdata: Path, name: str) -> None:
    with uproot.open(testdata / "cms/step6_nano.root") as file:
        assert is_numeric_branch(file["Events"][name])


@pytest.fixture
def physlite_path(testdata: Path) -> str:
    return str(testdata / "atlas/DAOD_PHYSLITE.out.pool.root")


def test_is_numeric_branch_on_physlite_vectors_of_vectors(physlite_path: str) -> None:
    with uproot.open(physlite_path) as file:
        tree = file["CollectionTree"]
        assert is_numeric_branch(tree["AnalysisJetsAuxDyn.constituentWeights"])
        assert not is_numeric_branch(tree["AnalysisJetsAuxDyn.constituentLinks"])


def test_is_numeric_branch_is_safe_on_every_physlite_branch(physlite_path: str) -> None:
    with uproot.open(physlite_path) as file:
        tree = file["CollectionTree"]
        results = {name: is_numeric_branch(branch) for name, branch in tree.items()}

    assert not results["EventInfoAuxDyn.hardScatterVertexLink"]
    assert not results["EventInfoAuxDyn.hardScatterVertexLink/EventInfoAuxDyn.hardScatterVertexLink"]
    assert not results["AnalysisJetsAuxDyn.btaggingLink"]
    assert not results["GlobalChargedParticleFlowObjectsAux."]
    assert not results["TruthParticlesAux./TruthParticlesAux.prodVtxLink"]
    assert results["AnalysisJetsAuxDyn.btaggingLink/AnalysisJetsAuxDyn.btaggingLink.m_persKey"]


PHYSLITE_SCHEMA = """\
source: demo_physlite
tree: CollectionTree
event_number: EventInfoAuxDyn.eventNumber
units: {energy: MeV, length: mm}
event:
  container: EventInfo
  fields:
    mu: {branch: actualInteractionsPerCrossing, unit: none}
collections:
  flow_element:
    container: GlobalChargedParticleFlowObjects
    fields:
      pt: {branch: pt, unit: energy}
  jet:
    container: AnalysisJets
    fields:
      pt: {branch: pt, unit: energy}
"""


def physlite_members(names: Sequence[str], container: str | None) -> dict[str, str]:
    """PHYSLITE-style lookup: <C>AuxDyn.<v> and <C>Aux./<C>Aux.<v>, leaving out the halves of split links."""
    found = {}
    for prefix in (f"{container}AuxDyn.", f"{container}Aux./{container}Aux."):
        found |= {name.removeprefix(prefix): name for name in names if name.startswith(prefix)}
    return {member: name for member, name in found.items() if "/" not in member}


def test_physlite_reads_nested_members_and_vectors_of_vectors(physlite_path: str) -> None:
    schema = schema_of(PHYSLITE_SCHEMA)
    static_pt = "GlobalChargedParticleFlowObjectsAux./GlobalChargedParticleFlowObjectsAux.pt"

    chunks = list(iterate_tree(physlite_path, schema, 40, physlite_members, extra_branches=[static_pt]))
    events = ak.concatenate([chunk for chunk, _ in chunks])
    in_mev = ak.concatenate([extra[static_pt] for _, extra in chunks])

    assert len(events) == 100
    assert ak.all(np.abs(ak.flatten(events.flow_element.pt) - ak.flatten(in_mev) * 1e-3) < 1e-3)
    assert events.jet.raw.constituentWeights.ndim == 3
    assert "constituentLinks" not in ak.fields(events.jet.raw)
    assert "btaggingLink" not in ak.fields(events.jet.raw)
    assert "hardScatterVertexLink" not in ak.fields(events.event.raw)
    assert ak.to_list(events.event_number) == ak.to_list(events.event.raw.eventNumber)
    assert type_of(events.event.raw.eventNumber) == "100 * uint64"


def test_physlite_uncovered_branches_walks_split_parents_and_matches_rules_on_either_name(physlite_path: str) -> None:
    schema = schema_of(PHYSLITE_SCHEMA)
    nested = "TruthParticlesAux./TruthParticlesAux.m"
    own_name_rule = schema_of(with_ignore_rule("TruthParticlesAux.m", PHYSLITE_SCHEMA))
    full_key_rule = schema_of(with_ignore_rule(nested, PHYSLITE_SCHEMA))

    uncovered = uncovered_branches(physlite_path, schema, physlite_members)

    assert nested in uncovered
    assert "TruthParticlesAux." in uncovered  # a split parent is a top-level branch
    assert "AnalysisJetsAuxDyn.pt" not in uncovered
    assert "EventInfoAuxDyn.hardScatterVertexLink" in uncovered  # a member, but not numeric, so never read
    assert nested not in uncovered_branches(physlite_path, own_name_rule, physlite_members)
    assert nested not in uncovered_branches(physlite_path, full_key_rule, physlite_members)


def test_physlite_undeclared_non_numeric_member_is_reported(physlite_path: str) -> None:
    schema = schema_of(PHYSLITE_SCHEMA)
    link = "AnalysisJetsAuxDyn.constituentLinks"
    ignored = schema_of(with_ignore_rule(link, PHYSLITE_SCHEMA))

    assert link in uncovered_branches(physlite_path, schema, physlite_members)
    assert link not in uncovered_branches(physlite_path, schema, physlite_members, handled=[link])
    assert link not in uncovered_branches(physlite_path, ignored, physlite_members)
