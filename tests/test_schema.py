"""Tests of the YAML schema loader and of the `testdata` fixture. None of them reads a data file."""

from pathlib import Path

import pytest

from colviews.schema import (
    CollectionSpec,
    FieldSpec,
    IgnoreRule,
    LinkSpec,
    ShallowCopySpec,
    SourceSchema,
    load_schema,
    parse_schema,
)

ORIGIN = "demo.yaml"

VALID_SCHEMA = """\
source: demo_source
tree: CollectionTree
event_number: eventNumber
units: {energy: MeV, length: cm}
event:
  fields:
    mu: {branch: actualInteractionsPerCrossing, unit: none}
collections:
  track:
    container: InDetTrackParticles
    fields:
      pt: {branch: pt, unit: energy}
      z0: {branch: z0, unit: length}
      q_over_p: {branch: qOverP, unit: inverse_energy}
      phi: {branch: phi, unit: none}
  flow_element:
    container: GlobalChargedParticleFlowObjects
    fields:
      eta: {branch: eta, unit: none}
    links:
      track: {kind: element_link_first, branch: chargedObjectLinks, targets: {InDetTrackParticles: track}}
    shallow_copies:
      chsg:
        container: CHSGChargedParticleFlowObjects
        fields:
          matched_to_pv: {branch: matchedToPV, unit: none}
  jet:
    container: AnalysisJets
    fields:
      energy: {branch: e, unit: energy}
    links:
      leading_track: {kind: element_link, branch: leadingTrackLink, targets: {InDetTrackParticles: track}}
      constituent:
        kind: element_link_list
        branch: constituentLinks
        targets: {CHSGChargedParticleFlowObjects: flow_element, InDetTrackParticles: track}
      ghost_track:
        kind: index_table
        table: JetGhostTracks
        parent: jetIdx
        child: trackIdx
        targets: {InDetTrackParticles: track}
ignore:
  - {pattern: "HLT_*", reason: "trigger decisions"}
"""

# Fragments of VALID_SCHEMA that several test edits start from.
MU_FIELD = "mu: {branch: actualInteractionsPerCrossing, unit: none}"
Z0_FIELD = "z0: {branch: z0, unit: length}"
PHI_FIELD = "phi: {branch: phi, unit: none}"
ETA_FIELD = "eta: {branch: eta, unit: none}"
JET_ENERGY_FIELD = "energy: {branch: e, unit: energy}"
MATCHED_TO_PV_FIELD = "matched_to_pv: {branch: matchedToPV, unit: none}"
CONSTITUENT_TARGETS = "targets: {CHSGChargedParticleFlowObjects: flow_element, InDetTrackParticles: track}"
GHOST_TRACK_TARGETS = "targets: {InDetTrackParticles: track}\n"
ADD_EVENT_LINK = "event:\n  links:\n    hard_scatter: {kind: element_link, branch: b, targets: %s}\n  fields:"


def test_valid_schema_parses_into_the_expected_dataclasses():
    expected = SourceSchema(
        source="demo_source",
        tree="CollectionTree",
        event_number="eventNumber",
        energy_to_gev=1e-3,
        length_to_mm=10.0,
        event=CollectionSpec(
            name="event",
            container=None,
            fields=(FieldSpec("mu", "actualInteractionsPerCrossing", None),),
            links=(),
            shallow_copies=(),
        ),
        collections=(
            CollectionSpec(
                name="track",
                container="InDetTrackParticles",
                fields=(
                    FieldSpec("pt", "pt", "energy"),
                    FieldSpec("z0", "z0", "length"),
                    FieldSpec("q_over_p", "qOverP", "inverse_energy"),
                    FieldSpec("phi", "phi", None),
                ),
                links=(),
                shallow_copies=(),
            ),
            CollectionSpec(
                name="flow_element",
                container="GlobalChargedParticleFlowObjects",
                fields=(FieldSpec("eta", "eta", None),),
                links=(
                    LinkSpec(
                        name="track",
                        kind="element_link_first",
                        targets={"InDetTrackParticles": "track"},
                        branch="chargedObjectLinks",
                        table=None,
                        parent=None,
                        child=None,
                    ),
                ),
                shallow_copies=(
                    ShallowCopySpec(
                        prefix="chsg",
                        container="CHSGChargedParticleFlowObjects",
                        fields=(FieldSpec("matched_to_pv", "matchedToPV", None),),
                    ),
                ),
            ),
            CollectionSpec(
                name="jet",
                container="AnalysisJets",
                fields=(FieldSpec("energy", "e", "energy"),),
                links=(
                    LinkSpec(
                        name="leading_track",
                        kind="element_link",
                        targets={"InDetTrackParticles": "track"},
                        branch="leadingTrackLink",
                        table=None,
                        parent=None,
                        child=None,
                    ),
                    LinkSpec(
                        name="constituent",
                        kind="element_link_list",
                        targets={"CHSGChargedParticleFlowObjects": "flow_element", "InDetTrackParticles": "track"},
                        branch="constituentLinks",
                        table=None,
                        parent=None,
                        child=None,
                    ),
                    LinkSpec(
                        name="ghost_track",
                        kind="index_table",
                        targets={"InDetTrackParticles": "track"},
                        branch=None,
                        table="JetGhostTracks",
                        parent="jetIdx",
                        child="trackIdx",
                    ),
                ),
                shallow_copies=(),
            ),
        ),
        ignore=(IgnoreRule("HLT_*", "trigger decisions"),),
    )
    assert parse_schema(VALID_SCHEMA, ORIGIN) == expected


def test_scale_with_mev_and_cm():
    schema = parse_schema(VALID_SCHEMA, ORIGIN)
    assert schema.scale("energy") == 1e-3
    assert schema.scale("length") == 10
    assert schema.scale("inverse_energy") == 1000
    assert schema.scale(None) == 1.0


def test_scale_with_gev_and_mm():
    schema = parse_schema(_edited("units: {energy: MeV, length: cm}", "units: {energy: GeV, length: mm}"), ORIGIN)
    assert schema.scale("energy") == 1.0
    assert schema.scale("length") == 1.0
    assert schema.scale("inverse_energy") == 1.0


@pytest.mark.parametrize(
    "targets, expected",
    [
        (
            "{InDetTrackParticles: track, AnalysisJets: jet, GlobalChargedParticleFlowObjects: flow_element}",
            ["InDetTrackParticles", "AnalysisJets", "GlobalChargedParticleFlowObjects"],
        ),
        (
            "{AnalysisJets: jet, GlobalChargedParticleFlowObjects: flow_element, InDetTrackParticles: track}",
            ["AnalysisJets", "GlobalChargedParticleFlowObjects", "InDetTrackParticles"],
        ),
    ],
)
def test_target_codes_follow_yaml_order(targets, expected):
    text = _edited(CONSTITUENT_TARGETS, f"targets: {targets}")
    constituent = _collection(parse_schema(text, ORIGIN), "jet").links[1]
    assert constituent.name == "constituent"
    assert list(constituent.targets) == expected


def test_a_link_may_target_a_collection_declared_later_in_the_file():
    old = "branch: chargedObjectLinks, targets: {InDetTrackParticles: track}}"
    text = _edited(old, "branch: chargedObjectLinks, targets: {AnalysisJets: jet}}")
    assert _collection(parse_schema(text, ORIGIN), "flow_element").links[0].targets == {"AnalysisJets": "jet"}


def test_tree_and_event_number_are_none_for_non_root_sources():
    old = "tree: CollectionTree\nevent_number: eventNumber\n"
    schema = parse_schema(_edited(old, "tree: null\nevent_number: null\n"), ORIGIN)
    assert schema.tree is None
    assert schema.event_number is None


def test_event_record_may_name_a_container():
    text = _edited("event:\n  fields:", "event:\n  container: EventInfo\n  fields:")
    assert parse_schema(text, ORIGIN).event.container == "EventInfo"


def test_a_field_without_a_type_is_float32():
    jet = _collection(parse_schema(VALID_SCHEMA, ORIGIN), "jet")
    assert jet.fields[0].type == "float32"


def test_a_field_may_declare_its_type():
    text = _edited("energy: {branch: e, unit: energy}", "energy: {branch: e, unit: energy, type: uint8}")
    assert _collection(parse_schema(text, ORIGIN), "jet").fields[0].type == "uint8"


def test_a_shallow_copy_may_repeat_a_branch_of_its_parent_collection():
    """CHSG copies carry the same variable names as the Global container, so a repeat is compared per block only."""
    text = _edited(MATCHED_TO_PV_FIELD, f"{MATCHED_TO_PV_FIELD}\n          eta: {{branch: eta, unit: none}}")
    flow_element = _collection(parse_schema(text, ORIGIN), "flow_element")
    assert FieldSpec("eta", "eta", None) in flow_element.fields
    assert FieldSpec("eta", "eta", None) in flow_element.shallow_copies[0].fields


@pytest.mark.parametrize(
    "old, new, message",
    [
        (
            "pt: {branch: pt, unit: energy}",
            "pt: {branch: pt, unit: energy, type: complex64}",
            "collections.track.fields.pt.type: unknown type 'complex64'",
        ),
        # An unknown key, at every level of the schema.
        ("tree: CollectionTree", "tree: CollectionTree\ntreee: x", "schema: unknown key 'treee'"),
        ("units: {energy: MeV,", "units: {time: ns, energy: MeV,", "units: unknown key 'time'"),
        ("event:\n  fields:", "event:\n  extra: 1\n  fields:", "event: unknown key 'extra'"),
        (
            MU_FIELD,
            "mu: {branch: actualInteractionsPerCrossing, unit: none, scale: 2}",
            "event.fields.mu: unknown key 'scale'",
        ),
        (
            "    container: InDetTrackParticles\n",
            "    container: InDetTrackParticles\n    contaner: x\n",
            "collections.track: unknown key 'contaner'",
        ),
        ("z0: {branch: z0,", "z0: {branh: z0, branch: z0,", "collections.track.fields.z0: unknown key 'branh'"),
        (
            "leading_track: {kind: element_link,",
            "leading_track: {bogus: 1, kind: element_link,",
            "collections.jet.links.leading_track: unknown key 'bogus'",
        ),
        (
            "leading_track: {kind: element_link,",
            "leading_track: {table: T, kind: element_link,",
            "collections.jet.links.leading_track: unknown key 'table'",
        ),
        (
            "        kind: index_table\n",
            "        kind: index_table\n        branch: b\n",
            "collections.jet.links.ghost_track: unknown key 'branch'",
        ),
        (
            "        container: CHSGChargedParticleFlowObjects\n",
            "        container: CHSGChargedParticleFlowObjects\n        bogus: x\n",
            "collections.flow_element.shallow_copies.chsg: unknown key 'bogus'",
        ),
        (
            MATCHED_TO_PV_FIELD,
            "matched_to_pv: {branch: matchedToPV, unit: none, scale: 2}",
            "collections.flow_element.shallow_copies.chsg.fields.matched_to_pv: unknown key 'scale'",
        ),
        ('reason: "trigger decisions"', 'reason: "trigger decisions", note: x', "ignore[0]: unknown key 'note'"),
        # An unknown unit name or unit kind.
        ("{energy: MeV,", "{energy: TeV,", "units.energy: unknown unit name 'TeV'"),
        ("length: cm}", "length: m}", "units.length: unknown unit name 'm'"),
        ("unit: length", "unit: distance", "collections.track.fields.z0.unit: unknown unit kind 'distance'"),
        (Z0_FIELD, "z0: {branch: z0, unit: None}", "collections.track.fields.z0.unit: unknown unit kind 'None'"),
        (Z0_FIELD, "z0: {branch: z0, unit: 7}", "collections.track.fields.z0.unit: expected a string, got 7"),
        # `unit` is mandatory on every field: absent or null is missing, also on the event and on shallow copies.
        (Z0_FIELD, "z0: {branch: z0}", "collections.track.fields.z0: missing required key 'unit'"),
        (Z0_FIELD, "z0: {branch: z0, unit: null}", "collections.track.fields.z0: missing required key 'unit'"),
        (
            Z0_FIELD,
            "z0:\n        branch: z0\n        unit:",
            "collections.track.fields.z0: missing required key 'unit'",
        ),
        (MU_FIELD, "mu: {branch: actualInteractionsPerCrossing}", "event.fields.mu: missing required key 'unit'"),
        (
            MATCHED_TO_PV_FIELD,
            "matched_to_pv: {branch: matchedToPV}",
            "collections.flow_element.shallow_copies.chsg.fields.matched_to_pv: missing required key 'unit'",
        ),
        # An unknown link kind.
        (
            "{kind: element_link,",
            "{kind: ghost_link,",
            "collections.jet.links.leading_track.kind: unknown link kind 'ghost_link'",
        ),
        # A missing required key, one case per required key.
        ("source: demo_source\n", "", "schema: missing required key 'source'"),
        ("tree: CollectionTree\n", "", "schema: missing required key 'tree'"),
        ("event_number: eventNumber\n", "", "schema: missing required key 'event_number'"),
        ("units: {energy: MeV, length: cm}\n", "", "schema: missing required key 'units'"),
        ("{energy: MeV, length: cm}", "{length: cm}", "units: missing required key 'energy'"),
        ("{energy: MeV, length: cm}", "{energy: MeV}", "units: missing required key 'length'"),
        (f"event:\n  fields:\n    {MU_FIELD}\n", "", "schema: missing required key 'event'"),
        (f"  fields:\n    {MU_FIELD}\n", "  container: EventInfo\n", "event: missing required key 'fields'"),
        ("    container: InDetTrackParticles\n", "", "collections.track: missing required key 'container'"),
        (f"    fields:\n      {JET_ENERGY_FIELD}\n", "", "collections.jet: missing required key 'fields'"),
        (Z0_FIELD, "z0: {unit: length}", "collections.track.fields.z0: missing required key 'branch'"),
        (
            "leading_track: {kind: element_link, ",
            "leading_track: {",
            "collections.jet.links.leading_track: missing required key 'kind'",
        ),
        (
            "branch: leadingTrackLink, targets: {InDetTrackParticles: track}}",
            "branch: leadingTrackLink}",
            "collections.jet.links.leading_track: missing required key 'targets'",
        ),
        (
            "branch: leadingTrackLink, ",
            "",
            "collections.jet.links.leading_track: missing required key 'branch'",
        ),
        ("        table: JetGhostTracks\n", "", "collections.jet.links.ghost_track: missing required key 'table'"),
        ("        parent: jetIdx\n", "", "collections.jet.links.ghost_track: missing required key 'parent'"),
        ("        child: trackIdx\n", "", "collections.jet.links.ghost_track: missing required key 'child'"),
        (
            "        container: CHSGChargedParticleFlowObjects\n",
            "",
            "collections.flow_element.shallow_copies.chsg: missing required key 'container'",
        ),
        (
            f"        fields:\n          {MATCHED_TO_PV_FIELD}\n",
            "",
            "collections.flow_element.shallow_copies.chsg: missing required key 'fields'",
        ),
        ('{pattern: "HLT_*", ', "{", "ignore[0]: missing required key 'pattern'"),
        (', reason: "trigger decisions"', "", "ignore[0]: missing required key 'reason'"),
        # A required key that is present but null counts as missing.
        ("z0: {branch: z0,", "z0: {branch: null,", "collections.track.fields.z0: missing required key 'branch'"),
        # `tree` and `event_number` are both null or both set.
        ("tree: CollectionTree", "tree: null", "schema: 'tree' and 'event_number' must be both null or both set"),
        (
            "event_number: eventNumber",
            "event_number:",
            "schema: 'tree' and 'event_number' must be both null or both set",
        ),
        # A link target naming a collection the schema does not declare, or a raw container not of that collection.
        (
            GHOST_TRACK_TARGETS,
            "targets: {InDetTrackParticles: trck}\n",
            "collections.jet.links.ghost_track.targets.InDetTrackParticles: "
            "collection 'trck' is not declared in the schema",
        ),
        (
            GHOST_TRACK_TARGETS,
            "targets: {InDetTrackParticle: track}\n",
            "collections.jet.links.ghost_track.targets.InDetTrackParticle: "
            "'InDetTrackParticle' is not a container of collection 'track'",
        ),
        (
            GHOST_TRACK_TARGETS,
            "targets: {CHSGChargedParticleFlowObjects: track}\n",
            "collections.jet.links.ghost_track.targets.CHSGChargedParticleFlowObjects: "
            "'CHSGChargedParticleFlowObjects' is not a container of collection 'track'",
        ),
        # Links on the event record obey the same two target rules, and the event record is not itself a target.
        (
            "event:\n  fields:",
            ADD_EVENT_LINK % "{InDetTrackParticles: nope}",
            "event.links.hard_scatter.targets.InDetTrackParticles: collection 'nope' is not declared in the schema",
        ),
        (
            "event:\n  fields:",
            ADD_EVENT_LINK % "{Typo: track}",
            "event.links.hard_scatter.targets.Typo: 'Typo' is not a container of collection 'track'",
        ),
        (
            "event:\n  fields:",
            ADD_EVENT_LINK % "{EventInfo: event}",
            "event.links.hard_scatter.targets.EventInfo: collection 'event' is not declared in the schema",
        ),
        # One `child` column cannot produce a target code.
        (
            GHOST_TRACK_TARGETS,
            "targets: {InDetTrackParticles: track, AnalysisJets: jet}\n",
            "collections.jet.links.ghost_track.targets: an index_table link takes exactly one target, got 2",
        ),
        # The same raw branch mapped twice in one `fields` block.
        (
            PHI_FIELD,
            f"{PHI_FIELD}\n      azimuth: {{branch: phi, unit: none}}",
            "collections.track.fields.azimuth.branch: raw branch 'phi' is mapped twice in this block",
        ),
        (
            MU_FIELD,
            f"{MU_FIELD}\n    mu_again: {{branch: actualInteractionsPerCrossing, unit: none}}",
            "event.fields.mu_again.branch: raw branch 'actualInteractionsPerCrossing' is mapped twice in this block",
        ),
        (
            MATCHED_TO_PV_FIELD,
            f"{MATCHED_TO_PV_FIELD}\n          pv_flag: {{branch: matchedToPV, unit: none}}",
            "collections.flow_element.shallow_copies.chsg.fields.pv_flag.branch: "
            "raw branch 'matchedToPV' is mapped twice in this block",
        ),
        # Duplicate canonical names: the same key twice, which PyYAML alone would silently collapse ...
        (PHI_FIELD, f"{PHI_FIELD}\n      phi: {{branch: phi2, unit: none}}", "duplicate key 'phi'"),
        # ... or two declarations producing the same column on the collection.
        (
            ETA_FIELD,
            f"{ETA_FIELD}\n      chsg_matched_to_pv: {{branch: x, unit: none}}",
            "collections.flow_element: duplicate canonical name 'chsg_matched_to_pv'",
        ),
        (
            JET_ENERGY_FIELD,
            f"{JET_ENERGY_FIELD}\n      ghost_track_index: {{branch: x, unit: none}}",
            "collections.jet: duplicate canonical name 'ghost_track_index'",
        ),
        (
            JET_ENERGY_FIELD,
            f"{JET_ENERGY_FIELD}\n      constituent_target: {{branch: x, unit: none}}",
            "collections.jet: duplicate canonical name 'constituent_target'",
        ),
        # Reserved names: the `raw` record of a collection or of the event, and what a reader emits beside collections.
        (PHI_FIELD, "raw: {branch: phi, unit: none}", "collections.track: reserved name 'raw'"),
        (MU_FIELD, "raw: {branch: actualInteractionsPerCrossing, unit: none}", "event: reserved name 'raw'"),
        (
            "collections:\n",
            "collections:\n  event:\n    container: C\n    fields: {}\n",
            "collections.event: reserved collection name 'event'",
        ),
        (
            "collections:\n",
            "collections:\n  entry:\n    container: C\n    fields: {}\n",
            "collections.entry: reserved collection name 'entry'",
        ),
        (
            "collections:\n",
            "collections:\n  event_number:\n    container: C\n    fields: {}\n",
            "collections.event_number: reserved collection name 'event_number'",
        ),
        # An ignore rule has to say why.
        ('reason: "trigger decisions"', 'reason: ""', "ignore[0].reason: must state why the branches are ignored"),
        ('reason: "trigger decisions"', 'reason: "   "', "ignore[0].reason: must state why the branches are ignored"),
    ],
)
def test_invalid_schema_names_the_origin_and_the_offending_key(old, new, message):
    with pytest.raises(ValueError) as error:
        parse_schema(_edited(old, new), ORIGIN)
    assert str(error.value).startswith(f"{ORIGIN}: ")
    assert message in str(error.value)


def test_missing_collections_key():
    text = "source: s\ntree: null\nevent_number: null\nunits: {energy: GeV, length: mm}\nevent: {fields: {}}\n"
    with pytest.raises(ValueError, match=f"^{ORIGIN}: schema: missing required key 'collections'$"):
        parse_schema(text, ORIGIN)


@pytest.mark.parametrize(
    "old, new, message",
    [
        (
            GHOST_TRACK_TARGETS,
            "targets: {}\n",
            "collections.jet.links.ghost_track: missing required key 'targets'",
        ),
        (
            GHOST_TRACK_TARGETS,
            "targets: {InDetTrackParticles: [track]}\n",
            "collections.jet.links.ghost_track.targets.InDetTrackParticles: expected a string",
        ),
        (
            ETA_FIELD,
            "no: {branch: eta, unit: none}",  # YAML reads an unquoted `no` as the boolean False
            "collections.flow_element.fields: expected a mapping",
        ),
        ("z0: {branch: z0,", "z0: {branch: 7,", "collections.track.fields.z0.branch: expected a string"),
        ("  - {pattern:", "  - bare\n  - {pattern:", "ignore[0]: expected a mapping"),
        ('  - {pattern: "HLT_*", reason: "trigger decisions"}\n', "  x: y\n", "ignore: expected a list"),
        ('{pattern: "HLT_*",', "{pattern: *HLT,", "undefined alias"),  # an unquoted * starts a YAML alias
    ],
)
def test_malformed_values_raise_valueerror_naming_the_origin(old, new, message):
    with pytest.raises(ValueError) as error:
        parse_schema(_edited(old, new), ORIGIN)
    assert str(error.value).startswith(f"{ORIGIN}: ")
    assert message in str(error.value)


def test_empty_document_raises_valueerror_naming_the_origin():
    with pytest.raises(ValueError, match=f"^{ORIGIN}: schema: expected a mapping"):
        parse_schema("", ORIGIN)


def test_load_schema_parses_the_file_under_the_package_schemas_directory(monkeypatch, tmp_path):
    requested_packages = []

    def fake_files(package: str) -> Path:
        requested_packages.append(package)
        return tmp_path

    (tmp_path / "schemas").mkdir()
    (tmp_path / "schemas" / "demo_source.yaml").write_text(VALID_SCHEMA, encoding="utf-8")
    (tmp_path / "schemas" / "broken.yaml").write_text("source: s\n", encoding="utf-8")
    (tmp_path / "schemas" / "renamed.yaml").write_text(VALID_SCHEMA, encoding="utf-8")
    monkeypatch.setattr("colviews.schema.resources.files", fake_files)

    assert load_schema("demo_source") == parse_schema(VALID_SCHEMA, ORIGIN)
    assert set(requested_packages) == {"colviews"}
    with pytest.raises(ValueError, match="^schemas/broken.yaml: "):
        load_schema("broken")
    mismatch = "^schemas/renamed.yaml: source is 'demo_source', but 'renamed' was requested$"
    with pytest.raises(ValueError, match=mismatch):
        load_schema("renamed")


def test_load_schema_of_an_unknown_source_names_the_missing_file():
    with pytest.raises(FileNotFoundError, match="colviews/schemas/no_such_source.yaml"):
        load_schema("no_such_source")


def _edited(old: str, new: str) -> str:
    """VALID_SCHEMA with `old`, which must occur exactly once, replaced by `new`."""
    assert VALID_SCHEMA.count(old) == 1, f"the test edit {old!r} must match exactly once"
    return VALID_SCHEMA.replace(old, new)


def _collection(schema: SourceSchema, name: str) -> CollectionSpec:
    return next(collection for collection in schema.collections if collection.name == name)


CONFTEST = Path(__file__).with_name("conftest.py")


def _run_a_test_using_the_fixture(pytester: pytest.Pytester):
    """Run, in a separate pytest process, one test that requests `testdata` from the real conftest."""
    pytester.makeconftest(CONFTEST.read_text(encoding="utf-8"))
    pytester.makepyfile(
        """
        import os
        from pathlib import Path

        def test_uses_fixture(testdata):
            assert isinstance(testdata, Path)
            assert testdata == Path(os.environ["COLVIEWS_TESTDATA"])
        """
    )
    return pytester.runpytest_subprocess()


@pytest.mark.parametrize("value", [None, "", "/no/such/directory"], ids=["unset", "empty", "missing-directory"])
def test_testdata_fixture_fails_and_does_not_skip_without_the_directory(pytester, monkeypatch, value):
    if value is None:
        monkeypatch.delenv("COLVIEWS_TESTDATA", raising=False)
    else:
        monkeypatch.setenv("COLVIEWS_TESTDATA", value)

    result = _run_a_test_using_the_fixture(pytester)

    result.assert_outcomes(errors=1)  # a failure during fixture setup; assert_outcomes also requires skipped == 0
    result.stdout.fnmatch_lines(["*COLVIEWS_TESTDATA is unset or not a directory*Set it to*"])


def test_testdata_fixture_returns_the_directory_as_a_path(pytester, monkeypatch):
    monkeypatch.setenv("COLVIEWS_TESTDATA", str(pytester.path))
    _run_a_test_using_the_fixture(pytester).assert_outcomes(passed=1)
