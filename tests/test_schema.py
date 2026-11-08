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
    mu: {branch: actualInteractionsPerCrossing}
collections:
  track:
    container: InDetTrackParticles
    fields:
      pt: {branch: pt, unit: energy}
      z0: {branch: z0, unit: length}
      q_over_p: {branch: qOverP, unit: inverse_energy}
      phi: {branch: phi}
  flow_element:
    container: GlobalChargedParticleFlowObjects
    fields:
      eta: {branch: eta}
    links:
      track: {kind: element_link_first, branch: chargedObjectLinks, targets: {InDetTrackParticles: track}}
    shallow_copies:
      chsg:
        container: CHSGChargedParticleFlowObjects
        fields:
          matched_to_pv: {branch: matchedToPV}
  jet:
    container: AnalysisJets
    fields:
      energy: {branch: e, unit: energy}
    links:
      leading_track: {kind: element_link, branch: leadingTrackLink, targets: {InDetTrackParticles: track}}
      constituent:
        kind: element_link_list
        branch: constituentLinks
        targets: {GlobalCharged: flow_element, Tracks: track}
      ghost_track: {kind: index_table, table: JetGhostTracks, parent: jetIdx, child: trackIdx, targets: {Tracks: track}}
ignore:
  - {pattern: "HLT_*", reason: "trigger decisions"}
"""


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
                        targets={"GlobalCharged": "flow_element", "Tracks": "track"},
                        branch="constituentLinks",
                        table=None,
                        parent=None,
                        child=None,
                    ),
                    LinkSpec(
                        name="ghost_track",
                        kind="index_table",
                        targets={"Tracks": "track"},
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
        ("{Zeta: track, Alpha: jet, Mu: flow_element}", ["Zeta", "Alpha", "Mu"]),
        ("{Alpha: jet, Mu: flow_element, Zeta: track}", ["Alpha", "Mu", "Zeta"]),
    ],
)
def test_target_codes_follow_yaml_order(targets, expected):
    text = _edited("targets: {GlobalCharged: flow_element, Tracks: track}", f"targets: {targets}")
    constituent = _collection(parse_schema(text, ORIGIN), "jet").links[1]
    assert constituent.name == "constituent"
    assert list(constituent.targets) == expected


def test_tree_and_event_number_are_none_for_non_root_sources():
    text = _edited("tree: CollectionTree\nevent_number: eventNumber\n", "")
    schema = parse_schema(text, ORIGIN)
    assert schema.tree is None
    assert schema.event_number is None


def test_event_record_may_name_a_container():
    text = _edited("event:\n  fields:", "event:\n  container: EventInfo\n  fields:")
    assert parse_schema(text, ORIGIN).event.container == "EventInfo"


@pytest.mark.parametrize(
    "old, new, message",
    [
        # An unknown key, at every level of the schema.
        ("tree: CollectionTree", "tree: CollectionTree\ntreee: x", "schema: unknown key 'treee'"),
        ("units: {energy: MeV,", "units: {time: ns, energy: MeV,", "units: unknown key 'time'"),
        ("event:\n  fields:", "event:\n  extra: 1\n  fields:", "event: unknown key 'extra'"),
        (
            "mu: {branch: actualInteractionsPerCrossing}",
            "mu: {branch: actualInteractionsPerCrossing, scale: 2}",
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
            "ghost_track: {kind: index_table,",
            "ghost_track: {branch: b, kind: index_table,",
            "collections.jet.links.ghost_track: unknown key 'branch'",
        ),
        (
            "        container: CHSGChargedParticleFlowObjects\n",
            "        container: CHSGChargedParticleFlowObjects\n        bogus: x\n",
            "collections.flow_element.shallow_copies.chsg: unknown key 'bogus'",
        ),
        (
            "matched_to_pv: {branch: matchedToPV}",
            "matched_to_pv: {branch: matchedToPV, scale: 2}",
            "collections.flow_element.shallow_copies.chsg.fields.matched_to_pv: unknown key 'scale'",
        ),
        ('reason: "trigger decisions"', 'reason: "trigger decisions", note: x', "ignore[0]: unknown key 'note'"),
        # An unknown unit name or unit kind.
        ("{energy: MeV,", "{energy: TeV,", "units.energy: unknown unit name 'TeV'"),
        ("length: cm}", "length: m}", "units.length: unknown unit name 'm'"),
        ("unit: length", "unit: distance", "collections.track.fields.z0.unit: unknown unit kind 'distance'"),
        # An unknown link kind.
        (
            "{kind: element_link,",
            "{kind: ghost_link,",
            "collections.jet.links.leading_track.kind: unknown link kind 'ghost_link'",
        ),
        # A missing required key, one case per required key.
        ("source: demo_source\n", "", "schema: missing required key 'source'"),
        ("units: {energy: MeV, length: cm}\n", "", "schema: missing required key 'units'"),
        ("{energy: MeV, length: cm}", "{length: cm}", "units: missing required key 'energy'"),
        ("{energy: MeV, length: cm}", "{energy: MeV}", "units: missing required key 'length'"),
        (
            "event:\n  fields:\n    mu: {branch: actualInteractionsPerCrossing}\n",
            "",
            "schema: missing required key 'event'",
        ),
        (
            "  fields:\n    mu: {branch: actualInteractionsPerCrossing}\n",
            "  container: EventInfo\n",
            "event: missing required key 'fields'",
        ),
        ("    container: InDetTrackParticles\n", "", "collections.track: missing required key 'container'"),
        (
            "    fields:\n      energy: {branch: e, unit: energy}\n",
            "",
            "collections.jet: missing required key 'fields'",
        ),
        (
            "z0: {branch: z0, unit: length}",
            "z0: {unit: length}",
            "collections.track.fields.z0: missing required key 'branch'",
        ),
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
        ("table: JetGhostTracks, ", "", "collections.jet.links.ghost_track: missing required key 'table'"),
        ("parent: jetIdx, ", "", "collections.jet.links.ghost_track: missing required key 'parent'"),
        ("child: trackIdx, ", "", "collections.jet.links.ghost_track: missing required key 'child'"),
        (
            "        container: CHSGChargedParticleFlowObjects\n",
            "",
            "collections.flow_element.shallow_copies.chsg: missing required key 'container'",
        ),
        (
            "        fields:\n          matched_to_pv: {branch: matchedToPV}\n",
            "",
            "collections.flow_element.shallow_copies.chsg: missing required key 'fields'",
        ),
        ('{pattern: "HLT_*", ', "{", "ignore[0]: missing required key 'pattern'"),
        (', reason: "trigger decisions"', "", "ignore[0]: missing required key 'reason'"),
        # A required key that is present but null counts as missing.
        ("z0: {branch: z0,", "z0: {branch: null,", "collections.track.fields.z0: missing required key 'branch'"),
        # A link target naming a collection the schema does not declare.
        (
            "targets: {Tracks: track}",
            "targets: {Tracks: trck}",
            "collections.jet.links.ghost_track.targets.Tracks: collection 'trck' is not declared in the schema",
        ),
        # Duplicate canonical names: the same key twice, which PyYAML alone would silently collapse ...
        ("      phi: {branch: phi}\n", "      phi: {branch: phi}\n      phi: {branch: phi2}\n", "duplicate key 'phi'"),
        # ... or two declarations producing the same column on the collection.
        (
            "      eta: {branch: eta}\n",
            "      eta: {branch: eta}\n      chsg_matched_to_pv: {branch: x}\n",
            "collections.flow_element: duplicate canonical name 'chsg_matched_to_pv'",
        ),
        (
            "      energy: {branch: e, unit: energy}\n",
            "      energy: {branch: e, unit: energy}\n      ghost_track_index: {branch: x}\n",
            "collections.jet: duplicate canonical name 'ghost_track_index'",
        ),
        (
            "      energy: {branch: e, unit: energy}\n",
            "      energy: {branch: e, unit: energy}\n      constituent_target: {branch: x}\n",
            "collections.jet: duplicate canonical name 'constituent_target'",
        ),
    ],
)
def test_invalid_schema_names_the_origin_and_the_offending_key(old, new, message):
    with pytest.raises(ValueError) as error:
        parse_schema(_edited(old, new), ORIGIN)
    assert str(error.value).startswith(f"{ORIGIN}: ")
    assert message in str(error.value)


def test_missing_collections_key():
    text = "source: s\nunits: {energy: GeV, length: mm}\nevent: {fields: {}}\n"
    with pytest.raises(ValueError, match=f"^{ORIGIN}: schema: missing required key 'collections'$"):
        parse_schema(text, ORIGIN)


@pytest.mark.parametrize(
    "old, new, message",
    [
        (
            "targets: {Tracks: track}",
            "targets: {}",
            "collections.jet.links.ghost_track: missing required key 'targets'",
        ),
        (
            "      eta: {branch: eta}\n",
            "      no: {branch: eta}\n",  # YAML reads an unquoted `no` as the boolean False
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
    monkeypatch.setattr("colviews.schema.resources.files", fake_files)

    assert load_schema("demo_source") == parse_schema(VALID_SCHEMA, ORIGIN)
    assert set(requested_packages) == {"colviews"}
    with pytest.raises(ValueError, match="^schemas/broken.yaml: "):
        load_schema("broken")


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
