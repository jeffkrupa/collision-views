"""Load and validate the YAML source schemas.

A schema declares, for one input format, the raw containers to read and their canonical collection names, the unit of
each field, how links between collections are stored, and which raw branches are deliberately ignored. The format is
described in docs/DESIGN.md. Canonical units are GeV, mm and rad.
"""

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from importlib import resources
from typing import Any

import yaml

UNIT_KINDS = ("energy", "length", "inverse_energy")

# Unit kind -> accepted name in the YAML `units` block -> factor to the canonical unit (GeV, mm).
_UNIT_FACTORS = {
    "energy": {"MeV": 1e-3, "GeV": 1.0},
    "length": {"mm": 1.0, "cm": 10.0},
}

# Link kind -> the keys that kind needs besides `kind` and `targets`.
_LINK_KIND_KEYS = {
    "element_link": ("branch",),
    "element_link_list": ("branch",),
    "element_link_first": ("branch",),
    "index_table": ("table", "parent", "child"),
}

# What a reader emits beside the collections (docs/DESIGN.md), so no collection may use these names.
_RESERVED_COLLECTION_NAMES = ("event", "entry", "event_number")

# Accepted values of a field's optional `type`.
_FIELD_TYPES = ("bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64", "float32")


@dataclass(frozen=True)
class FieldSpec:
    """One canonical field of a collection."""

    name: str  # canonical name
    branch: str  # raw branch name, relative to the container
    unit: str | None  # one of UNIT_KINDS, or None for dimensionless and angular fields (`unit: none` in the YAML)
    # numpy name of the canonical type, float32 unless the YAML says otherwise. Used only for a collection absent from a
    # file, which has no branch to learn the type from. The reader takes every other type from the file.
    type: str = "float32"


@dataclass(frozen=True)
class LinkSpec:
    """One link from a collection to objects of one or more target collections."""

    name: str  # column stem: produces <name>_index and, with several targets, <name>_target
    kind: str  # element_link | element_link_list | element_link_first | index_table
    targets: dict[str, str]  # raw container -> canonical collection; insertion order defines the target codes
    branch: str | None  # element_link*: raw branch name
    table: str | None  # index_table: raw name of the table collection
    parent: str | None  # index_table: column of the table pointing at this collection
    child: str | None  # index_table: column of the table pointing at the target


@dataclass(frozen=True)
class ShallowCopySpec:
    """An index-aligned shallow copy whose fields become <prefix>_<field> columns of the collection."""

    prefix: str  # column prefix on the collection, e.g. "chsg"
    container: str  # raw container of the shallow copy
    fields: tuple[FieldSpec, ...]


@dataclass(frozen=True)
class CollectionSpec:
    """One canonical collection, mapped to one raw container."""

    name: str
    container: str | None  # None only for the event record
    fields: tuple[FieldSpec, ...]
    links: tuple[LinkSpec, ...]
    shallow_copies: tuple[ShallowCopySpec, ...]


@dataclass(frozen=True)
class IgnoreRule:
    """Raw branches deliberately not read, and why."""

    pattern: str  # fnmatch pattern on the raw branch name
    reason: str


@dataclass(frozen=True)
class SourceSchema:
    """Everything the readers need to know about one input format."""

    source: str
    tree: str | None  # None for non-ROOT sources
    event_number: str | None  # raw branch; None for non-ROOT sources
    energy_to_gev: float  # multiply a raw energy by this to get GeV
    length_to_mm: float  # multiply a raw length by this to get mm
    event: CollectionSpec
    collections: tuple[CollectionSpec, ...]
    ignore: tuple[IgnoreRule, ...]

    def scale(self, unit: str | None) -> float:
        """Factor converting a raw value of this unit kind to canonical units (1.0 for None).

        The canonical units are GeV for energy, mm for length and 1/GeV for inverse_energy.
        """
        return {
            None: 1.0,
            "energy": self.energy_to_gev,
            "length": self.length_to_mm,
            "inverse_energy": 1.0 / self.energy_to_gev,
        }[unit]


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that rejects a repeated mapping key, which PyYAML would otherwise resolve silently to the last one."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        seen = set()
        for key_node, _ in node.value:
            if isinstance(key_node, yaml.ScalarNode):
                if key_node.value in seen:
                    raise ValueError(f"duplicate key {key_node.value!r} on line {key_node.start_mark.line + 1}")
                seen.add(key_node.value)
        return super().construct_mapping(node, deep)


def _mapping(value: object, where: str) -> dict[str, Any]:
    """Return `value` if it is a YAML mapping with string keys (an unquoted `no:` key is the boolean False)."""
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{where}: expected a mapping with string keys, got {value!r}")
    return value


def _named_blocks(value: object, where: str) -> Iterator[tuple[str, dict[str, Any], str]]:
    """Yield (name, block, path of the block) for a YAML mapping of names to mappings."""
    for name, block in _mapping(value, where).items():
        path = f"{where}.{name}"
        yield name, _mapping(block, path), path


def _check_keys(block: dict[str, Any], where: str, required: tuple[str, ...], optional: tuple[str, ...] = ()) -> None:
    """Reject a key outside `required` and `optional`, and a required key that is absent or null."""
    for key in block:
        if key not in required and key not in optional:
            raise ValueError(f"{where}: unknown key {key!r}")
    for key in required:
        if block.get(key) is None:
            raise ValueError(f"{where}: missing required key {key!r}")


def _string(block: dict[str, Any], key: str, where: str) -> str | None:
    """Return the string at `key`, or None if the key is absent or null."""
    value = block.get(key)
    if value is not None and not isinstance(value, str):
        raise ValueError(f"{where}.{key}: expected a string, got {value!r}")
    return value


def _unit_factor(units: dict[str, Any], kind: str) -> float:
    """Return the factor to the canonical unit for the unit name declared for `kind` ("energy" or "length")."""
    name = _string(units, kind, "units")
    if name not in _UNIT_FACTORS[kind]:
        raise ValueError(f"units.{kind}: unknown unit name {name!r}")
    return _UNIT_FACTORS[kind][name]


def _parse_fields(value: object, where: str) -> tuple[FieldSpec, ...]:
    fields = []
    for name, block, path in _named_blocks(value, where):
        _check_keys(block, path, required=("branch", "unit"), optional=("type",))
        unit = _string(block, "unit", path)
        if unit != "none" and unit not in UNIT_KINDS:
            raise ValueError(f"{path}.unit: unknown unit kind {unit!r}")
        branch = _string(block, "branch", path)
        if any(field.branch == branch for field in fields):
            raise ValueError(f"{path}.branch: raw branch {branch!r} is mapped twice in this block")
        field_type = _string(block, "type", path) or FieldSpec.type
        if field_type not in _FIELD_TYPES:
            raise ValueError(f"{path}.type: unknown type {field_type!r}")
        fields.append(FieldSpec(name, branch, None if unit == "none" else unit, field_type))
    return tuple(fields)


def _parse_link(name: str, block: dict[str, Any], path: str) -> LinkSpec:
    _check_keys(block, path, required=("kind",), optional=("targets", "branch", "table", "parent", "child"))
    kind = _string(block, "kind", path)
    if kind not in _LINK_KIND_KEYS:
        raise ValueError(f"{path}.kind: unknown link kind {kind!r}")
    _check_keys(block, path, required=("kind", "targets", *_LINK_KIND_KEYS[kind]))

    targets = _mapping(block["targets"], f"{path}.targets")
    if not targets:
        raise ValueError(f"{path}: missing required key 'targets': it lists no target")
    if kind == "index_table" and len(targets) > 1:
        raise ValueError(f"{path}.targets: an index_table link takes exactly one target, got {len(targets)}")
    for container in targets:
        _string(targets, container, f"{path}.targets")

    return LinkSpec(
        name=name,
        kind=kind,
        targets=targets,
        branch=_string(block, "branch", path),
        table=_string(block, "table", path),
        parent=_string(block, "parent", path),
        child=_string(block, "child", path),
    )


def _check_column_names(collection: CollectionSpec, where: str) -> None:
    """Reject a column named `raw`, which holds the unnamed branches, and two declarations producing the same column."""
    columns = [field.name for field in collection.fields]
    for shallow_copy in collection.shallow_copies:
        columns += [f"{shallow_copy.prefix}_{field.name}" for field in shallow_copy.fields]
    for link in collection.links:
        columns.append(f"{link.name}_index")
        if len(link.targets) > 1:
            columns.append(f"{link.name}_target")
    if "raw" in columns:
        raise ValueError(f"{where}: reserved name 'raw'")
    for column, count in Counter(columns).items():
        if count > 1:
            raise ValueError(f"{where}: duplicate canonical name {column!r}")


def _parse_collection(name: str, block: dict[str, Any], where: str, required: tuple[str, ...]) -> CollectionSpec:
    _check_keys(block, where, required, optional=("container", "links", "shallow_copies"))

    links = tuple(
        _parse_link(link_name, link_block, path)
        for link_name, link_block, path in _named_blocks(block.get("links", {}), f"{where}.links")
    )

    shallow_copies = []
    for prefix, copy_block, path in _named_blocks(block.get("shallow_copies", {}), f"{where}.shallow_copies"):
        _check_keys(copy_block, path, required=("container", "fields"))
        fields = _parse_fields(copy_block["fields"], f"{path}.fields")
        shallow_copies.append(ShallowCopySpec(prefix, _string(copy_block, "container", path), fields))

    collection = CollectionSpec(
        name=name,
        container=_string(block, "container", where),
        fields=_parse_fields(block["fields"], f"{where}.fields"),
        links=links,
        shallow_copies=tuple(shallow_copies),
    )
    _check_column_names(collection, where)
    return collection


def _check_link_targets(event: CollectionSpec, collections: list[CollectionSpec]) -> None:
    """Reject a link target naming an undeclared collection, or a raw container that is not that collection's.

    The raw container must be the collection's own or that of one of its shallow copies: a misspelt one would match
    no link and resolve every index to -1, which is a legal value.
    """
    containers = {
        collection.name: {collection.container, *(shallow_copy.container for shallow_copy in collection.shallow_copies)}
        for collection in collections
    }
    owners = [("event", event), *((f"collections.{collection.name}", collection) for collection in collections)]
    for owner_path, owner in owners:
        for link in owner.links:
            for container, target in link.targets.items():
                where = f"{owner_path}.links.{link.name}.targets.{container}"
                if target not in containers:
                    raise ValueError(f"{where}: collection {target!r} is not declared in the schema")
                if container not in containers[target]:
                    raise ValueError(f"{where}: {container!r} is not a container of collection {target!r}")


def _parse_ignore(value: object) -> tuple[IgnoreRule, ...]:
    if not isinstance(value, list):
        raise ValueError(f"ignore: expected a list, got {value!r}")
    rules = []
    for position, entry in enumerate(value):
        path = f"ignore[{position}]"
        block = _mapping(entry, path)
        _check_keys(block, path, required=("pattern", "reason"))
        reason = _string(block, "reason", path)
        if not reason.strip():
            raise ValueError(f"{path}.reason: must state why the branches are ignored")
        rules.append(IgnoreRule(_string(block, "pattern", path), reason))
    return tuple(rules)


def _parse_document(document: object) -> SourceSchema:
    top = _mapping(document, "schema")
    _check_keys(
        top,
        "schema",
        required=("source", "units", "event", "collections"),
        optional=("tree", "event_number", "ignore"),
    )

    for key in ("tree", "event_number"):  # required, but null for non-ROOT sources
        if key not in top:
            raise ValueError(f"schema: missing required key {key!r}")
    tree = _string(top, "tree", "schema")
    event_number = _string(top, "event_number", "schema")
    if (tree is None) != (event_number is None):
        raise ValueError(
            f"schema: 'tree' and 'event_number' must be both null or both set, got {tree!r} and {event_number!r}"
        )

    units = _mapping(top["units"], "units")
    _check_keys(units, "units", required=("energy", "length"))

    event = _parse_collection("event", _mapping(top["event"], "event"), "event", ("fields",))
    collections = []
    for name, block, path in _named_blocks(top["collections"], "collections"):
        if name in _RESERVED_COLLECTION_NAMES:
            raise ValueError(f"{path}: reserved collection name {name!r}")
        collections.append(_parse_collection(name, block, path, ("container", "fields")))
    _check_link_targets(event, collections)

    return SourceSchema(
        source=_string(top, "source", "schema"),
        tree=tree,
        event_number=event_number,
        energy_to_gev=_unit_factor(units, "energy"),
        length_to_mm=_unit_factor(units, "length"),
        event=event,
        collections=tuple(collections),
        ignore=_parse_ignore(top.get("ignore", [])),
    )


def parse_schema(text: str, origin: str) -> SourceSchema:
    """Parse and validate YAML text. `origin` names it in error messages.

    Raises ValueError naming `origin` and the offending key for: an unknown key at any level; a missing required key;
    an unknown unit name, unit kind or field type; an unknown link kind; `tree` and `event_number` not being both null
    or both set;
    a link target whose collection is undeclared or whose raw container is neither that collection's nor one of its
    shallow copies'; an index_table link with several targets; a raw branch mapped twice in one `fields` block; two
    declarations producing the same column on one collection; a reserved name; an ignore rule with an empty reason.

    Every field must state `unit`: a unit kind, or `none` for dimensionless and angular fields (stored as None).

    In the result, each link's `targets` keeps the YAML order, which defines the target codes: code i refers to the
    i-th raw container listed. Raw values are not converted here; `SourceSchema.scale` gives the factor to GeV, mm or
    1/GeV for a field's unit kind.
    """
    try:
        return _parse_document(yaml.load(text, Loader=_UniqueKeyLoader))
    except (yaml.YAMLError, ValueError) as error:
        raise ValueError(f"{origin}: {error}") from error


def load_schema(source: str) -> SourceSchema:
    """Load the packaged schemas/<source>.yaml.

    Raises FileNotFoundError if no such schema is packaged, and ValueError if the file declares a different `source`.
    """
    relative_path = f"schemas/{source}.yaml"
    text = (resources.files("colviews") / relative_path).read_text(encoding="utf-8")
    schema = parse_schema(text, origin=relative_path)
    if schema.source != source:
        raise ValueError(f"{relative_path}: source is {schema.source!r}, but {source!r} was requested")
    return schema
