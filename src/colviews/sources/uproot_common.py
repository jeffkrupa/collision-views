"""Schema-driven reading of a ROOT tree into the event array of docs/DESIGN.md, shared by the ATLAS and CMS readers.

`iterate_tree` streams the branches a schema asks for: canonical fields in GeV, mm and rad, and every other numeric
branch of a declared collection in a nested `raw` record, in the experiment's native units. Links and shallow copies are
added afterwards by each experiment's reader, from the columns it requests through `extra_branches`.

Branch names are uproot's full keys throughout: "Jet_pt" in NanoAOD; "AnalysisJetsAuxDyn.pt", and
"InDetTrackParticlesAux./InDetTrackParticlesAux.phi" for a static member nested under its split parent, in PHYSLITE.
"""

from collections import Counter
from collections.abc import Callable, Collection, Iterator, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase

import awkward as ak
import numpy as np
import uproot
from uproot.interpretation.numerical import TruncatedNumerical

from colviews.schema import CollectionSpec, SourceSchema

MemberLookup = Callable[[Sequence[str], str | None], dict[str, str]]
"""Given every branch name in the tree and a raw container name (None for the event record), return
{member name as used in the YAML: full branch name}. Each experiment supplies its own (ATLAS <C>Aux.<v>,
CMS <C>_<v>)."""


def _holds_numbers(content: object) -> bool:
    """True if uproot's description of a branch's content is a number, or vectors and arrays nested down to numbers."""
    if isinstance(content, uproot.AsJagged):
        return _holds_numbers(content.content)
    if isinstance(content, uproot.AsObjects):
        return _holds_numbers(content.model)
    if isinstance(content, uproot.AsVector | uproot.AsArray | uproot.AsRVec):
        return _holds_numbers(content.values)
    if isinstance(content, uproot.AsDtype | TruncatedNumerical):  # an unsplit ElementLink is an AsDtype of a record
        return _holds_numbers(content.to_dtype.base)
    return isinstance(content, np.dtype) and content.kind in "biuf"  # bool, signed, unsigned, floating-point


def is_numeric_branch(branch: uproot.TBranch) -> bool:
    """True for numbers and nested vectors or arrays of numbers (including bool); False for ElementLinks and others.

    Never reads data and accepts any branch, including split parents and those uproot has no interpretation for.
    """
    return _holds_numbers(branch.interpretation)


def _is_ignored(branch: str, schema: SourceSchema) -> bool:
    """True if an ignore rule matches the branch's full key or its own name.

    A nested branch has the key "<C>Aux./<C>Aux.pt" and the name "<C>Aux.pt"; a rule may be written for either.
    """
    names = (branch, branch.rsplit("/", 1)[-1])
    return any(fnmatchcase(name, rule.pattern) for rule in schema.ignore for name in names)


@dataclass(frozen=True)
class _RecordColumns:
    """The branches that feed one record: the event record or one collection."""

    name: str  # canonical name of the collection
    canonical: dict[str, tuple[str, float]]  # canonical field -> (full branch name, factor to canonical units)
    raw: dict[str, str]  # experiment's member name -> full branch name

    @property
    def branches(self) -> list[str]:
        return [branch for branch, _ in self.canonical.values()] + list(self.raw.values())


def _find_columns(
    collection: CollectionSpec, schema: SourceSchema, branches: dict[str, uproot.TBranch], members: MemberLookup
) -> _RecordColumns:
    """Choose the branches of one record. An ignore rule never removes a canonical field, which names its branch."""
    found = members(list(branches), collection.container)
    canonical = {}
    for field in collection.fields:
        if field.branch not in found:
            raise ValueError(f"{collection.name}.{field.name}: branch {field.branch!r} not found in the tree")
        canonical[field.name] = (found[field.branch], schema.scale(field.unit))

    has_field = {field.branch for field in collection.fields}
    raw = {
        member: branch
        for member, branch in found.items()
        if member not in has_field and not _is_ignored(branch, schema) and is_numeric_branch(branches[branch])
    }
    if not canonical and not raw:
        raise ValueError(f"{collection.name}: no numeric branch found for container {collection.container!r}")
    return _RecordColumns(collection.name, canonical, raw)


def absent_collections(all_branches: Sequence[str], schema: SourceSchema, members: MemberLookup) -> list[str]:
    """Canonical names, sorted, of the schema's collections the tree does not store: the member lookup finds nothing at
    all for their container. Such a collection reads as empty (docs/DECISIONS.md, D27).

    A collection declaring no field is left out, since it would have no column: iterate_tree reports it as a mistake.
    """
    return sorted(
        collection.name
        for collection in schema.collections
        if collection.fields and not members(all_branches, collection.container)
    )


def empty_lists(n_events: int, numeric_type: str, nested: bool = False) -> ak.Array:
    """n_events * var * numeric_type with an empty list in every event; with nested, var * var * numeric_type."""
    lists = np.empty(0, dtype=numeric_type)
    if nested:
        lists = ak.unflatten(lists, np.empty(0, dtype=np.int64))
    return ak.unflatten(lists, np.zeros(n_events, dtype=np.int64))


def _absent_record(collection: CollectionSpec, n_events: int) -> ak.Array:
    """var * record with no object in any event: every canonical field of the collection, with its type; no `raw`."""
    return ak.zip({field.name: empty_lists(n_events, field.type) for field in collection.fields}, depth_limit=2)


def _check_member_lengths(columns: _RecordColumns, arrays: dict[str, ak.Array]) -> None:
    """Raise ValueError naming any member without exactly one entry per object of its collection.

    The expected per-event lengths are those most members share, so that the odd member is the one blamed.
    """
    lengths = {}
    for branch in columns.branches:
        if arrays[branch].ndim < 2:
            raise ValueError(f"{columns.name}: branch {branch!r} has one value per event, not one per object")
        lengths[branch] = ak.to_numpy(ak.num(arrays[branch], axis=1)).tobytes()  # bytes, to be hashable

    expected = Counter(lengths.values()).most_common(1)[0][0]
    odd = [branch for branch, value in lengths.items() if value != expected]
    if odd:
        reference = next(branch for branch, value in lengths.items() if value == expected)
        raise ValueError(
            f"{columns.name}: per-event length of {odd} disagrees with {reference!r}; "
            "list the branch under `ignore` with a reason if it is not one entry per object"
        )


def to_canonical(column: ak.Array, scale: float) -> ak.Array:
    """Scale a raw column to canonical units. `scale` is the factor from `SourceSchema.scale`, to GeV, mm or 1/GeV.

    Floating-point values become float32; others keep their type.
    """
    if scale != 1.0:  # multiplying by 1.0 would turn integers into float64
        column = column * scale
    if np.issubdtype(ak.flatten(column, axis=None).layout.dtype, np.floating):
        column = ak.values_astype(column, np.float32)
    return column


def _build_record(columns: _RecordColumns, arrays: dict[str, ak.Array], depth_limit: int) -> ak.Array:
    """Zip one record's columns, with a nested `raw` record if it has any. depth_limit: 1 per event, 2 per object."""
    fields = {name: to_canonical(arrays[branch], scale) for name, (branch, scale) in columns.canonical.items()}
    if columns.raw:
        raw_fields = {member: arrays[branch] for member, branch in columns.raw.items()}
        fields["raw"] = ak.zip(raw_fields, depth_limit=depth_limit)
    return ak.zip(fields, depth_limit=depth_limit)


def iterate_tree(
    path: str, schema: SourceSchema, step_size: int, members: MemberLookup, extra_branches: Sequence[str] = ()
) -> Iterator[tuple[ak.Array, dict[str, ak.Array]]]:
    """Stream the tree in chunks of step_size entries.

    Yields (events, extra). events has the fields of the DESIGN table: event_number (int64), entry (int64, position in
    the file), event, one var * record per schema collection. Canonical fields are scaled to GeV/mm by their unit, and
    floating-point ones cast to float32. Each record holds a nested `raw` record with every numeric member that has no
    canonical field, in native units, and omits `raw` when there are none. Members matching an ignore rule are not
    read, except one with a canonical field, which is always read. extra maps each name in extra_branches to its column
    for the same entries, as read from the file (no scaling). A split branch such as an ElementLink cannot be read
    whole: request its `.m_persKey` and `.m_persIndex` sub-branches.

    A collection the file does not store at all (see absent_collections) has an empty list in every event, with its
    canonical fields and no `raw`.

    Raises ValueError naming the branch when event_number, an extra branch or a field's branch of the event record or
    of a collection with at least one member in the file is missing, or when a member's per-event length disagrees with
    the rest of its collection.
    """
    with uproot.open(path) as file:
        tree = file[schema.tree]
        branches = dict(tree.items())
        missing = [name for name in (schema.event_number, *extra_branches) if name not in branches]
        if missing:
            raise ValueError(f"{path}: branches {missing} not found in tree {schema.tree!r}")

        event_columns = _find_columns(schema.event, schema, branches, members)
        absent = set(absent_collections(list(branches), schema, members))
        collection_columns = {
            collection.name: _find_columns(collection, schema, branches, members)
            for collection in schema.collections
            if collection.name not in absent
        }

        needed = [schema.event_number, *extra_branches, *event_columns.branches]
        for columns in collection_columns.values():
            needed += columns.branches

        first_entry = 0
        for arrays in tree.iterate(needed, step_size=step_size, library="ak", how=dict):
            num_events = len(arrays[schema.event_number])
            fields = {
                "event_number": ak.values_astype(arrays[schema.event_number], np.int64),
                "entry": np.arange(first_entry, first_entry + num_events, dtype=np.int64),
                "event": _build_record(event_columns, arrays, depth_limit=1),
            }
            for collection in schema.collections:
                if collection.name in absent:
                    fields[collection.name] = _absent_record(collection, num_events)
                else:
                    columns = collection_columns[collection.name]
                    _check_member_lengths(columns, arrays)
                    fields[collection.name] = _build_record(columns, arrays, depth_limit=2)
            yield ak.zip(fields, depth_limit=1), {name: arrays[name] for name in extra_branches}
            first_entry += num_events


def uncovered_branches(
    path: str, schema: SourceSchema, members: MemberLookup, handled: Collection[str] = ()
) -> list[str]:
    """Top-level or leaf branches of the tree that nothing accounts for: not in `handled`, not a numeric member of a
    declared collection or of the event record, and not matched by an ignore rule. A non-numeric member is never read,
    so it is reported too: a link branch belongs in `handled`, anything else under `ignore` with a reason. A reader's
    test asserts this is empty, so that a new production with a new collection fails loudly (docs/DECISIONS.md, D6)."""
    with uproot.open(path) as file:
        tree = file[schema.tree]
        branches = dict(tree.items())
        top_level = set(tree.keys(recursive=False))
        names = list(branches)
        covered = set(handled)
        for collection in (schema.event, *schema.collections):
            found = members(names, collection.container).values()
            covered.update(branch for branch in found if is_numeric_branch(branches[branch]))

    return [
        name
        for name, branch in branches.items()
        if (name in top_level or not branch.branches) and name not in covered and not _is_ignored(name, schema)
    ]
