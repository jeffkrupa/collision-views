"""Read ATLAS DAOD_PHYSLITE into the event array of docs/DESIGN.md, in GeV, mm and rad (the file stores MeV and mm).

The canonical fields and `raw` records come from sources/uproot_common.py and schemas/atlas_physlite.yaml. This module
adds what is not one branch of one container: the CHSG and CSSK shallow copies as columns of the Global flow elements,
the PFlow weight, the track kinematics, the event-level vertices, pile-up density and MET terms, and the ElementLinks
as index columns.
"""

from collections.abc import Collection, Iterator, Mapping, Sequence

import awkward as ak
import numpy as np
import uproot

from colviews.links import first_link, resolve_element_links
from colviews.schema import CollectionSpec, LinkSpec, ShallowCopySpec, SourceSchema
from colviews.sources.atlas_eventformat import read_key_map
from colviews.sources.uproot_common import absent_collections, empty_lists, iterate_tree, to_canonical

_EVENT_SHAPE = "Kt4EMPFlowEventShape"
_RHO_BRANCH = f"{_EVENT_SHAPE}AuxDyn.Density"

# Canonical MET variant -> (xAOD MissingET container, name of the term inside it).
_MET_TERMS = {
    "truth": ("MET_Truth", "NonInt"),
    "truth_int": ("MET_Truth", "Int"),
    "truth_int_out": ("MET_Truth", "IntOut"),
    "truth_int_muons": ("MET_Truth", "IntMuons"),
    "soft_clus": ("MET_Core_AnalysisMET", "SoftClusCore"),
    "soft_trk": ("MET_Core_AnalysisMET", "PVSoftTrkCore"),
}

_PRIMARY_VERTEX = 1  # xAOD::VxType::PriVtx, the reconstructed hard-scatter vertex
_PILEUP_VERTEX = 3  # xAOD::VxType::PileUp
# xAOD::VxType::NoVtx, the placeholder closing PrimaryVertices. Its position is a copy of the primary vertex, or of the
# beam spot in an event without one.
_DUMMY_VERTEX = 0

_NAN = np.float32(np.nan)


def member_branches(all_branches: Sequence[str], container: str | None) -> dict[str, str]:
    """The MemberLookup for PHYSLITE: <C>Aux. static members (uproot key `<C>Aux./<C>Aux.<v>`) and <C>AuxDyn.<v>.

    Returns {<v>: full branch name}. The sub-branches of a split link (`<C>AuxDyn.<v>/<C>AuxDyn.<v>.m_persKey`) are not
    members. Every PHYSLITE record has a container, so None returns nothing.
    """
    if container is None:
        return {}
    members = {}
    for prefix in (f"{container}Aux./{container}Aux.", f"{container}AuxDyn."):
        for branch in all_branches:
            if branch.startswith(prefix) and "/" not in branch.removeprefix(prefix):
                members[branch.removeprefix(prefix)] = branch
    return members


def _met_branch(container: str, member: str) -> str:
    return f"{container}AuxDyn.{member}"


def _met_branches() -> list[str]:
    """The MET members the reader uses: each term's name and its missing momentum components."""
    containers = dict.fromkeys(container for container, _ in _MET_TERMS.values())
    return [_met_branch(container, member) for container in containers for member in ("name", "mpx", "mpy")]


def _copy_branch(shallow_copy: ShallowCopySpec, member: str) -> str:
    """Full name of a member of a shallow copy. A copy has only dynamic members, the variables its tool modified."""
    return f"{shallow_copy.container}AuxDyn.{member}"


def _copy_branches(schema: SourceSchema) -> list[str]:
    """Every shallow-copy branch the schema declares, whether or not a given file stores it."""
    return [
        _copy_branch(shallow_copy, field.branch)
        for collection in schema.collections
        for shallow_copy in collection.shallow_copies
        for field in shallow_copy.fields
    ]


def _split_link_branches(branch: str) -> tuple[str, str]:
    """The uproot keys of the m_persKey and m_persIndex sub-branches of a split ElementLink branch."""
    return f"{branch}/{branch}.m_persKey", f"{branch}/{branch}.m_persIndex"


def _link_branches(
    all_branches: Sequence[str], schema: SourceSchema
) -> Iterator[tuple[CollectionSpec, LinkSpec, str]]:
    """Each link of the schema as (owning collection, link, full branch name of its member in the tree), except the
    links of a collection the tree does not store, which have no member to read.

    Raises ValueError naming the link if the collection is in the tree but its member for the link is not.
    """
    for collection in schema.collections:
        members = member_branches(all_branches, collection.container)
        if not members:
            continue
        for link in collection.links:
            if link.branch not in members:
                raise ValueError(f"{collection.name}.{link.name}: branch {link.branch!r} not found in the tree")
            yield collection, link, members[link.branch]


def handled_branches(path: str, schema: SourceSchema) -> set[str]:
    """Branches read other than as canonical fields or raw, or structural (split parents).

    Read by this module: the shallow-copy members, ρ, the MET members and the ElementLink members, with the two
    sub-branches of a split link. Structural: for each container read, its interface branch `<C>` and its aux-store
    branch `<C>Aux.`, which hold no values of their own.
    """
    containers = {schema.event.container, _EVENT_SHAPE, *(container for container, _ in _MET_TERMS.values())}
    for collection in schema.collections:
        containers.add(collection.container)
        containers.update(shallow_copy.container for shallow_copy in collection.shallow_copies)

    handled = {_RHO_BRANCH, *_met_branches(), *_copy_branches(schema)}
    for container in containers:
        handled.update((container, f"{container}Aux."))
    with uproot.open(path) as file:
        stored = file[schema.tree].keys()
    for _, _, branch in _link_branches(stored, schema):
        handled.update((branch, *_split_link_branches(branch)))
    return handled & set(stored)


def _fall_back_to_global(stored: ak.Array, global_values: ak.Array, name: str) -> ak.Array:
    """Per event, the shallow-copy values, or the Global ones where the copy's vector is empty (docs/DECISIONS.md, D5).

    Both arguments are var * number in canonical units. Raises ValueError naming the column if a non-empty copy does not
    have one value per Global object, since a misaligned copy would be silently attached to the wrong objects.
    """
    n_stored = ak.to_numpy(ak.num(stored, axis=1))
    n_global = ak.to_numpy(ak.num(global_values, axis=1))
    if np.any((n_stored != n_global) & (n_stored != 0)):
        raise ValueError(f"{name}: a non-empty shallow-copy vector differs in length from the Global container")
    entries = np.arange(len(stored)) + np.where(n_stored != n_global, len(stored), 0)
    return ak.concatenate([stored, global_values])[entries]


def _shallow_copy_columns(
    record: ak.Array, collection: CollectionSpec, extra: Mapping[str, ak.Array], schema: SourceSchema
) -> dict[str, ak.Array]:
    """The <prefix>_<field> columns of a collection's shallow copies, index-aligned with its Global objects.

    record is the collection in canonical units; extra holds the raw shallow-copy branches this file stores. A variable
    absent from the file, or empty in an event while the Global container has objects, takes the Global value
    (docs/DECISIONS.md, D5). Raises ValueError for such a variable when the Global container has no member of that name
    (matchedToPV, CSWeight, SoftKillerWeight), because there is then no value to fall back on.
    """
    global_fields = {field.branch: field.name for field in collection.fields}
    columns = {}
    for shallow_copy in collection.shallow_copies:
        for field in shallow_copy.fields:
            name = f"{shallow_copy.prefix}_{field.name}"
            branch = _copy_branch(shallow_copy, field.branch)
            stored = to_canonical(extra[branch], schema.scale(field.unit)) if branch in extra else None
            if field.branch in global_fields:
                global_values = record[global_fields[field.branch]]
                columns[name] = global_values if stored is None else _fall_back_to_global(stored, global_values, name)
            elif stored is None or not ak.all(ak.num(stored, axis=1) == ak.num(record, axis=1)):
                raise ValueError(f"{name}: {branch!r} has no value per object and no Global member to fall back on")
            else:
                columns[name] = stored
    return columns


def _track_columns(track: ak.Array) -> dict[str, ak.Array]:
    """pt [GeV], eta and charge of each track, from its perigee theta [rad] and q/p [1/GeV].

    Computed in float64 and stored as float32, so that eta keeps the precision of the theta stored in the file.
    """
    theta = ak.values_astype(track.theta, np.float64)
    q_over_p = ak.values_astype(track.q_over_p, np.float64)
    return {
        "pt": ak.values_astype(np.sin(theta) / np.abs(q_over_p), np.float32),
        "eta": ak.values_astype(-np.log(np.tan(theta / 2)), np.float32),
        "charge": ak.values_astype(np.sign(q_over_p), np.float32),
    }


def _first_or_nan(values: ak.Array) -> ak.Array:
    """The first object's value in each event as float32, NaN in an event with no object."""
    return ak.values_astype(ak.fill_none(ak.firsts(values), np.nan), np.float32)


def _met_term(
    extra: Mapping[str, ak.Array], container: str, term: str, schema: SourceSchema
) -> tuple[ak.Array, ak.Array]:
    """(pt [GeV], phi [rad]) per event of one term of a MissingET container, selected by name, from its mpx and mpy.

    A term that is exactly zero (no muon for IntMuons, no neutrino for NonInt) has pt 0 and phi NaN, since a zero
    vector has no direction (docs/DECISIONS.md, D14). Raises ValueError if the term is not stored exactly once in every
    event, which includes a term that is missing.
    """
    is_term = extra[_met_branch(container, "name")] == term
    if not ak.all(ak.sum(is_term, axis=1) == 1):
        raise ValueError(f"{container}: term {term!r} is not stored exactly once in every event")
    mpx = ak.flatten(extra[_met_branch(container, "mpx")][is_term])
    mpy = ak.flatten(extra[_met_branch(container, "mpy")][is_term])
    phi = ak.where((mpx == 0) & (mpy == 0), _NAN, np.arctan2(mpy, mpx))
    return to_canonical(np.hypot(mpx, mpy), schema.scale("energy")), phi


def _event_columns(
    columns: Mapping[str, ak.Array], extra: Mapping[str, ak.Array], schema: SourceSchema
) -> dict[str, ak.Array]:
    """The event-level columns built from other containers, with the names shared with the CMS reader.

    reco_vertex_* [mm] is the PrimaryVertices vertex with vertexType 1, NaN in an event without one. truth_vertex_* [mm]
    is the hard-scatter vertex, TruthPrimaryVertices[0]. n_vertices counts PrimaryVertices of type 1 or 3. rho [GeV] is
    the Kt4EMPFlowEventShape density. met_<variant>_pt [GeV] and met_<variant>_phi [rad] come from _MET_TERMS.
    """
    vertex = columns["vertex"]
    hard_scatter = vertex[vertex.vertex_type == _PRIMARY_VERTEX]
    is_counted = (vertex.vertex_type == _PRIMARY_VERTEX) | (vertex.vertex_type == _PILEUP_VERTEX)
    result = {
        "rho": to_canonical(extra[_RHO_BRANCH], schema.scale("energy")),
        "n_vertices": ak.values_astype(ak.sum(is_counted, axis=1), np.int32),
    }
    for coordinate in ("x", "y", "z"):
        result[f"reco_vertex_{coordinate}"] = _first_or_nan(hard_scatter[coordinate])
        result[f"truth_vertex_{coordinate}"] = _first_or_nan(columns["truth_primary_vertex"][coordinate])
    for variant, (container, term) in _MET_TERMS.items():
        result[f"met_{variant}_pt"], result[f"met_{variant}_phi"] = _met_term(extra, container, term, schema)
    return result


def _link_columns(
    link: LinkSpec, branch: str, extra: Mapping[str, ak.Array], key_map: Mapping[int, str]
) -> dict[str, ak.Array]:
    """The columns of one ElementLink (docs/DESIGN.md, "Links"), from `extra`, which holds the member or its halves.

    <name>_index (int32) counts positions in the target collection of the same event, -1 for unresolved. <name>_target
    (int8), present only with several targets, is the position of the target in the link's `targets`. Both have one
    entry per owning object, except `element_link_list`, which has a list per object.
    """
    key_branch, index_branch = _split_link_branches(branch)
    if key_branch in extra:
        pers_key, pers_index = extra[key_branch], extra[index_branch]
    else:
        pers_key, pers_index = extra[branch].m_persKey, extra[branch].m_persIndex
    if link.kind == "element_link_first":
        pers_key, pers_index = first_link(pers_key), first_link(pers_index)

    target_code, index = resolve_element_links(pers_key, pers_index, key_map, link.targets)
    columns = {f"{link.name}_index": index}
    if len(link.targets) > 1:
        columns[f"{link.name}_target"] = target_code
    return columns


def _absent_shallow_copy_columns(collection: CollectionSpec, n_events: int) -> dict[str, ak.Array]:
    """The <prefix>_<field> columns of a collection the file does not store: an empty list in every event."""
    return {
        f"{shallow_copy.prefix}_{field.name}": empty_lists(n_events, field.type)
        for shallow_copy in collection.shallow_copies
        for field in shallow_copy.fields
    }


def _absent_link_columns(link: LinkSpec, n_events: int) -> dict[str, ak.Array]:
    """The columns of _link_columns for a link of a collection the file does not store: an empty list per event."""
    per_object = link.kind == "element_link_list"
    columns = {f"{link.name}_index": empty_lists(n_events, "int32", per_object)}
    if len(link.targets) > 1:
        columns[f"{link.name}_target"] = empty_lists(n_events, "int8", per_object)
    return columns


def _key_map_of_present_targets(
    key_map: Mapping[int, str], schema: SourceSchema, absent: Collection[str]
) -> dict[int, str]:
    """key_map without the raw containers of link targets whose collection the file does not store.

    The key map still names such a container, so a link into one would otherwise resolve to a position in nothing.
    Without its key the link stays unresolved (-1), keeping the target codes of the links that resolve.
    """
    absent_containers = {
        container
        for collection in schema.collections
        for link in collection.links
        for container, target in link.targets.items()
        if target in absent
    }
    return {key: name for key, name in key_map.items() if name not in absent_containers}


def _with_columns(record: ak.Array, new: Mapping[str, ak.Array], depth_limit: int) -> ak.Array:
    """The record with columns added or replaced. depth_limit: 1 for the event record, 2 for a collection."""
    return ak.zip({**{name: record[name] for name in ak.fields(record)}, **new}, depth_limit=depth_limit)


def _nan_where(objects: ak.Array, no_value: ak.Array, fields: Sequence[str]) -> ak.Array:
    """`objects` (var * record) with `fields` set to float32 NaN where `no_value` is true."""
    return _with_columns(objects, {name: ak.where(no_value, _NAN, objects[name]) for name in fields}, depth_limit=2)


def _codes_to_nan(columns: Mapping[str, ak.Array]) -> dict[str, ak.Array]:
    """The collections in which PHYSLITE stores a code for "no value", with NaN in its place (docs/DECISIONS.md, D14).

    cssk_eta and cssk_phi of a neutral flow element the constituent subtraction removed entirely (CSWeight 0) are stored
    as 0; one removed only by SoftKiller keeps its direction. x, y, z of the dummy vertex (vertexType 0) are a copy of
    the primary vertex, or of the beam spot in an event without one. The quark-gluon tagger's qg_tracks_width and
    qg_tracks_c1 of a jet with no tracks (qg_n_tracks 0) are stored as -1. `raw` is left as stored.
    """
    neutral, vertex, jet = columns["flow_element_neutral"], columns["vertex"], columns["jet"]
    return {
        "flow_element_neutral": _nan_where(neutral, neutral.cssk_cs_weight == 0, ("cssk_eta", "cssk_phi")),
        "vertex": _nan_where(vertex, vertex.vertex_type == _DUMMY_VERTEX, ("x", "y", "z")),
        "jet": _nan_where(jet, jet.qg_n_tracks == 0, ("qg_tracks_width", "qg_tracks_c1")),
    }


def read_events(path: str, schema: SourceSchema, step_size: int) -> Iterator[ak.Array]:
    """Yield chunks of events (docs/DESIGN.md). GeV, mm, rad; PHYSLITE energies are MeV in the file.

    Beyond the schema's fields, flow_element_charged has chsg_* and pflow_weight (CHSG pT / Global pT),
    flow_element_neutral has chsg_* and cssk_*, track has pt, eta and charge, and event has the columns of
    _event_columns. Each ElementLink of the schema becomes the columns of _link_columns. A canonical float with no value
    is NaN, in place of the file's code (see _codes_to_nan and _met_term; docs/DECISIONS.md, D14).

    A collection the file does not store has no object in any event (PHYSLITE writes no members for a container that is
    empty in all its events) and keeps its columns; a link into one stays unresolved (-1). Raises ValueError if a
    shallow copy, MET term or member is malformed, or a link's branch is missing from a stored collection (see the
    functions above).
    """
    with uproot.open(path) as file:
        stored = file[schema.tree].keys()
    absent = set(absent_collections(stored, schema, member_branches))
    key_map = _key_map_of_present_targets(read_key_map(path), schema, absent)
    links = list(_link_branches(stored, schema))
    links_of_absent = [
        (collection, link)
        for collection in schema.collections
        if collection.name in absent
        for link in collection.links
    ]
    link_branches = []
    for _, _, branch in links:
        halves = _split_link_branches(branch)
        link_branches.extend(halves if halves[0] in stored else (branch,))
    extra_branches = [
        _RHO_BRANCH, *_met_branches(), *(name for name in _copy_branches(schema) if name in stored), *link_branches
    ]

    for events, extra in iterate_tree(path, schema, step_size, member_branches, extra_branches):
        columns = {name: events[name] for name in ak.fields(events)}
        for collection in schema.collections:
            if collection.shallow_copies:
                copies = (
                    _absent_shallow_copy_columns(collection, len(events))
                    if collection.name in absent
                    else _shallow_copy_columns(columns[collection.name], collection, extra, schema)
                )
                columns[collection.name] = _with_columns(columns[collection.name], copies, depth_limit=2)

        columns |= _codes_to_nan(columns)
        charged = columns["flow_element_charged"]
        weight = {"pflow_weight": charged.chsg_pt / charged.pt}
        columns["flow_element_charged"] = _with_columns(charged, weight, depth_limit=2)
        columns["track"] = _with_columns(columns["track"], _track_columns(columns["track"]), depth_limit=2)
        columns["event"] = _with_columns(columns["event"], _event_columns(columns, extra, schema), depth_limit=1)
        for collection, link, branch in links:
            columns[collection.name] = _with_columns(
                columns[collection.name], _link_columns(link, branch, extra, key_map), depth_limit=2
            )
        for collection, link in links_of_absent:
            empty_link = _absent_link_columns(link, len(events))
            columns[collection.name] = _with_columns(columns[collection.name], empty_link, depth_limit=2)
        yield ak.zip(columns, depth_limit=1)
