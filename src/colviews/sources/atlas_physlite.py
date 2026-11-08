"""Read ATLAS DAOD_PHYSLITE into the event array of docs/DESIGN.md, in GeV, mm and rad (the file stores MeV and mm).

The canonical fields and `raw` records come from sources/uproot_common.py and schemas/atlas_physlite.yaml. This module
adds what is not one branch of one container: the CHSG and CSSK shallow copies as columns of the Global flow elements,
the PFlow weight, the track kinematics, and the event-level vertices, pile-up density and MET terms.
"""

from collections.abc import Iterator, Mapping, Sequence

import awkward as ak
import numpy as np
import uproot

from colviews.schema import CollectionSpec, ShallowCopySpec, SourceSchema
from colviews.sources.uproot_common import iterate_tree, to_canonical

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
_DUMMY_VERTEX = 0  # xAOD::VxType::NoVtx, the placeholder closing PrimaryVertices, a copy of the primary vertex position

_NAN = np.float32(np.nan)

# A fixed output of GN2v00, identical to float32 precision on jets of any pT and eta although both are inputs of the
# network, so it says nothing about the jet. On the test file: 118 of 862 jets, 99 of them without any ghost track.
# These are the exact float32 values of that file; a different GN2 training would need its own.
_GN2V00_NO_OUTPUT = {"gn2v00_pb": 0.2086804360151291, "gn2v00_pc": 0.06608721613883972, "gn2v00_pu": 0.7252323627471924}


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


def handled_branches(path: str, schema: SourceSchema) -> set[str]:
    """Branches read other than as canonical fields or raw, or structural (split parents).

    Read by this module: the shallow-copy members, ρ and the MET members. Structural: for each container read, its
    interface branch `<C>` and its aux-store branch `<C>Aux.`, which hold no values of their own.
    """
    containers = {schema.event.container, _EVENT_SHAPE, *(container for container, _ in _MET_TERMS.values())}
    for collection in schema.collections:
        containers.add(collection.container)
        containers.update(shallow_copy.container for shallow_copy in collection.shallow_copies)

    handled = {_RHO_BRANCH, *_met_branches(), *_copy_branches(schema)}
    for container in containers:
        handled.update((container, f"{container}Aux."))
    with uproot.open(path) as file:
        return handled & set(file[schema.tree].keys())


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


def _with_columns(record: ak.Array, new: Mapping[str, ak.Array], depth_limit: int) -> ak.Array:
    """The record with columns added or replaced. depth_limit: 1 for the event record, 2 for a collection."""
    return ak.zip({**{name: record[name] for name in ak.fields(record)}, **new}, depth_limit=depth_limit)


def _nan_where(objects: ak.Array, no_value: ak.Array, fields: Sequence[str]) -> ak.Array:
    """`objects` (var * record) with `fields` set to float32 NaN where `no_value` is true."""
    return _with_columns(objects, {name: ak.where(no_value, _NAN, objects[name]) for name in fields}, depth_limit=2)


def _codes_to_nan(columns: Mapping[str, ak.Array]) -> dict[str, ak.Array]:
    """The collections in which PHYSLITE stores a code for "no value", with NaN in its place (docs/DECISIONS.md, D14).

    cssk_eta and cssk_phi of a neutral flow element the constituent subtraction removed entirely (CSWeight 0) are stored
    as 0; one removed only by SoftKiller keeps its direction. x, y, z of the dummy vertex (vertexType 0) copy the
    primary vertex. gn2v00_* are NaN where they equal the fixed _GN2V00_NO_OUTPUT. `raw` is left as stored.
    """
    neutral, vertex, btagging = columns["flow_element_neutral"], columns["vertex"], columns["btagging"]
    gn2v00_has_no_output = (
        (btagging.gn2v00_pb == _GN2V00_NO_OUTPUT["gn2v00_pb"])
        & (btagging.gn2v00_pc == _GN2V00_NO_OUTPUT["gn2v00_pc"])
        & (btagging.gn2v00_pu == _GN2V00_NO_OUTPUT["gn2v00_pu"])
    )
    return {
        "flow_element_neutral": _nan_where(neutral, neutral.cssk_cs_weight == 0, ("cssk_eta", "cssk_phi")),
        "vertex": _nan_where(vertex, vertex.vertex_type == _DUMMY_VERTEX, ("x", "y", "z")),
        "btagging": _nan_where(btagging, gn2v00_has_no_output, tuple(_GN2V00_NO_OUTPUT)),
    }


def read_events(path: str, schema: SourceSchema, step_size: int) -> Iterator[ak.Array]:
    """Yield chunks of events (docs/DESIGN.md). GeV, mm, rad; PHYSLITE energies are MeV in the file.

    Beyond the schema's fields, flow_element_charged has chsg_* and pflow_weight (CHSG pT / Global pT),
    flow_element_neutral has chsg_* and cssk_*, track has pt, eta and charge, and event has the columns of
    _event_columns. A canonical float with no value is NaN, in place of the file's code (see _codes_to_nan and
    _met_term; docs/DECISIONS.md, D14). Link columns are added in T6b. Raises ValueError if a shallow copy, MET term or
    member is malformed (see the functions above).
    """
    with uproot.open(path) as file:
        stored = set(file[schema.tree].keys())
    extra_branches = [_RHO_BRANCH, *_met_branches(), *(name for name in _copy_branches(schema) if name in stored)]

    for events, extra in iterate_tree(path, schema, step_size, member_branches, extra_branches):
        columns = {name: events[name] for name in ak.fields(events)}
        for collection in schema.collections:
            if collection.shallow_copies:
                copies = _shallow_copy_columns(columns[collection.name], collection, extra, schema)
                columns[collection.name] = _with_columns(columns[collection.name], copies, depth_limit=2)

        columns |= _codes_to_nan(columns)
        charged = columns["flow_element_charged"]
        weight = {"pflow_weight": charged.chsg_pt / charged.pt}
        columns["flow_element_charged"] = _with_columns(charged, weight, depth_limit=2)
        columns["track"] = _with_columns(columns["track"], _track_columns(columns["track"]), depth_limit=2)
        columns["event"] = _with_columns(columns["event"], _event_columns(columns, extra, schema), depth_limit=1)
        yield ak.zip(columns, depth_limit=1)
