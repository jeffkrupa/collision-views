"""Read CMS NanoAOD into the event array of docs/DESIGN.md.

NanoAOD branches are flat. A collection C has the counter n<C> and members C_<member>, one value per object; any other
branch holds one value per event. Links are integer columns: the tables JetPFCands and GenJetCands hold one row per
jet-constituent pair and become, here, a list of constituent indices on each jet. Lengths are cm in the file and
energies GeV; the schema's units convert them to mm and GeV.
"""

from collections.abc import Collection, Iterator, Sequence

import awkward as ak
import numpy as np
import uproot

from colviews.links import index_table_to_lists
from colviews.schema import LinkSpec, SourceSchema
from colviews.sources.uproot_common import absent_collections, empty_lists, iterate_tree

_NAN = np.float32(np.nan)

# Canonical floats that have no value for some objects, which NaN states (docs/DECISIONS.md, D14). The file codes that
# as a negative value of a flag field. Collection -> (flag field, fields that become NaN where the flag is negative).
_NO_VALUE_WHERE_NEGATIVE = {
    "pf_candidate": (  # no track details stored; not the same as neutral
        "d0_err",
        ("d0", "d0_err", "dz", "dz_err", "trk_pt", "trk_eta", "trk_phi", "trk_p", "trk_chi2", "vtx_chi2"),
    ),
    "low_pt_electron": ("conv_vtx_radius", ("conv_vtx_radius",)),
    "fat_jet": ("msoftdrop", ("msoftdrop",)),
    **{f"pf_cluster_{layer}": ("corrected_energy", ("corrected_energy",)) for layer in ("ecal", "hcal", "hf", "ho")},
}

# Canonical floats that hold their own code for "no value" (docs/DECISIONS.md, D14): jet taggers with no output for the
# jet. Collection -> {field: the code}; the field becomes NaN where it equals the code, and keeps any other value.
_NO_VALUE_CODES = {
    "jet": {
        "btag_csv_v2": -10,
        "btag_deep_b": -1,
        "btag_deep_cvb": -1,
        "btag_deep_cvl": -1,
        "qgl": -1,
        "pu_id_disc": -2,
    },
}


def _counted_collections(all_branches: Sequence[str]) -> set[str]:
    """Names C with a counter branch n<C> and a member C_<x>, or an array branch named C itself (PSWeight)."""
    stems = {branch.split("_", 1)[0] for branch in all_branches}
    return {branch[1:] for branch in all_branches if branch.startswith("n") and branch[1:] in stems}


def member_branches(all_branches: Sequence[str], container: str | None) -> dict[str, str]:
    """The MemberLookup for NanoAOD: {member: full branch name} for the `<container>_<member>` branches, or for None
    {branch: branch} for the per-event scalars (branches that belong to no counted collection, counters excluded)."""
    if container is not None:
        prefix = f"{container}_"
        return {branch.removeprefix(prefix): branch for branch in all_branches if branch.startswith(prefix)}
    counted = _counted_collections(all_branches)
    counters = {f"n{name}" for name in counted}
    return {
        branch: branch
        for branch in all_branches
        if branch.split("_", 1)[0] not in counted and branch not in counters
    }


def _table_columns(link: LinkSpec) -> tuple[str, str]:
    """Full branch names of the parent and child columns of an index_table link."""
    return f"{link.table}_{link.parent}", f"{link.table}_{link.child}"


def _target_is_absent(link: LinkSpec, absent: Collection[str]) -> bool:
    """True if the collection an index_table link points at (it has one target) is one the file does not store."""
    return next(iter(link.targets.values())) in absent


def _no_value_to_nan(objects: ak.Array, no_value: ak.Array, fields: Sequence[str]) -> ak.Array:
    """`objects` (var * record) with `fields` set to float32 NaN where `no_value` (var * bool, per object) is True."""
    columns = {
        name: ak.where(no_value, _NAN, objects[name]) if name in fields else objects[name] for name in objects.fields
    }
    return ak.zip(columns, depth_limit=2)


def handled_branches(path: str, schema: SourceSchema) -> set[str]:
    """Branches read other than as canonical fields or raw: the counters n<Collection> and the link tables."""
    with uproot.open(path) as file:
        names = file[schema.tree].keys()
    counters = {f"n{name}" for name in _counted_collections(names)}
    links = (link for collection in schema.collections for link in collection.links)
    return counters.union(*map(_table_columns, links))


def read_events(path: str, schema: SourceSchema, step_size: int) -> Iterator[ak.Array]:
    """Yield chunks of step_size events (docs/DESIGN.md), in file order. GeV, mm, rad; NanoAOD lengths are cm in the
    file.

    jet.constituent_index (var * int32 per jet) counts positions in this event's pf_candidate, and
    gen_jet.constituent_index in this event's gen_cand, each in the order of the link table.

    A canonical float with no value is NaN, in place of the file's code (docs/DECISIONS.md, D14): pf_candidate d0,
    d0_err, dz, dz_err, trk_pt, trk_eta, trk_phi, trk_p, trk_chi2 and vtx_chi2 where the raw d0Err is negative (no track
    details); low_pt_electron.conv_vtx_radius, fat_jet.msoftdrop and the pf_cluster corrected_energy where the raw value
    is negative; the jet taggers btag_csv_v2, btag_deep_b, btag_deep_cvb, btag_deep_cvl, qgl and pu_id_disc where the
    value is the tagger's own code (_NO_VALUE_CODES); gen_part eta and phi where pt == 0 (the incoming partons, which
    have no direction). Integer fields and `raw` keep the file's values.

    A collection the file does not store has no object in any event and keeps its columns. A link into one stays
    unresolved: -1 for each row of its table, or an empty list per jet if the table went with its target.

    Raises ValueError, from index_table_to_lists, on a table row whose jet index is outside the event's jets, and from
    iterate_tree when a table is missing while both its owner and its target are stored.
    """
    with uproot.open(path) as file:
        stored = file[schema.tree].keys()
    absent = set(absent_collections(stored, schema, member_branches))
    links = [(collection.name, link) for collection in schema.collections for link in collection.links]
    table_columns = [
        column
        for name, link in links
        if name not in absent
        for column in _table_columns(link)
        if column in stored or not _target_is_absent(link, absent)
    ]
    for events, tables in iterate_tree(path, schema, step_size, member_branches, table_columns):
        for name, (flag, fields) in _NO_VALUE_WHERE_NEGATIVE.items():
            events[name] = _no_value_to_nan(events[name], events[name][flag] < 0, fields)
        for name, codes in _NO_VALUE_CODES.items():
            for field, code in codes.items():
                events[name] = _no_value_to_nan(events[name], events[name][field] == code, (field,))
        # With pt == 0 the stored eta is ROOT's flag for rho = 0, and phi is 0 (docs/DECISIONS.md, D14).
        events["gen_part"] = _no_value_to_nan(events["gen_part"], events["gen_part"].pt == 0, ("eta", "phi"))
        no_rows = empty_lists(len(events), "int32")
        for name, link in links:
            parent, child = _table_columns(link)
            n_owners = ak.num(events[name])
            indices = index_table_to_lists(tables.get(parent, no_rows), tables.get(child, no_rows), n_owners)
            if _target_is_absent(link, absent):  # the rows point at a collection this file does not store
                indices = ak.full_like(indices, -1)
            events[name] = ak.with_field(events[name], indices, f"{link.name}_index")
        yield events
