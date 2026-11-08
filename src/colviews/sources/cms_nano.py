"""Read CMS NanoAOD into the event array of docs/DESIGN.md.

NanoAOD branches are flat. A collection C has the counter n<C> and members C_<member>, one value per object; any other
branch holds one value per event. Links are integer columns: the tables JetPFCands and GenJetCands hold one row per
jet-constituent pair and become, here, a list of constituent indices on each jet. Lengths are cm in the file and
energies GeV; the schema's units convert them to mm and GeV.
"""

from collections.abc import Iterator, Sequence

import awkward as ak
import uproot

from colviews.links import index_table_to_lists
from colviews.schema import LinkSpec, SourceSchema
from colviews.sources.uproot_common import iterate_tree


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
    Raises ValueError, from index_table_to_lists, on a table row whose jet index is outside the event's jets.
    """
    links = [(collection.name, link) for collection in schema.collections for link in collection.links]
    table_columns = [column for _, link in links for column in _table_columns(link)]
    for events, tables in iterate_tree(path, schema, step_size, member_branches, table_columns):
        for name, link in links:
            parent, child = _table_columns(link)
            indices = index_table_to_lists(tables[parent], tables[child], ak.num(events[name]))
            events[name] = ak.with_field(events[name], indices, f"{link.name}_index")
        yield events
