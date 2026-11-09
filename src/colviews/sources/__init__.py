"""The source readers: source name -> read_events function, whose output is described in docs/DESIGN.md."""

from collections.abc import Callable, Iterator

import awkward as ak
import uproot

from colviews.schema import SourceSchema
from colviews.sources import atlas_physlite, cms_nano, hepmc3
from colviews.sources.uproot_common import absent_collections

READERS: dict[str, Callable[[str, SourceSchema, int], Iterator[ak.Array]]] = {
    "hepmc3": hepmc3.read_events,
    "atlas_physlite": atlas_physlite.read_events,
    "cms_nano": cms_nano.read_events,
}

_MEMBER_LOOKUPS = {"atlas_physlite": atlas_physlite.member_branches, "cms_nano": cms_nano.member_branches}


def absent_in_file(source: str, path: str, schema: SourceSchema) -> list[str]:
    """Canonical names, sorted, of the collections the input file does not store, which read as empty (see
    uproot_common.absent_collections). A HepMC3 record has no such case: its events list their objects directly."""
    if source not in _MEMBER_LOOKUPS:
        return []
    with uproot.open(path) as file:
        return absent_collections(file[schema.tree].keys(), schema, _MEMBER_LOOKUPS[source])
