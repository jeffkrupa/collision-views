"""The source readers: source name -> read_events function, whose output is described in docs/DESIGN.md."""

from collections.abc import Callable, Iterator

import awkward as ak

from colviews.schema import SourceSchema
from colviews.sources import atlas_physlite, cms_nano, hepmc3

READERS: dict[str, Callable[[str, SourceSchema, int], Iterator[ak.Array]]] = {
    "hepmc3": hepmc3.read_events,
    "atlas_physlite": atlas_physlite.read_events,
    "cms_nano": cms_nano.read_events,
}
