"""What the views share: dropping link columns from a record, and checking that sources hold the same events."""

from collections.abc import Mapping

import awkward as ak

_LINK_COLUMN_SUFFIXES = ("_index", "_target")  # a link's integer columns, in the naming of docs/DESIGN.md


def without_link_columns(records: ak.Array) -> ak.Array:
    """The record (or var * record) with its link columns (docs/DESIGN.md) removed; `raw` stays."""
    return records[[name for name in ak.fields(records) if not name.endswith(_LINK_COLUMN_SUFFIXES)]]


def canonical_only(records: ak.Array) -> ak.Array:
    """The record (or var * record) with its `raw` record and its link columns (docs/DESIGN.md) removed."""
    return records[[name for name in ak.fields(records) if name != "raw" and not name.endswith(_LINK_COLUMN_SUFFIXES)]]


def check_same_events(sources: Mapping[str, ak.Array], reference: str) -> None:
    """Raises ValueError, naming the source, unless every source holds the (seed, event_number) of sources[reference]
    in the same order."""
    for name, events in sources.items():
        same_seed = ak.array_equal(events.seed, sources[reference].seed)
        if not (same_seed and ak.array_equal(events.event_number, sources[reference].event_number)):
            raise ValueError(f"source {name!r} does not hold the same (seed, event_number) in the same order")
