"""The event-level view: one element per event, from the converted sources joined through the manifest.

Experiment knowledge stays in views/events.yaml, which says which collections each reconstruction source contributes.
Canonical units are GeV, mm and rad.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import resources

import awkward as ak
import numpy as np
import yaml

_LINK_COLUMN_SUFFIXES = ("_index", "_target")  # a link's integer columns, in the naming of docs/DESIGN.md


@dataclass(frozen=True)
class EventViewConfig:
    """What views/events.yaml declares."""

    object_lists: dict[str, tuple[str, ...]]  # reconstruction source -> canonical collections to copy
    truth_source: str  # source providing the truth summary
    truth_collection: str  # collection of that source with one `status` field per particle


def load_event_view_config() -> EventViewConfig:
    """Load the packaged views/events.yaml. Raises ValueError if a key is missing or a source lists no collection."""
    document = yaml.safe_load((resources.files("colviews") / "views/events.yaml").read_text(encoding="utf-8"))
    try:
        object_lists = {source: tuple(collections) for source, collections in document["object_lists"].items()}
        truth_source, truth_collection = document["truth"]["source"], document["truth"]["collection"]
    except (KeyError, TypeError) as error:
        raise ValueError(f"views/events.yaml: missing {error}") from error
    if not all(object_lists.values()):
        raise ValueError("views/events.yaml: a source lists no collections")
    return EventViewConfig(object_lists, truth_source, truth_collection)


def _canonical_only(records: ak.Array) -> ak.Array:
    """The record (or var * record) with its `raw` record and its link columns (docs/DESIGN.md) removed."""
    return records[[name for name in ak.fields(records) if name != "raw" and not name.endswith(_LINK_COLUMN_SUFFIXES)]]


def build_event_view(
    sources: Mapping[str, ak.Array],
    object_lists: Mapping[str, Sequence[str]],
    truth_source: str,
    truth_collection: str,
) -> ak.Array:
    """One element per event; every input array holds the same events in the same order (joined through the manifest).

    sources: source name -> converted events (docs/DESIGN.md), each with `seed`, `event_number`, `event` and the
    collections. object_lists: reconstruction source -> its canonical collections to copy (views/events.yaml).

    Fields: seed, event_number; per reco source a record with the canonical `event` fields (no raw) under `event`, and
    the named object lists (canonical fields only: no raw, no link columns); `truth` with n_particles and n_status_1
    (int32 counts of truth_collection and of its status == 1 particles) and weight (the first event weight of
    truth_source). Units are the canonical GeV, mm and rad. Raises ValueError if the inputs do not hold the same (seed,
    event_number) in the same order.
    """
    reference = sources[truth_source]
    for name, events in sources.items():
        same_seed = ak.array_equal(events.seed, reference.seed)
        if not (same_seed and ak.array_equal(events.event_number, reference.event_number)):
            raise ValueError(f"source {name!r} does not hold the same (seed, event_number) in the same order")

    view = {"seed": reference.seed, "event_number": reference.event_number}
    for source, collections in object_lists.items():
        events = sources[source]
        fields = {"event": _canonical_only(events.event)}
        fields |= {name: _canonical_only(events[name]) for name in collections}
        view[source] = ak.zip(fields, depth_limit=1)

    particles = reference[truth_collection]
    view["truth"] = ak.zip(
        {
            "n_particles": ak.values_astype(ak.num(particles), np.int32),
            "n_status_1": ak.values_astype(ak.sum(particles.status == 1, axis=1), np.int32),
            "weight": reference.event.weight,
        },
        depth_limit=1,
    )
    return ak.zip(view, depth_limit=1)
