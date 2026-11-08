"""The paired-jet view: one row per jet per side, with its associated particles, tracks and clusters.

The sides are the common truth jets and each reconstruction source of views/jets.yaml, joined by `pair_id`, the position
of the truth jet in its event's list (docs/DECISIONS.md, D17, D19, D20). A reconstruction jet's list of a collection
holds the objects reached through a link, or strictly within the association cone of the jet axis; a truth jet's list
holds its constituents. Experiment knowledge stays in views/jets.yaml. Canonical units are GeV, mm and rad.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from importlib import resources
from typing import Any

import awkward as ak
import numpy as np
import yaml

from colviews.links import delta_r_matrix, one_to_one_delta_r_match
from colviews.schema import LinkSpec, SourceSchema, load_schema
from colviews.views.common import canonical_only, check_same_events, without_link_columns


@dataclass(frozen=True)
class FlagLink:
    """How one flag of a member list finds its objects: the jet's link, restricted to one target, then one hop more."""

    link: str  # the jet's columns <link>_index and, when target_code is set, <link>_target
    target: str | None = None  # the collection the link's object is in; needed with `then`
    target_code: int | None = None  # the code of `target` in the jet's <link>_target column; None keeps every link
    then: str | None = None  # an index column of `target`, leading from the object reached to the list's collection


@dataclass(frozen=True)
class RecoSideConfig:
    """What views/jets.yaml declares for one reconstruction source."""

    jet: str  # the canonical collection of the jets
    records: dict[str, tuple[str, str]]  # record name -> (link on the jet, target collection), one record per jet
    lists: dict[str, dict[str, FlagLink]]  # object collection -> flag name -> link; no flags means by delta R only


@dataclass(frozen=True)
class JetViewConfig:
    """What views/jets.yaml declares."""

    pairing_max_delta_r: float  # a jet and its truth partner are strictly closer than this (D20)
    association_delta_r: float  # a list takes the objects strictly within this of the jet axis (D17)
    unmatched_reco_jet_pt_min: float  # GeV: a reco jet with no truth partner has a row only above this (D20)
    truth_source: str  # source holding the truth particles and the event weight
    truth_particles: str  # collection of that source that the truth jets' constituent_index counts
    reco: dict[str, RecoSideConfig]  # reconstruction source -> its side


def _parse_flag(entry: Mapping[str, Any], jet_links: Mapping[str, LinkSpec]) -> FlagLink:
    """One flag of views/jets.yaml. The code of a target is its position in the link's `targets` (docs/DESIGN.md)."""
    targets = list(jet_links[entry["link"]].targets.values())
    target, then = entry.get("target"), entry.get("then")
    if target is not None and target not in targets:
        raise ValueError(f"views/jets.yaml: link {entry['link']!r} has no target {target!r}")
    if then is not None and target is None:
        raise ValueError(f"views/jets.yaml: link {entry['link']!r} has `then` but no `target`")
    return FlagLink(entry["link"], target, targets.index(target) if target and len(targets) > 1 else None, then)


def _parse_reco_side(block: Mapping[str, Any], schema: SourceSchema) -> RecoSideConfig:
    collections = {collection.name: collection for collection in schema.collections}
    jet_links = {link.name: link for link in collections[block["jet"]].links}
    records = {}
    for name, entry in block.get("records", {}).items():
        targets = list(jet_links[entry["link"]].targets.values())
        if len(targets) != 1:
            raise ValueError(f"views/jets.yaml: record {name!r} needs a link with a single target")
        records[name] = (entry["link"], targets[0])
    lists = {
        name: {flag: _parse_flag(entry, jet_links) for flag, entry in flags.items()}
        for name, flags in block["lists"].items()
    }
    return RecoSideConfig(block["jet"], records, lists)


def load_jet_view_config() -> JetViewConfig:
    """Load the packaged views/jets.yaml, taking each target code from the source schema's `targets` order.

    Raises ValueError if a key is missing or a link or target is not in the schema.
    """
    document = yaml.safe_load((resources.files("colviews") / "views/jets.yaml").read_text(encoding="utf-8"))
    try:
        return JetViewConfig(
            pairing_max_delta_r=document["pairing_max_delta_r"],
            association_delta_r=document["association_delta_r"],
            unmatched_reco_jet_pt_min=document["unmatched_reco_jet_pt_min"],
            truth_source=document["truth"]["source"],
            truth_particles=document["truth"]["particles"],
            reco={source: _parse_reco_side(block, load_schema(source)) for source, block in document["reco"].items()},
        )
    except (KeyError, TypeError) as error:
        raise ValueError(f"views/jets.yaml: missing {error}") from error


def _float64(column: ak.Array) -> np.ndarray:
    return np.asarray(ak.to_numpy(column), dtype=np.float64)


def _flat_positions(position: np.ndarray, event: np.ndarray, jagged: ak.Array) -> np.ndarray:
    """int64 position in ak.flatten(jagged) of the objects at non-negative `position` of `event`, position by position.

    Raises ValueError when a position is past the end of its event's list: left unchecked, it would silently pick an
    object of the next event.
    """
    n_per_event = ak.to_numpy(ak.num(jagged))
    if np.any(position >= n_per_event[event]):
        raise ValueError("a link index is past the end of its target collection in the event")
    return (np.cumsum(n_per_event) - n_per_event)[event] + position


def _linked_objects(
    jets: ak.Array, has_row: np.ndarray, event_of_row: np.ndarray, events: ak.Array, flag: FlagLink,
) -> tuple[np.ndarray, np.ndarray]:
    """(row, position) of each object one flag's link reaches for the jets with rows; both int64.

    row counts the rows; position counts objects of the list's collection within the row's event. has_row selects those
    jets in ak.flatten order. An index of -1 reaches nothing, at the link and at the `then` hop.
    """
    index_per_row = ak.flatten(jets[f"{flag.link}_index"])[has_row]
    row = np.repeat(np.arange(len(index_per_row), dtype=np.int64), ak.to_numpy(ak.num(index_per_row)))
    position = ak.to_numpy(ak.flatten(index_per_row)).astype(np.int64)

    if flag.target_code is not None:
        is_target = ak.to_numpy(ak.flatten(ak.flatten(jets[f"{flag.link}_target"])[has_row])) == flag.target_code
        row, position = row[is_target], position[is_target]
    row, position = row[position >= 0], position[position >= 0]

    if flag.then is not None:
        column = events[flag.target][flag.then]
        flat_position = _flat_positions(position, event_of_row[row], column)
        position = ak.to_numpy(ak.flatten(column))[flat_position].astype(np.int64)
        row, position = row[position >= 0], position[position >= 0]
    return row, position


def _pairs_in_cone(
    jet_eta: np.ndarray,
    jet_phi: np.ndarray,
    event_of_row: np.ndarray,
    objects: ak.Array,
    object_eta: np.ndarray,
    object_phi: np.ndarray,
    max_delta_r: float,
) -> tuple[np.ndarray, np.ndarray]:
    """(row, flat object position) of each jet and object strictly within max_delta_r; a NaN coordinate never is."""
    n_objects = ak.to_numpy(ak.num(objects))
    first_object = np.cumsum(n_objects) - n_objects
    first_row = np.searchsorted(event_of_row, np.arange(len(n_objects) + 1))
    rows, positions = [np.empty(0, dtype=np.int64)], [np.empty(0, dtype=np.int64)]
    for event in np.flatnonzero(first_row[:-1] < first_row[1:]):
        row_slice = slice(first_row[event], first_row[event + 1])
        object_slice = slice(first_object[event], first_object[event] + n_objects[event])
        distance = delta_r_matrix(
            jet_eta[row_slice], jet_phi[row_slice], object_eta[object_slice], object_phi[object_slice],
        )
        row_in_event, object_in_event = np.nonzero(distance < max_delta_r)
        rows.append(row_slice.start + row_in_event)
        positions.append(object_slice.start + object_in_event)
    return np.concatenate(rows), np.concatenate(positions)


def _log_or_nan(values: np.ndarray) -> np.ndarray:
    """ln(values) as float32; NaN where values is not positive and finite."""
    logs = np.full(len(values), np.nan, dtype=np.float32)
    is_defined = np.isfinite(values) & (values > 0)
    logs[is_defined] = np.log(values[is_defined])
    return logs


def _pt_and_energy(objects: ak.Array) -> tuple[np.ndarray, np.ndarray]:
    """(pt, energy), float64 GeV: from `pt` and `energy` if the collection has them, otherwise from what it has."""
    fields = ak.fields(objects)
    eta = _float64(objects.eta)
    pt = _float64(objects.pt) if "pt" in fields else _float64(objects.energy) / np.cosh(eta)
    if "energy" in fields:
        return pt, _float64(objects.energy)
    mass = _float64(objects.mass) if "mass" in fields else np.zeros(len(pt))
    return pt, np.sqrt((pt * np.cosh(eta)) ** 2 + mass**2)


def _member_list(
    objects: ak.Array,
    event_of_row: np.ndarray,
    jet_eta: np.ndarray,
    jet_phi: np.ndarray,
    linked: Mapping[str, tuple[np.ndarray, np.ndarray]],
    association_delta_r: float | None,
) -> ak.Array:
    """var * record, one list per row: the objects of `objects` associated to each jet, in source collection order.

    objects: one collection, var * record per event. event_of_row: position of each row's event (rows sorted by event);
    jet_eta, jet_phi: of each row. linked: flag -> (row, position in the event) from _linked_objects; each flag is True
    for those objects. association_delta_r: also take objects strictly within this of the jet axis; None takes the
    linked objects only. Each member keeps its fields except link columns and gets delta_eta, delta_phi, log_pt,
    log_energy, the flags, and associated_by_link (any flag true).
    """
    flat = ak.flatten(without_link_columns(objects))
    # One key per (row, flat position), so that sorting keys orders by row and then by source order.
    key_scale = len(flat) + 1
    flag_keys = {}
    for flag, (row, position) in linked.items():
        flag_keys[flag] = row * key_scale + _flat_positions(position, event_of_row[row], objects)

    keys = [np.empty(0, dtype=np.int64), *flag_keys.values()]
    if association_delta_r is not None:
        cone_row, cone_position = _pairs_in_cone(
            jet_eta, jet_phi, event_of_row, objects, _float64(flat.eta), _float64(flat.phi), association_delta_r
        )
        keys.append(cone_row * key_scale + cone_position)
    member_key = np.unique(np.concatenate(keys))
    row, flat_position = np.divmod(member_key, key_scale)

    members = flat[flat_position]
    pt, energy = _pt_and_energy(members)
    delta_phi = (_float64(members.phi) - jet_phi[row] + np.pi) % (2 * np.pi) - np.pi
    columns: dict[str, Any] = {field: members[field] for field in ak.fields(members)}
    columns["delta_eta"] = (_float64(members.eta) - jet_eta[row]).astype(np.float32)
    columns["delta_phi"] = delta_phi.astype(np.float32)
    columns["log_pt"] = _log_or_nan(pt)
    columns["log_energy"] = _log_or_nan(energy)
    columns |= {flag: np.isin(member_key, keys_of_flag) for flag, keys_of_flag in flag_keys.items()}
    is_linked = np.zeros(len(member_key), dtype=bool)
    for flag in flag_keys:
        is_linked |= columns[flag]
    columns["associated_by_link"] = is_linked

    return ak.unflatten(ak.zip(columns, depth_limit=1), np.bincount(row, minlength=len(event_of_row)))


def _jet_positions(jets: ak.Array) -> tuple[np.ndarray, np.ndarray]:
    """(event position, position in the event's jet list) of every jet, flat, in ak.flatten order."""
    n_jets = ak.to_numpy(ak.num(jets))
    first_jet = np.cumsum(n_jets) - n_jets
    event = np.repeat(np.arange(len(n_jets), dtype=np.int64), n_jets)
    return event, np.arange(n_jets.sum(), dtype=np.int64) - first_jet[event]


def _reco_rows(
    events: ak.Array, truth_jets: ak.Array, side: RecoSideConfig, config: JetViewConfig,
) -> ak.Array:
    """One side's rows: jets with a truth partner, or above the threshold with `pair_id` -1 (D20)."""
    jets = events[side.jet]
    pair_id = ak.to_numpy(
        ak.flatten(
            one_to_one_delta_r_match(truth_jets.eta, truth_jets.phi, jets.eta, jets.phi, config.pairing_max_delta_r)
        )
    )
    has_row = (pair_id >= 0) | (_float64(ak.flatten(jets.pt)) > config.unmatched_reco_jet_pt_min)
    event_of_jet, jet_index = _jet_positions(jets)
    event_of_row, pair_id = event_of_jet[has_row], pair_id[has_row]

    flat_jets = ak.flatten(without_link_columns(jets))[has_row]
    jet_eta, jet_phi = _float64(flat_jets.eta), _float64(flat_jets.phi)
    columns: dict[str, Any] = {
        "seed": events.seed[event_of_row],
        "event_number": events.event_number[event_of_row],
        "jet_index": jet_index[has_row].astype(np.int32),
        "pair_id": pair_id,
    }
    columns |= {field: flat_jets[field] for field in ak.fields(flat_jets)}
    for name, (link, target) in side.records.items():
        position = ak.to_numpy(ak.flatten(jets[f"{link}_index"]))[has_row].astype(np.int64)
        resolved = position >= 0
        flat_target_position = np.full(len(position), -1, dtype=np.int64)
        flat_target_position[resolved] = _flat_positions(position[resolved], event_of_row[resolved], events[target])
        columns[name] = ak.flatten(without_link_columns(events[target]))[ak.mask(flat_target_position, resolved)]

    matched = pair_id >= 0
    for label in ("ghost", "cone"):
        flavours = truth_jets[f"hadron_flavour_{label}"]
        partner_flavour = np.full(len(pair_id), -1, dtype=np.int8)
        partner_flavour[matched] = ak.to_numpy(ak.flatten(flavours))[
            _flat_positions(pair_id[matched].astype(np.int64), event_of_row[matched], flavours)
        ]
        columns[f"truth_flavour_{label}"] = partner_flavour

    columns["event"] = canonical_only(events.event)[event_of_row]
    for name, flags in side.lists.items():
        linked = {flag: _linked_objects(jets, has_row, event_of_row, events, link) for flag, link in flags.items()}
        columns[name] = _member_list(events[name], event_of_row, jet_eta, jet_phi, linked, config.association_delta_r)
    return ak.zip(columns, depth_limit=1)


def _truth_rows(events: ak.Array, truth_jets: ak.Array, particles: str) -> ak.Array:
    """The truth side's rows: every truth jet, with `pair_id` its position in the event's list, and its constituents."""
    flat_jets = ak.flatten(without_link_columns(truth_jets))
    event_of_row, jet_index = _jet_positions(truth_jets)
    has_row = np.ones(len(event_of_row), dtype=bool)
    constituents = _linked_objects(truth_jets, has_row, event_of_row, events, FlagLink("constituent"))

    columns: dict[str, Any] = {
        "seed": events.seed[event_of_row],
        "event_number": events.event_number[event_of_row],
        "jet_index": jet_index.astype(np.int32),
        "pair_id": jet_index.astype(np.int32),
    }
    columns |= {field: flat_jets[field] for field in ak.fields(flat_jets)}
    columns["weight"] = events.event.weight[event_of_row]
    columns["particle"] = _member_list(
        events[particles],
        event_of_row,
        _float64(flat_jets.eta),
        _float64(flat_jets.phi),
        {"is_constituent": constituents},
        None,
    )
    return ak.zip(columns, depth_limit=1)


def build_jet_view(
    sources: Mapping[str, ak.Array], truth_jets: ak.Array, config: JetViewConfig,
) -> dict[str, ak.Array]:
    """Rows per side: 'truth' and each reco source name -> one element per jet (docs/DECISIONS.md, D20).

    sources: source name -> converted events (docs/DESIGN.md), every array holding the same events in the same order.
    truth_jets: the `truth_jet` column for those events. Rows are in event order, then position in the jet list.

    Every side: seed (int64), event_number (int64), jet_index (int32: position in the source's jet list), pair_id
    (int32: position of the partner truth jet in the event's truth list, -1 without one). Reco rows: the jet's fields
    except link columns, each `records` entry (null at link -1), truth_flavour_ghost and truth_flavour_cone (int8: the
    partner truth jet's labels, -1 without one), `event` (the canonical event record without `raw`), and a var * record
    per `lists` entry. Truth rows: the truth-jet fields except constituent_index, weight, and `particle`, its
    constituents.

    List members keep their fields except link columns, including `raw`, in source collection order, and add delta_eta,
    delta_phi (rad, wrapped into [-pi, pi)), log_pt, log_energy (float32, NaN when pt or energy is <= 0 or undefined),
    one bool per flag, and associated_by_link (any flag is true; false means present through delta R only).
    Units are GeV, mm and rad. Raises ValueError if the events do not line up.
    """
    check_same_events(sources, config.truth_source)
    reference = sources[config.truth_source]
    if len(truth_jets) != len(reference):
        raise ValueError(f"truth_jets holds {len(truth_jets)} events, the sources {len(reference)}")
    view = {"truth": _truth_rows(reference, truth_jets, config.truth_particles)}
    view |= {name: _reco_rows(sources[name], truth_jets, side, config) for name, side in config.reco.items()}
    return view
