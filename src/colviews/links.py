"""Turn links between objects into integer index columns, with -1 for unresolved ("Links" in docs/DESIGN.md).

No file access and no knowledge of any particular collection: a source reader extracts the raw link columns and calls
these functions. An index always counts positions in the target collection of the same event.
"""

from collections.abc import Mapping, Sequence

import awkward as ak
import numpy as np

# m_persIndex of an ElementLink that points at nothing. It is unsigned 32-bit: compare it before any cast to int32.
_INVALID_ELEMENT_INDEX = 0xFFFFFFFF
_INT32 = np.iinfo(np.int32)


def _unflatten_like(flat: np.ndarray, jagged: ak.Array) -> ak.Array:
    """`flat`, one value per leaf of `jagged` in order, rearranged into the nested-list shape of `jagged`."""
    for axis in range(jagged.ndim - 1, 0, -1):
        flat = ak.unflatten(flat, ak.flatten(ak.num(jagged, axis=axis), axis=None))
    return flat


def resolve_element_links(
    pers_key: ak.Array, pers_index: ak.Array, key_map: Mapping[int, str], targets: Mapping[str, str],
) -> tuple[ak.Array, ak.Array]:
    """(target_code, index), same jagged shape as the inputs.

    pers_key, pers_index: ATLAS ElementLink members, any list depth. key_map: hash -> container name for this file.
    targets: raw container -> canonical collection; target_code is the container's position in `targets` (int8).
    index (int32) counts positions in that container within the same event.
    A link is unresolved, both outputs -1, when its key is 0, its key is not in key_map, its container is not in
    targets, or its index is the invalid value 0xFFFFFFFF.
    Raises ValueError when the index of a resolved link is any other value outside [0, 2**31 - 1].
    """
    keys = np.asarray(ak.flatten(pers_key, axis=None), dtype=np.int64)  # int64 holds every uint32 unchanged
    element_index = np.asarray(ak.flatten(pers_index, axis=None), dtype=np.int64)

    target_code = np.full(len(keys), -1, dtype=np.int8)
    for code, container in enumerate(targets):
        hashes = [key for key, name in key_map.items() if name == container]
        target_code[np.isin(keys, hashes)] = code
    target_code[(keys == 0) | (element_index == _INVALID_ELEMENT_INDEX)] = -1

    index = np.full(len(keys), -1, dtype=np.int32)
    resolved = target_code >= 0
    resolved_index = element_index[resolved]
    outside = (resolved_index < 0) | (resolved_index > _INT32.max)
    if outside.any():
        raise ValueError(f"resolved element link has index {resolved_index[outside][0]}, outside [0, {_INT32.max}]")
    index[resolved] = resolved_index
    return _unflatten_like(target_code, pers_key), _unflatten_like(index, pers_key)


def first_link(values: ak.Array) -> ak.Array:
    """For var * var * int: the first entry of each inner list, -1 where the inner list is empty. Used for links
    stored as a vector of which only element [0] is meaningful (ATLAS flow element -> track or topo-cluster).

    Applies equally to raw ElementLink members or to resolved columns: signed integer types are kept, and uint32 widens
    to int64 so that -1 fits and 0xFFFFFFFF does not wrap.
    """
    return ak.fill_none(ak.firsts(values, axis=2), np.int8(-1))  # int8 merges into the smallest type holding both


def index_table_to_lists(parent: ak.Array, child: ak.Array, n_parent: ak.Array) -> ak.Array:
    """Turn a flat per-event link table (CMS JetPFCands, GenJetCands) into var * var * int32.

    parent, child: var * int, one row per link; parent counts objects of the owning collection, child counts objects of
    the target collection, both within the same event. n_parent: number of owning objects per event.
    Result: per event, per owning object, the child indices in table order. Objects with no row get an empty list.
    Raises ValueError, naming the event position, when a parent index is negative or >= n_parent, or a child index does
    not fit int32.
    """
    parent_index = np.asarray(ak.flatten(parent), dtype=np.int64)
    child_index = np.asarray(ak.flatten(child), dtype=np.int64)
    n_parent = np.asarray(n_parent, dtype=np.int64)
    event_of_row = np.repeat(np.arange(len(n_parent)), ak.to_numpy(ak.num(parent)))

    outside = (parent_index < 0) | (parent_index >= n_parent[event_of_row])
    if outside.any():
        row = np.argmax(outside)
        event = event_of_row[row]
        raise ValueError(f"event position {event}: parent index {parent_index[row]} outside [0, {n_parent[event]})")

    too_wide = (child_index < _INT32.min) | (child_index > _INT32.max)
    if too_wide.any():
        row = np.argmax(too_wide)
        raise ValueError(f"event position {event_of_row[row]}: child index {child_index[row]} does not fit int32")

    # Number the owning objects across all events, so one stable sort groups the rows by object and keeps table order.
    first_parent_of_event = np.cumsum(n_parent) - n_parent
    global_parent = first_parent_of_event[event_of_row] + parent_index
    children = child_index[np.argsort(global_parent, kind="stable")].astype(np.int32)
    n_children = np.bincount(global_parent, minlength=n_parent.sum())
    return ak.unflatten(ak.unflatten(children, n_children), n_parent)


def _delta_r_matrix(first_eta: ak.Array, first_phi: ak.Array, second_eta: ak.Array, second_phi: ak.Array) -> np.ndarray:
    """delta R (float64) of one event, rows counting `first` objects and columns `second` objects, NaN where a
    coordinate is NaN. eta dimensionless, phi in rad, wrapped into [-pi, pi) when differencing."""
    eta_1, phi_1, eta_2, phi_2 = (
        np.asarray(column, dtype=np.float64) for column in (first_eta, first_phi, second_eta, second_phi)
    )
    # Follows `nearest` in multidetector-dataset/scripts/compare_truthmatch.py (commit 5823182).
    d_phi = (phi_1[:, None] - phi_2[None, :] + np.pi) % (2 * np.pi) - np.pi
    return np.hypot(eta_1[:, None] - eta_2[None, :], d_phi)


def delta_r_match(
    source_eta: ak.Array, source_phi: ak.Array, target_eta: ak.Array, target_phi: ak.Array, max_delta_r: float,
) -> tuple[ak.Array, ak.Array]:
    """(index, delta_r) of the nearest target for each source object, within the same event.

    eta dimensionless, phi in rad, wrapped into [-pi, pi) when differencing. index (int32) counts target objects,
    -1 when no target lies strictly within max_delta_r; delta_r (float32) is then NaN. Several sources may pick the
    same target. A target with a NaN coordinate is never picked.
    """
    n_source = ak.to_numpy(ak.num(source_eta))
    index = np.full(n_source.sum(), -1, dtype=np.int32)
    delta_r = np.full(n_source.sum(), np.nan, dtype=np.float32)

    for event, first_source in enumerate(np.cumsum(n_source) - n_source):
        distance = _delta_r_matrix(source_eta[event], source_phi[event], target_eta[event], target_phi[event])
        if distance.size == 0:
            continue
        distance = np.where(np.isnan(distance), np.inf, distance)  # np.argmin alone would return the first NaN
        nearest = np.argmin(distance, axis=1)
        nearest_delta_r = distance[np.arange(len(distance)), nearest]

        in_window = nearest_delta_r < max_delta_r
        matched_source = first_source + np.flatnonzero(in_window)
        index[matched_source] = nearest[in_window]
        delta_r[matched_source] = nearest_delta_r[in_window]

    return ak.unflatten(index, n_source), ak.unflatten(delta_r, n_source)


def one_to_one_delta_r_match(
    reference_eta: ak.Array, reference_phi: ak.Array, other_eta: ak.Array, other_phi: ak.Array, max_delta_r: float,
) -> ak.Array:
    """For each `other` object, the int32 position of the `reference` object it is paired with, -1 when it has none.

    eta dimensionless, phi in rad, within the same event. Candidate pairs have delta R strictly below max_delta_r and
    are taken in increasing delta R, each reference and each other object used at most once. Equal delta R is resolved
    by reference position, then other position. A NaN coordinate never matches.
    """
    n_other = ak.to_numpy(ak.num(other_eta))
    index = np.full(n_other.sum(), -1, dtype=np.int32)

    for event, first_other in enumerate(np.cumsum(n_other) - n_other):
        distance = _delta_r_matrix(reference_eta[event], reference_phi[event], other_eta[event], other_phi[event])
        # np.nonzero lists candidates by reference, then other; the stable sort keeps that order for equal delta R.
        reference, other = np.nonzero(distance < max_delta_r)  # a NaN delta R compares False
        closest_first = np.argsort(distance[reference, other], kind="stable")

        reference_used = np.zeros(distance.shape[0], dtype=bool)
        other_used = np.zeros(distance.shape[1], dtype=bool)
        for r, o in zip(reference[closest_first], other[closest_first], strict=True):
            if not reference_used[r] and not other_used[o]:
                index[first_other + o] = r
                reference_used[r] = other_used[o] = True

    return ak.unflatten(index, n_other)


def match_by_pdg_id_and_values(
    source_pdg_id: ak.Array, source_values: Sequence[ak.Array],
    target_pdg_id: ak.Array, target_values: Sequence[ak.Array],
    tolerances: Sequence[float],
) -> ak.Array:
    """For each source object, the int32 index of a target with the same pdgId whose every value agrees within the
    absolute tolerance of that position (|source - target| <= tolerance); -1 when there is none. The index counts
    target objects of the same event. One-to-one: each target is claimed at most once, in source order, and a source
    takes the first unclaimed target that agrees. For a relative tolerance on a positive quantity, pass its logarithm.
    """
    n_source = ak.to_numpy(ak.num(source_pdg_id))
    index = np.full(n_source.sum(), -1, dtype=np.int32)

    for event, first_source in enumerate(np.cumsum(n_source) - n_source):
        target_ids = np.asarray(target_pdg_id[event], dtype=np.int64)
        agrees = np.asarray(source_pdg_id[event], dtype=np.int64)[:, None] == target_ids[None, :]
        for source_value, target_value, tolerance in zip(source_values, target_values, tolerances, strict=True):
            source_floats = np.asarray(source_value[event], dtype=np.float64)
            target_floats = np.asarray(target_value[event], dtype=np.float64)
            agrees &= np.abs(source_floats[:, None] - target_floats[None, :]) <= tolerance

        claimed = np.zeros(len(target_ids), dtype=bool)
        for source, agrees_with_targets in enumerate(agrees):
            unclaimed = np.flatnonzero(agrees_with_targets & ~claimed)
            if unclaimed.size:
                index[first_source + source] = unclaimed[0]
                claimed[unclaimed[0]] = True

    return ak.unflatten(index, n_source)
