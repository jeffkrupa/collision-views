"""Tests of the link-resolution primitives, on synthetic arrays only."""

import math

import awkward as ak
import numpy as np
import pytest

from colviews.links import (
    delta_r_match,
    first_link,
    index_table_to_lists,
    match_by_pdg_id_and_values,
    one_to_one_delta_r_match,
    resolve_element_links,
)

TRACK_KEY, CLUSTER_KEY, VERTEX_KEY, UNKNOWN_KEY = 11, 22, 33, 44
KEY_MAP = {TRACK_KEY: "Tracks", CLUSTER_KEY: "Clusters", VERTEX_KEY: "Vertices"}
TARGETS = {"Tracks": "track", "Clusters": "cluster"}
INVALID_INDEX = 0xFFFFFFFF


def typed(data: list, dtype: type) -> ak.Array:
    """`data` as an awkward array whose leaves are `dtype`, also when every list is empty."""
    return ak.values_astype(ak.Array(data), dtype, including_unknown=True)


def u32(data: list) -> ak.Array:
    """The unsigned 32-bit leaves uproot returns for ElementLink members."""
    return typed(data, np.uint32)


# resolve_element_links


def test_resolve_valid_links_in_two_containers():
    key = u32([[[TRACK_KEY, CLUSTER_KEY], [CLUSTER_KEY]], [[TRACK_KEY]]])
    index = u32([[[5, 6], [7]], [[8]]])
    target_code, resolved = resolve_element_links(key, index, KEY_MAP, TARGETS)
    assert target_code.tolist() == [[[0, 1], [1]], [[0]]]
    assert resolved.tolist() == [[[5, 6], [7]], [[8]]]


def test_resolve_code_order_follows_targets():
    reversed_targets = {"Clusters": "cluster", "Tracks": "track"}
    target_code, _ = resolve_element_links(
        u32([[TRACK_KEY, CLUSTER_KEY]]), u32([[0, 0]]), KEY_MAP, reversed_targets,
    )
    assert target_code.tolist() == [[1, 0]]


@pytest.mark.parametrize(
    "key, index",
    [(0, 5), (UNKNOWN_KEY, 5), (VERTEX_KEY, 5), (TRACK_KEY, INVALID_INDEX)],
    ids=["key_0", "unknown_key", "container_not_in_targets", "invalid_index"],
)
def test_resolve_unresolved_gives_minus_one_in_both_outputs(key, index):
    target_code, resolved = resolve_element_links(
        u32([[key, CLUSTER_KEY]]), u32([[index, 7]]), KEY_MAP, TARGETS,
    )
    assert target_code.tolist() == [[-1, 1]]
    assert resolved.tolist() == [[-1, 7]]


def test_resolve_key_0_is_unresolved_even_if_the_table_lists_it():
    target_code, resolved = resolve_element_links(u32([[0]]), u32([[5]]), {0: "Tracks"}, TARGETS)
    assert target_code.tolist() == [[-1]]
    assert resolved.tolist() == [[-1]]


def test_resolve_hash_above_int32_range_is_not_wrapped():
    high_hash = 0x80000001
    target_code, resolved = resolve_element_links(u32([[high_hash]]), u32([[3]]), {high_hash: "Tracks"}, TARGETS)
    assert target_code.tolist() == [[0]]
    assert resolved.tolist() == [[3]]


@pytest.mark.parametrize(
    "index",
    [typed([[0x80000000]], np.uint32), typed([[0xFFFFFFFE]], np.uint32), typed([[-1]], np.int32)],
    ids=["above_int32", "just_below_invalid", "signed_minus_one"],
)
def test_resolve_valid_key_with_index_outside_int32_raises(index):
    with pytest.raises(ValueError, match="outside"):
        resolve_element_links(u32([[TRACK_KEY]]), index, KEY_MAP, TARGETS)


def test_resolve_keeps_the_largest_int32_index():
    _, resolved = resolve_element_links(u32([[TRACK_KEY]]), u32([[2**31 - 1]]), KEY_MAP, TARGETS)
    assert resolved.tolist() == [[2**31 - 1]]


def test_resolve_var_var_record_members():
    links = u32([
        [[{"m_persKey": TRACK_KEY, "m_persIndex": 1}, {"m_persKey": 0, "m_persIndex": INVALID_INDEX}], []],
        [],
    ])
    target_code, resolved = resolve_element_links(links.m_persKey, links.m_persIndex, KEY_MAP, TARGETS)
    assert target_code.tolist() == [[[0, -1], []], []]
    assert resolved.tolist() == [[[1, -1], []], []]
    assert str(target_code.type) == "2 * var * var * int8"
    assert str(resolved.type) == "2 * var * var * int32"


def test_resolve_single_link_sub_branches():
    key, index = u32([[TRACK_KEY, 0], []]), u32([[9, INVALID_INDEX], []])
    target_code, resolved = resolve_element_links(key, index, KEY_MAP, TARGETS)
    assert target_code.tolist() == [[0, -1], []]
    assert resolved.tolist() == [[9, -1], []]
    assert str(target_code.type) == "2 * var * int8"
    assert str(resolved.type) == "2 * var * int32"


def test_resolve_empty_events_and_empty_inner_lists_survive():
    key = u32([[[TRACK_KEY], []], [], [[], [CLUSTER_KEY]]])
    index = u32([[[1], []], [], [[], [2]]])
    target_code, resolved = resolve_element_links(key, index, KEY_MAP, TARGETS)
    assert target_code.tolist() == [[[0], []], [], [[], [1]]]
    assert resolved.tolist() == [[[1], []], [], [[], [2]]]


@pytest.mark.parametrize("empty", [[[], []], [[[]], []]], ids=["var", "var_var"])
def test_resolve_with_no_link_at_all_keeps_shape_and_types(empty):
    target_code, resolved = resolve_element_links(u32(empty), u32(empty), KEY_MAP, TARGETS)
    assert target_code.tolist() == empty
    assert resolved.tolist() == empty
    assert np.issubdtype(ak.flatten(target_code, axis=None).layout.dtype, np.int8)
    assert np.issubdtype(ak.flatten(resolved, axis=None).layout.dtype, np.int32)


def test_resolve_slice_of_a_larger_array():
    """uproot chunks and event selections give lists whose offsets do not start at 0."""
    key = u32([[[TRACK_KEY]], [[CLUSTER_KEY, TRACK_KEY], []]])[1:]
    index = u32([[[1]], [[2, 3], []]])[1:]
    target_code, resolved = resolve_element_links(key, index, KEY_MAP, TARGETS)
    assert target_code.tolist() == [[[1, 0], []]]
    assert resolved.tolist() == [[[2, 3], []]]


# first_link


def test_first_link_normal_empty_inner_list_and_empty_event():
    assert first_link(ak.Array([[[3, 4], [], [5]], []])).tolist() == [[3, -1, 5], []]


@pytest.mark.parametrize("dtype", [np.int8, np.int32], ids=["target_code_int8", "index_int32"])
def test_first_link_keeps_signed_types(dtype):
    result = first_link(typed([[[3, 4], []]], dtype))
    assert result.tolist() == [[3, -1]]
    assert str(result.type) == f"1 * var * {dtype.__name__}"


def test_first_link_does_not_wrap_uint32():
    assert first_link(u32([[[INVALID_INDEX, 1], []]])).tolist() == [[INVALID_INDEX, -1]]


def test_first_link_then_resolve_equals_resolve_then_first_link():
    key = u32([[[TRACK_KEY, CLUSTER_KEY], [], [CLUSTER_KEY], [TRACK_KEY]], []])
    index = u32([[[4, 5], [], [INVALID_INDEX], [6]], []])
    expected_code, expected_index = [[0, -1, -1, 0], []], [[4, -1, -1, 6], []]

    code_after_first, index_after_first = resolve_element_links(first_link(key), first_link(index), KEY_MAP, TARGETS)
    assert code_after_first.tolist() == expected_code
    assert index_after_first.tolist() == expected_index

    code_before_first, index_before_first = resolve_element_links(key, index, KEY_MAP, TARGETS)
    assert first_link(code_before_first).tolist() == expected_code
    assert first_link(index_before_first).tolist() == expected_index


# index_table_to_lists


def test_index_table_shuffled_rows_keep_table_order_within_a_parent():
    result = index_table_to_lists(ak.Array([[1, 0, 1, 0]]), ak.Array([[10, 20, 30, 40]]), ak.Array([2]))
    assert result.tolist() == [[[20, 40], [10, 30]]]


def test_index_table_keeps_table_order_for_many_rows():
    """Enough rows that an unstable sort would reorder them."""
    parent = np.random.default_rng(1).integers(0, 5, 2000)
    result = index_table_to_lists(ak.Array([parent.tolist()]), ak.Array([list(range(2000))]), ak.Array([5]))
    for position, children in enumerate(result[0].tolist()):
        assert children == np.flatnonzero(parent == position).tolist()


def test_index_table_parent_with_no_rows_gets_an_empty_list():
    result = index_table_to_lists(ak.Array([[2, 0]]), ak.Array([[7, 8]]), ak.Array([4]))
    assert result.tolist() == [[[8], [], [7], []]]


def test_index_table_event_with_no_rows():
    result = index_table_to_lists(ak.Array([[0], [], [0]]), ak.Array([[1], [], [2]]), ak.Array([1, 2, 1]))
    assert result.tolist() == [[[1]], [[], []], [[2]]]


def test_index_table_parent_numbering_restarts_in_each_event():
    result = index_table_to_lists(ak.Array([[1, 0], [1, 0]]), ak.Array([[1, 2], [3, 4]]), ak.Array([2, 2]))
    assert result.tolist() == [[[2], [1]], [[4], [3]]]


def test_index_table_with_no_rows_at_all():
    result = index_table_to_lists(ak.Array([[], []]), ak.Array([[], []]), ak.Array([0, 2]))
    assert result.tolist() == [[], [[], []]]
    assert str(result.type) == "2 * var * var * int32"


def test_index_table_result_is_int32_for_unsigned_inputs():
    """NanoAOD counts such as nJet are unsigned."""
    result = index_table_to_lists(u32([[1, 0]]), u32([[10, 20]]), np.array([2], dtype=np.uint32))
    assert result.tolist() == [[[20], [10]]]
    assert str(result.type) == "1 * var * var * int32"


@pytest.mark.parametrize(
    "dtype, bad_child",
    [(np.uint32, 0x80000000), (np.int64, 2**32 + 3), (np.int64, -(2**31) - 1)],
    ids=["uint32_above_int32", "int64_above_uint32", "int64_below_int32"],
)
def test_index_table_child_that_does_not_fit_int32_raises_naming_the_event(dtype, bad_child):
    with pytest.raises(ValueError, match="event position 1"):
        index_table_to_lists(ak.Array([[0], [0]]), typed([[1], [bad_child]], dtype), ak.Array([1, 1]))


def test_index_table_keeps_children_at_the_int32_limits():
    child = typed([[2**31 - 1, -(2**31)]], np.int64)
    assert index_table_to_lists(ak.Array([[0, 0]]), child, ak.Array([1])).tolist() == [[[2**31 - 1, -(2**31)]]]


@pytest.mark.parametrize("bad_parent", [-1, 2], ids=["negative", "too_large"])
def test_index_table_bad_parent_raises_naming_the_event(bad_parent):
    with pytest.raises(ValueError, match="event position 1"):
        index_table_to_lists(ak.Array([[0], [bad_parent]]), ak.Array([[1], [2]]), ak.Array([2, 2]))


# delta_r_match


def test_delta_r_nearest_wins_over_a_farther_one():
    index, delta_r = delta_r_match(
        ak.Array([[0.0]]), ak.Array([[0.0]]), ak.Array([[0.3, 0.1, 0.2]]), ak.Array([[0.0, 0.0, 0.0]]), 0.5,
    )
    assert index.tolist() == [[1]]
    assert delta_r[0, 0] == pytest.approx(0.1)


def test_delta_r_window_edge_excludes():
    index, delta_r = delta_r_match(ak.Array([[0.0]]), ak.Array([[0.0]]), ak.Array([[0.5]]), ak.Array([[0.0]]), 0.5)
    assert index.tolist() == [[-1]]
    assert math.isnan(delta_r[0, 0])


def test_delta_r_no_target_in_window_leaves_others_matched():
    index, delta_r = delta_r_match(
        ak.Array([[0.0, 3.0]]), ak.Array([[0.0, 0.0]]), ak.Array([[0.1]]), ak.Array([[0.0]]), 0.4,
    )
    assert index.tolist() == [[0, -1]]
    assert delta_r[0, 0] == pytest.approx(0.1)
    assert math.isnan(delta_r[0, 1])


def test_delta_r_phi_wrap_around():
    index, delta_r = delta_r_match(
        ak.Array([[0.0]]), ak.Array([[math.pi - 0.05]]), ak.Array([[0.0]]), ak.Array([[-math.pi + 0.05]]), 0.2,
    )
    assert index.tolist() == [[0]]
    assert delta_r[0, 0] == pytest.approx(0.1)


def test_delta_r_empty_source_and_empty_target_events():
    index, delta_r = delta_r_match(
        ak.Array([[], [0.0], [0.0]]),
        ak.Array([[], [0.0], [0.0]]),
        ak.Array([[0.0], [], [0.1]]),
        ak.Array([[0.0], [], [0.0]]),
        0.4,
    )
    assert index.tolist() == [[], [-1], [0]]
    assert math.isnan(delta_r[1, 0])
    assert delta_r[2, 0] == pytest.approx(0.1)


def test_delta_r_two_sources_may_share_a_target():
    index, _ = delta_r_match(
        ak.Array([[0.0, 0.1]]), ak.Array([[0.0, 0.0]]), ak.Array([[0.05, 3.0]]), ak.Array([[0.0, 0.0]]), 0.4,
    )
    assert index.tolist() == [[0, 0]]


def test_delta_r_nan_target_does_not_hide_a_valid_one():
    index, delta_r = delta_r_match(
        ak.Array([[0.0]]), ak.Array([[0.0]]), ak.Array([[math.nan, 0.1]]), ak.Array([[0.0, 0.0]]), 0.4,
    )
    assert index.tolist() == [[1]]
    assert delta_r[0, 0] == pytest.approx(0.1)


def test_delta_r_output_types():
    index, delta_r = delta_r_match(ak.Array([[0.0]]), ak.Array([[0.0]]), ak.Array([[0.1]]), ak.Array([[0.0]]), 0.4)
    assert str(index.type) == "1 * var * int32"
    assert str(delta_r.type) == "1 * var * float32"


# one_to_one_delta_r_match


def one_to_one_along_eta(reference_eta: list[float], other_eta: list[float], max_delta_r: float = 0.5) -> list[int]:
    """The result for one event with every object at phi = 0, so that delta R is the difference in eta."""
    result = one_to_one_delta_r_match(
        ak.Array([reference_eta]),
        ak.Array([[0.0] * len(reference_eta)]),
        ak.Array([other_eta]),
        ak.Array([[0.0] * len(other_eta)]),
        max_delta_r,
    )
    return result[0].tolist()


@pytest.mark.parametrize("other_eta, expected", [(0.24, [0]), (0.25, [-1])], ids=["inside", "at_the_edge"])
def test_one_to_one_window_is_strict(other_eta, expected):
    assert one_to_one_along_eta([0.0], [other_eta], max_delta_r=0.25) == expected


@pytest.mark.parametrize(
    "reference_phi, other_phi, expected",
    [(math.pi - 0.05, -math.pi + 0.05, [[0]]), (-math.pi + 0.05, math.pi - 0.05, [[0]]), (0.0, 1.0, [[-1]])],
    ids=["across_plus_pi", "across_minus_pi", "far_in_phi"],
)
def test_one_to_one_phi_difference_wraps_around(reference_phi, other_phi, expected):
    result = one_to_one_delta_r_match(
        ak.Array([[0.0]]), ak.Array([[reference_phi]]), ak.Array([[0.0]]), ak.Array([[other_phi]]), 0.2,
    )
    assert result.tolist() == expected


@pytest.mark.parametrize(
    "second_other_eta, expected", [(-0.2, [1, 0]), (-0.6, [1, -1])], ids=["next_in_window", "next_outside_window"],
)
def test_one_to_one_two_references_want_one_other(second_other_eta, expected):
    """Reference 1 is closer to other 0 (0.05 against 0.15), so reference 0 can only take the second other."""
    assert one_to_one_along_eta([0.0, 0.2], [0.15, second_other_eta]) == expected


def test_one_to_one_two_others_want_one_reference():
    assert one_to_one_along_eta([0.0], [0.2, 0.1]) == [-1, 0]


def test_one_to_one_chain_differs_from_nearest_neighbour():
    """Both others are nearest to reference 1. The closest pair takes it, which leaves reference 0 for other 0. Picking
    in the order of the others would instead give other 0 reference 1."""
    reference_eta, other_eta = [0.0, 0.3], [0.45, 0.2]
    phi = ak.Array([[0.0, 0.0]])
    nearest, _ = delta_r_match(ak.Array([other_eta]), phi, ak.Array([reference_eta]), phi, 0.5)
    assert nearest.tolist() == [[1, 1]]
    assert one_to_one_along_eta(reference_eta, other_eta) == [0, 1]


@pytest.mark.parametrize("shuffled", ["references", "others"])
def test_one_to_one_result_follows_a_permutation_of_the_inputs(shuffled):
    n_objects = 20
    rng = np.random.default_rng(7)
    # Dense enough that pairs compete.
    reference_eta, reference_phi, other_eta, other_phi = rng.uniform(-1.0, 1.0, (4, n_objects))
    unchanged, permutation = np.arange(n_objects), rng.permutation(n_objects)
    reference_order = permutation if shuffled == "references" else unchanged
    other_order = permutation if shuffled == "others" else unchanged

    def match(references: np.ndarray, others: np.ndarray) -> np.ndarray:
        return ak.to_numpy(
            one_to_one_delta_r_match(
                ak.Array([reference_eta[references].tolist()]),
                ak.Array([reference_phi[references].tolist()]),
                ak.Array([other_eta[others].tolist()]),
                ak.Array([other_phi[others].tolist()]),
                0.4,
            )[0]
        )

    original = match(unchanged, unchanged)
    assert 0 < (original == -1).sum() < n_objects

    reordered = match(reference_order, other_order)
    in_original_reference_positions = np.where(reordered >= 0, reference_order[reordered], -1)
    assert in_original_reference_positions.tolist() == original[other_order].tolist()


@pytest.mark.parametrize(
    "reference_eta, other_eta, expected",
    [([0.1, -0.1], [0.0], [0]), ([0.0], [0.1, -0.1], [0, -1]), ([0.1, -0.1], [0.0, 0.0], [0, 1])],
    ids=["references_tie_for_one_other", "others_tie_for_one_reference", "all_pairs_tie"],
)
def test_one_to_one_equal_delta_r_goes_to_the_lower_position(reference_eta, other_eta, expected):
    assert one_to_one_along_eta(reference_eta, other_eta) == expected


@pytest.mark.parametrize("nan_at", ["reference_eta", "reference_phi", "other_eta", "other_phi"])
def test_one_to_one_nan_coordinate_never_matches(nan_at):
    """Object 0 on each side would pair if not for the NaN; objects 1 are far away and still pair."""
    columns = {
        "reference_eta": [0.0, 3.0],
        "reference_phi": [0.0, 0.0],
        "other_eta": [0.1, 3.1],
        "other_phi": [0.0, 0.0],
    }
    columns[nan_at][0] = math.nan
    result = one_to_one_delta_r_match(*(ak.Array([column]) for column in columns.values()), 0.4)
    assert result.tolist() == [[-1, 1]]


def test_one_to_one_objects_are_used_once_per_event_only():
    single = ak.Array([[0.0], [0.0]])
    assert one_to_one_delta_r_match(single, single, single, single, 0.4).tolist() == [[0], [0]]


def test_one_to_one_empty_events_on_either_side():
    result = one_to_one_delta_r_match(
        ak.Array([[], [0.0], [0.0]]),
        ak.Array([[], [0.0], [0.0]]),
        ak.Array([[0.0], [], [0.1]]),
        ak.Array([[0.0], [], [0.0]]),
        0.4,
    )
    assert result.tolist() == [[-1], [], [0]]
    assert str(result.type) == "3 * var * int32"


@pytest.mark.parametrize(
    "reference, other, n_events",
    [
        (ak.Array([[], []]), ak.Array([[], []]), 2),
        (ak.Array([[0.0], [0.0]]), ak.Array([[], []]), 2),
        (ak.Array([[0.0]])[:0], ak.Array([[0.0]])[:0], 0),
    ],
    ids=["all_events_empty", "no_others", "no_events"],
)
def test_one_to_one_is_var_int32_when_everything_is_empty(reference, other, n_events):
    result = one_to_one_delta_r_match(reference, reference, other, other, 0.4)
    assert result.tolist() == [[] for _ in range(n_events)]
    assert str(result.type) == f"{n_events} * var * int32"


# match_by_pdg_id_and_values


def test_pdg_match_requires_the_same_pdg_id():
    result = match_by_pdg_id_and_values(
        ak.Array([[211]]), [ak.Array([[1.0]])], ak.Array([[-211, 211]]), [ak.Array([[1.0, 1.0]])], [0.1],
    )
    assert result.tolist() == [[1]]


@pytest.mark.parametrize(
    "target_values, expected",
    [
        ((1.05, 2.05), 0),
        ((1.05, 2.3), 0),  # the second value is judged by its own, wider tolerance
        ((1.2, 2.05), -1),  # outside the first tolerance only
        ((1.05, 2.8), -1),  # outside the second tolerance only
        ((1.2, 2.8), -1),
    ],
    ids=["both_within", "second_uses_its_own_tolerance", "first_outside", "second_outside", "both_outside"],
)
def test_pdg_match_applies_each_tolerance_at_its_position(target_values, expected):
    result = match_by_pdg_id_and_values(
        ak.Array([[13]]),
        [ak.Array([[1.0]]), ak.Array([[2.0]])],
        ak.Array([[13]]),
        [ak.Array([[target_values[0]]]), ak.Array([[target_values[1]]])],
        [0.1, 0.5],
    )
    assert result.tolist() == [[expected]]


def test_pdg_match_tolerance_zero_requires_equality():
    result = match_by_pdg_id_and_values(
        ak.Array([[13, 13]]), [ak.Array([[1.5, 2.5]])], ak.Array([[13]]), [ak.Array([[1.5]])], [0.0],
    )
    assert result.tolist() == [[0, -1]]


def test_pdg_match_is_one_to_one_in_source_order():
    result = match_by_pdg_id_and_values(
        ak.Array([[22, 22, 22]]),
        [ak.Array([[1.0, 1.0, 1.0]])],
        ak.Array([[22, 22]]),
        [ak.Array([[1.01, 1.02]])],
        [0.1],
    )
    assert result.tolist() == [[0, 1, -1]]


def test_pdg_match_no_candidate_gives_minus_one():
    result = match_by_pdg_id_and_values(
        ak.Array([[11]]), [ak.Array([[1.0]])], ak.Array([[13]]), [ak.Array([[1.0]])], [0.1],
    )
    assert result.tolist() == [[-1]]


def test_pdg_match_empty_events():
    result = match_by_pdg_id_and_values(
        ak.Array([[], [11], [11]]),
        [ak.Array([[], [1.0], [1.0]])],
        ak.Array([[11], [], [11]]),
        [ak.Array([[1.0], [], [1.0]])],
        [0.1],
    )
    assert result.tolist() == [[], [-1], [0]]
    assert str(result.type) == "3 * var * int32"


def test_pdg_match_rejects_a_tolerance_list_of_the_wrong_length():
    one_event = ak.Array([[1.0]])
    with pytest.raises(ValueError, match="zip"):
        match_by_pdg_id_and_values(ak.Array([[11]]), [one_event], ak.Array([[11]]), [one_event], [0.1, 0.2])


def test_pdg_match_claims_are_per_event():
    result = match_by_pdg_id_and_values(
        ak.Array([[22], [22]]), [ak.Array([[1.0], [1.0]])], ak.Array([[22], [22]]), [ak.Array([[1.0], [1.0]])], [0.1],
    )
    assert result.tolist() == [[0], [0]]
