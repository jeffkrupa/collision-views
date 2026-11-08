# T2: link-resolution primitives

**Goal.** The experiment-independent functions that turn links into integer index columns with -1 for unresolved, as in
the "Links" section of `docs/DESIGN.md`. No experiment names, no file access.

## Files

- `src/colviews/links.py`
- `tests/test_links.py` (synthetic arrays only, no data files)

## Public interface

```python
def resolve_element_links(
    pers_key: ak.Array, pers_index: ak.Array, key_map: Mapping[int, str], targets: Mapping[str, str],
) -> tuple[ak.Array, ak.Array]:
    """(target_code, index), same jagged shape as the inputs.

    pers_key, pers_index: ATLAS ElementLink members. key_map: hash -> container name for this file.
    targets: raw container -> canonical collection; target_code is the container's position in `targets` (int8).
    index (int32) counts positions in that container within the same event.
    A link is unresolved, both outputs -1, when its key is 0, its key is not in key_map, its container is not in
    targets, or its index is the invalid value 0xFFFFFFFF."""

def first_link(values: ak.Array) -> ak.Array:
    """For var * var * int: the first entry of each inner list, -1 where the inner list is empty. Used for links
    stored as a vector of which only element [0] is meaningful (ATLAS flow element -> track or topo-cluster)."""

def index_table_to_lists(parent: ak.Array, child: ak.Array, n_parent: ak.Array) -> ak.Array:
    """Turn a flat per-event link table (CMS JetPFCands, GenJetCands) into var * var * int32.

    parent, child: var * int, one row per link; parent counts objects of the owning collection, child counts objects of
    the target collection, both within the same event. n_parent: number of owning objects per event.
    Result: per event, per owning object, the child indices in table order. Objects with no row get an empty list.
    Raises ValueError, naming the event position, when a parent index is negative or >= n_parent."""

def delta_r_match(
    source_eta: ak.Array, source_phi: ak.Array, target_eta: ak.Array, target_phi: ak.Array, max_delta_r: float,
) -> tuple[ak.Array, ak.Array]:
    """(index, delta_r) of the nearest target for each source object, within the same event.

    eta dimensionless, phi in rad, wrapped into [-pi, pi) when differencing. index is int32, -1 when no target lies
    within max_delta_r; delta_r is then NaN. Several sources may pick the same target."""

def match_by_pdg_id_and_values(
    source_pdg_id: ak.Array, source_values: Sequence[ak.Array],
    target_pdg_id: ak.Array, target_values: Sequence[ak.Array],
    tolerances: Sequence[float],
) -> ak.Array:
    """For each source object, the int32 index of a target with the same pdgId whose every value agrees within the
    absolute tolerance of that position; -1 when there is none. One-to-one: each target is claimed at most once, in
    source order. For a relative tolerance on a positive quantity, pass its logarithm."""
```

`delta_r_match` follows `nearest` in `multidetector-dataset/scripts/compare_truthmatch.py` (commit 5823182); note the source
in a comment if you copy from it.

## Performance

M4 runs 500k events. `resolve_element_links`, `first_link`, `index_table_to_lists` run on every event of every conversion:
write them without per-event Python loops. `delta_r_match` and `match_by_pdg_id_and_values` may loop per event if that is
the shorter clear version.

## Acceptance tests (synthetic)

- `resolve_element_links`: valid links in two containers give the right codes and indices; code order follows `targets`;
  each unresolved case (key 0, unknown key, container not in targets, index 0xFFFFFFFF) gives -1 in both outputs; works on
  both `var * record-members` and `var * var *` shapes; empty events and empty inner lists survive; output types are int8
  and int32.
- `first_link`: normal case, empty inner list gives -1, empty event.
- `index_table_to_lists`: shuffled rows keep table order within a parent; a parent with no rows gives an empty list; an
  event with no rows; negative and too-large parent raise `ValueError` naming the event.
- `delta_r_match`: nearest wins over a farther one; the window edge excludes; phi wrap-around across ±pi; empty source
  and empty target events; two sources may share a target.
- `match_by_pdg_id_and_values`: same pdgId required; each tolerance applied; one-to-one claim in source order; no
  candidate gives -1; empty events.

## Out of scope

Reading files, YAML, combining ΔR with charge and pT (the truth-matching module, M2).
