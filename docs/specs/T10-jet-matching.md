# T10: one-to-one jet matching

**Goal.** The function that assigns `pair_id`: pair each reco jet with at most one truth jet, closest pair first
(`docs/DECISIONS.md`, D20). It has no experiment knowledge and no file access.

## Files

- `src/colviews/links.py`: add the function below, next to `delta_r_match`
- `tests/test_links.py`: synthetic tests
- `tests/test_links_jet_matching.py`: the test-seed check

## Public interface

```python
def one_to_one_delta_r_match(
    reference_eta: ak.Array, reference_phi: ak.Array, other_eta: ak.Array, other_phi: ak.Array, max_delta_r: float,
) -> ak.Array:
    """For each `other` object, the int32 position of the `reference` object it is paired with, -1 when it has none.

    eta dimensionless, phi in rad, within the same event. Candidate pairs have delta R strictly below max_delta_r and are
    taken in increasing delta R, each reference and each other object used at most once. Equal delta R is resolved by
    reference position, then other position. A NaN coordinate never matches."""
```

Reuse the ΔR arithmetic of `delta_r_match` rather than writing a second copy, by a private helper if that is the shorter
clear version. A per-event loop is fine.

## Acceptance tests

Synthetic:

- A pair within the window matches; at exactly `max_delta_r` it does not.
- phi wrap-around across ±pi.
- Two references want one other: the closer gets it, and the loser takes its next candidate if that lies in the window.
- Two others want one reference: the closer gets it, and the other is -1.
- A chain where nearest-neighbour matching and closest-pair-first differ.
- The result does not depend on input order: permuting references or others permutes the result accordingly.
- Equal ΔR follows the stated order.
- NaN in either coordinate never matches.
- Empty events on either side; the output type is `var * int32`, including when everything is empty.

On the test seed, using ATLAS `truth_jet` above 20 GeV as references against ATLAS `jet`, and against CMS `jet` after joining the
two files on `event_number`:

- no reference position appears twice in an event;
- every pair lies within ΔR < 0.3;
- the number of pairs, pinned to what you measure. For scale, a nearest-match count on these events found 556 of 558 truth jets
  with an ATLAS jet and 542 with a CMS jet.

## Out of scope

Choosing which jets to keep, writing `pair_id` anywhere (T11).
