# T3: schema-driven ROOT reading

**Goal.** The part shared by the ATLAS and CMS readers: given a `SourceSchema`, stream a ROOT tree in chunks and build the
event array of `docs/DESIGN.md` (canonical fields, unit conversion, the `raw` record). Links and shallow copies are added
afterwards by each experiment's reader.

## Files

- `src/colviews/sources/__init__.py` (empty)
- `src/colviews/sources/uproot_common.py`
- `tests/test_uproot_common.py`

## Public interface

```python
MemberLookup = Callable[[Sequence[str], str | None], dict[str, str]]
"""Given every branch name in the tree and a raw container name (None for the event record), return
{member name as used in the YAML: full branch name}. Each experiment supplies its own (ATLAS <C>Aux.<v>, CMS <C>_<v>)."""

def is_numeric_branch(branch: uproot.TBranch) -> bool:
    """True for numbers and nested vectors or arrays of numbers (including bool); False for ElementLinks and other objects."""

def iterate_tree(
    path: str, schema: SourceSchema, step_size: int, members: MemberLookup, extra_branches: Sequence[str] = (),
) -> Iterator[tuple[ak.Array, dict[str, ak.Array]]]:
    """Stream the tree in chunks of step_size entries.

    Yields (events, extra). events has the fields of the DESIGN table: event_number (int64), entry (int64, position in the
    file), event, one var * record per schema collection. Canonical fields are scaled to GeV/mm by their unit, and
    floating-point ones cast to float32. Each record holds a nested `raw` record with every numeric member that has no
    canonical field, in native units, and omits `raw` when there are none. Members matching an ignore rule are not read.
    extra maps each name in extra_branches to its column for the same entries, as read from the file (no scaling)."""

def uncovered_branches(
    path: str, schema: SourceSchema, members: MemberLookup, handled: Collection[str] = (),
) -> list[str]:
    """Top-level or leaf branches of the tree that nothing accounts for: not in `handled`, not a numeric member of a
    declared collection or of the event record, and not matched by an ignore rule. A non-numeric member (an ElementLink,
    say) cannot go to `raw`, so it counts as uncovered until a reader handles it or a rule ignores it. A reader's test
    asserts this is empty, so that a new production with a new collection fails loudly (docs/DECISIONS.md, D6)."""
```

## Behaviour

- Raise `ValueError` naming the branch when a field's branch is missing, or when a member's per-event length disagrees with
  the rest of its collection. Never drop such a branch silently: the schema must list it under `ignore` with a reason.
- Read only needed branches, in one `tree.iterate` call per file.
- `event_number` comes from `schema.event_number`; it may be a member of the event record and then also appears wherever
  the schema or `raw` puts it.

## Acceptance tests

Use a small tree written in the test with `uproot.recreate` (CMS-style names, counter branch `nJet`, MeV and mm in the
schema) and a small schema string via `parse_schema`, with a `members` lookup defined in the test.

- Fields are scaled and cast to float32; `raw` keeps native units and types; `event_number` and `entry` are correct across
  chunk boundaries with step_size smaller than the file.
- Chunks concatenate to the same result as one big step.
- A member with a mismatched length raises `ValueError` naming it; a missing field branch raises `ValueError` naming it.
- An `ignore` rule excludes a member from `raw` and from `uncovered_branches`.
- `uncovered_branches` lists a branch that belongs to nothing, and does not list one given in `handled`.
- `extra_branches` come back aligned with the events and unscaled.
- `is_numeric_branch` on the real files: true for `PFCands_pt`, `nPFCands`, `HLT_IsoMu24` in the NanoAOD and for
  `AnalysisJetsAuxDyn.constituentWeights` in the PHYSLITE; false for `AnalysisJetsAuxDyn.constituentLinks`.

## Out of scope

The experiment `MemberLookup`s and YAML files (T5, T6), links, shallow copies.
