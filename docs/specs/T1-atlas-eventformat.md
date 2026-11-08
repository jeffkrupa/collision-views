# T1: the ATLAS ElementLink key map

**Goal.** Read, per PHYSLITE file, the authoritative table from `m_persKey` hash to StoreGate container name. Everything
that resolves an ATLAS ElementLink depends on it.

## Files

- `src/colviews/sources/__init__.py` (empty)
- `src/colviews/sources/atlas_eventformat.py`
- `tests/test_atlas_eventformat.py`

## Public interface

```python
def read_key_map(path: str) -> dict[int, str]:
    """Hash (the m_persKey of an ElementLink) -> container name, for one PHYSLITE file.

    Read from MetaData/EventFormatStreamDAOD_PHYSLITE. Build it per file; never hard-code it."""
```

## Facts to use

From `docs/BRIEF.md`: uproot cannot stream the object, but its single basket parses directly. Layout: `vector<string>`
keys, `vector<string>` class names, `vector<string>` parent names, `vector<uint32>` hashes. Every vector, including the
first, has a 6-byte bytecount/version header (`docs/DECISIONS.md`, C1). Confirm the layout against the file before relying
on it.

Keep the byte parsing in small private helpers. Raise `ValueError` with the file path when the vectors differ in length or
the buffer is not consumed as expected: a wrong table would silently mis-resolve every link.

## Acceptance tests

- The table has 509 entries.
- It reproduces all seven hashes in the brief's table. The brief abbreviates two names; assert on the full container names
  (`GlobalChargedParticleFlowObjects`, `GlobalNeutralParticleFlowObjects`) and report if the table spells them differently.
- A corrupted buffer (synthetic bytes in the test, truncated or with mismatched vector lengths) raises `ValueError`.

## Out of scope

Resolving links (T2), reading any other branch.
