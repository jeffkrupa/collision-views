# T4: HepMC3 reader

**Goal.** Stream `events.hepmc3.gz` with `pyhepmc` into the event array of `docs/DESIGN.md`.

## Files

- `src/colviews/sources/__init__.py` (empty)
- `src/colviews/schemas/hepmc3.yaml`
- `src/colviews/sources/hepmc3.py`
- `tests/test_source_hepmc3.py`

## Public interface

```python
def read_events(path: str, schema: SourceSchema, step_size: int) -> Iterator[ak.Array]:
    """Yield chunks of at most step_size events, in file order, with the fields of docs/DESIGN.md.

    Momenta and masses in GeV, vertex positions in mm. production_vertex_index and end_vertex_index count positions in
    this event's `vertex` collection; -1 when the particle has none."""
```

## Schema

`tree` and `event_number` are null; units are `{energy: GeV, length: mm}`. Field `branch` values name the `pyhepmc`
attribute. Collections:

| Collection | Canonical fields |
|---|---|
| `particle` | `pdg_id` (int32), `status` (int32), `px`, `py`, `pz`, `energy`, `mass`, `pt`, `eta`, `phi`, `production_vertex_index`, `end_vertex_index` |
| `vertex` | `x`, `y`, `z`, `t` |
| `event` | `weight` (the first event weight) |

`pt`, `eta`, `phi` are derived in the reader. Beam particles have pT 0, so `eta` is ±inf; keep it.

Canonical floats are float32 (`docs/DESIGN.md`). `event.raw` holds the other numeric attributes present in the file, under
their HepMC names. List any attribute you cannot store in the schema's `ignore` with a reason.

## Behaviour

- Use the `pyhepmc` numpy view of an event rather than per-particle Python attribute access; this reader sits in the
  throughput budget. Say in your report what you measured in events per second.
- HepMC ids are not indices: particle ids are 1-based and vertex ids are negative. Convert them, and check by test that the
  conversion gives the right vertex.
- Raise `ValueError` if the file's momentum or length unit differs from the schema.
- Works on `.gz` (through `pyhepmc.open`).

## Acceptance tests (on the test file)

Verified facts assigned to this task, from `docs/BRIEF.md`:

- 100 events, `event_number` is exactly the set 1…100, unique.
- Units are GeV and mm.
- HepMC vertices are at the origin. Decide what this means after looking at the data (all vertices, or only the
  hard-scatter one) and report what you find. If they are not, follow the "verified facts" rule in `docs/specs/README.md`.
- Mean particles per event ≈ 1700, mean status-1 per event ≈ 570, and event 1 has exactly 570 status-1 particles.

Reader behaviour:

- Chunks concatenate to the same arrays as one big step; `entry` counts file position.
- For a sample of particles, `production_vertex_index` and `end_vertex_index` reproduce what direct per-particle `pyhepmc`
  access gives, and `particle` order matches the file's id order.
- `pt`, `eta`, `phi` agree with `px`, `py`, `pz`; `energy² − p² ≈ mass²` within float32 precision for non-beam particles.

## Out of scope

Truth jets, flavour labels, truth MET, hard-process record (M2); the `READERS` table (T7).
