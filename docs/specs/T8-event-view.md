# T8: event-level view, `build events`, `validate`, `info`, cross-source facts, measurements

**Goal.** The last M1 task: event-level Parquet, the rest of the M1 CLI, every verified fact that needs more than one
source, and the throughput and size measurements for the lead's report.

## Files

- `src/colviews/views/__init__.py` (empty), `src/colviews/views/events.py`, `src/colviews/views/events.yaml`
- `src/colviews/validate.py`
- `src/colviews/cli.py`: add `build events`, `validate`, `info`
- `pyproject.toml`: package data for `views/*.yaml`
- `scripts/measure_m1.py`
- `tests/test_views_events.py`, `tests/test_validate.py`, `tests/test_cli_build_validate_info.py`, `tests/test_cross_source_facts.py`

## Event view

`views/events.yaml` names, per source, the object lists to copy, and which source and collection give the truth summary. No
experiment names in `events.py`.

```python
def build_event_view(
    sources: Mapping[str, ak.Array], object_lists: Mapping[str, Sequence[str]], truth_source: str, truth_collection: str,
) -> ak.Array:
    """One element per event; every input array holds the same events in the same order (joined through the manifest).

    Fields: seed, event_number; per reco source a record with the canonical `event` fields (no raw) and the named object
    lists (canonical fields only: no raw, no link columns); `truth` with n_particles, n_status_1, weight."""
```

`colviews build events <config> --out DIR` writes `<out>/<config>/views/events/seed<N>.parquet`, using only paired rows of the
manifest, ordered by `event_number`, with provenance metadata. Each source's columns stay independent, so a loader can shuffle
partners (M3).

Object lists: jets (AK4, and large-R where declared), electrons, muons, photons, taus, and the reconstructed vertices.

## `colviews validate <config> --out DIR`

Exit non-zero, naming the problem, unless: the manifest exists and every row is paired; every referenced file exists, is
readable and has the row count the manifest implies; every Parquet file has complete provenance metadata (`docs/DESIGN.md`:
`colviews.seed` only on per-seed files); and `rho`, `mu`,
`n_vertices` and the reco vertex coordinates are in plausible ranges. The ranges catch a unit error: |z| of a vertex below
300 mm, ρ below 100 GeV. NaN is a legal value and is skipped (`docs/DECISIONS.md`, D14): the ATLAS dummy vertex is NaN in
every event, and `reco_vertex_*` is NaN in an event without a primary vertex.

## `colviews info <file>`

Identify the source type (`.hepmc3.gz`; tree `CollectionTree`; tree `Events`), and print the number of events and, per
canonical collection, the mean objects per event. For PHYSLITE also the key-map size. Reads at most 100 events.

## Cross-source facts (`tests/test_cross_source_facts.py`)

From `docs/BRIEF.md`, with `docs/DECISIONS.md` for corrections:

- ATLAS truth status-1 generator particles (barcode < 200000) ≡ HepMC status-1, per event, by pdgId and momentum through
  `links.match_by_pdg_id_and_values`; counts equal in all events, every particle matched; 570 = 570 in event 1. The two carry
  float32 of the same value in different units, so use a tolerance: 1 ulp differences are expected, and the second-nearest
  particle is far away.
- CMS GenCands ⊂ HepMC status-1 by pdgId + pT + η: at least 94 % of GenCands matched. Report the fraction in both directions,
  and whether the unmatched HepMC particles are those with |η| > 5.
- Pile-up independent: `mu` of ATLAS and of CMS are different draws per event; report their correlation.
- ATLAS truth vertex z minus CMS truth vertex z, rms 46 mm; σz of 38 mm and 33 mm for the two.
- Round trip: the event view written and read back equals `build_event_view`'s output.

If a verified fact does not reproduce, follow the rule in `docs/specs/README.md`.

## `scripts/measure_m1.py`

Reproducible numbers for the report, printed as a markdown table and written as JSON. Run on the test seed. Say in the output
what machine and load it ran on.

**Throughput, events/s on one core** (`taskset` to one CPU, median of at least 3 runs, spread reported): read only and
read+write, per source, and the total for one seed across the three sources.

**Size per event in bytes**, per source and per collection, compressed (from the Parquet metadata) and uncompressed, for:

| Variant | Definition |
|---|---|
| full | everything as converted |
| PV-associated charged | ATLAS charged flow elements with `chsg_matched_to_pv`; CMS charged PF candidates with `puppi_weight > 0`; neutrals kept |
| PV-associated charged, suppressed neutrals | as above, and neutrals with `cssk_pt > 0` (ATLAS) or `puppi_weight > 0` (CMS) |
| no raw | the full variant without `raw` records |
| float16 | the full variant with float32 canonical fields as float16, as a what-if for the lead's decision |

The variants are for measurement only. Filtering does not renumber link columns; that does not change their stored width.
Do not add these as options of `convert`: they are the lead's decisions.

## Acceptance tests

- `build_event_view` on small synthetic arrays: fields, no `raw`, no link columns, order preserved, two sources stay aligned.
- `build events` on the test seed: 100 rows, provenance present, reruns byte-identical.
- `validate` passes on a good output and fails, naming the problem, for each of: an unpaired row, a missing file, missing
  provenance, a vertex z in cm-like wrong units.
- `info` on each of the three test files prints the right source and event count.
- The cross-source facts above.

## Out of scope

Particle-level and jet-level views, common truth (M2), loaders (M3), batch (M4).
