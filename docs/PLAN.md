# Plan

Requirement: `BRIEF.md`. Data model and module layout: `DESIGN.md`. Why things are the way they are: `DECISIONS.md`.
Task specs: `specs/`. Rules every implementer and reviewer follows: `specs/README.md`.

## Milestones

| | Content | Status |
|---|---|---|
| **M1** | Readers, key map, link resolver, pairing manifest, event-level Parquet on the test files; all tests green. Report: design note (`DESIGN_NOTE_M1.md`), events/s per core, size per event with and without pile-up candidates | **done 2026-11-08, reported; waiting for the lead's decisions** |
| M2 | Common truth module, jet-level paired table, particle-level tables, physics closure, optional METMaker step, truth-matching module | waiting for M1 report and the lead's decisions |
| M3 | Loaders (paired and unpaired), tensor export, docs with the 20-line example | not started |
| M4 | Batch submission, scale test on full `prod100k_v1` tt̄, size and runtime table | not started |

**Stop and report after M1.**

## M1 tasks

Waves run in order; tasks inside a wave run in parallel.

| ID | Wave | Task | Depends on | Status |
|---|---|---|---|---|
| T0 | 0 | Scaffold, pins, test-data fixture, YAML schema loader | – | merged (babb586) |
| T1 | 1 | ATLAS EventFormat key map | T0 | merged (bdc190c) |
| T2 | 1 | Link-resolution primitives | T0 | merged |
| T3 | 1 | Schema-driven ROOT reading (`uproot_common`) | T0 | merged |
| T4 | 1 | HepMC3 reader and schema | T0 | merged |
| T5 | 2 | CMS NanoAOD schema and reader, CMS facts | T2, T3 | merged |
| T6a | 2 | ATLAS PHYSLITE schema and reader without links, ATLAS facts | T3 | merged |
| T6b | 3 | ATLAS links, link facts | T1, T2, T6a | merged |
| T7 | 4 | Parquet writer, sample config, pairing manifest, `convert` / `pair` | T4, T5, T6b | merged |
| T8 | 5 | Event-level view, `build events` / `validate` / `info`, cross-source facts, measurement script | T7 | merged |

Status values: – (not specified), specified, implementing, in review, changes requested, merged (commit).

## Moved out of M1 on purpose

- Physics-closure table (needs the common truth jets): M2.
- PF candidate ↔ truth matching as a stored per-object column (the brief makes it its own module): M2. M1 builds and tests the ΔR and p4 primitives only.
- METMaker: needs AnalysisBase, so it is an optional derived step, planned for M2. Until then the ATLAS event table has no final reco MET.
- Batch submission: M4. It also owns reading `root://` inputs directly (with the EOS token), and removing leftover `.tmp`
  files from killed jobs, which pairing ignores but which use disk.
- Loader round-trip tests: M3. M1 tests the Parquet round trip at the awkward level.
