# Plan

Requirement: `BRIEF.md`. Data model and module layout: `DESIGN.md`. Why things are the way they are: `DECISIONS.md`.
Task specs: `specs/`. Rules every implementer and reviewer follows: `specs/README.md`.

## Milestones

| | Content | Status |
|---|---|---|
| **M1** | Readers, key map, link resolver, pairing manifest, event-level Parquet on the test files; all tests green. Report: design note (`DESIGN_NOTE_M1.md`), events/s per core, size per event with and without pile-up candidates | **done 2026-11-08, reported** |
| M2 | Jets first (`DECISIONS.md`, D16): common truth jets, jet-level paired table, its padded h5 export, physics closure. Then truth MET and hard-process record, particle-level tables, optional METMaker step, truth-matching module | jet level done 2026-11-08 and reported; that level over both productions done and reported (`RUN_prod100k_v1.md`, `RUN_prod_v2.md`); the rest waits for the lead |
| M3 | Loaders (paired and unpaired), tensor export beyond the jet h5 (D18), docs with the 20-line example | not started |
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

## M2 tasks, jets first

| ID | Wave | Task | Depends on | Status |
|---|---|---|---|---|
| T9 | 0 | Common truth jets from HepMC: anti-kt R = 0.4 with fastjet on visible status-1 particles, B/C flavour labels (ghost and ΔR < 0.3 cone) | – | merged (c2a900a) |
| T10 | 0 | Jet matching: `pair_id` through ΔR < 0.3 to the same truth jet, one-to-one | – | merged (8394af8) |
| T11 | 2 | Jet-level view and `build jets`, with the contents of D17 | T9, T10 | merged (cb10fe0) |
| T12 | 3 | Padded h5 export of the jet table, with masks and the paired flag | T11 | merged (0d8735f) |
| T13 | 3 | Physics-closure table from the brief, on the test seed | T11 | merged (d30ab62) |

## Jet level over the production (D26, D27)

The run happens at CERN on HTCondor, reading EOS in place (D29); T18 is done by a session on lxplus from `HANDOFF_LXPLUS.md`.

| ID | Wave | Task | Depends on | Status |
|---|---|---|---|---|
| T14 | 0 | Reader: a collection absent from a file reads as empty and is recorded | – | merged (a6f3f72) |
| T15 | 0 | Export: a missing value never stops it; negative-energy members flagged; truth list 120 | – | merged (8066d37) |
| T16 | 1 | A seed that fails is skipped and listed across the CLI; sample configs for the other six processes | T14, T15 | merged (cd8c1ad) |
| T17 | 2 | Batch submission on HTCondor at CERN, reading EOS in place | T16 | merged (07b6090) |
| T18 | 3 | Run on lxplus, validate, size and runtime table (handoff) | T17 | done 2026-11-12 at 812e239, reported (`RUN_prod100k_v1.md`) |
| T19 | 4 | Sample configs for `prod_v2`; `make_jobs.py --production` (D31) | T18 | merged (5e77d5c) |
| T20 | 5 | Run `prod_v2` on lxplus, validate, size and runtime table | T19 | done 2026-11-13 at 967efd2, reported (`RUN_prod_v2.md`) |
| T21 | 6 | CMS secondary vertices in the jet lists; every stored tagger in the jet record and export (D32) | T20 | merged (3d8cf9e) |
| T22 | 7 | Sample config for `prod10M` tt̄ (D33) | T21 | merged (1bf1d9b) |

## Moved out of M1 on purpose

- Physics-closure table (needs the common truth jets): M2.
- PF candidate ↔ truth matching as a stored per-object column (the brief makes it its own module): M2. M1 builds and tests the ΔR and p4 primitives only.
- METMaker: needs AnalysisBase, so it is an optional derived step, planned for M2. Until then the ATLAS event table has no final reco MET.
- Batch submission: M4. It also owns reading `root://` inputs directly (with the EOS token), and removing leftover `.tmp`
  files from killed jobs, which pairing ignores but which use disk.
- Loader round-trip tests: M3. M1 tests the Parquet round trip at the awkward level.
