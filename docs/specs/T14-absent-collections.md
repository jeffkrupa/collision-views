# T14: a collection absent from a file reads as empty

**Goal.** A file that lacks a whole collection is valid input. Today the reader raises and the seed is lost. See `DECISIONS.md`, D26
item 1, D27 and Q6.

Two cases exist in `prod100k_v1`:

- PHYSLITE writes no members for a container with no object in any event of the file. 128 of the 4,000 NERSC files, all Z:
  `AnalysisLargeRJets` in 105, `AnalysisMuons` in 26. Each of those files has its 100 events, and `member_branches` finds nothing for
  the container (checked on all 128; only `<C>Aux.` and the interface branch `<C>` remain).
- The S3DF block's NanoAOD (commit `e7b355d`) has no `Track_*` or `PFCluster{ECAL,HCAL,HF,HO}_*` and no `nTrack` or `nPFCluster*`.

## Rule

In `iterate_tree` (`sources/uproot_common.py`), a collection is **absent** when the member lookup finds nothing at all for its
container. An absent collection does not raise.

A collection with at least one member present and a declared field missing **still raises** as today: that is a format change, not an
empty collection. The event record, the event-number branch and `extra_branches` are never absent. Nothing else becomes optional.

Other code that needs an absent collection's branches (link resolution, shallow copies, per-source post-processing in the readers) must
also cope. Check `atlas_physlite.py` and `cms_nano.py`; an object linking into an absent target stays unresolved (-1).

## Output

- `event[<collection>]` is an empty list in every event, for every chunk.
- Canonical fields and link columns are present, with the same names and numeric types as in a file that has the collection, so that the
  per-seed files of a sample share one schema for them. `raw` is omitted; canonical code must not need it.
- A reader cannot learn a non-float type from a file without the branch. If you need to declare one, add the smallest thing that works
  to the YAML schema (for example an optional `type` on the non-float fields) and test on the test seed that every declaration equals what
  the file holds. Tell me which way you chose.
- Readers stay unaware of seeds and output paths. How the absent names reach the writer is your choice; keep `read_events`'s yielded
  arrays as in `DESIGN.md`.

## Provenance

New key-value metadata `colviews.absent_collections`, so an empty list can always be told from "nothing was stored":

- On a source Parquet file: the absent canonical collection names, sorted, comma-joined; the empty string when none. HepMC always has the
  empty string.
- On a jet-view file and on the h5 export: the union over the sources of that seed, as sorted comma-joined `<source>:<collection>`
  (e.g. `cms_nano:track,cms_nano:pf_cluster_ecal`); the empty string when none. The h5 writer already copies metadata to root attributes.

Add the key to `docs/DESIGN.md`, in the paragraph on key-value metadata (this is the one edit you make to a planning document), and say
there that an empty list with the collection named in this key means "not stored in this file".

`build jets` on an absent collection gives every jet an empty member list for it. `build events` counts 0 objects.

## Acceptance tests

Synthetic (write small ROOT files with uproot, as the existing tests do):

- A whole collection absent: an empty list in every event, across chunks, with the expected fields and types. Names correct in the metadata.
- A collection with one declared field missing and another present raises naming the field, as before.
- An absent target of a link leaves the link unresolved.

On the test seed:

- For all three sources, no collection is absent and the metadata is the empty string. This is what catches a typo in a schema, so make
  it explicit.

## Checks on real files (report the results; not in the suite, which uses only `COLVIEWS_TESTDATA`)

Inputs. Read-only; write only under `/pscratch/sd/j/jkrupa/collision-views/tmp/T14/`:

- Probe seeds, in `<card>/seed<N>/` under `/pscratch/sd/j/jkrupa/collision-views/tmp/scale-probe/input/`. Run the CLI with the sample name
  `prod100k_v1_ttbar_13TeV` and `--input-base` at the card directory; the name is only a label here.
- `zmumu_13TeV` seed 1020400 (no large-R jets); `ttbar_13TeV` seed 1000100 (S3DF, no CMS `Track` or `PFCluster`).
- `read_events` directly on `/pscratch/sd/j/jkrupa/multidet/nersc_smoke_cmp/prod/zee_13TeV/seed1010128/atlas/DAOD_PHYSLITE.out.pool.root` (no
  muons) and on `.../zee_13TeV/seed1010253/...` (neither).

Run `convert`, `pair`, `build truth`, `build jets` and `build events` on the two CLI seeds and report: return codes; `colviews.absent_collections` in the
outputs; that the per-seed Parquet schemas of canonical fields equal those of a seed that has the collection (`ttbar_13TeV` seed 1000600 for CMS).
`export jets` can still stop on the negative-energy values until T15 is merged; report what it does.

## Out of scope

The export's treatment of missing values (T15). Skipping seeds that fail (T16).
