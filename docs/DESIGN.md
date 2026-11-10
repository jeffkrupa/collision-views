# Design: the contract between modules

Written before the code. Tasks may refine details; a change to anything here goes through the organiser.

## Layout

```
src/colviews/
  schema.py                  load and validate the YAML source schemas
  schemas/<source>.yaml      collections, fields, units, links, ignored branches, per source
  samples/<name>.yaml        where each source's file sits inside a seed directory
  sources/
    __init__.py              READERS: source name -> read_events function
    uproot_common.py         schema-driven ROOT -> awkward reading
    atlas_eventformat.py     the ElementLink hash -> container table of one PHYSLITE file
    atlas_physlite.py        read_events for PHYSLITE
    cms_nano.py              read_events for NanoAOD
    hepmc3.py                read_events for HepMC3
  links.py                   link resolution, no experiment knowledge
  pairing.py                 the manifest
  failures.py                running one seed of a stage, and the record of a seed left out
  truth.py                   common truth, computed once from HepMC
  views/common.py            helpers shared by the views
  views/events.py            event-level view
  views/jets.py, jets.yaml   paired-jet view: one row per jet per side, joined by pair_id
  views/jets_export.yaml     which jet-table features the h5 export carries, and each list's size
  writers/parquet.py         Parquet output and provenance metadata
  writers/h5.py              padded h5 export of the jet table
  cli.py                     colviews convert | pair | build truth | build jets | build events | export jets | validate [--view events|jets] | info
```

Experiment-specific names and units live only in `schemas/` and in the `sources/` module of that experiment.

`batch/htcondor/` (outside the package) runs the CLI on HTCondor at CERN (T17, D29): `env.sh`, `make_overlay.sh`, `make_jobs.py`, `submit.sh`,
`colviews.sub`, `launch.sh`, `job.sh`, `finish.sh`, `check_versions.py`, `check_submitted.py`. Its `README.md` is the operator's guide.

## What a reader emits

```python
def read_events(path: str, schema: SourceSchema, step_size: int) -> Iterator[ak.Array]: ...
```

Each yielded array has one element per event and these fields:

| Field | Type | Meaning |
|---|---|---|
| `event_number` | int64 | generator event number; with the seed, the pairing key |
| `entry` | int64 | entry of this event in the input file |
| `event` | record | event-level scalars, canonical units, plus `raw` |
| `<collection>` | var * record | one per canonical collection, canonical units, plus `raw` |

Readers do not know about seeds, samples or output paths; the conversion step adds those.

## Conventions

- **Units:** GeV, mm, rad. Conversion is declared per field in the YAML. Values in `raw` keep native units.
- **Kinematics:** `pt`, `eta`, `phi`, `mass`, `energy`, in the detector frame as stored by the experiment.
- **Floats:** float32 (D8). **Indices:** int32. **Target codes:** int8.
- **Names:** the experiments' vocabulary in snake_case: `flow_element_charged`, `topo_cluster`, `pf_candidate`, `puppi_weight`, `matched_to_pv`.
- **Raw:** every numeric branch of a declared collection without a canonical name goes to the nested record `raw`, under its experiment name (D6).
- **Missing values:** a canonical float with no value is NaN. Where an experiment stores a code for "no value" (CMS uses -1 for a PF candidate without track details), the reader turns it into NaN (D14). Integer fields keep their codes.

## Event-record names common to the reco sources

So that views need no experiment knowledge, ATLAS and CMS use the same canonical names for these `event` fields:

| Field | ATLAS | CMS |
|---|---|---|
| `reco_vertex_x/y/z` [mm] | `PrimaryVertices` with `vertexType == 1` | `PV_x/y/z` |
| `truth_vertex_x/y/z` [mm] | truth hard-scatter vertex | `GenVtx_x/y/z` |
| `n_vertices` | `PrimaryVertices` with `vertexType` 1 or 3 | `PV_npvs` |
| `rho` [GeV] | `Kt4EMPFlowEventShape` Density | `fixedGridRhoFastjetAll` |
| `mu` | `actualInteractionsPerCrossing` | `Pileup_nTrueInt` |
| `met_<variant>_pt`, `met_<variant>_phi` | available terms | every MET variant |

## Links

A link becomes integer columns on the collection that owns it, with -1 for unresolved.

| Case | Columns |
|---|---|
| one target, one link per object | `<name>_index`: int32 |
| one target, several links per object | `<name>_index`: var * int32 |
| several targets | as above, plus `<name>_target`: int8 of the same shape, the position of the target in the schema's `targets` list; -1 when unresolved |

An index always counts positions in the target collection of the same event.

## YAML schema

```yaml
source: cms_nano
tree: Events
event_number: event            # raw branch holding the generator event number
units: {energy: GeV, length: cm}
event:
  fields:
    rho_all: {branch: fixedGridRhoFastjetAll, unit: energy}
collections:
  jet:
    container: Jet
    fields:
      pt: {branch: pt, unit: energy}
      eta: {branch: eta, unit: none}
    links:
      constituent: {kind: index_table, table: JetPFCands, parent: jetIdx, child: pFCandsIdx, targets: {PFCands: pf_candidate}}
ignore:
  - {pattern: "HLT_*", reason: "trigger decisions, not used by any view"}
```

`unit` is required on every field: `energy`, `length`, `inverse_energy`, or `none` for dimensionless and angular fields (D12).
`type` is optional and defaults to `float32`. A field of any other numeric type declares it, because a file without the collection cannot show it (T14).

ATLAS adds the link kinds `element_link`, `element_link_list`, `element_link_first`, and `shallow_copies` under a collection (D5):

```yaml
shallow_copies:
  chsg:
    container: CHSGChargedParticleFlowObjects
    fields:
      pt: {branch: pt, unit: energy}
```

A shallow-copy field becomes the column `<prefix>_<field>` on the collection, here `chsg_pt`.

## Output layout

```
<out>/<sample>/manifest.parquet
<out>/<sample>/pairing_report.json
<out>/<sample>/<source>/seed<N>.parquet
<out>/<sample>/truth/seed<N>.parquet
<out>/<sample>/views/events/seed<N>.parquet
<out>/<sample>/views/jets/<side>/seed<N>.parquet       side: truth or a reco source name
<out>/<sample>/export/jets/seed<N>.h5                  padded arrays; the first n_paired rows of every side are the triplets
<out>/<sample>/failed/<stage>/seed<N>.txt              a seed left out; stage: convert, build_truth, build_events, build_jets, export_jets
<out>/_batch/submission-<ClusterId>.txt               one HTCondor submission: colviews commit, command, job list (T17)
```

Every Parquet file carries in its key-value metadata: `colviews.production` (e.g. `prod100k_v1`),
`colviews.generation_commit` and `colviews.generation_uncommitted` (from the seed's `PROVENANCE` file), `colviews.sample`,
`colviews.version`. Per-seed files also carry `colviews.seed` and `colviews.input_file`. The manifest spans seeds, so its
commit is the sorted unique list, comma-joined, and its `uncommitted` names the affected seeds.
A source file also carries `colviews.absent_collections`: the canonical collections its input does not store at all,
sorted and comma-joined, empty when there are none. An event-view file, a jet-view file and an h5 export carry the union
over the sources of their seed, as `<source>:<collection>`. An empty list with its collection named in this key means
"not stored in this file".
`raw` is omitted for an absent collection, so two seeds differ in schema when one stores the collection and the other does not.
Reading such seeds together needs a permissive concatenation: `pa.concat_tables` with `promote_options="permissive"`, a pyarrow dataset, or
`ak.concatenate` work; `pa.concat_tables` with its default and `ak.from_parquet` on a list of files do not. The canonical fields always agree.
Outputs contain no timestamps, so reruns are byte-identical.

A record's first line is `<ExceptionType>: <message>`, and the traceback follows. It is removed when that stage completes for that seed. Rerunning a stage retries its failed seeds.

| Command | 0 | 3 | 1 |
|---|---|---|---|
| the five stages | no seed failed | finished, some seeds left out | nothing to do, or every seed attempted failed |
| `pair` | every key paired, or only seeds with no rows at all were left out | every missing key belongs to a seed with a `convert` record | nothing paired, a duplicated key, or a missing key with no record |
| `validate` | no problem and no record | no problem, but a seed has a record | any problem |
| `job.sh` (batch) | every stage 0 | worst stage 3 | a stage other than `pair` ended the chain, or `pair` found a key it cannot pair; plus 100 when delivery failed |
| `finish.sh` (batch) | as `validate` | as `validate` | as `validate`, or a submitted seed left neither a manifest row nor a `convert` record, or no submission lists the sample |

A batch job works in its scratch on one chunk of seeds and delivers only per-seed files and records, each through a temporary name and a rename. It replaces the `<out>` records of its seeds only for the stages it ran. The sample's `manifest.parquet` and `pairing_report.json` come from `finish.sh`.
Each job runs the code of the commit it was submitted at: `submit.sh` ships `code-<commit>.tar.gz`, `launch.sh` runs that tarball's `job.sh`, and the job logs the commit. The outputs themselves record only `colviews.version`.

`validate --view events` (the default) checks the event views. `--view jets` checks that every seed with paired rows has its jet-view file for each side and its h5 file, and totals `colviews.unexpected_missing` and `colviews.absent_collections`. A record excuses the missing outputs of its seed and nothing else. `colviews.absent_collections` is required on source and view files, not on `truth/` or the manifest.
