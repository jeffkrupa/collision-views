# T16: a seed that fails is left out and listed

**Goal.** The lead's decision (`DECISIONS.md`, D27): a seed that cannot be processed is left out and listed, and the others carry on. Today `convert`, `build truth`, `build events`,
`build jets` and `export jets` stop the whole sample at the first bad seed (D26 item 3). Also: sample configs for the other six processes.

Base: `main` with T14 and T15 merged.

## The record

New module `colviews/failures.py`, used by `cli.py` and `validate.py`.

- A failed seed leaves one file per stage: `<out>/<sample>/failed/<stage>/seed<N>.txt`, with `<stage>` one of `convert`, `build_truth`, `build_events`, `build_jets`, `export_jets`. One file per seed,
  not one shared list, because the batch step will run seeds of a sample concurrently.
- Its first line is `<ExceptionType>: <message>` on one line. The traceback follows. Written through `atomic_output`.
- The file is written **outside** the `try`, so that an output disk that is full stops the run rather than listing every seed.
- When a stage completes for a seed, including by finding that its outputs already exist, that seed's record for that stage is removed. Rerunning after a fix leaves no stale entry.

## Which errors are caught

Around one seed's work in each of the five stages, one shared helper rather than five `try` blocks: `except Exception`. Outputs are written atomically already, so a failed seed leaves no partial file; files
of other sources of that seed that were finished stay, as they do today, and `convert` resumes from them.

**These still stop the run** (D27, configuration mistakes):

- Everything the configuration alone can show raises before the first seed: load every source's schema and the view or export config before the loop. Move `_check_nullable_names` from `write_jet_export`
  into `load_jet_export_config`, which is where the T15 review suggested.
- A feature, list or `event` block named in `jets_export.yaml` that is not in the rows (`writers/h5.py`, the `no field` error) can only be seen with data. Raise it as a new `MissingFeatureError(ValueError)`, defined in `writers/h5.py`, and let it through the
  helper uncaught. Existing tests of that error stay valid.

Everything else that a seed raises is that seed's failure, including a duplicated key on a side, a partly present collection, a missing input file and a missing `PROVENANCE`.

Known limit, accepted: an ATLAS file with no `track` or `topo_cluster` at all would reach `MissingFeatureError`, because the export reads their `raw` fields. None exists in the 4,000 NERSC files scanned.

The checks that stop one stage for the whole sample become per-seed failures, keeping their "run `colviews ...` first" text as the failure's message: a seed with no truth file in `build jets`, a seed with a side missing in `export jets`.
The checks for "nothing to do at all" stay as they are (no seed directory, no manifest, no converted HepMC, no jet view).

## Exit status and log

The same for all five stages:

| Status | Meaning |
|---|---|
| 0 | no seed failed |
| 3 | finished; at least one seed failed and at least one did not. Named constant, `EXIT_SEEDS_FAILED` |
| 1 | nothing to do, as today, or every seed attempted in this run failed |

A seed found complete counts as not failed. Each failure logs one line when it happens: `seed <N>: <stage> failed, left out: <first line of the record>`. Each stage ends, when any seed failed, with one line giving the count of seeds failed
out of those attempted and the seeds (at most `_MAX_KEYS_SHOWN`), after every `wrote` line. T15's `unexpected_missing` lines still come after the last seed, for every seed that was written.

## `pair`

The manifest and `pairing_report.json` stay as they are. Only the exit status changes, reading `failed/convert/`:

- 1 if no event is paired, if any key is duplicated, or if a key is missing from a source and its seed has no `convert` record: that is an inconsistency nobody has explained.
- 3 if keys are missing and every one of them belongs to a seed with a `convert` record.
- 0 otherwise.

Log how many seeds were left out for that reason.

## `validate`

- New option `--view {events,jets}`, default `events`, which is today's behaviour. The jet-level run does not build event views (D26), so it validates with `jets`.
- With `jets`, for each seed with paired rows: `views/jets/<side>/seed<N>.parquet` exists and is readable for every side of the export config, and `export/jets/seed<N>.h5` exists and opens.
- Unpaired rows of a seed with a `convert` record are not a problem. Other unpaired rows still are.
- A missing output of a seed with a record for a stage that produces it is not a problem but a counted failure. Those stages are `build_events` for `events`, and `build_truth`, `build_jets`, `export_jets` for `jets`.
- `colviews.absent_collections` becomes a required provenance key, which may be empty, on source files and view files. Not on `truth/`, which only comes from HepMC.
- Always log, whether or not there are problems: the number of seeds with paired rows, and the failed seeds per stage. With `jets`, also the totals over the h5 files of `colviews.unexpected_missing` per feature and the number of seeds per
  `<source>:<collection>` in `colviews.absent_collections`.
- Exit 1 if there is any problem, 3 if none but a seed failed, 0 otherwise.

Range and physics checks of the jet view are out of scope.

## Sample configs

Add `samples/prod100k_v1_<card>.yaml` for `zee_13TeV`, `zmumu_13TeV`, `qcd_dijet_13TeV_pthat80to120`, `qcd_dijet_13TeV_pthat170to300`, `qcd_dijet_13TeV_pthat470to600` and `qcd_dijet_13TeV_pthat1800to2400`. They are the tt̄ file with `name` and `sample` changed.
Test that all seven load, and have the same `production`, `seed_directory`, `provenance_file` and `sources`.

## Acceptance tests

Use the test seed and small synthetic cases (a seed directory with no `PROVENANCE`, a truncated HepMC file, a removed output). Each of these needs two seeds, so that the good one is seen to carry on, with the bad seed **first** in the order:

- For each of the five stages: the good seed's output exists and is byte-identical to a run without the bad seed, the record exists with the expected first line, the status is 3, and the log has the line for the seed and the summary line.
- A single bad seed: status 1, the record exists, no output. Change `test_a_seed_without_a_directory_raises` and `test_truncated_hepmc_input_fails_and_leaves_no_output_for_a_rerun_to_skip` to this, and the two "says which command to run" tests.
- A rerun after the input is repaired removes the record, status 0. A rerun of a seed whose outputs exist removes the record too.
- A failed `atomic_output` while writing the record raises out of the command.
- `MissingFeatureError` stops `export jets` with no record. A bad `nullable` raises from `load_jet_export_config`, with no seed touched. Both `convert` with an unknown schema and the view stages raise before the first seed.
- `pair`: each of the three statuses, including a key missing from a seed with no record.
- `validate`: both views on the test seed report valid; a seed left out with a record for each stage gives status 3 and is in the counts; the same output with the record deleted gives status 1 and names the file; a missing `colviews.absent_collections` is a problem; an empty one is not;
  an unpaired row with and without a record.

## Checks on real files (report the results; not in the suite)

Build `/pscratch/sd/j/jkrupa/collision-views/tmp/T16/input/` from symlinks to the probe seeds under `/pscratch/sd/j/jkrupa/collision-views/tmp/scale-probe/input/`, treated as read-only; write only under `tmp/T16/`. Under `ttbar_13TeV`: seed 1000600, seed 1000100 (S3DF, no CMS tracks or clusters), one copy of a seed
with `cms/step6_nano.root` left out, and one with `PROVENANCE` left out. Under `zmumu_13TeV`: seed 1020400, with the new config.

Run `convert`, `pair`, `build truth`, `build jets`, `export jets` and `validate --view jets`, and report for each: the exit status, the records and their first lines, and for `validate` all it logs. Confirm that the good seeds' h5 files are byte-identical to those from a run without the bad seeds.
If any status differs from what this spec says, say so and do not adjust it.

## Out of scope

Staging and batch submission, and `--seeds` on the other stages (T17). I will update `docs/DESIGN.md` at integration; do not edit `docs/`.
