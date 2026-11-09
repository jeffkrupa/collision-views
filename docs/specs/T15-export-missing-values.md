# T15: a missing value never stops the export

**Goal.** The lead's decision (`DECISIONS.md`, D27): an undefined value is written as zero and marked or counted; it does not stop the run.
This replaces the T12 rule that a NaN in a feature not declared nullable raises.

## Changes

`views/jets_export.yaml`:

- `atlas_physlite`, lists `flow_element_neutral` and `topo_cluster`: add `log_pt` and `log_energy` to `nullable`. Those members can have negative
  pT or energy (D26 item 2), so the logs are undefined. They get 0 and `_valid` False, as any nullable feature does. They keep their row in the list.
- `truth`, list `particle`: `max_members: 120`. The other limits stay as they are; members are pT-sorted, so truncation drops the softest, and
  `n_total` still records it.

`writers/h5.py`:

- A NaN or null in a feature **not** declared nullable no longer raises. It is written as 0 and counted. This covers jet, event and member features,
  `shifted` and `significances`.
- New root attribute `colviews.unexpected_missing`: a JSON object from `<side>/<list or jet or event>/<feature>` to the number of entries in that file,
  with sorted keys, and `{}` when there are none. Two runs stay byte-identical.
- `write_jet_export` keeps its signature and return value.
- The `export jets` command logs one line per seed with a non-empty count, naming the file and the features, so it is visible at the end of a run.

**These still raise**, because they are mistakes in the configuration or the input's structure, not missing data: a feature named in the YAML that does
not exist in the rows; a key appearing on two rows of a side; anything else that is not a NaN or null value.

Update `writers/h5.py`'s module docstring to state the new rule.

## Tests

Change the existing tests that assert a raise for a NaN or null value in `tests/test_writers_h5.py` (non-nullable member, jet and event features, shifted, a zero error in
a significance, a null record) so that they assert: value 0, the count in `colviews.unexpected_missing` under the right key, and no `_valid` dataset for that feature. Keep
the tests for a missing field and a duplicated key as they are.

Add: `{}` when nothing is missing; the attribute's keys are sorted, and two writes of data with missing values are byte-identical.

On the test seed: `colviews.unexpected_missing` is `{}`, the round trip still holds, and the truth padding is 120. The new `_valid` datasets exist for the four features above.

## Checks on real files (report the results; not in the suite)

Run `write_jet_export` on the 21 seeds with jet views under
`/pscratch/sd/j/jkrupa/collision-views/tmp/scale-probe/out/<card>/nersc/prod100k_v1_ttbar_13TeV/views/jets/<side>/seed<N>.parquet`. Treat that directory as read-only and write under
`/pscratch/sd/j/jkrupa/collision-views/tmp/T15/`.

Expected, from a scan with the code before this change: all 21 succeed; False entries (among present members) of `flow_element_neutral/log_pt_valid` 6, `topo_cluster/log_pt_valid` 1,
`topo_cluster/log_energy_valid` 1; `colviews.unexpected_missing` is `{}` in all 21. If any of these differs, say so; do not adjust the expectation.

Report also, for the three `qcd_dijet_13TeV_pthat1800to2400` seeds: how many truth jets exceed 120 particles, out of how many.

## Out of scope

Absent collections (T14). Skipping seeds that fail, and `validate` reporting these counts (T16).
