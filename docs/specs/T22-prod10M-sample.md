# T22: sample config for `prod10M` tt̄

**Goal.** The lead's decision (2026-11-17, `DECISIONS.md`, D33): run the jet level over the third production, `prod10M`, as `prod_v2` was run (T19,
T20). It is under `/eos/project/o/open-collider-sim/run2/prod10M/<card>/seed<N>/`, tt̄ only so far, with the same layout inside a seed directory
(`PROVENANCE`, `gen/events.hepmc3.gz`, `atlas/DAOD_PHYSLITE.out.pool.root`, `atlas/pfo_weight.root`, `cms/step6_nano.root`) and seeds from
`seed2000001`.

Base: `main` at the commit that adds this spec.

## Sample config

Add `src/colviews/samples/prod10M_ttbar_13TeV.yaml`: `prod_v2_ttbar_13TeV.yaml` with `name: prod10M_ttbar_13TeV` and `production: prod10M`;
`sample`, `seed_directory`, `provenance_file` and `sources` unchanged. No other card, and nothing else in `src/` changes.

`make_jobs.py --production prod10M` then selects it as it is (T19). Update `batch/htcondor/README.md` where it names the productions, in one phrase.

## Acceptance tests

1. `tests/test_samples.py`: the config loads, has `production == "prod10M"`, and equals `prod_v2_ttbar_13TeV` with only `name` and `production`
   replaced.
2. `tests/test_batch_htcondor.py`: on the existing `input_root` fixture, `--production prod10M` gives exactly the `prod_v2_ttbar_13TeV` lines of
   `--production prod_v2`, with the sample name replaced, and no other sample; the error test for an unknown production also names `prod10M`.
3. The full suite passes on lxplus (`specs/README.md`), with the count above today's 1,035 by the new tests only.

## Out of scope

Other `prod10M` cards (added when they exist), the batch delivery, the job flavour and chunk size, `finish.sh`, and any change to `job.sh`,
`submit.sh`, `check_submitted.py` or `colviews.sub`.
