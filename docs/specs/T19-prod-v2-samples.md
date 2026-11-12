# T19: sample configs for `prod_v2`, and the job list of a chosen production

**Goal.** The lead's decision (2026-11-12, `DECISIONS.md`, D31): run the jet level over the second production, `prod_v2`, as it was run over
`prod100k_v1` (T18, `RUN_prod100k_v1.md`). `prod_v2` is under `/eos/project/o/open-collider-sim/run2/prod_v2/<card>/seed<N>/`, with the same seven
cards, 5,000 seeds of 100 events, the same layout inside a seed directory, and seed numbers that continue those of `prod100k_v1`.

Today only `samples/prod100k_v1_*.yaml` exist and `batch/htcondor/make_jobs.py` hard-codes `PRODUCTION = "prod100k_v1"`. Running `prod_v2` through
them would label every output `colviews.production = prod100k_v1` and deliver into the existing `<out>/prod100k_v1_<card>/`, where `finish.sh` would
rewrite their manifests and pairing reports. So `prod_v2` gets its own samples, `prod_v2_<card>`, which name their own output directories.

Base: `main` at `02093a1`.

## Sample configs

Add `src/colviews/samples/prod_v2_<card>.yaml` for the seven cards of `prod100k_v1`: `ttbar_13TeV`, `zee_13TeV`, `zmumu_13TeV`,
`qcd_dijet_13TeV_pthat80to120`, `qcd_dijet_13TeV_pthat170to300`, `qcd_dijet_13TeV_pthat470to600`, `qcd_dijet_13TeV_pthat1800to2400`. Each is the
`prod100k_v1_<card>.yaml` of the same card with `name: prod_v2_<card>` and `production: prod_v2`; `sample`, `seed_directory`, `provenance_file` and
`sources` are unchanged. Nothing else in `src/` changes.

## `make_jobs.py --production <name> --input-root <dir> [--chunk <n>]`

- New required option `--production`. The samples are the packaged configs whose `production` equals it, in name order, replacing the module constant
  `PRODUCTION`. Everything else is as today: input base `<input-root>/<config.sample>`, every seed directory from `find_seeds`, sorted, chunked within a
  sample, deterministic, default `--chunk 50`.
- A production with no packaged config is an error before anything is printed: exit status 2 (`parser.error`), naming the production and the productions
  that do have configs.
- Update the module docstring and the `--help` description.

## `batch/htcondor/README.md`

Step 4 becomes, with `<production>` named once in the text as `prod100k_v1` or `prod_v2`:

    python3 batch/htcondor/make_jobs.py --production <production> --input-root /eos/project/o/open-collider-sim/run2/<production> > "$OUT/_batch/jobs-<production>.txt"

and steps 5 and 7 read that file. One `<out>` holds the samples of both productions; `_batch/` is shared, which works because submission records are named
by cluster and `check_submitted.py` selects by sample name. Say so in one sentence. The first paragraph says "reading the production from EOS in place"
rather than naming `prod100k_v1`.

## Acceptance tests

In `tests/test_samples.py`:

1. Each of the seven `prod_v2_<card>` configs loads, has `production == "prod_v2"`, and equals `prod100k_v1_<card>` with only `name` and `production`
   replaced.

In `tests/test_batch_htcondor.py`, extending the `make_jobs.py` section. The `input_root` fixture builds seed directories per card, which both
productions share, so it serves both as it is:

2. `--production prod100k_v1` gives what today's test asserts, for its seven samples and no `prod_v2` sample.
3. `--production prod_v2`, on the same input root, gives the lines of `--production prod100k_v1` with each `prod100k_v1_<card>` replaced by
   `prod_v2_<card>`: the same input bases, seeds and chunks.
4. `--production no_such_production` exits 2 with nothing on stdout, and stderr names `no_such_production`, `prod100k_v1` and `prod_v2`.
5. Two runs with the same arguments give byte-identical output (today's test, with `--production`).

The other `make_jobs.py` callers in the tests get `--production prod100k_v1`. The full suite passes, with the test count above today's 1,001 by the new
tests.

## Out of scope

The MET φ float32 `arctan2` (D30, kept as is by the lead), the `--seeds` of the tests that convert every seed in the test seed's parent, the job flavour and
the delivery. No change to `job.sh`, `submit.sh`, `finish.sh`, `check_submitted.py` or `colviews.sub`.
