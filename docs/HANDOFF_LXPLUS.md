# Handoff: run the jet level of `prod100k_v1` on lxplus (T18)

**Done 2026-11-12; the report is `docs/RUN_prod100k_v1.md`.** Two corrections from that run are made below: the suite needs a copy of the test seed
alone in its directory, and lxplus runs HTCondor 25.0.14.

You are continuing `collision-views` (package `colviews`, GitHub `jeffkrupa/collision-views`, branch `main`). It turns the open-collider-sim
production into paired ATLAS / CMS / truth jet datasets. The code is finished and tested for this run. Your task is to run it on HTCondor at CERN
over all of `prod100k_v1`, check the result, and report. The previous session ran on NERSC Perlmutter, where EOS is not mounted. That is why
the run moved here (`docs/DECISIONS.md`, D29).

Read first: `docs/BRIEF.md` (the requirement), `docs/PLAN.md`, `docs/DECISIONS.md` D26 to D29 and Q6, `docs/DESIGN.md` (output layout and exit
statuses), `docs/specs/README.md`, `docs/specs/T17-htcondor-batch.md` and `batch/htcondor/README.md` (the operator's steps, which the steps below
follow). Run from `main`. Nothing here has run on lxplus or HTCondor before: the scripts were tested on Perlmutter, also inside an AlmaLinux 9
image with LCG_110 from CVMFS (1001 tests passed), without a scheduler.

## Rules

- **The production is read-only.** Never write, move or delete anything under `/eos/project/o/open-collider-sim/run2/prod100k_v1/`. The
  `multidetector-dataset` repository is read-only reference too.
- **You organise; you do not write code.** If the run needs a code change, make it the way `docs/specs/README.md` says: a spec, an implementer
  subagent on its own branch and worktree, a separate reviewer, then merge with the full suite passing. You may edit planning documents and this
  file.
- **A seed's bad data is not a reason to stop.** It becomes a record under `failed/<stage>/` (D27, D28). Anything else that fails is a reason to stop
  and ask the user: a whole job, the environment, or a result that contradicts a number below. Do not work around it.
- Commit messages say what changed and why, and end with the two trailers in `docs/specs/README.md`. Push only when the user agrees.
- Use `condor_q` and the job logs to follow the jobs. Do not rely on background watchers on lxplus.
- While jobs are idle or running, keep the clone at the commit they were submitted from and do not rerun `make_overlay.sh`: HTCondor reads
  `launch.sh` and `overlay.tar.gz` from the clone when each job starts.

## Fixed inputs

| | |
|---|---|
| Production | `/eos/project/o/open-collider-sim/run2/prod100k_v1/<card>/seed<N>/`: `gen/events.hepmc3.gz`, `atlas/DAOD_PHYSLITE.out.pool.root`, `cms/step6_nano.root`, `PROVENANCE` |
| Test seed | `/eos/project/o/open-collider-sim/run2/prod100k_v1/ttbar_13TeV/seed1001341` (`COLVIEWS_TESTDATA`) |
| Code, overlay, job list, logs | `~/collision-views` on lxplus (the AFS home), where the session starts. Submit from there through the default schedds, not EosSubmit |
| Output, to confirm with the user first | `/eos/project/o/open-collider-sim/run2/colviews`, giving `<out>/prod100k_v1_<card>/...` |

Seeds per card: NERSC block, commit `5823182`; S3DF block, commit `e7b355d`.

| Card | S3DF | NERSC | Seeds |
|---|---|---|---|
| `ttbar_13TeV` | 1000001–1000500 | 1000501–1002500 | 2,500 |
| `zee_13TeV` | 1010001–1010125 | 1010126–1010625 | 625 |
| `zmumu_13TeV` | 1020001–1020125 | 1020126–1020625 | 625 |
| `qcd_dijet_13TeV_pthat80to120` | 1030001–1030100 | 1030101–1030500 | 500 |
| `qcd_dijet_13TeV_pthat170to300` | 1040001–1040050 | 1040051–1040250 | 250 |
| `qcd_dijet_13TeV_pthat470to600` | 1050001–1050050 | 1050051–1050250 | 250 |
| `qcd_dijet_13TeV_pthat1800to2400` | 1060001–1060050 | 1060051–1060250 | 250 |

5,000 seeds of 100 events each.

## Steps

1. **Before anything is written:**
   - Confirm the output location with the user.
   - Confirm that the S3DF block goes in, as D29 says.
   - Check the project's EOS quota, which needs about 170 GB free.
2. **Environment.**
   - In `~/collision-views` (cloned already, or `git clone git@github.com:jeffkrupa/collision-views.git ~/collision-views`), on `main`, build the
     overlay and source the environment. Its version check must pass. In the EL9 image on Perlmutter the overlay held exactly `pyarrow` 24.0.0
     (LCG_110's is built without zstd), `pyhepmc` 2.16.1 and `fastjet` 3.5.2.0; anything else is a finding.
     ```
     batch/htcondor/make_overlay.sh batch/htcondor/overlay
     export COLVIEWS_OVERLAY=$PWD/batch/htcondor/overlay
     source batch/htcondor/env.sh
     ```
   - Check the AFS quota with `fs lq ~`; the overlay and the logs need a few hundred MB.
   - Run the full suite, with `TMPDIR` on local disk, not EOS. Every test must pass; report the summary line. (`docs/specs/README.md` gives the
     Perlmutter command; this is the lxplus one.) `COLVIEWS_TESTDATA` must be a copy of the test seed alone in its directory: some tests convert
     every seed in its parent, which on EOS is the whole ttbar sample (20 h and 61 GB of scratch before it was stopped, 2026-11-11).
     ```
     T=/tmp/$USER/colviews-testdata/prod100k_v1/ttbar_13TeV/seed1001341
     S=/eos/project/o/open-collider-sim/run2/prod100k_v1/ttbar_13TeV/seed1001341
     mkdir -p $T/atlas $T/cms $T/gen && cp $S/PROVENANCE $T/ && cp $S/atlas/DAOD_PHYSLITE.out.pool.root $S/atlas/pfo_weight.root $T/atlas/ \
       && cp $S/cms/step6_nano.root $T/cms/ && cp $S/gen/events.hepmc3.gz $T/gen/
     mkdir -p /tmp/$USER/colviews-tests
     TMPDIR=/tmp/$USER/colviews-tests COLVIEWS_TESTDATA=$T python3 -m pytest -q -p no:cacheprovider
     ```
3. **Cross-site check, interactively on lxplus.**
   - Run `batch/htcondor/job.sh` directly (outside HTCondor it takes the environment from `COLVIEWS_OVERLAY`) with a local directory as
     `<out>`, on ttbar seeds 1000600 and 1000100 and on zmumu seed 1020400:
     ```
     P=/eos/project/o/open-collider-sim/run2/prod100k_v1; X=/tmp/$USER/colviews-xsite
     batch/htcondor/job.sh prod100k_v1_ttbar_13TeV $P/ttbar_13TeV $X 1000600,1000100,1001341
     batch/htcondor/job.sh prod100k_v1_zmumu_13TeV $P/zmumu_13TeV $X 1020400
     sha256sum $X/*/export/jets/*.h5
     ```
     Both should exit 0. On Perlmutter, `job.sh` at this commit gives the test seed's checksum below.
   - Compare the `sha256sum` of each `export/jets/seed<N>.h5` with the files made on Perlmutter:

     | File | sha256 | Bytes |
     |---|---|---|
     | `prod100k_v1_ttbar_13TeV/export/jets/seed1000600.h5` | `b32f1b13969d7c7bf27ae3fa3475307cade52e98aa3821e421f5c63e34c44d7b` | 2,790,094 |
     | `prod100k_v1_ttbar_13TeV/export/jets/seed1000100.h5` | `582e092a885f9a8d80f8c442dad7107ab30d280616c4ea150850f9be660244cd` | 2,212,598 |
     | `prod100k_v1_zmumu_13TeV/export/jets/seed1020400.h5` | `2f740e18e208acf38dfb6dfaed99862b15cf9453edfdf601b665036dba18b1ec` | 988,947 |
     | `prod100k_v1_ttbar_13TeV/export/jets/seed1001341.h5` (the test seed) | `f5d138141bb1bc9b85a23e2071116ced31db06053cb046aa43b4505b56242628` | 2,690,113 |

   - If one differs, compare every dataset and attribute numerically. Report the largest difference per dataset and stop for the user: a different
     result at CERN must be understood before the run.
4. **Job list.**
   - Run `make_jobs.py` against the production as `batch/htcondor/README.md` says, and time it (it lists 5,000 directories through FUSE).
   - Check that the seeds per card equal the table above. With 50 seeds per job that is 101 jobs: ttbar 50, zee 13, zmumu 13, qcd80to120 10, and 5
     each for the other three. Report any difference before submitting.
5. **Test submission.**
   - Run `condor_submit -dry-run` on the submit file, with the variables `submit.sh` passes.
   - Then submit, with `submit.sh`, a job list of one line into a test directory such as `/eos/project/o/open-collider-sim/tests/colviews_<date>/`,
     not the real output: `prod100k_v1_ttbar_13TeV /eos/project/o/open-collider-sim/run2/prod100k_v1/ttbar_13TeV 1000100,1000139,1000600`, that is an
     S3DF seed, the S3DF seed without NanoAOD, and a NERSC seed. The line format is strict: single spaces, no blank or `#` lines.
   - Check, because nothing on Perlmutter could:
     - `condor_submit -dry-run` with lxplus's HTCondor: one job per line, with the whole comma-separated seed list in `Args` (true for HTCondor
       24.0.7, and for the 25.0.14 that lxplus runs), and the "submitted to cluster N." line that `submit.sh` reads the cluster id from;
     - that HTCondor transfers `launch.sh` from the clone and starts it in the job's scratch directory, where it finds the one `code-<commit>.tar.gz`,
       and that the job log's `[job] code commit=` line names the commit submitted;
     - that the job, submitted from AFS through the default schedds, writes its logs to AFS and, through `MY.SendCredential`, its outputs to
       `/eos/project/o/open-collider-sim/` through FUSE;
     - on EOS FUSE: `mkdir -p`, a copy to a temporary name, then `mv -f` onto an existing file (a rerun) all work, and no temporary names are left;
     - the job's exit status and the `[job] stage=... status=... seconds=...` lines, against D26's 5.7 to 7.5 s per seed, and whether `microcentury`
       (1 h) is enough for 50 seeds. Also memory and disk against the 2 GB and 4 GB requested;
     - the delivered files and the record for 1000139;
     - `finish.sh` on that directory: it can write `manifest.parquet` to EOS, and how long `validate` takes over FUSE;
     - the h5 checksums against step 3, now made on a batch node through FUSE.
6. **The run.**
   - Submit with `submit.sh` into the confirmed output.
   - Follow the jobs with `condor_q` and the logs.
   - Resubmit a job that was held, evicted or exited 100 or more, with a job list holding its line. Its seeds' files are simply replaced.
   - A job's status: 0 no seed failed, 3 some left out with records, 1 a stage ended the chain or `pair` found a key it cannot pair. A 1 is a
     finding unless its records explain it.
7. **Finish.**
   - Run `finish.sh` per sample once its jobs have ended. It also fails if a submitted seed left neither output nor record, naming it.
   - The expected records are listed below. Any other record, or any `validate` problem, goes to the user with its first line.

## What to expect (measured on Perlmutter; differences are findings)

- **Records:**
  - Expected: `convert` records for the 12 S3DF seeds without `cms/step6_nano.root`:
    - ttbar 1000139, 1000158–1000162, 1000269–1000271, 1000439;
    - zmumu 1020021;
    - qcd470to600 1050015.
  - 1000439 also has no `PROVENANCE`.
  - No other seed is known to fail.
- **Paired events:** 4,988 seeds × 100 = 498,800.
- **Absent collections** (`validate --view jets` counts them):
  - CMS `track` and `pf_cluster_{ecal,hcal,hf,ho}` in every S3DF seed;
  - ATLAS `large_r_jet` in 105 NERSC Z seeds, and `muon` in 26 (3 have both).
  - The S3DF PHYSLITE files were never scanned for this, so their counts are new information.
- **Unexpectedly missing values:** 0 so far. Negative-energy members are marked with `_valid` flags, not counted.
- **Time:** about 6 to 7.5 s per seed on one Perlmutter core, 80 % of it in `convert`, so about 9.4 core-hours in total. FUSE reading may change it.
- **Peak memory:** 0.64 GB.
- **Size:**
  - Per-source Parquet: 217 to 287 kB per event.
  - Jet table: 9 to 66 kB per event; Z low, high-pT QCD high.
  - Overall: about 130 GB per-source Parquet, 20 GB jet table and 11 GB h5.

## Report

Use the project's format: what was run, test results, numbers, open questions and commits. The numbers, per card and in total:

- seeds, seeds left out per stage with their reasons, paired events, paired jets;
- size on EOS per output kind;
- mean time per seed per stage, from the job logs, and the wall time of the run;
- the totals `validate --view jets` prints;
- the cross-site checksum result.

Write it to `docs/RUN_prod100k_v1.md`, set T18's row in `docs/PLAN.md`, and commit.
