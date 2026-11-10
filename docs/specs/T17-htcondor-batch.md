# T17: batch submission on HTCondor at CERN

**Goal.** The lead's decision (2026-11-10, `DECISIONS.md`, D29): run the jet level over `prod100k_v1` at CERN, where every input is on EOS, instead of
staging the inputs to Perlmutter. The jobs read `/eos/project/o/open-collider-sim/run2/prod100k_v1/<card>/seed<N>/` in place, through the EOS FUSE
mount of the batch nodes.

This task writes and tests the batch scripts here, without HTCondor. The first real submission is made on lxplus by a separate session (T18), which
also runs `condor_submit -dry-run`. Anything that can only be checked there goes in your report as a list of things for that session to confirm.

## CERN conventions to follow

These come from `multidetector-dataset/condor/submit.sub` and `condor/probe/probe.sub`, read-only reference; they were used for that repo's lxplus jobs.

- The operator clones into `~/collision-views` on lxplus, which is the AFS home, and submits from there through the default schedds, not EosSubmit (lead,
  2026-11-10). `colviews.sub` must not depend on where the repository sits. The executable, the shipped tarballs and the logs are relative to the submit
  directory or set by variables, with defaults inside the clone. Logs default to `batch/htcondor/logs/`, gitignored. Keep one log file per cluster, with no
  `$(ProcId)` in the `log` name.
- `MY.SendCredential = True`, so that the job has the Kerberos credential it needs to write to EOS through FUSE on the node. `requirements = (OpSysAndVer =?= "AlmaLinux9")`.
- `<out>` is an absolute path argument, on EOS for the run. No path in the scripts may assume AFS or EOS.
- Ship the code with the job (`transfer_input_files`), and have the job copy its results to EOS itself (`transfer_output_files = ""`).
- `+JobFlavour`: `espresso` 20 min, `microcentury` 1 h, `longlunch` 2 h, `workday` 8 h.

## Files

Everything goes under `batch/htcondor/`. Add the tarballs it makes to `.gitignore`.

**`env.sh`** (sourced by the job and by the operator)
- Sets up the LCG_110 view `x86_64-el9-gcc14-opt` and an overlay directory, with `PYTHONPATH` and `LD_LIBRARY_PATH` as in `DECISIONS.md`, D15.
- Then checks that every dependency pinned in `pyproject.toml` imports at the pinned version. If one does not, it fails, naming the package, the version found and the pin. The outputs must be made with exactly the versions tested.
- If `COLVIEWS_PYTHON` names an interpreter, `env.sh` uses it instead of the LCG view. That is how the tests here run it, with the venv. The version check runs either way.

**`make_overlay.sh <dir>`**
- Installs into `<dir>`, with `pip install --no-deps --target`, exactly the pins that the LCG view lacks or has at another version. The version check decides which those are, so the list is not hard-coded.
- D15 found `pyhepmc`, `pyarrow` and then `fastjet`. Check whether `h5py` and `particle`, added in M2, need to join them.

**`make_jobs.py --input-root <dir> --chunk <n>`**, writes the job list to stdout
- One line per chunk of at most `<n>` seeds: `<sample> <input base> <seed>,<seed>,...`.
- `<sample>` is each packaged `samples/prod100k_v1_*.yaml`, and the input base is `<input-root>/<config.sample>`.
- Seeds come from `find_seeds`, sorted, and chunked within one sample. Every seed directory found is included; incomplete seeds become records (T16).
- Deterministic; default `--chunk 50`.

**`job.sh <sample> <input base> <out> <seeds>`**
1. Works in `$_CONDOR_SCRATCH_DIR`, else `$TMPDIR`. Unpacks the shipped tarballs if they are there, sources `env.sh`, and writes nothing outside scratch and `<out>`.
2. With `--out <scratch>/out`, runs in order: `convert --input-base <input base> --seeds ...`, `pair`, `build truth`, `build jets`, `export jets`.
   - A stage that exits 0 or 3 lets the chain go on.
   - Any other status ends the chain. The later stages are skipped, and step 3 still runs.
   - It logs each stage's exit status and elapsed seconds to stdout, which gives T18 its runtime table.
3. Delivers the chunk's per-seed files to `<out>/<sample>/`, in the layout of `DESIGN.md`: the source Parquet, `truth/`, `views/jets/<side>/`, `export/jets/` and `failed/<stage>/`.
   - It does not deliver the chunk's `manifest.parquet` or `pairing_report.json`; those cover only the chunk, and `finish.sh` makes the sample's.
   - Before delivering, it removes any record of this chunk's seeds from `<out>/<sample>/failed/*/`, so that a seed that now succeeds is no longer listed.
   - Each file is copied to a temporary name in its destination directory and then renamed. A killed copy therefore never leaves a file that looks complete, and `validate` ignores the temporary names, as it ignores `.tmp`.
4. Exits with the worst stage status, where anything other than 0 or 3 counts as 1. It adds 100 to that when delivery failed, as the production's `job.sh` does.

**`finish.sh <sample> <out>`**, run on lxplus once a sample's jobs have ended
- Runs `pair` and then `validate --view jets` on `<out>` directly. It logs `pair`'s status and exits with `validate`'s.

**`colviews.sub`**
- Queues one job per line of a job list, following the conventions above. Paths are variables with defaults, overridable on the `condor_submit` command line, as `submit.sub` does.
- One core. Memory 2 GB (peak measured 0.64 GB, D26). Disk 4 GB: about 36 MB of output per seed locally, with inputs read through FUSE. `+JobFlavour = "microcentury"`.

**`submit.sh <jobs file> <out> <logdir>`**
- Refuses a working tree with uncommitted changes. Packs `git archive HEAD` as the code tarball, and checks that the overlay tarball exists.
- Runs `condor_submit`, then writes `<out>/_batch/submission-<ClusterId>.txt` with the colviews commit, the job list and the command. The outputs do not record the colviews commit themselves (`colviews.version` only), so this file does.

**`README.md`**: the operator's steps on lxplus, in order, short.

## Acceptance tests (in the suite; no HTCondor or EOS needed)

Use the venv through `COLVIEWS_PYTHON`, the test seed, a local directory standing for `<out>`, and copies of the test seed under other seed numbers as T16's tests do.

- `make_jobs.py`: chunking at the boundary (n, n+1 seeds), one sample's seeds never mixed with another's, all seven samples, and byte-identical output from two runs.
- `job.sh` on one good seed:
  - status 0;
  - exactly the expected files delivered, and no manifest;
  - each byte-identical to running the five CLI commands directly;
  - no temporary names left.
- `job.sh` on a chunk with a bad seed first (no `PROVENANCE`) and a good one: status 3, the record delivered, the good seed's files as above. A rerun after the repair: status 0, and the delivered record gone.
- A stale record of a chunk seed in `<out>` is removed by a successful run. A record of a seed outside the chunk is left alone.
- A chunk where every seed fails: status 1, later stages skipped, records delivered.
- Delivery into an unwritable `<out>`: status at least 100.
- `finish.sh` after two `job.sh` runs with different seeds into the same `<out>`: the manifest covers both, and `validate --view jets` exits 0. Exits 3 when one chunk had a bad seed.
- `env.sh`'s version check: a stub package at a wrong version on `PYTHONPATH` is named, and the check fails.
- `submit.sh`, with a stub `condor_submit` on `PATH` that records its arguments and prints a cluster id:
  - refuses a dirty tree;
  - on a clean one, makes a tarball of `HEAD` and writes the submission record.

## Checks outside the suite (report the results)

- CVMFS is mounted on Perlmutter, and an EL9 container can be run here with `podman-hpc` or `shifter`. `multidetector-dataset/config/versions.env` names the EL9 images that production used.
- If you can, run `make_overlay.sh` and then the full suite inside such an image with `env.sh`, as D15 did. Report the overlay's contents and the suite's summary line, or say why you could not.

## Out of scope

The run itself, the job list for the real production and the output location (T18). Changes to `src/colviews/`: if one is needed, stop and say why. Do not edit `docs/`; tell me what `DESIGN.md` should gain.
