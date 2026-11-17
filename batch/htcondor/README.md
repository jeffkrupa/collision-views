# The jet-level run on HTCondor at CERN

Each job runs `convert`, `pair`, `build truth`, `build jets` and `export jets` on one chunk of seeds of one sample,
reading the production from EOS in place (`docs/DECISIONS.md`, D29 and D31), and copies the chunk's per-seed files to
`<out>/<sample>/`. `<out>` is an absolute EOS path, which the nodes reach through FUSE with the Kerberos credential the
job is given. `finish.sh` then makes each sample's manifest and checks it.

On lxplus, in bash:

1. `cd ~/collision-views`, the clone at the commit to run, with no uncommitted changes.
2. Once: `batch/htcondor/make_overlay.sh batch/htcondor/overlay`. It installs with pip the pins that the LCG_110 view
   lacks, has at another version, or (pyarrow) has without zstd, and writes `batch/htcondor/overlay.tar.gz`.
3. `export COLVIEWS_OVERLAY=$PWD/batch/htcondor/overlay OUT=<out>`, then `source batch/htcondor/env.sh`. It fails,
   naming the package, if a pin does not import at its version.
4. `mkdir -p "$OUT/_batch"`, then, with `<production>` the production to run, `prod100k_v1`, `prod_v2` or `prod10M`,
   `python3 batch/htcondor/make_jobs.py --production <production> --input-root /eos/project/o/open-collider-sim/run2/<production> > "$OUT/_batch/jobs-<production>.txt"`.
   One line per job; `--chunk` sets the seeds per job (default 50). One `<out>` holds the samples of every production,
   which share `$OUT/_batch/`: submission records are named by cluster, and `check_submitted.py` selects by sample name.
5. `batch/htcondor/submit.sh "$OUT/_batch/jobs-<production>.txt" "$OUT" batch/htcondor/logs`. It checks the job list, ships
   `HEAD` as `batch/htcondor/code-<commit>.tar.gz` (kept, so that idle jobs keep their code after a later submission;
   each job's executable, `launch.sh`, unpacks it and runs that commit's `job.sh`), and records the commit, the command and the job list in `$OUT/_batch/submission-<ClusterId>.txt`. That record is
   written as `submission-pending-*.txt` before `condor_submit` and renamed after; a pending one left behind is named
   in the error and still counts as submitted.
6. Each job's `batch/htcondor/logs/<sample>.<ClusterId>.<ProcId>.out` has `[job] code commit=<commit>` and a line
   `[job] stage=<stage> status=<status> seconds=<elapsed>` per stage. The job exits 0 when no seed failed, 3 when some
   were left out (each has a record in `$OUT/<sample>/failed/<stage>/`), 1 when a stage ended the chain or `pair`
   found a key it cannot pair, and 100 more when the delivery failed. To rerun a chunk, submit a job list holding its
   line: its files are replaced, and so are its seeds' records of each stage that finishes.
7. Once a sample's jobs have all ended: `batch/htcondor/finish.sh <sample> "$OUT"`, or for every sample,
   `for sample in $(cut -d' ' -f1 "$OUT/_batch/jobs-<production>.txt" | sort -u); do batch/htcondor/finish.sh "$sample" "$OUT"; done`.
   It runs `pair`, then `validate --view jets`, and exits as `validate` does: 0 valid, 3 valid with seeds left out,
   1 problems found. It also exits 1 if no `$OUT/_batch/submission-*.txt` lists the sample, or, naming them, if seeds
   listed for it have neither a manifest row nor a `convert` record: their jobs delivered nothing, so resubmit them.
