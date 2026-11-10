#!/bin/bash
# Submit the jobs of a job list (make_jobs.py), on lxplus from the clone: packs HEAD as code.tar.gz, runs condor_submit
# from the clone's root, and records the submission as <out>/_batch/submission-<ClusterId>.txt.
#   submit.sh <jobs file> <out> <logdir>
set -euo pipefail
usage="usage: submit.sh <jobs file> <out> <logdir>"
jobs="$(realpath "${1:?$usage}")" out="$(realpath -m "${2:?$usage}")" logdir="$(realpath -m "${3:?$usage}")"
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo"  # colviews.sub's paths are relative to the submit directory

# The outputs record colviews.version, not the commit, so the commit recorded here must be all of the code: the jobs
# run HEAD (git archive), and finish.sh runs this working tree.
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "submit.sh: $repo has uncommitted changes; commit them first:" >&2
  git status --short --untracked-files=no >&2
  exit 1
fi
if [ ! -f batch/htcondor/overlay.tar.gz ]; then
  echo "submit.sh: no batch/htcondor/overlay.tar.gz; run make_overlay.sh first" >&2
  exit 1
fi
commit="$(git rev-parse HEAD)"
git archive --format=tar.gz -o batch/htcondor/code.tar.gz HEAD

mkdir -p "$out/_batch" "$logdir"
command=(condor_submit "jobs=$jobs" "out=$out" "logdir=$logdir" batch/htcondor/colviews.sub)
submitted="$("${command[@]}")"
echo "$submitted"
cluster="$(sed -n 's/.* submitted to cluster \([0-9][0-9]*\)\.$/\1/p' <<< "$submitted")"
if [ -z "$cluster" ]; then
  echo "submit.sh: no cluster id in condor_submit's output, so no submission record was written" >&2
  exit 1
fi
record="$out/_batch/submission-$cluster.txt"
{
  echo "colviews commit: $commit"
  echo "command, in $repo: ${command[*]}"
  echo "job list, $jobs:"
  cat "$jobs"
} > "$record"
echo "submit.sh: recorded $record"
