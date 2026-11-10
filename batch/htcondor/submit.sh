#!/bin/bash
# Submit the jobs of a job list (make_jobs.py), on lxplus from the clone: checks the job list, packs HEAD as
# code-<commit>.tar.gz, records the submission, runs condor_submit from the clone's root, and renames the record
# <out>/_batch/submission-<ClusterId>.txt.
#   submit.sh <jobs file> <out> <logdir>
set -euo pipefail
usage="usage: submit.sh <jobs file> <out> <logdir>"
jobs="${1:?$usage}" out="$(realpath -m "${2:?$usage}")" logdir="$(realpath -m "${3:?$usage}")"
if [ ! -s "$jobs" ]; then
  echo "submit.sh: $jobs is missing or empty" >&2
  exit 1
fi
jobs="$(realpath "$jobs")"
# Every line exactly `<sample> <input base> <seed>,<seed>,...`, with single spaces, as check_submitted.py splits it and
# with no comma before the seeds, where HTCondor would split too. HTCondor queues a blank line as a copy of the job
# before it, and a `#` line as a job.
line_form='^[^[:space:],#]+ [^[:space:],]+ [0-9]+(,[0-9]+)*$'
bad_lines="$(awk -v form="$line_form" '$0 !~ form { print FNR": "$0 }' "$jobs")"
if [ -n "$bad_lines" ]; then
  echo "submit.sh: $jobs: each line must be '<sample> <input base> <seed>,<seed>,...'; these are not:" >&2
  echo "$bad_lines" >&2
  exit 1
fi
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." >/dev/null && pwd)"
cd "$repo"  # colviews.sub's paths are relative to the submit directory

# The outputs record colviews.version, not the commit, so the commit recorded here must be all of the code: the jobs
# run the tarball of HEAD, and finish.sh runs this working tree.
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
# One tarball per commit: HTCondor reads it from here when each job starts, so idle jobs of an earlier submission keep
# the code of theirs. Written under a temporary name, so that a tarball found here is complete.
code="batch/htcondor/code-$commit.tar.gz"
if [ ! -f "$code" ]; then
  git archive --format=tar.gz -o "$code.tmp" HEAD
  mv "$code.tmp" "$code"
fi

mkdir -p "$out/_batch" "$logdir"
command=(condor_submit "code=$code" "jobs=$jobs" "out=$out" "logdir=$logdir" batch/htcondor/colviews.sub)
# Recorded before submitting, so that jobs which run always have a record; finish.sh reads pending records too.
pending="$out/_batch/submission-pending-$(date -u +%Y%m%dT%H%M%SZ)-$$.txt"
{
  echo "colviews commit: $commit"
  echo "command, in $repo: ${command[*]}"
  echo "job list, $jobs:"
  cat "$jobs"
} > "$pending"
if ! submitted="$("${command[@]}")"; then
  echo "$submitted"
  echo "submit.sh: condor_submit failed. If it queued no jobs (condor_q), delete $pending" >&2
  exit 1
fi
echo "$submitted"
cluster="$(sed -n 's/.* submitted to cluster \([0-9][0-9]*\)\.$/\1/p' <<< "$submitted")"
record="$out/_batch/submission-$cluster.txt"
if [ -z "$cluster" ] || ! mv "$pending" "$record"; then
  echo "submit.sh: the jobs were submitted, but the record could not be named by its cluster id; it is $pending" >&2
  exit 1
fi
echo "submit.sh: recorded $record"
