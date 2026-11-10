#!/bin/bash
# One HTCondor job of the jet-level run: the five stages on one chunk of seeds of one sample, on the node's scratch
# disk, then the chunk's per-seed files delivered to <out>/<sample>/ in the layout of docs/DESIGN.md.
#   job.sh <sample> <input base> <out> <seed>,<seed>,...
# <out> is absolute: on the node, a relative path would land in the scratch directory, which HTCondor deletes.
# Exits with the worst stage status (0, 3, or 1 for any other), plus 100 if the delivery failed, as
# multidetector-dataset's condor/job.sh does. Logs `stage=<stage> status=<status> seconds=<elapsed>` to stdout.
set -euo pipefail
sample="${1:?usage: job.sh <sample> <input base> <out> <seeds>}" input_base="${2:?}" out="${3:?}"
IFS=, read -r -a seeds <<< "${4:?}"
case "$out" in
  /*) ;;
  *) echo "[job] <out> must be an absolute path, got $out" >&2; exit 1 ;;
esac

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
self="$here/$(basename -- "${BASH_SOURCE[0]}")"
# HTCondor starts the job in its own scratch directory and puts the transferred tarballs there; elsewhere a new
# directory under TMPDIR, so that two runs never share one.
scratch="${_CONDOR_SCRATCH_DIR:-$(mktemp -d "${TMPDIR:?}/colviews-job.XXXXXX")}"
cd "$scratch"
code_tarballs=(code-*.tar.gz)  # code-<commit>.tar.gz, the submitted commit (submit.sh); the pattern itself if none
code_tarball=""
if [ -f "${code_tarballs[0]}" ]; then
  if [ "${#code_tarballs[@]}" -ne 1 ]; then
    echo "[job] more than one code tarball: ${code_tarballs[*]}" >&2
    exit 1
  fi
  code_tarball="$scratch/${code_tarballs[0]}"
  if [ ! -d code ]; then
    mkdir code
    tar -xzf "$code_tarball" -C code
  fi
  here="$scratch/code/batch/htcondor"
  # HTCondor copies the executable from the clone when the job starts, and the clone may have moved on since the
  # submission: the submitted commit's own job.sh runs instead. Everything above this line must therefore stay the
  # same in every commit. Compared in bash, as a minimal EL9 image has no cmp; the shipped job.sh is never re-run.
  if [ "$self" != "$here/job.sh" ] && [ "$(< "$self")" != "$(< "$here/job.sh")" ]; then
    exec "$here/job.sh" "$@"
  fi
fi
if [ -f overlay.tar.gz ]; then  # make_overlay.sh
  mkdir overlay
  tar -xzf overlay.tar.gz -C overlay
  export COLVIEWS_OVERLAY="$scratch/overlay"
fi
echo "[job] host=$(hostname) scratch=$scratch sample=$sample seeds=$4"
source "$here/env.sh"
if [ -n "$code_tarball" ]; then
  # git archive stores the commit as the comment of the tarball's pax header
  read_commit='import sys, tarfile; print(tarfile.open(sys.argv[1]).pax_headers["comment"])'
  echo "[job] code commit=$("${COLVIEWS_PYTHON:-python3}" -c "$read_commit" "$code_tarball") from ${code_tarball##*/}"
fi

work="$scratch/out"
worst=0
completed=()  # the stages that finished, with status 0 or 3
ended=""      # the stage whose status ended the chain
run_stage() {  # <stage> <colviews arguments...>: one stage, unless an earlier one ended the chain
  local stage="$1" start="$SECONDS" status=0
  shift
  if [ -n "$ended" ]; then
    echo "[job] stage=$stage skipped after $ended"
    return
  fi
  colviews "$@" --out "$work" || status=$?
  echo "[job] stage=$stage status=$status seconds=$((SECONDS - start))"
  case "$status" in
    0) completed+=("$stage") ;;
    3) completed+=("$stage"); [ "$worst" = 1 ] || worst=3 ;;  # finished with seeds left out: the chain goes on
    *)
      worst=1
      # `pair` always writes the chunk's manifest, and the later stages use only its paired rows, so a key it cannot
      # pair stops no seed (docs/DECISIONS.md, D27); its status still counts, and finish.sh reports the key
      [ "$stage" = pair ] || ended="$stage"
      ;;
  esac
}
run_stage convert convert "$sample" --input-base "$input_base" --seeds "${seeds[@]}"
run_stage pair pair "$sample"
run_stage build_truth build truth "$sample"
run_stage build_jets build jets "$sample"
run_stage export_jets export jets "$sample"

# The chunk's per-seed files are those below a subdirectory of the sample's, its records included. The manifest and
# pairing report at its top cover only this chunk; finish.sh makes the sample's. Returns non-zero at the first step
# that fails.
deliver() {
  local from="$work/$sample" to="$out/$sample" stage seed file target temporary n=0
  # A stage that finished here has just retried the chunk's seeds, so their records of it in <out> are replaced by
  # this run's, copied below. A stage that was skipped or ended the chain leaves <out>'s records alone: a job that
  # fails before or in `convert` removes nothing.
  for stage in "${completed[@]}"; do
    for seed in "${seeds[@]}"; do
      rm -f "$to/failed/$stage/seed$seed.txt" || return 1
    done
  done
  [ -d "$from" ] || return 0
  while IFS= read -r -d '' file; do
    target="$to/${file#"$from/"}"
    # copied under a temporary name, then renamed, so that a killed copy never looks complete; colviews ignores the
    # .tmp suffix, as for its own temporary files
    temporary="$(mktemp -u "$target.XXXXXXXX.tmp")"
    if ! { mkdir -p "$(dirname "$target")" && cp "$file" "$temporary" && mv -f "$temporary" "$target"; }; then
      rm -f "$temporary"
      return 1
    fi
    n=$((n + 1))
  done < <(find "$from" -mindepth 2 -type f ! -name '*.tmp' -print0)
  echo "[job] delivered $n files to $to"
}
status="$worst"
if ! deliver; then
  echo "[job] delivery to $out/$sample FAILED"
  status=$((status + 100))
fi
echo "[job] exit $status"
exit "$status"
