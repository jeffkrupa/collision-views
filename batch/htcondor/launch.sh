#!/bin/bash
# The executable of colviews.sub. HTCondor reads it from the clone when each job starts, which may be after later
# commits, so it should rarely change: it only unpacks the shipped code-<commit>.tar.gz (submit.sh) and runs that
# commit's job.sh with the same arguments.
set -euo pipefail
cd "${_CONDOR_SCRATCH_DIR:?launch.sh runs in an HTCondor job; run job.sh elsewhere}"
tarballs=(code-*.tar.gz)
if [ "${#tarballs[@]}" -ne 1 ] || [ ! -f "${tarballs[0]}" ]; then
  echo "[launch] expected one code-*.tar.gz in $PWD, found: ${tarballs[*]}" >&2
  exit 1
fi
mkdir code
tar -xzf "${tarballs[0]}" -C code
COLVIEWS_CODE_TARBALL="$PWD/${tarballs[0]}" exec "$PWD/code/batch/htcondor/job.sh" "$@"
