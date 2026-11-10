# The Python environment of the jet-level batch run, sourced (in bash) by job.sh, finish.sh and make_overlay.sh, and by
# the operator on lxplus. It defines `colviews`, the command line run in that environment.
#
# By default the LCG_110 view x86_64-el9-gcc14-opt, with the overlay directory $COLVIEWS_OVERLAY (made by
# make_overlay.sh) in front of it, as in docs/DECISIONS.md D15 and D23. COLVIEWS_PYTHON=<interpreter> replaces both:
# the tests use the venv that way. Either way every pin of pyproject.toml must then import at its pinned version, or
# this returns 1 naming it (check_versions.py): the outputs are made with exactly the versions tested.
#
# No `set -euo pipefail` here: this file is sourced, and would change the operator's shell.

# >/dev/null: with CDPATH set, cd also prints the path
_colviews_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." >/dev/null && pwd)"
if [ -n "${COLVIEWS_PYTHON:-}" ]; then
  export PYTHONPATH="$_colviews_repo/src${PYTHONPATH:+:$PYTHONPATH}"
else
  if [ ! -d "${COLVIEWS_OVERLAY:-}" ]; then
    echo "env.sh: COLVIEWS_OVERLAY must name the overlay directory made by make_overlay.sh" >&2
    return 1
  fi
  _colviews_view=/cvmfs/sft.cern.ch/lcg/views/LCG_110/x86_64-el9-gcc14-opt/setup.sh
  # LCG's setup.sh reads unset variables, so a caller's `set -u` (job.sh's) is lifted while it runs
  case "$-" in
    *u*) set +u; source "$_colviews_view" || return 1; set -u ;;
    *) source "$_colviews_view" || return 1 ;;
  esac
  export PYTHONPATH="$_colviews_repo/src:$COLVIEWS_OVERLAY:$PYTHONPATH"
  # the wheels' own libraries ahead of the view's, fastjet's (D23) and then pyarrow's (D15), or LCG's
  # libfastjetplugins and libarrow are loaded instead
  export LD_LIBRARY_PATH="$COLVIEWS_OVERLAY/fastjet/lib64:$COLVIEWS_OVERLAY/pyarrow:$LD_LIBRARY_PATH"
fi

colviews() { "${COLVIEWS_PYTHON:-python3}" -m colviews.cli "$@"; }

"${COLVIEWS_PYTHON:-python3}" "$_colviews_repo/batch/htcondor/check_versions.py"
