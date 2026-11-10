#!/bin/bash
# The overlay of the LCG_110 view (docs/DECISIONS.md, D15): installs into <dir>, with pip, exactly the pins of
# pyproject.toml that fail env.sh's check in the view alone (absent, at another version, or pyarrow without zstd), then
# packs <dir> as overlay.tar.gz beside this script, which submit.sh ships with the jobs. Run once on lxplus (EL9,
# network access).
#   make_overlay.sh <dir>        <dir> must not exist yet, so that the view is checked alone
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
overlay="${1:?usage: make_overlay.sh <dir>}"
if [ -e "$overlay" ]; then
  echo "make_overlay.sh: $overlay exists; give a new directory, so that the view is checked without an overlay" >&2
  exit 1
fi
mkdir -p "$overlay"
COLVIEWS_OVERLAY="$(cd -- "$overlay" >/dev/null && pwd)"
export COLVIEWS_OVERLAY

echo "make_overlay.sh: checking the view with an empty overlay; each pin it fails is installed"
source "$here/env.sh" || true  # sets up the view, then fails naming the pins it lacks
mapfile -t pins < <("${COLVIEWS_PYTHON:-python3}" "$here/check_versions.py" --pins-to-install)
if [ "${#pins[@]}" -gt 0 ]; then
  "${COLVIEWS_PYTHON:-python3}" -m pip install --no-deps --target "$COLVIEWS_OVERLAY" "${pins[@]}"
fi
"${COLVIEWS_PYTHON:-python3}" "$here/check_versions.py"  # with the overlay, every pin must now pass
# packed under a temporary name, then renamed: HTCondor reads overlay.tar.gz when each job starts, and an idle job
# must never pick up a half-written one
tar -czf "$here/overlay.tar.gz.tmp" -C "$COLVIEWS_OVERLAY" .
mv "$here/overlay.tar.gz.tmp" "$here/overlay.tar.gz"
echo "make_overlay.sh: installed ${pins[*]:-nothing}; packed $here/overlay.tar.gz"
