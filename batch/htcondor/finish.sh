#!/bin/bash
# Run on lxplus once a sample's jobs have ended: `pair` makes the sample's manifest from every seed delivered to <out>,
# `validate --view jets` checks the sample, and check_submitted.py checks that every seed submitted for it left a
# trace. Logs pair's status; exits 1 if a submitted seed left none, and with validate's status otherwise.
#   finish.sh <sample> <out>
set -euo pipefail
sample="${1:?usage: finish.sh <sample> <out>}" out="${2:?usage: finish.sh <sample> <out>}"
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null && pwd)"
source "$here/env.sh"

status=0
colviews pair "$sample" --out "$out" || status=$?
echo "[finish] pair status=$status"
status=0
colviews validate "$sample" --out "$out" --view jets || status=$?
echo "[finish] validate status=$status"
"${COLVIEWS_PYTHON:-python3}" "$here/check_submitted.py" "$sample" "$out" || status=1
exit "$status"
