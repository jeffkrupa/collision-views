#!/bin/bash
# Run on lxplus once a sample's jobs have ended: `pair` makes the sample's manifest from every seed delivered to <out>,
# then `validate --view jets` checks the sample. Logs pair's status, and exits with validate's (docs/DESIGN.md).
#   finish.sh <sample> <out>
set -euo pipefail
sample="${1:?usage: finish.sh <sample> <out>}" out="${2:?usage: finish.sh <sample> <out>}"
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

status=0
colviews pair "$sample" --out "$out" || status=$?
echo "[finish] pair status=$status"
status=0
colviews validate "$sample" --out "$out" --view jets || status=$?
echo "[finish] validate status=$status"
exit "$status"
