#!/usr/bin/env bash
# Runs every method in experiments/methods.tsv on a tiny model with a handful of examples.
# Catches import errors, prompt-template errors, adapter-loading errors, and harness regressions
# before any real GPU-hours are spent. Works on CPU too (slowly).
#   bash experiments/smoke.sh            # all methods
#   bash experiments/smoke.sh had palm_cot
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
cd "$FF_REPO"
methods=("$@")
if [[ ${#methods[@]} -eq 0 ]]; then
  mapfile -t methods < <(grep -v '^#' "$HERE/methods.tsv" | cut -f1)
fi
fail=0
for m in "${methods[@]}"; do
  echo "################ smoke: $m"
  if bash "$HERE/run_one.sh" 00_smoke "$m" "$m" \
        FF_BASE="$FF_SMOKE_BASE" FF_MAX_EXAMPLES=30 FF_PROD_N=30 FF_BATCH_SIZES=1,8 \
        FF_TRAIN_ARGS="--max-train 64 --max-steps 4 --bs 4" \
        FF_SMOKE=1 HAD_AGENTS=2 PALM_COT_PATHS=2 ICL_K=3 I_RAG_RL_K=2; then
    echo "OK   $m"
  else
    echo "FAIL $m"; fail=1
  fi
done
[[ $fail -eq 0 ]] && echo "SMOKE PASSED" || { echo "SMOKE FAILED (see $FF_RESULTS/00_smoke/*/run.log)"; exit 1; }
