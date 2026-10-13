#!/usr/bin/env bash
set -Eeuo pipefail

REPO="${FF_REPO:-/scratch2/$USER/Financial-AI-Benchmarking-arr}"
scope="${1:-all}"
[[ "$scope" == "g1" || "$scope" == "g2" || "$scope" == "all" ]] || {
  echo "Usage: $0 g1|g2|all" >&2
  exit 2
}
cd "$REPO"
source experiments/reviews_arr/runtime_env.sh
python experiments/reviews_arr/validate_results.py --scope "$scope"

commit=$(git rev-parse --short HEAD)
archive="/scratch2/$USER/finfrontier_arr_${scope}_${commit}.tar.gz"
paths=()
if [[ "$scope" == "g1" || "$scope" == "all" ]]; then
  paths+=(results_v2/10_reviews/g1_calibrated_prompting)
fi
if [[ "$scope" == "g2" || "$scope" == "all" ]]; then
  paths+=(results_v2/10_reviews/g2_frozen_probe)
fi
tar -czf "$archive" "${paths[@]}"
sha256sum "$archive" > "$archive.sha256"
ls -lh "$archive" "$archive.sha256"
