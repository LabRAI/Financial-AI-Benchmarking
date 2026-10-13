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

branch=$(git branch --show-current)
if [[ "$branch" == "main" || -z "$branch" ]]; then
  echo "FATAL: results must be committed on the ARR experiment branch, not main" >&2
  exit 1
fi

python experiments/reviews_arr/validate_results.py --scope "$scope"

paths=()
if [[ "$scope" == "g1" || "$scope" == "all" ]]; then
  paths+=(results_v2/10_reviews/g1_calibrated_prompting)
fi
if [[ "$scope" == "g2" || "$scope" == "all" ]]; then
  paths+=(results_v2/10_reviews/g2_frozen_probe)
fi
git add -- "${paths[@]}"

echo "=== STAGED RESULT SIZE ==="
git diff --cached --stat
git diff --cached --numstat | tail -20

if git diff --cached --quiet; then
  echo "No new result changes to commit."
  exit 0
fi

git commit -m "Add ARR $scope review results"
echo "RESULT COMMIT CREATED: $(git rev-parse HEAD)"
echo "Push with: git push -u origin $branch"
