#!/usr/bin/env bash
set -u

REPO="${FF_REPO:-/scratch2/$USER/Financial-AI-Benchmarking-arr}"
STATUS="$REPO/results_v2/10_reviews/_status"
LOGS="$REPO/results_v2/10_reviews/_logs"
JOBS="$STATUS/jobs.env"
cd "$REPO" || exit 1

date -u
echo "=== JOB IDS ==="
if [[ -f "$JOBS" ]]; then
  cat "$JOBS"
  source "$JOBS"
  ids=()
  for job_id in "${SMOKE_JOB_ID:-}" "${G1_JOB_ID:-}" "${G2_JOB_ID:-}" "${G2_PROBE_JOB_ID:-}"; do
    [[ -n "$job_id" ]] && ids+=("$job_id")
  done
  if ((${#ids[@]})); then
    joined=$(IFS=,; echo "${ids[*]}")
    echo "=== SQUEUE ==="
    squeue -j "$joined" -o '%.18i %.12j %.2t %.10M %.10l %.20R' 2>/dev/null || true
    echo "=== SACCT ==="
    sacct -j "$joined" --format=JobID,JobName%16,State,Elapsed,ExitCode,NodeList%18 \
      --noheader 2>/dev/null || true
  fi
else
  echo "No jobs.env yet"
fi

echo "=== RESULT MARKERS ==="
for pair in \
  "G1 results_v2/10_reviews/g1_calibrated_prompting" \
  "G2 results_v2/10_reviews/g2_frozen_probe"
do
  label=${pair%% *}
  path=${pair#* }
  if [[ -f "$path/DONE" ]]; then
    state=DONE
  elif [[ -f "$path/FAILED.json" ]]; then
    state=FAILED
  elif [[ -d "$path" ]]; then
    state=IN_PROGRESS
  else
    state=WAITING
  fi
  printf '%-4s %s\n' "$label" "$state"
done

echo "=== G1 CHECKPOINTS ==="
find results_v2/10_reviews/g1_calibrated_prompting/_work \
  -maxdepth 1 -type f -name 'logits_*.jsonl' -print 2>/dev/null |
while read -r file; do
  printf '%-70s %6s rows\n' "$file" "$(wc -l < "$file")"
done

echo "=== G2 EMBEDDING MANIFESTS ==="
find results_v2/10_reviews/g2_frozen_probe/embeddings \
  -maxdepth 1 -type f -name '*manifest*.json' -printf '%f\n' 2>/dev/null | sort

echo "=== LATEST LOG LINES ==="
for log_file in $(ls -1t "$LOGS"/*.log 2>/dev/null | head -3); do
  echo "--- $log_file ---"
  tail -8 "$log_file"
done
