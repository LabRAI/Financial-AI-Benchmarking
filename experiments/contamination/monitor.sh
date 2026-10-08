#!/usr/bin/env bash
set -u

REPO=${REPO:-/workspace/Financial-AI-Benchmarking}
OUT="$REPO/results_v2/09_contamination"

date -u
echo "=== state ==="
if [[ -f "$OUT/DONE" ]]; then
  echo "COMPLETE"
elif [[ -f "$OUT/ABORTED" ]]; then
  echo "ABORTED"
else
  echo "RUNNING OR WAITING"
fi

echo "=== progress ==="
tail -15 /workspace/contamination_status/progress.log 2>/dev/null || true

echo "=== row counts ==="
for file in original_scores.jsonl paraphrases.jsonl paraphrase_scores.jsonl; do
  if [[ -f "$OUT/$file" ]]; then
    printf '%-28s %s\n' "$file" "$(wc -l < "$OUT/$file")"
  elif [[ -f "$OUT/$file.partial" ]]; then
    printf '%-28s %s partial\n' "$file" "$(wc -l < "$OUT/$file.partial")"
  else
    printf '%-28s 0\n' "$file"
  fi
done

echo "=== processes ==="
ps -ww -eo pid,etime,stat,%cpu,%mem,args= | \
  grep -E '[c]ontamination_mink.py (score|paraphrase)|[r]un.sh' || echo "No active processes"

echo "=== GPUs ==="
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total \
  --format=csv,noheader

echo "=== failures ==="
if [[ -s /workspace/contamination_status/failures.log ]]; then
  tail -20 /workspace/contamination_status/failures.log
else
  echo "No failures logged"
fi
