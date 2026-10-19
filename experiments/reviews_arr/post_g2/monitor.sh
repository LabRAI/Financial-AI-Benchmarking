#!/usr/bin/env bash
set -Eeuo pipefail
repo="${FF_REPO:-/scratch2/$USER/Financial-AI-Benchmarking-arr}"
cd "$repo"
results="$repo/results_v2/10_reviews"
mkdir -p "$results/_logs"
date -u
for phase in priority2 priority3; do
  jobs="$results/_status/post_g2_${phase}.env"
  if [[ -f "$jobs" ]]; then
    echo "=== $phase jobs ==="
    cat "$jobs"
    ids=$(awk -F= '/_JOB_ID=/ && $2 ~ /^[0-9]+$/ {printf "%s,", $2}' "$jobs")
    ids=${ids%,}
    if [[ -n "$ids" ]]; then
      squeue -j "$ids" -o '%i %j %t %M %l %R' || true
      sacct -j "$ids" --format=JobID,JobName%19,State,Elapsed,ExitCode -X || true
    fi
  fi
done
echo '=== result markers ==='
for run in post_g2_cpu a1_bootstrap a2_balanced a3_breakeven \
           g3_prior_shift g4_sentfin_three_shot a4_overlap a5_timing \
           g5_small_encoder g5_small_encoder_s42 g5_small_encoder_s1 \
           g5_small_encoder_s2 g5_small_encoder_s3 \
           g6_merged_instruct_fingpt g6_merged_biofinbert; do
  if [[ -f "$results/$run/DONE" ]]; then echo "DONE $run"; else echo "WAIT $run"; fi
done
for method in instruct_fingpt biofinbert; do
  for source in tfns fiqa_2018; do
    run="g3_prior_shift/${method}_wo_${source}"
    if [[ -f "$results/$run/DONE" ]]; then echo "DONE $run"; else echo "WAIT $run"; fi
  done
done
echo '=== latest logs ==='
find "$results/_logs" -maxdepth 1 -type f -name '*.log' -printf '%T@ %p\n' | sort -nr | sed -n '1,8p' | cut -d' ' -f2- | while IFS= read -r file; do
  echo "$file"
  tail -3 "$file"
done
