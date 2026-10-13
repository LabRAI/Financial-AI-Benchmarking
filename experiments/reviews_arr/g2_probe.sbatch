#!/usr/bin/env bash
#SBATCH --job-name=ff-arr-g2-probe
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@180
#SBATCH --open-mode=append

set -Eeuo pipefail
source "${FF_REPO:-/scratch2/$USER/Financial-AI-Benchmarking-arr}/experiments/reviews_arr/runtime_env.sh"

on_requeue() {
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] USR1 received; requeueing CPU probe" >&2
  if scontrol requeue "$SLURM_JOB_ID"; then
    exit 0
  fi
  exit 99
}
trap on_requeue USR1

echo "=== G2 CPU PROBE START $(date -u) ==="
python analysis/reviews_g2_frozen_probe.py \
  --output "$FF_REPO/results_v2/10_reviews/g2_frozen_probe" \
  --layers 8,16,24,32 \
  --budgets 100,300,1000,all \
  --draws 1,2,3 \
  --probe-only
python experiments/reviews_arr/validate_results.py --scope g2
echo "=== G2 COMPLETE $(date -u) ==="
