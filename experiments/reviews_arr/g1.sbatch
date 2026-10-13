#!/usr/bin/env bash
#SBATCH --job-name=ff-arr-g1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@180
#SBATCH --open-mode=append

set -Eeuo pipefail

source "${FF_REPO:-/scratch2/$USER/Financial-AI-Benchmarking-arr}/experiments/reviews_arr/runtime_env.sh"

on_requeue() {
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] USR1 received; work is checkpointed; requeueing" >&2
  if scontrol requeue "$SLURM_JOB_ID"; then
    exit 0
  fi
  echo "FATAL: Slurm requeue request failed" >&2
  exit 99
}
trap on_requeue USR1

echo "=== G1 START $(date -u) ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
python analysis/reviews_g1_calibrated_prompting.py \
  --output "$FF_REPO/results_v2/10_reviews/g1_calibrated_prompting" \
  --batch-size 32 \
  --offset-budgets 100,300 \
  --draws 1,2,3
python experiments/reviews_arr/validate_results.py --scope g1
echo "=== G1 COMPLETE $(date -u) ==="
