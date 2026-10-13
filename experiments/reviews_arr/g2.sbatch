#!/usr/bin/env bash
#SBATCH --job-name=ff-arr-g2-extract
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@180
#SBATCH --open-mode=append

set -Eeuo pipefail

source "${FF_REPO:-/scratch2/$USER/Financial-AI-Benchmarking-arr}/experiments/reviews_arr/runtime_env.sh"

on_requeue() {
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] USR1 received; embedding shards are checkpointed; requeueing" >&2
  if scontrol requeue "$SLURM_JOB_ID"; then
    exit 0
  fi
  echo "FATAL: Slurm requeue request failed" >&2
  exit 99
}
trap on_requeue USR1

echo "=== G2 START $(date -u) ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
python analysis/reviews_g2_frozen_probe.py \
  --output "$FF_REPO/results_v2/10_reviews/g2_frozen_probe" \
  --layers 8,16,24,32 \
  --budgets 100,300,1000,all \
  --draws 1,2,3 \
  --batch-size 32 \
  --shard-size 4096 \
  --extract-only
echo "=== G2 EMBEDDINGS COMPLETE $(date -u) ==="
