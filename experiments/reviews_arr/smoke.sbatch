#!/usr/bin/env bash
#SBATCH --job-name=ff-arr-smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@180
#SBATCH --open-mode=append

set -Eeuo pipefail

source "${FF_REPO:-/scratch2/$USER/Financial-AI-Benchmarking-arr}/experiments/reviews_arr/runtime_env.sh"

on_requeue() {
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] USR1 received; requesting Slurm requeue" >&2
  if scontrol requeue "$SLURM_JOB_ID"; then
    exit 0
  fi
  echo "FATAL: Slurm requeue request failed" >&2
  exit 99
}
trap on_requeue USR1

echo "=== SMOKE START $(date -u) ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
python experiments/reviews_arr/preflight.py --repo "$FF_REPO" --require-cache

SMOKE_ROOT="$FF_ARR_SCRATCH/smoke/$SLURM_JOB_ID"
mkdir -p "$SMOKE_ROOT"

python analysis/reviews_g1_calibrated_prompting.py \
  --output "$SMOKE_ROOT/g1" \
  --pool-limit 600 \
  --max-val 30 \
  --max-test 30 \
  --offset-budgets 12,24 \
  --draws 1 \
  --batch-size 8 \
  --fresh

python analysis/reviews_g2_frozen_probe.py \
  --output "$SMOKE_ROOT/g2" \
  --max-train 120 \
  --max-val 60 \
  --max-test 60 \
  --budgets 30,all \
  --draws 1 \
  --batch-size 8 \
  --shard-size 64 \
  --max-iter 100 \
  --fresh

test -f "$SMOKE_ROOT/g1/DONE"
test -f "$SMOKE_ROOT/g2/DONE"
STATUS_DIR="$FF_REPO/results_v2/10_reviews/_status"
mkdir -p "$STATUS_DIR"
printf '%s\n' "$SMOKE_ROOT" > "$STATUS_DIR/smoke_${SLURM_JOB_ID}.DONE"
echo "=== SMOKE PASS $(date -u) ==="
