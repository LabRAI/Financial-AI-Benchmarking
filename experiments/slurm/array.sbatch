#!/bin/bash
# Generic job array: one line of a manifest per task.
#   sbatch --array=1-N%8 --export=ALL,MANIFEST=experiments/manifests/01_baselines.tsv experiments/slurm/array.sbatch
# Resource lines below are the 1-GPU profile; submit.sh rewrites them for 2-GPU manifests.
#SBATCH --job-name=ff
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --time=14:00:00
#SBATCH --output=logs/ff_%A_%a.out
#SBATCH --error=logs/ff_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source experiments/env.sh
: "${MANIFEST:?set MANIFEST=<manifest.tsv>}"
line="$(grep -v '^#' "$MANIFEST" | sed -n "${SLURM_ARRAY_TASK_ID}p")"
[[ -n "$line" ]] || { echo "no line $SLURM_ARRAY_TASK_ID in $MANIFEST"; exit 1; }
IFS=$'\t' read -r exp run method gpus overrides <<<"$line"
echo "task $SLURM_ARRAY_TASK_ID: $exp $run $method gpus=$gpus  [$overrides]"
ov=()
if [[ -n "${overrides:-}" ]]; then IFS='|' read -ra ov <<<"$overrides"; fi     # KEY=VAL|KEY=VAL
if [[ -f "$FF_RESULTS/$exp/$run/DONE" ]]; then echo "already DONE, skipping"; exit 0; fi
bash experiments/run_one.sh "$exp" "$run" "$method" FF_GPUS="$gpus" "${ov[@]}"
