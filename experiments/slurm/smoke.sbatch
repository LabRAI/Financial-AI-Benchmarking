#!/bin/bash
# Smoke test: every method file, tiny model, 30 examples, 4 training steps. ~15-25 min on one A100.
# Every other job in submit_all.sh depends on this finishing with exit 0.
#SBATCH --job-name=ff_smoke
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=1:30:00
#SBATCH --output=logs/ff_smoke_%j.out
#SBATCH --error=logs/ff_smoke_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
bash experiments/smoke.sh
