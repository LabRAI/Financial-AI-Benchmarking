#!/usr/bin/env bash
#SBATCH --job-name=ff-arr-a5
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00

set -Eeuo pipefail
source "${FF_REPO:-/scratch2/$USER/Financial-AI-Benchmarking-arr}/experiments/reviews_arr/runtime_env.sh"
source experiments/reviews_arr/post_g2/storage.sh
python analysis/reviews_a5_timing.py
