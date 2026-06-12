#!/bin/bash
#SBATCH --job-name=six_part_prompt
#SBATCH --partition=gpu
#SBATCH --account=vsharan_1861
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --time=2:00:00
#SBATCH --output=logs/six_part_prompt_%j.out
#SBATCH --error=logs/six_part_prompt_%j.err
# Verify partition/gres against current CARC docs (may be `--gres=gpu:1 --constraint=a100`).
# One A100 40GB — same card for every method so timings compare.
# SUBMIT FROM THE REPO ROOT:   cd <repo> && mkdir -p logs && sbatch carc/run.sh

set -e
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

module purge
# (modules not needed — conda torch bundles its own CUDA)
source ~/.bashrc
conda activate finfrontier                         # torch, transformers, scikit-learn, numpy

# Load Llama-3.1-8B from your scratch HF cache (ungated NousResearch mirror; must already be downloaded there).
export HF_HOME=/scratch1/dwoetzel/hf_cache
# export HF_HUB_OFFLINE=1                           # uncomment once the 8B weights are cached

mkdir -p logs results
LLAMA=NousResearch/Meta-Llama-3.1-8B-Instruct

# Prompt-opt method: NO training. The frozen shared base is held fixed; only the
# six-part Financial Attribute Prompt is "the method". TRAINING_GPU_HOURS stays 0.
export LLAMA_BASE="$LLAMA"

# One run -> unified results + free per-source slice + production readiness.
python eval/evaluate.py   --method carc/method.py --name six_part_prompt
python eval/production.py --method carc/method.py --name six_part_prompt --gpu-cost-per-hour 1.50

echo "Six-part Prompt done. Results in results/six_part_prompt/."
