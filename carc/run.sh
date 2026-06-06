#!/bin/bash
#SBATCH --job-name=palm_cot
#SBATCH --account=xiangren_1715
#SBATCH --partition=nlp_hiprio
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --time=16:00:00
#SBATCH --output=logs/palm_cot_%j.out
#SBATCH --error=logs/palm_cot_%j.err
# Verify partition/gres against current CARC docs. One A100 40GB, same as every method.
# SUBMIT FROM THE REPO ROOT:   cd <repo> && mkdir -p logs && sbatch carc/run.sh

set -e
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"                   # run from the repo root, not carc/

module purge
# (modules not needed — conda torch bundles its own CUDA)
source ~/.bashrc
conda activate finfrontier                         # torch, transformers, accelerate

export HF_HOME=/scratch1/nimase/hf_cache           # Llama-3.1-8B loads from your scratch cache
# export HF_HUB_OFFLINE=1                           # uncomment once the 8B weights are cached

mkdir -p logs results
export LLAMA_BASE=meta-llama/Llama-3.1-8B-Instruct
export PALM_COT_PATHS=8                             # self-consistency paths; lower to 5 to cut compute

# Inference method — NO training step.
# NOTE: 8 paths x 2,503 test sentences = ~20k generations; a few hours on one A100.
python eval/evaluate.py   --method carc/method.py --name palm_cot

# Production timing on a sample is enough (each call = 8 generations x 3 reps):
python eval/production.py --method carc/method.py --name palm_cot --gpu-cost-per-hour 1.50 --n 200

echo "PaLM CoT done. Results in results/palm_cot/."
