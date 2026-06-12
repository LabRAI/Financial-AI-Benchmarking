#!/bin/bash
#SBATCH --job-name=biofinbert
#SBATCH --partition=gpu
#SBATCH --account=vsharan_1861
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --time=2:00:00
#SBATCH --output=logs/biofinbert_%j.out
#SBATCH --error=logs/biofinbert_%j.err
# Verify partition/gres against current CARC docs (may be `--gres=gpu:1 --constraint=a100`).
# One A100 40GB — same card for every method so timings compare.
# SUBMIT FROM THE REPO ROOT:   cd <repo> && mkdir -p logs && sbatch carc/run.sh

set -e
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
CKPT_DIR="${CKPT_DIR:-checkpoints}"                  # run from the repo root, not carc/

module purge
# (modules not needed — conda torch bundles its own CUDA)
source ~/.bashrc
conda activate finfrontier                         # torch, transformers, peft, accelerate, datasets, scikit-learn

# Load Llama-3.1-8B from your scratch HF cache (ungated NousResearch mirror; must already be downloaded there).
export HF_HOME=/scratch1/dwoetzel/hf_cache
# export HF_HUB_OFFLINE=1                           # uncomment once the 8B weights are cached

mkdir -p logs checkpoints results
LLAMA=NousResearch/Meta-Llama-3.1-8B-Instruct

# 1) Fine-tune BioFinBERT (LoRA seq-cls on Llama-3.1-8B) on the unified control set.
#    NO synthetic augmentation (that is FinBERT-LC's trick) -- see carc/README.md.
_T0=$(date +%s)
python carc/train_biofinbert.py --base "$LLAMA" --out $CKPT_DIR/biofinbert
export BIOFINBERT_TRAIN_GPU_HOURS=$(awk "BEGIN{printf \"%.4f\", ($(date +%s)-$_T0)/3600}")

# 2) Point method.py at the base + adapter; record training GPU-hours for the cost curve
#    (or read elapsed from `sacct -j $SLURM_JOB_ID --format=Elapsed`).
export LLAMA_BASE="$LLAMA"
export BIOFINBERT_CKPT=$CKPT_DIR/biofinbert
# export BIOFINBERT_TRAIN_GPU_HOURS=1.0

# 3) One run -> unified results + free per-source slice + production readiness.
python eval/evaluate.py   --method carc/method.py --name biofinbert
python eval/production.py --method carc/method.py --name biofinbert --gpu-cost-per-hour 1.50

echo "BioFinBERT done. Results in results/biofinbert/."
