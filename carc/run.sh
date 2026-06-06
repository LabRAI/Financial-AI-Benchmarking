#!/bin/bash
#SBATCH --job-name=instruct_fingpt
#SBATCH --account=xiangren_1715
#SBATCH --partition=nlp_hiprio
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --time=16:00:00
#SBATCH --output=logs/instruct_fingpt_%j.out
#SBATCH --error=logs/instruct_fingpt_%j.err
# Verify partition/gres against current CARC docs. One A100 40GB, same as every method.
# SUBMIT FROM THE REPO ROOT:   cd <repo> && mkdir -p logs && sbatch carc/run.sh

set -e
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"                   # run from the repo root, not carc/

module purge
# (modules not needed — conda torch bundles its own CUDA)
source ~/.bashrc
conda activate finfrontier                         # torch, transformers, peft, accelerate, datasets

export HF_HOME=/scratch1/nimase/hf_cache           # Llama-3.1-8B loads from your scratch cache
# export HF_HUB_OFFLINE=1                           # uncomment once the 8B weights are cached

mkdir -p logs checkpoints results
LLAMA=meta-llama/Llama-3.1-8B-Instruct

# 1) LoRA instruction-tuning of Llama-3.1-8B on the unified control set.
_T0=$(date +%s)
python carc/train_lora_sft.py --base "$LLAMA" --out checkpoints/instruct_fingpt
export METHOD_TRAIN_GPU_HOURS=$(awk "BEGIN{printf \"%.4f\", ($(date +%s)-$_T0)/3600}")

# 2) Point method.py at the base + adapter; record training GPU-hours for the cost curve.
export LLAMA_BASE="$LLAMA"
export METHOD_CKPT=checkpoints/instruct_fingpt
# export METHOD_TRAIN_GPU_HOURS=1.5

# 3) One run -> unified results + free per-source slice + production readiness.
python eval/evaluate.py   --method carc/method.py --name instruct_fingpt
python eval/production.py --method carc/method.py --name instruct_fingpt --gpu-cost-per-hour 1.50

echo "Instruct-FinGPT done. Results in results/instruct_fingpt/."
