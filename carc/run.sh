#!/bin/bash
#SBATCH --job-name=i_rag_rl
#SBATCH --partition=gpu
#SBATCH --account=vsharan_1861
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --time=3:00:00
#SBATCH --output=logs/i_rag_rl_%j.out
#SBATCH --error=logs/i_rag_rl_%j.err
# Verify partition/gres against current CARC docs (may be `--gres=gpu:1 --constraint=a100`).
# One A100 40GB — same card for every method so timings compare.
# SUBMIT FROM THE REPO ROOT:   cd <repo> && mkdir -p logs && sbatch carc/run.sh

set -e
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
CKPT_DIR="${CKPT_DIR:-checkpoints}"                  # run from the repo root, not carc/

module purge
# (modules not needed — conda torch bundles its own CUDA)
source ~/.bashrc
conda activate finfrontier                         # torch, transformers, peft, accelerate, datasets, sentence-transformers, scikit-learn

# Load Llama-3.1-8B from your scratch HF cache (ungated NousResearch mirror; must already be downloaded there).
export HF_HOME=/scratch1/dwoetzel/hf_cache
# export HF_HUB_OFFLINE=1                           # uncomment once the 8B weights are cached

mkdir -p logs checkpoints results
LLAMA=NousResearch/Meta-Llama-3.1-8B-Instruct

# 1) Instruction-tuning stage ("I"): LoRA SFT of Llama-3.1-8B on the unified control set.
#    (RAG context is NOT added during training -- plain SFT; RAG is applied at inference.)
_T0=$(date +%s)
python carc/train_lora_sft.py --base "$LLAMA" --out $CKPT_DIR/i_rag_rl
export METHOD_TRAIN_GPU_HOURS=$(awk "BEGIN{printf \"%.4f\", ($(date +%s)-$_T0)/3600}")

# 2) Point method.py at the base + adapter; record training GPU-hours for the cost curve
#    (or read elapsed from `sacct -j $SLURM_JOB_ID --format=Elapsed`).
export LLAMA_BASE="$LLAMA"
export METHOD_CKPT=$CKPT_DIR/i_rag_rl
# export METHOD_TRAIN_GPU_HOURS=1.5

# 3) One run -> unified results + free per-source slice + production readiness.
#    method.py adds the RAG stage (top-k=3 retrieval from data/merged/merged.train.jsonl).
#    The market-feedback RL source-weighting stage is reduced out -- see carc/README.md.
python eval/evaluate.py   --method carc/method.py --name i_rag_rl
python eval/production.py --method carc/method.py --name i_rag_rl --gpu-cost-per-hour 1.50

echo "I-RAG-RL done. Results in results/i_rag_rl/."
