#!/usr/bin/env bash
# Shared environment for every FinFrontier experiment. Sourced by run_one.sh and the sbatch files.
# Override anything by exporting it before you call submit_all.sh / run_one.sh.

# ---- repo root (works from any cwd inside the clone) ----
if [[ -z "${FF_REPO:-}" ]]; then
  FF_REPO="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel 2>/dev/null || pwd)"
fi
export FF_REPO

# ---- cluster ----
export FF_SLURM_ACCOUNT="${FF_SLURM_ACCOUNT:-YOUR_SLURM_ACCOUNT}"
export FF_SLURM_PARTITION="${FF_SLURM_PARTITION:-gpu}"
export FF_SLURM_GRES1="${FF_SLURM_GRES1:-gpu:a100:1}"       # one A100 (40 GB)
export FF_SLURM_GRES2="${FF_SLURM_GRES2:-gpu:a100:2}"       # two A100s (70B int4, 8B full-FT)
export FF_SBATCH_EXTRA="${FF_SBATCH_EXTRA:-}"               # e.g. "--constraint=a100-40g" to pin one node type
export FF_CONDA_ENV="${FF_CONDA_ENV:-finfrontier}"

# ---- storage (scratch, not home: checkpoints are GBs) ----
export FF_SCRATCH="${FF_SCRATCH:-/scratch1/$USER}"
export FF_HF_HOME="${FF_HF_HOME:-$FF_SCRATCH/hf_cache}"
export FF_WORK="${FF_WORK:-$FF_SCRATCH/ffwork}"               # checkpoints/, methods/, logs/
export FF_RESULTS="${FF_RESULTS:-$FF_REPO/results_v2}"         # committed to git when done
export HF_HOME="$FF_HF_HOME"
export HF_HUB_OFFLINE="${FF_HF_OFFLINE:-0}"     # set FF_HF_OFFLINE=1 once every model is cached (compute nodes without network)
export TOKENIZERS_PARALLELISM=false

# ---- models ----
# If your HF account is not approved for the gated meta-llama repos, set
#   export FF_BASE_8B=NousResearch/Meta-Llama-3.1-8B-Instruct   (identical weights, ungated)
export FF_BASE_8B="${FF_BASE_8B:-meta-llama/Llama-3.1-8B-Instruct}"
export FF_BASE_1B="${FF_BASE_1B:-meta-llama/Llama-3.2-1B-Instruct}"
export FF_BASE_3B="${FF_BASE_3B:-meta-llama/Llama-3.2-3B-Instruct}"
export FF_BASE_70B="${FF_BASE_70B:-meta-llama/Llama-3.1-70B-Instruct}"
export FF_BASE_QWEN="${FF_BASE_QWEN:-Qwen/Qwen2.5-7B-Instruct}"
export FF_BASE_MISTRAL="${FF_BASE_MISTRAL:-mistralai/Mistral-7B-Instruct-v0.3}"
export FF_SMOKE_BASE="${FF_SMOKE_BASE:-HuggingFaceTB/SmolLM2-135M-Instruct}"

# ---- protocol constants (do not vary per method) ----
export FF_GPU_COST="${FF_GPU_COST:-1.50}"      # $/A100-hour used for every cost number
export FF_PROD_N="${FF_PROD_N:-500}"           # latency sweep size
export FF_BATCH_SIZES="${FF_BATCH_SIZES:-1,8,32}"
export FF_SUBSET="${FF_SUBSET:-$FF_REPO/data_subset_800.jsonl}"   # stratified 801-record test subset

mkdir -p "$FF_WORK"/{checkpoints,methods,logs} "$FF_RESULTS" 2>/dev/null || true
