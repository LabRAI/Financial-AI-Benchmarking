#!/usr/bin/env bash
# Common runtime environment. Source this file; do not execute it directly.

set -Eeuo pipefail

module load gcc/13.3.0 python/3.11.9

export FF_REPO="${FF_REPO:-/scratch2/$USER/Financial-AI-Benchmarking-arr}"
export FF_ARR_SCRATCH="${FF_ARR_SCRATCH:-/scratch2/$USER/finfrontier_arr}"
export FF_ARR_VENV="${FF_ARR_VENV:-$FF_ARR_SCRATCH/venv}"

export HF_HOME="${HF_HOME:-$FF_ARR_SCRATCH/hf_home}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
export SENTENCE_TRANSFORMERS_HOME="${SENTENCE_TRANSFORMERS_HOME:-$HF_HOME/sentence_transformers}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$FF_ARR_SCRATCH/xdg_cache}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$FF_ARR_SCRATCH/pip_cache}"
export TMPDIR="$FF_ARR_SCRATCH/tmp"

for path in "$FF_REPO" "$FF_ARR_SCRATCH" "$FF_ARR_VENV" "$HF_HOME" \
  "$HF_HUB_CACHE" "$SENTENCE_TRANSFORMERS_HOME" "$XDG_CACHE_HOME" "$PIP_CACHE_DIR"; do
  if [[ "$path" != "/scratch2/$USER/"* ]]; then
    echo "FATAL: path must be under /scratch2/$USER: $path" >&2
    return 1 2>/dev/null || exit 1
  fi
done

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export NUMEXPR_NUM_THREADS="$OMP_NUM_THREADS"

mkdir -p "$FF_ARR_SCRATCH" "$HF_HOME" "$HF_HUB_CACHE" \
  "$SENTENCE_TRANSFORMERS_HOME" "$XDG_CACHE_HOME" "$PIP_CACHE_DIR" "$TMPDIR"

if [[ ! -x "$FF_ARR_VENV/bin/python" ]]; then
  echo "FATAL: missing virtual environment: $FF_ARR_VENV" >&2
  echo "Run: bash experiments/reviews_arr/setup_carc.sh" >&2
  return 1 2>/dev/null || exit 1
fi

export PATH="$FF_ARR_VENV/bin:$PATH"
cd "$FF_REPO"
