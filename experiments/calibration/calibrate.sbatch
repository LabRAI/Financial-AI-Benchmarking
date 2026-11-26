#!/bin/bash
# Calibrated-prompting control (ARR response). One GPU, about 10-15 minutes on the 8B model.
#
# Submit from the repo root on Endeavour (nlp_hiprio, account xiangren_1715):
#   mkdir -p logs && sbatch experiments/calibration/calibrate.sbatch
#
# nlp_hiprio has A100 nodes (c05-04, c05-05, c06-05) and RTX A6000 nodes. If the A100s are busy:
#   sbatch --gres=gpu:rtxa6000:1 experiments/calibration/calibrate.sbatch
# To use Discovery instead, override the three lines below on the command line:
#   sbatch --account=yzhao010_1245 --partition=gpu --gres=gpu:a100:1 experiments/calibration/calibrate.sbatch
#SBATCH --job-name=ff_calib
#SBATCH --account=xiangren_1715
#SBATCH --partition=nlp_hiprio
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/ff_calib_%j.out
#SBATCH --error=logs/ff_calib_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

# ---- Hugging Face cache on /scratch2 (model folders sit directly in hf_cache/) ----
export FF_HF_HOME=/scratch2/nimase/hf_cache
export FF_HF_OFFLINE=1                       # use the cache only; no downloads on the compute node
export FF_SCRATCH=/scratch2/nimase
source experiments/env.sh                    # sets HF_HOME=$FF_HF_HOME, HF_HUB_OFFLINE=1
export HF_HUB_CACHE=/scratch2/nimase/hf_cache
# The cache holds the 8B model under its original repo name. Same weights as
# meta-llama/Llama-3.1-8B-Instruct (Meta renamed the repo); the script checks it reproduces 0.740.
export FF_BASE="${FF_BASE:-meta-llama/Meta-Llama-3.1-8B-Instruct}"
export FF_GPUS="${FF_GPUS:-1}"

# CARC: conda comes from a module
if command -v module >/dev/null 2>&1; then module purge || true; module load conda || true; fi
if [[ -z "${FF_NO_CONDA:-}" ]] && command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate "$FF_CONDA_ENV" \
    || echo "conda env '$FF_CONDA_ENV' not found; using $(which python)"
fi
export PYTHONPATH="$FF_REPO/eval:${PYTHONPATH:-}"

# ---- preflight ----
nvidia-smi --query-gpu=name,memory.total --format=csv || true
python -c "import torch, transformers, sklearn, numpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| transformers', transformers.__version__)"
snap="$HF_HUB_CACHE/models--${FF_BASE//\//--}/snapshots"
ls "$snap" >/dev/null 2>&1 || { echo "model not in cache: $snap"; exit 3; }

python experiments/calibration/calibrate_3shot.py --run llama-3.1-8b-instruct "$@"
