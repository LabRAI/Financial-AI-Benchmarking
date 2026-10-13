#!/usr/bin/env bash
set -Eeuo pipefail

REPO="${FF_REPO:-/scratch2/$USER/Financial-AI-Benchmarking-arr}"
ARR_SCRATCH="${FF_ARR_SCRATCH:-/scratch2/$USER/finfrontier_arr}"
VENV="${FF_ARR_VENV:-$ARR_SCRATCH/venv}"
HF_ROOT="${HF_HOME:-$ARR_SCRATCH/hf_home}"

[[ -d "/scratch2/$USER" && -w "/scratch2/$USER" ]] || {
  echo "FATAL: /scratch2/$USER is not mounted and writable" >&2
  exit 1
}
[[ "$REPO" == "/scratch2/$USER/"* && "$ARR_SCRATCH" == "/scratch2/$USER/"* && \
   "$VENV" == "/scratch2/$USER/"* && "$HF_ROOT" == "/scratch2/$USER/"* ]] || {
  echo "FATAL: repository, experiment scratch, venv, and HF cache must be under /scratch2/$USER" >&2
  exit 1
}

if [[ "${HF_TOKEN:-}" != hf_* || "${HF_TOKEN:-}" =~ [[:space:]] ]]; then echo "FATAL: invalid HF_TOKEN input" >&2; exit 1; fi
module load gcc/13.3.0 python/3.11.9
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

cd "$REPO"
git merge-base --is-ancestor 03093c17b3b34a92720a0928b34ac76afab98b5a HEAD || {
  echo "FATAL: this worktree is not based on source commit 03093c1" >&2
  exit 1
}

mkdir -p "$ARR_SCRATCH" "$HF_ROOT" "$HF_ROOT/hub" "$ARR_SCRATCH/tmp"
export TMPDIR="$ARR_SCRATCH/tmp"
export XDG_CACHE_HOME="$ARR_SCRATCH/xdg_cache"
export PIP_CACHE_DIR="$ARR_SCRATCH/pip_cache"
export HF_HOME="$HF_ROOT"
mkdir -p "$XDG_CACHE_HOME" "$PIP_CACHE_DIR"

if [[ ! -x "$VENV/bin/python" ]]; then
  python3 -m venv "$VENV"
fi

"$VENV/bin/python" -m pip install --upgrade pip setuptools wheel

# A clean CUDA 12.1 wheel avoids ABI conflicts with login-node Python packages and runs
# on both 40 GB and 80 GB CARC A100 nodes through the NVIDIA driver.
"$VENV/bin/python" -m pip install \
  --index-url https://download.pytorch.org/whl/cu121 \
  "torch==2.5.1"
"$VENV/bin/python" -m pip install -r experiments/reviews_arr/requirements.txt
"$VENV/bin/python" -m pip check

export FF_REPO="$REPO"
export FF_ARR_SCRATCH="$ARR_SCRATCH"
export FF_ARR_VENV="$VENV"
export HF_HOME="$HF_ROOT"
export HF_HUB_CACHE="$HF_ROOT/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
export HF_HUB_ENABLE_HF_TRANSFER=1

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "FATAL: HF_TOKEN is not exported." >&2
  echo "Read it silently, export it, and rerun this script." >&2
  exit 1
fi

hf_user=$("$VENV/bin/python" - <<'PY'
import os
from huggingface_hub import HfApi
print(HfApi(token=os.environ["HF_TOKEN"]).whoami()["name"])
PY
)
echo "Hugging Face token verified for: $hf_user"

"$VENV/bin/python" - <<'PY'
import os
from huggingface_hub import snapshot_download

cache = os.environ["HF_HUB_CACHE"]
token = os.environ["HF_TOKEN"]
for repo_id in (
    "meta-llama/Llama-3.1-8B-Instruct",
    "sentence-transformers/all-mpnet-base-v2",
):
    print(f"Downloading/verifying {repo_id}", flush=True)
    path = snapshot_download(
        repo_id=repo_id,
        cache_dir=cache,
        token=token,
        resume_download=True,
    )
    print(f"CACHE OK: {repo_id} -> {path}", flush=True)
PY

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
"$VENV/bin/python" experiments/reviews_arr/preflight.py --repo "$REPO" --require-cache
"$VENV/bin/python" experiments/reviews_arr/selftest.py

echo "SETUP PASS"
echo "VENV=$VENV"
echo "HF_HOME=$HF_HOME"
echo "You may now: unset HF_TOKEN"
