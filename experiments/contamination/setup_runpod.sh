#!/usr/bin/env bash
set -Eeuo pipefail

REPO=${REPO:-/workspace/Financial-AI-Benchmarking}
VENV=${VENV:-/workspace/ffvenv}
HF_CACHE=${HF_CACHE:-/root/hf_cache}

cd "$REPO"

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "STOP: HF_TOKEN is not exported" >&2
  exit 1
fi

python3 -m venv --system-site-packages "$VENV"
source "$VENV/bin/activate"
python -m pip install --upgrade pip setuptools wheel
python -m pip install --no-cache-dir -r experiments/contamination/requirements.txt
python -m pip check

mkdir -p "$HF_CACHE" /workspace/contamination_status /workspace/contamination_logs

export HF_HOME="$HF_CACHE"
export HF_HUB_CACHE="$HF_CACHE/hub"
export HUGGINGFACE_HUB_CACHE="$HF_CACHE/hub"
export HF_HUB_ENABLE_HF_TRANSFER=1

python - <<'PY'
import os
import torch
import transformers
from huggingface_hub import hf_hub_download

print("torch:", torch.__version__)
print("transformers:", transformers.__version__)
print("CUDA available:", torch.cuda.is_available())
print("GPU count:", torch.cuda.device_count())
assert torch.cuda.is_available(), "CUDA is unavailable"
assert torch.cuda.device_count() == 2, f"expected 2 GPUs, found {torch.cuda.device_count()}"
assert transformers.__version__ == "4.57.6"

for model in (
    "meta-llama/Llama-3.1-8B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
):
    path = hf_hub_download(model, "config.json", token=os.environ["HF_TOKEN"])
    print("ACCESS OK:", model, path)

for index in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(index)
    print(index, props.name, round(props.total_memory / 2**30, 1), "GiB")
    assert "A100" in props.name, f"GPU {index} is not an A100: {props.name}"
    assert props.total_memory >= 75 * 2**30, f"GPU {index} has less than 75 GiB"

print("ENVIRONMENT PASS")
PY

python analysis/contamination_mink.py preflight \
  --test data/merged/merged.test.jsonl \
  --pred-root results_v2/01_baselines \
  --strict-full \
  --json-out /workspace/contamination_status/preflight.json

echo "=== storage ==="
df -h / /workspace
echo "SETUP AND CPU PREFLIGHT PASS"
