#!/usr/bin/env bash
# Run on the login node after reviewing priority-2 results.
set -Eeuo pipefail
source "${FF_REPO:-/scratch2/$USER/Financial-AI-Benchmarking-arr}/experiments/reviews_arr/runtime_env.sh"
source experiments/reviews_arr/post_g2/storage.sh
python -m pip check
python - <<'PY'
import datasets, peft, sentence_transformers
print('P3 packages:', datasets.__version__, peft.__version__, sentence_transformers.__version__)
PY
echo 'Caching public G5 encoder (no Hugging Face token needed):'
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 python - <<'PY'
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer
name = 'ProsusAI/finbert'
snapshot_download(repo_id=name, allow_patterns=[
    '*.json', '*.txt', '*.model', '*.safetensors', '*.bin', 'vocab.txt'])
AutoConfig.from_pretrained(name, local_files_only=True)
AutoTokenizer.from_pretrained(name, local_files_only=True)
print('G5 ENCODER CACHE PASS')
PY
echo 'G6 baseline adapter inventory:'
ckpt_root="${FF_G6_CKPT_ROOT:-$FF_WORK/checkpoints/01_baselines}"
[[ "$ckpt_root" == "/scratch2/$USER/"* ]] || { echo 'checkpoints must be on scratch2' >&2; exit 1; }
for method in instruct_fingpt biofinbert; do
  if [[ -f "$ckpt_root/$method/training_meta.json" && \
        ( -f "$ckpt_root/$method/adapter_model.safetensors" || -f "$ckpt_root/$method/adapter_model.bin" ) ]]; then
    echo "REUSE $ckpt_root/$method"
  else
    echo "RETRAIN $ckpt_root/$method"
  fi
done
