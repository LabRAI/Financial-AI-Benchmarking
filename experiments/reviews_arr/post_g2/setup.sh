#!/usr/bin/env bash
# Run on a Discovery login node before submitting post-G2 jobs.
set -Eeuo pipefail
source "${FF_REPO:-/scratch2/$USER/Financial-AI-Benchmarking-arr}/experiments/reviews_arr/runtime_env.sh"
source experiments/reviews_arr/post_g2/storage.sh
for run in g1_calibrated_prompting g2_frozen_probe; do
  if [[ ! -f "$FF_REPO/results_v2/10_reviews/$run/DONE" ]]; then
    echo "Wait for $run/DONE before changing the shared G1/G2 Python environment" >&2
    exit 1
  fi
done
python -m pip install --no-input 'peft==0.20.0' 'datasets==3.6.0'
python -m pip check
python - <<'PY'
import importlib.metadata as m
for name in ('torch', 'transformers', 'peft', 'datasets', 'numpy'):
    print(f'{name}={m.version(name)}')
PY
for method in instruct_fingpt biofinbert; do
  case "$method" in
    instruct_fingpt) source_branch=replicate/instruct-fingpt; source_file=carc/method.py ;;
    biofinbert) source_branch=replicate/biofinbert; source_file=carc/method.py ;;
  esac
  git show "origin/$source_branch:$source_file" >/dev/null || {
    echo "missing method source: origin/$source_branch:$source_file" >&2
    exit 1
  }
done
python - <<'PY'
from pathlib import Path
from analysis.reviews_common import load_jsonl
root = Path('results_v2')
for method in ('instruct_fingpt', 'biofinbert'):
    for source in ('tfns', 'fiqa_2018'):
        assert (root / '04_loso' / f'{method}_wo_{source}' / 'quality.json').is_file()
for method in ('clustering_icl', 'six_part_prompt', 'llama_rag', 'palm_cot',
               'had', 'untuned_base', 'instruct_fingpt', 'fingpt', 'i_rag_rl',
               'finllama', 'luo_gong_sft', 'luo_gong_classhead', 'biofinbert', 'finbert_lc'):
    assert len(load_jsonl(root / '01_baselines' / method / 'predictions.jsonl')) == 2503
print('POST-G2 PREFLIGHT PASS')
PY
python pipeline/make_splits.py --loso tfns
python pipeline/make_splits.py --loso fiqa_2018
echo 'G3 adapter inventory on scratch2:'
ckpt_root="${FF_G3_CKPT_ROOT:-$FF_WORK/checkpoints/04_loso}"
[[ "$ckpt_root" == "/scratch2/$USER/"* ]] || { echo "G3 root not under scratch2: $ckpt_root" >&2; exit 1; }
for method in instruct_fingpt biofinbert; do
  for source in tfns fiqa_2018; do
    dir="$ckpt_root/${method}_wo_${source}"
    if [[ -f "$dir/training_meta.json" && ( -f "$dir/adapter_model.safetensors" || \
          -f "$dir/adapter_model.bin" || -f "$dir/model.safetensors" || -f "$dir/pytorch_model.bin" ) ]]; then
      echo "REUSE $dir"
    else
      echo "RETRAIN $dir (original weights not present here)"
    fi
  done
done
