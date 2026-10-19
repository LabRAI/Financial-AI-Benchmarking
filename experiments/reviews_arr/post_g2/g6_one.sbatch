#!/usr/bin/env bash
#SBATCH --job-name=ff-arr-g6
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=05:00:00
#SBATCH --array=0-1%1

set -Eeuo pipefail
source "${FF_REPO:-/scratch2/$USER/Financial-AI-Benchmarking-arr}/experiments/reviews_arr/runtime_env.sh"
source experiments/reviews_arr/post_g2/storage.sh
case "${SLURM_ARRAY_TASK_ID:?}" in
  0) method=instruct_fingpt; branch=replicate/instruct-fingpt ;;
  1) method=biofinbert; branch=replicate/biofinbert ;;
  *) echo "bad array task" >&2; exit 2 ;;
esac
python - <<'PY'
from analysis.reviews_common import assert_a100
print(assert_a100())
PY
export FF_BASE="${FF_BASE_8B:-meta-llama/Llama-3.1-8B-Instruct}"
export PYTHONPATH="$FF_REPO/eval:${PYTHONPATH:-}"
ckpt_root="${FF_G6_CKPT_ROOT:-$FF_WORK/checkpoints/01_baselines}"
[[ "$ckpt_root" == "/scratch2/$USER/"* ]] || { echo "G6 checkpoints must be on scratch2" >&2; exit 1; }
ckpt="$ckpt_root/$method"
merged="$FF_WORK/checkpoints/10_reviews/g6_merged_${method}"
out="$FF_REPO/results_v2/10_reviews/g6_merged_${method}"
if [[ -f "$out/DONE" ]]; then
  echo "G6 already complete: $out"
  exit 0
fi
method_file="$FF_WORK/methods/${method}_g6.py"
git show "origin/$branch:carc/method.py" > "$method_file"
if [[ ! -f "$ckpt/training_meta.json" || \
      ( ! -f "$ckpt/adapter_model.safetensors" && ! -f "$ckpt/adapter_model.bin" ) ]]; then
  echo "G6 RETRAIN baseline adapter: $ckpt"
  python eval/train_lora.py --method "$method_file" --out "$ckpt" \
    --base "$FF_BASE" --seed 42 \
    --train data/merged/merged.train.jsonl --val data/merged/merged.val.jsonl
else
  echo "G6 REUSE baseline adapter: $ckpt"
fi
mkdir -p "$out"
export FF_CKPT="$ckpt"
if [[ ! -f "$out/unmerged/quality.json" ]]; then
  python eval/evaluate.py --method "$method_file" --name unmerged --out "$out" \
    --test data/merged/merged.test.jsonl --batch-size 8
fi
python analysis/reviews_g6_merge.py --method "$method" --source "$ckpt" --dest "$merged"
export FF_CKPT="$merged"
python eval/evaluate.py --method "$method_file" --name merged --out "$out" \
  --test data/merged/merged.test.jsonl --batch-size 8
python eval/production.py --method "$method_file" --name merged --out "$out" \
  --test data/merged/merged.test.jsonl --n 500 --batch-sizes 1,8,32 \
  --gpu-cost-per-hour 1.50
python - <<'PY'
import json, os
from pathlib import Path
from analysis.reviews_common import atomic_json, atomic_write_text, load_jsonl
method = ('instruct_fingpt' if os.environ['SLURM_ARRAY_TASK_ID'] == '0' else 'biofinbert')
out = Path('results_v2/10_reviews') / f'g6_merged_{method}'
plain = load_jsonl(out / 'unmerged/predictions.jsonl')
merged = load_jsonl(out / 'merged/predictions.jsonl')
assert len(plain) == len(merged) == 2503
assert [r['id'] for r in plain] == [r['id'] for r in merged]
f1_plain = json.loads((out / 'unmerged/quality.json').read_text())['macro_f1']
f1_merged = json.loads((out / 'merged/quality.json').read_text())['macro_f1']
diff = abs(f1_plain - f1_merged)
atomic_json(out / 'comparison.json', {'f1_unmerged': f1_plain, 'f1_merged': f1_merged,
                                      'abs_f1_diff': diff, 'disagreements': sum(
                                          a['pred'] != b['pred'] for a,b in zip(plain,merged))})
if diff > 0.005:
    raise RuntimeError(f'merged model F1 changed by {diff:.4f}; inspect comparison.json')
atomic_write_text(out / 'DONE', 'G6 merged serving complete\n')
PY
