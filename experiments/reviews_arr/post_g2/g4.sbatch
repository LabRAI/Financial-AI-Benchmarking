#!/usr/bin/env bash
#SBATCH --job-name=ff-arr-g4
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00

set -Eeuo pipefail
source "${FF_REPO:-/scratch2/$USER/Financial-AI-Benchmarking-arr}/experiments/reviews_arr/runtime_env.sh"
source experiments/reviews_arr/post_g2/storage.sh
export FF_BASE="${FF_BASE_8B:-meta-llama/Llama-3.1-8B-Instruct}"

out="$FF_REPO/results_v2/10_reviews/g4_sentfin_three_shot"
if [[ -f "$out/DONE" ]]; then
  echo "G4 already complete: $out"
  exit 0
fi
python - <<'PY'
from analysis.reviews_common import assert_a100
print(assert_a100())
PY
export PYTHONPATH="$FF_REPO/eval:${PYTHONPATH:-}"
export FF_G4_DEMO_MANIFEST="$out/demo_manifest.json"
python eval/evaluate.py \
  --method experiments/reviews_arr/post_g2/sentfin_three_shot_method.py \
  --name g4_sentfin_three_shot --out "$FF_REPO/results_v2/10_reviews" \
  --test data/merged/merged.test.jsonl --batch-size 8
python - <<'PY'
import json
from pathlib import Path
from analysis.reviews_common import atomic_write_text, load_jsonl
out = Path('results_v2/10_reviews/g4_sentfin_three_shot')
rows = load_jsonl(out / 'predictions.jsonl')
reference = load_jsonl('data/merged/merged.test.jsonl')
assert len(rows) == len(reference) == 2503
assert [r['id'] for r in rows] == [r['id'] for r in reference]
q = json.loads((out / 'quality.json').read_text())
assert all(s in q['per_source'] for s in ('financial_phrasebank', 'sentfin_1_0'))
assert json.loads((out / 'demo_manifest.json').read_text())['source'] == 'sentfin_1_0'
atomic_write_text(out / 'DONE', 'G4 complete\n')
print('G4 FPB F1:', q['per_source']['financial_phrasebank']['macro_f1'])
print('G4 pooled F1:', q['macro_f1'])
PY
