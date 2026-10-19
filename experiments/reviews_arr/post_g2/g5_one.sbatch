#!/usr/bin/env bash
#SBATCH --job-name=ff-arr-g5
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --array=0-3%2

set -Eeuo pipefail
source "${FF_REPO:-/scratch2/$USER/Financial-AI-Benchmarking-arr}/experiments/reviews_arr/runtime_env.sh"
source experiments/reviews_arr/post_g2/storage.sh
case "${SLURM_ARRAY_TASK_ID:?}" in
  0) seed=42 ;; 1) seed=1 ;; 2) seed=2 ;; 3) seed=3 ;;
  *) echo "bad seed" >&2; exit 2 ;;
esac
python - <<'PY'
from analysis.reviews_common import assert_a100
print(assert_a100())
PY
export FF_BASE=ProsusAI/finbert
export FF_SEED="$seed"
export FF_CKPT="$FF_WORK/checkpoints/10_reviews/g5_small_encoder_s${seed}"
export PYTHONPATH="$FF_REPO/eval:${PYTHONPATH:-}"
out="$FF_REPO/results_v2/10_reviews/g5_small_encoder_s${seed}"
if [[ -f "$out/DONE" ]]; then
  echo "G5 already complete: $out"
  exit 0
fi
if [[ ! -f "$FF_CKPT/training_meta.json" ]]; then
  python eval/train_lora.py --recipe seqcls --full --select-best \
    --out "$FF_CKPT" --base "$FF_BASE" --precision bf16 \
    --train data/merged/merged.train.jsonl --val data/merged/merged.val.jsonl \
    --seed "$seed" --epochs 4 --bs 16 --lr 2e-5 --max-length 256
fi
python eval/evaluate.py --method experiments/reviews_arr/post_g2/small_encoder_method.py \
  --out "$FF_REPO/results_v2/10_reviews" --name "g5_small_encoder_s${seed}" \
  --test data/merged/merged.test.jsonl --batch-size 32
python eval/production.py --method experiments/reviews_arr/post_g2/small_encoder_method.py \
  --out "$FF_REPO/results_v2/10_reviews" --name "g5_small_encoder_s${seed}" \
  --test data/merged/merged.test.jsonl --n 500 --batch-sizes 1,8,32 \
  --gpu-cost-per-hour 1.50
python - <<'PY'
import json, os
from pathlib import Path
from analysis.reviews_common import atomic_write_text, load_jsonl
out = Path('results_v2/10_reviews') / f'g5_small_encoder_s{os.environ["FF_SEED"]}'
assert len(load_jsonl(out / 'predictions.jsonl')) == 2503
assert json.loads((out / 'production.json').read_text())['throughput_by_batch']['b32']['queries_per_sec'] > 0
atomic_write_text(out / 'DONE', 'G5 complete\n')
PY
