#!/usr/bin/env bash
#SBATCH --job-name=ff-arr-g3
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=05:00:00
#SBATCH --array=0-3%2

set -Eeuo pipefail
source "${FF_REPO:-/scratch2/$USER/Financial-AI-Benchmarking-arr}/experiments/reviews_arr/runtime_env.sh"
source experiments/reviews_arr/post_g2/storage.sh
export FF_BASE="${FF_BASE_8B:-meta-llama/Llama-3.1-8B-Instruct}"
case "${SLURM_ARRAY_TASK_ID:?}" in
  0) method=instruct_fingpt; held=tfns; branch=replicate/instruct-fingpt ;;
  1) method=instruct_fingpt; held=fiqa_2018; branch=replicate/instruct-fingpt ;;
  2) method=biofinbert; held=tfns; branch=replicate/biofinbert ;;
  3) method=biofinbert; held=fiqa_2018; branch=replicate/biofinbert ;;
  *) echo "bad array task" >&2; exit 2 ;;
esac
python - <<'PY'
from analysis.reviews_common import assert_a100
print(assert_a100())
PY
out="$FF_REPO/results_v2/10_reviews/g3_prior_shift/${method}_wo_${held}"
if [[ -f "$out/DONE" ]]; then
  echo "G3 already complete: $out"
  exit 0
fi
ckpt_root="${FF_G3_CKPT_ROOT:-$FF_WORK/checkpoints/04_loso}"
[[ "$ckpt_root" == "/scratch2/$USER/"* ]] || { echo "checkpoint root outside scratch2" >&2; exit 1; }
ckpt="$ckpt_root/${method}_wo_${held}"
if [[ ! -f "$ckpt/training_meta.json" || \
      ( ! -f "$ckpt/adapter_model.safetensors" && ! -f "$ckpt/adapter_model.bin" && \
        ! -f "$ckpt/model.safetensors" && ! -f "$ckpt/pytorch_model.bin" ) ]]; then
  echo "G3 RETRAIN: $ckpt"
  [[ -f "data/splits/loso_${held}/train.jsonl" && -f "data/splits/loso_${held}/val.jsonl" ]] || {
    echo "missing LOSO splits; run post_g2/setup.sh before submission" >&2
    exit 1
  }
  method_file="$FF_WORK/methods/${method}_${held}_g3.py"
  git show "origin/$branch:carc/method.py" > "$method_file"
  python eval/train_lora.py --method "$method_file" --out "$ckpt" \
    --base "${FF_BASE_8B:-meta-llama/Llama-3.1-8B-Instruct}" --seed 42 \
    --train "data/splits/loso_${held}/train.jsonl" \
    --val "data/splits/loso_${held}/val.jsonl"
else
  echo "G3 REUSE: $ckpt"
fi
python analysis/reviews_g3_prior_shift.py \
  --method "$method" --held-out "$held" --checkpoint "$ckpt" --batch-size 8
