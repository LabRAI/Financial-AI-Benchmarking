#!/usr/bin/env bash
# Run ONE benchmark run end to end: (train if adapted) -> evaluate -> production.
#
#   experiments/run_one.sh <exp> <run_name> <method> [KEY=VAL ...]
#
#   exp       experiment family (results land in $FF_RESULTS/<exp>/<run_name>/)
#   run_name  unique within exp
#   method    a name from experiments/methods.tsv
#   KEY=VAL   environment overrides, e.g. FF_BASE=... FF_SEED=1 FF_PRECISION=int4
#             FF_TRAIN=<jsonl> FF_VAL=<jsonl> FF_TEST=<jsonl> FF_TRAIN_POOL=<jsonl>
#             FF_TRAIN_ARGS="--full"  (extra args for eval/train_lora.py)
#             FF_REUSE_CKPT=<exp>/<run>  (reuse another run's adapter instead of training)
#             FF_SKIP_PROD=1  FF_PROD_ONLY=1  FF_MAX_EXAMPLES=30  FF_GPUS=2
#             ICL_K=6 PALM_COT_PATHS=8 HAD_AGENTS=5 I_RAG_RL_K=3 ...
#
# The method file is extracted from its branch with `git show` (branches are the source of
# truth; nothing needs to be checked out). Set FF_METHOD_FILE=<path> to run a local file instead.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
cd "$FF_REPO"

EXP="${1:?exp}"; RUN="${2:?run_name}"; METHOD="${3:?method}"; shift 3
for kv in "$@"; do export "$kv"; done

# ---- conda (skip silently if not present, e.g. on a laptop) ----
if [[ -z "${FF_NO_CONDA:-}" ]] && command -v conda >/dev/null 2>&1; then
  # shellcheck disable=SC1090
  source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate "$FF_CONDA_ENV" || true
fi

# ---- look up the method ----
row="$(awk -F'\t' -v m="$METHOD" '$1==m {print; exit}' "$HERE/methods.tsv")"
[[ -n "$row" ]] || { echo "unknown method '$METHOD' (see experiments/methods.tsv)"; exit 2; }
BRANCH="$(cut -f2 <<<"$row")"; MFILE="$(cut -f3 <<<"$row")"; KLASS="$(cut -f4 <<<"$row")"

if [[ -n "${FF_METHOD_FILE:-}" ]]; then
  MPATH="$FF_METHOD_FILE"
else
  MPATH="$FF_WORK/methods/${METHOD}.py"
  ref="$BRANCH"; git rev-parse -q --verify "$ref" >/dev/null 2>&1 || ref="origin/$BRANCH"
  git show "$ref:$MFILE" > "$MPATH" || { echo "cannot read $MFILE from $BRANCH (git fetch --all?)"; exit 2; }
fi
export PYTHONPATH="$FF_REPO/eval:${PYTHONPATH:-}"

# ---- defaults ----
export FF_BASE="${FF_BASE:-$FF_BASE_8B}"
export FF_SEED="${FF_SEED:-42}"
# FF_PRECISION: unset = method default (bf16 for all but fingpt, which is 4-bit QLoRA)
export FF_DECODING="${FF_DECODING:-greedy}"
export FF_GPUS="${FF_GPUS:-1}"
export FF_TEST="${FF_TEST:-data/merged/merged.test.jsonl}"
export FF_TRAIN="${FF_TRAIN:-data/merged/merged.train.jsonl}"
export FF_VAL="${FF_VAL:-data/merged/merged.val.jsonl}"
export FF_TRAIN_POOL="${FF_TRAIN_POOL:-$FF_TRAIN}"     # demo/retrieval pool follows the train split (LOSO-safe)
OUT="$FF_RESULTS/$EXP"; mkdir -p "$OUT/$RUN"
LOG="$OUT/$RUN/run.log"
echo "=== $EXP/$RUN  method=$METHOD branch=$BRANCH file=$MFILE klass=$KLASS  $(date)" | tee -a "$LOG"
{ env | grep -E '^(FF_|ICL_K|PALM_COT|HAD_AGENTS|I_RAG_RL|SIX_PART|SLURM_JOB_ID|CUDA_VISIBLE)';
  echo "FF_METHOD=$METHOD"; echo "FF_KLASS=$KLASS"; echo "FF_BRANCH=$BRANCH"; echo "FF_MFILE=$MFILE"; } | sort > "$OUT/$RUN/run.env"

# ---- train (adapted methods only) ----
if [[ "$KLASS" == "adapted" ]]; then
  if [[ -n "${FF_REUSE_CKPT:-}" ]]; then
    export FF_CKPT="$FF_WORK/checkpoints/$FF_REUSE_CKPT"
    [[ -f "$FF_CKPT/training_meta.json" ]] || { echo "FF_REUSE_CKPT=$FF_REUSE_CKPT has no adapter yet"; exit 3; }
  else
    export FF_CKPT="${FF_CKPT:-$FF_WORK/checkpoints/$EXP/$RUN}"
    if [[ -n "${FF_SKIP_TRAIN:-}" ]]; then
      echo "--- FF_SKIP_TRAIN set; using whatever is at $FF_CKPT" | tee -a "$LOG"
    elif [[ ! -f "$FF_CKPT/training_meta.json" ]]; then
      echo "--- training -> $FF_CKPT" | tee -a "$LOG"
      # FF_TRAIN_PRECISION lets the adapter be trained in bf16 and later served quantized.
      python eval/train_lora.py --method "$MPATH" --out "$FF_CKPT" --base "$FF_BASE" \
        --seed "$FF_SEED" ${FF_PRECISION:+--precision "$FF_PRECISION"} \
        ${FF_TRAIN_PRECISION:+--precision "$FF_TRAIN_PRECISION"} \
        --train "$FF_TRAIN" --val "$FF_VAL" ${FF_TRAIN_ARGS:-} 2>&1 | tee -a "$LOG"
    else
      echo "--- adapter exists, skipping training: $FF_CKPT" | tee -a "$LOG"
    fi
  fi
  cp "$FF_CKPT/training_meta.json" "$OUT/$RUN/training_meta.json" 2>/dev/null || true
fi

# ---- evaluate ----
if [[ -z "${FF_PROD_ONLY:-}" ]]; then
  echo "--- evaluate" | tee -a "$LOG"
  python eval/evaluate.py --method "$MPATH" --name "$RUN" --out "$OUT" --test "$FF_TEST" \
    ${FF_MAX_EXAMPLES:+--max-examples "$FF_MAX_EXAMPLES"} 2>&1 | tee -a "$LOG"
fi

# ---- production ----
if [[ -z "${FF_SKIP_PROD:-}" ]]; then
  echo "--- production" | tee -a "$LOG"
  python eval/production.py --method "$MPATH" --name "$RUN" --out "$OUT" --test "$FF_TEST" \
    --gpu-cost-per-hour "$FF_GPU_COST" --gpus "$FF_GPUS" --n "$FF_PROD_N" \
    --batch-sizes "$FF_BATCH_SIZES" 2>&1 | tee -a "$LOG"
fi
touch "$OUT/$RUN/DONE"
echo "=== done $EXP/$RUN $(date)" | tee -a "$LOG"
