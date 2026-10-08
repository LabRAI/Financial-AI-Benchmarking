#!/usr/bin/env bash
set -Eeuo pipefail

REPO=${REPO:-/workspace/Financial-AI-Benchmarking}
VENV=${VENV:-/workspace/ffvenv}
OUT="$REPO/results_v2/09_contamination"
TEST="$REPO/data/merged/merged.test.jsonl"
PRED_ROOT="$REPO/results_v2/01_baselines"
PY="$REPO/analysis/contamination_mink.py"
STATUS=/workspace/contamination_status
LOGS=/workspace/contamination_logs
PROGRESS="$STATUS/progress.log"
FAILURES="$STATUS/failures.log"
LOCK="$STATUS/launcher.lock"

mkdir -p "$STATUS" "$LOGS" "$OUT"
touch "$PROGRESS" "$FAILURES"

log() {
  printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" | tee -a "$PROGRESS"
}

fail() {
  rc=$?
  log "FAIL rc=$rc line=${BASH_LINENO[0]} command=$BASH_COMMAND"
  printf '[%s] rc=%s line=%s command=%s\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$rc" "${BASH_LINENO[0]}" "$BASH_COMMAND" \
    >> "$FAILURES"
  touch "$OUT/ABORTED"
  exit "$rc"
}
trap fail ERR

exec 9>"$LOCK"
flock -n 9 || { echo "Another contamination launcher is already running" >&2; exit 1; }

cd "$REPO"
source "$VENV/bin/activate"

[[ -f /workspace/contamination_smoke/SMOKE_PASS ]] || {
  log "FATAL smoke gate has not passed"
  exit 1
}
CURRENT_CODE_SHA=$(sha256sum "$PY" | cut -d' ' -f1)
SMOKE_CODE_SHA=$(cat /workspace/contamination_smoke/CODE_SHA256 2>/dev/null || true)
[[ "$SMOKE_CODE_SHA" == "$CURRENT_CODE_SHA" ]] || {
  log "FATAL smoke gate belongs to a different code version"
  exit 1
}
[[ ! -f "$OUT/DONE" ]] || {
  log "Already complete: $OUT/DONE exists"
  exit 0
}

if [[ -f "$OUT/run.env" ]]; then
  PRIOR_CODE_SHA=$(awk -F= '$1=="CODE_SHA256"{print $2}' "$OUT/run.env")
  [[ -z "$PRIOR_CODE_SHA" || "$PRIOR_CODE_SHA" == "$CURRENT_CODE_SHA" ]] || {
    log "FATAL incomplete output belongs to a different code version"
    exit 1
  }
fi

export HF_HOME=${HF_HOME:-/root/hf_cache}
export HF_HUB_CACHE=${HF_HUB_CACHE:-$HF_HOME/hub}
export HUGGINGFACE_HUB_CACHE=${HUGGINGFACE_HUB_CACHE:-$HF_HUB_CACHE}
export HF_HUB_ENABLE_HF_TRANSFER=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8

rm -f "$OUT/ABORTED"

python "$PY" preflight \
  --test "$TEST" \
  --pred-root "$PRED_ROOT" \
  --strict-full \
  --json-out "$OUT/preflight.json" \
  > "$LOGS/full_preflight.log" 2>&1

{
  echo "GIT_COMMIT=$(git rev-parse HEAD)"
  echo "RUN_STARTED_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "LLAMA_MODEL=meta-llama/Llama-3.1-8B-Instruct"
  echo "QWEN_MODEL=Qwen/Qwen2.5-7B-Instruct"
  echo "MIN_K_PERCENT=20"
  echo "SCORING_BATCH_SIZE=32"
  echo "PARAPHRASE_BATCH_SIZE=32"
  echo "SEED=42"
  echo "TEST_FILE=data/merged/merged.test.jsonl"
  echo "TRANSFORMERS_VERSION=$(python -c 'import transformers; print(transformers.__version__)')"
  echo "TORCH_VERSION=$(python -c 'import torch; print(torch.__version__)')"
  echo "CODE_SHA256=$CURRENT_CODE_SHA"
  echo "PARAPHRASE_PROMPT=Rewrite this sentence in different words, keeping the meaning and roughly the same length. Output only the rewritten sentence."
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | sed 's/^/GPU=/'
} > "$OUT/run.env"

log "LAUNCH commit=$(git rev-parse HEAD)"
log "START original Min-K scoring physical_gpu=0"
CUDA_VISIBLE_DEVICES=0 python "$PY" score \
  --input "$TEST" \
  --text-field text \
  --out "$OUT/original_scores.jsonl" \
  --batch-size 32 \
  > "$LOGS/original_score.log" 2>&1 &
P0=$!

log "START Qwen paraphrasing physical_gpu=1"
CUDA_VISIBLE_DEVICES=1 python "$PY" paraphrase \
  --input "$TEST" \
  --out "$OUT/paraphrases.jsonl" \
  --batch-size 32 \
  > "$LOGS/paraphrase.log" 2>&1 &
P1=$!

log "PIDS original=$P0 paraphrase=$P1"
rc0=0
rc1=0
wait "$P0" || rc0=$?
[[ "$rc0" -eq 0 ]] && log "DONE original Min-K scoring" || log "FAILED original scoring rc=$rc0"
wait "$P1" || rc1=$?
[[ "$rc1" -eq 0 ]] && log "DONE Qwen paraphrasing" || log "FAILED paraphrasing rc=$rc1"
if [[ "$rc0" -ne 0 || "$rc1" -ne 0 ]]; then
  exit 1
fi

log "START paraphrase Min-K scoring physical_gpu=0"
CUDA_VISIBLE_DEVICES=0 python "$PY" score \
  --input "$OUT/paraphrases.jsonl" \
  --text-field paraphrase \
  --out "$OUT/paraphrase_scores.jsonl" \
  --batch-size 32 \
  > "$LOGS/paraphrase_score.log" 2>&1
log "DONE paraphrase Min-K scoring"

log "START analysis and prediction joins"
python "$PY" analyze \
  --test "$TEST" \
  --original-scores "$OUT/original_scores.jsonl" \
  --paraphrases "$OUT/paraphrases.jsonl" \
  --paraphrase-scores "$OUT/paraphrase_scores.jsonl" \
  --pred-root "$PRED_ROOT" \
  --out "$OUT" \
  > "$LOGS/analysis.log" 2>&1

python "$PY" validate --out "$OUT" --expected-n 2503 | tee "$LOGS/validation.log"

echo "RUN_FINISHED_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/run.env"
touch "$OUT/DONE"
log "SUCCESS contamination ablation complete: 2503 examples, 5 sources, 6 methods"
