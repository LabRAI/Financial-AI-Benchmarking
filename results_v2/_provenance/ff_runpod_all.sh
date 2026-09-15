#!/usr/bin/env bash
# Run FinFrontier experiment families 05-08 on one RunPod with six GPUs.
# Resumable: every completed run has a DONE marker and is skipped on restart.
set -uo pipefail

WORKSPACE="${WORKSPACE:-/workspace}"
REPO="${FF_REPO:-$WORKSPACE/Financial-AI-Benchmarking}"
VENV="${FF_VENV:-$WORKSPACE/ffvenv}"
export FF_SCRATCH="${FF_SCRATCH:-$WORKSPACE/ffscratch}"
SMALL_CACHE="${FF_SMALL_HF_CACHE:-/root/hf_cache}"
LARGE_CACHE="${FF_LARGE_HF_CACHE:-$WORKSPACE/hf_cache_large}"
PALM_METHOD="$REPO/results_v2/03_backbone/palm_cot_mistral/method.production.py"
MODE="${1:-all}"

case "$MODE" in
  all|scale|06-08) ;;
  *) echo "Usage: $0 [all|scale|06-08]"; exit 2 ;;
esac

export FF_NO_CONDA=1
export HF_HUB_ENABLE_HF_TRANSFER=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

: "${HF_TOKEN:?Export HF_TOKEN before launching}"
[[ -d "$REPO/.git" ]] || { echo "Missing repository: $REPO"; exit 2; }
[[ -x "$VENV/bin/python" ]] || { echo "Missing virtual environment: $VENV"; exit 2; }
[[ -s "$PALM_METHOD" ]] || { echo "Missing patched Palm-CoT method: $PALM_METHOD"; exit 2; }
command -v flock >/dev/null || { echo "flock is required"; exit 2; }

if pgrep -af 'experiments/run_one.sh|eval/evaluate.py|eval/production.py|eval/train_lora.py' >/tmp/ff_existing_jobs.$$; then
  echo "Existing experiment processes detected; refusing to launch a duplicate scheduler:"
  cat /tmp/ff_existing_jobs.$$
  rm -f /tmp/ff_existing_jobs.$$
  exit 2
fi
rm -f /tmp/ff_existing_jobs.$$

cd "$REPO"
source "$VENV/bin/activate"
source experiments/env.sh
export FF_NO_CONDA=1
mkdir -p "$FF_RESULTS" "$FF_WORK" "$SMALL_CACHE" "$LARGE_CACHE"

grep -q 'FF_DEVICE_MAP' eval/ffcommon.py || {
  echo "eval/ffcommon.py lacks the guarded FF_DEVICE_MAP/balanced-device patch"
  exit 2
}

NGPU="$(nvidia-smi -L 2>/dev/null | wc -l)"
[[ "$NGPU" -eq 6 ]] || { echo "Expected exactly 6 visible GPUs, found $NGPU"; exit 2; }

[[ -s data_subset_800.jsonl ]] || { echo "Missing data_subset_800.jsonl"; exit 2; }
for method in i_rag_rl instruct_fingpt finbert_lc finllama; do
  meta="$FF_WORK/checkpoints/01_baselines/$method/training_meta.json"
  [[ -s "$meta" ]] || { echo "Missing reusable checkpoint metadata: $meta"; exit 2; }
done

python pipeline/make_splits.py --loso all --subsample 100,300,1000,3000,10000 --seeds 1,2,3 >/dev/null
python experiments/gen_manifests.py >/dev/null

# Snapshot every method once. This avoids concurrent run_one.sh processes racing
# while writing the same generated method file.
METHOD_DIR="$FF_WORK/methods_full"
mkdir -p "$METHOD_DIR"
while IFS=$'\t' read -r method branch file klass rest; do
  [[ -z "${method:-}" || "$method" == \#* ]] && continue
  target="$METHOD_DIR/$method.py"
  if [[ "$method" == "palm_cot" ]]; then
    cp -p "$PALM_METHOD" "$target"
  else
    ref="$branch"
    git rev-parse -q --verify "$ref" >/dev/null 2>&1 || ref="origin/$branch"
    tmp="$target.tmp.$$"
    git show "$ref:$file" > "$tmp" || { echo "Cannot snapshot $method from $branch:$file"; exit 2; }
    mv "$tmp" "$target"
  fi
done < experiments/methods.tsv
sha256sum "$METHOD_DIR"/*.py > "$METHOD_DIR/SHA256SUMS"

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
PROG="$FF_RESULTS/full_progress_$STAMP.log"
CONSOLE="$FF_RESULTS/full_console_$STAMP.log"
FAIL="$FF_RESULTS/full_failures_$STAMP.log"
MISSING="$FF_RESULTS/full_missing_$STAMP.txt"
touch "$PROG" "$CONSOLE" "$FAIL"
ln -sfn "$(basename "$PROG")" "$FF_RESULTS/full_progress.log"
ln -sfn "$(basename "$CONSOLE")" "$FF_RESULTS/full_console.log"
ln -sfn "$(basename "$FAIL")" "$FF_RESULTS/full_failures.log"
mkdir -p "$FF_RESULTS/_provenance"
cp -p "$0" "$FF_RESULTS/_provenance/ff_runpod_all.sh"
cp -p "$METHOD_DIR/SHA256SUMS" "$FF_RESULTS/_provenance/full_method_SHA256SUMS_$STAMP"

log() { printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" | tee -a "$PROG"; }

run_job() {
  local exp="$1" run="$2" method="$3" gpus="$4" ov="${5:-}" gpu_csv="$6"
  local out="$FF_RESULTS/$exp/$run"
  if [[ -f "$out/DONE" ]]; then
    log "SKIP DONE $exp/$run"
    return 0
  fi

  local cache="$SMALL_CACHE"
  [[ "$gpus" -eq 2 && "$ov" == *"Llama-3.1-70B-Instruct"* ]] && cache="$LARGE_CACHE"
  mkdir -p "$cache" "$cache/hub"

  local args=("FF_GPUS=$gpus" "FF_METHOD_FILE=$METHOD_DIR/$method.py")
  local ovargs=()
  [[ -n "$ov" ]] && IFS='|' read -ra ovargs <<< "$ov"
  args+=("${ovargs[@]}")
  if [[ "$gpus" -eq 2 ]]; then
    args+=("FF_DEVICE_MAP=balanced")
  fi
  if [[ "$method" == "palm_cot" ]]; then
    if [[ "$gpus" -eq 2 ]]; then
      args+=("PALM_COT_MAX_SEQS_PER_CALL=64")
    else
      args+=("PALM_COT_MAX_SEQS_PER_CALL=128")
    fi
  fi

  log "START $exp/$run physical_gpu=$gpu_csv gpus=$gpus"
  local rc=0
  CUDA_VISIBLE_DEVICES="$gpu_csv" \
  FF_HF_HOME="$cache" \
  HF_HOME="$cache" \
  HF_HUB_CACHE="$cache/hub" \
  HUGGINGFACE_HUB_CACHE="$cache/hub" \
  TRANSFORMERS_CACHE="$cache/hub" \
    bash experiments/run_one.sh "$exp" "$run" "$method" "${args[@]}" >>"$CONSOLE" 2>&1 || rc=$?

  if [[ "$rc" -eq 0 && -f "$out/DONE" ]]; then
    log "DONE $exp/$run physical_gpu=$gpu_csv"
  else
    printf '%s\t%s\trc=%s\tphysical_gpu=%s\n' "$exp" "$run" "$rc" "$gpu_csv" >> "$FAIL"
    log "FAIL $exp/$run rc=$rc physical_gpu=$gpu_csv"
  fi
  return 0
}

claim_job() {
  local queue="$1" state="$2" lock="$3" idx line
  {
    flock -x 9
    idx="$(cat "$state")"
    line="$(sed -n "$((idx + 1))p" "$queue")"
    if [[ -n "$line" ]]; then
      printf '%s\n' "$((idx + 1))" > "$state"
      printf '%s\n' "$line"
    fi
  } 9>"$lock"
}

worker() {
  local gpu_csv="$1" queue="$2" state="$3" lock="$4" line
  while true; do
    line="$(claim_job "$queue" "$state" "$lock")"
    [[ -n "$line" ]] || break
    local exp run method gpus ov
    IFS=$'\t' read -r exp run method gpus ov <<< "$line"
    run_job "$exp" "$run" "$method" "$gpus" "${ov:-}" "$gpu_csv"
  done
}

TMP="$(mktemp -d /tmp/ffall.XXXXXX)"
trap 'rm -rf -- "$TMP"' EXIT
ONE_QUEUE="$TMP/one_gpu.tsv"
TWO_QUEUE="$TMP/two_gpu.tsv"

case "$MODE" in
  all)
    ONE_MANIFESTS=(05_scale.tsv 06_datasize.tsv 07_compute.tsv 08_precision.tsv)
    TWO_MANIFESTS=(05_scale.2gpu.tsv)
    EXPECTED_MANIFESTS=(05_scale.tsv 05_scale.2gpu.tsv 06_datasize.tsv 07_compute.tsv 08_precision.tsv)
    ;;
  scale)
    ONE_MANIFESTS=(05_scale.tsv)
    TWO_MANIFESTS=(05_scale.2gpu.tsv)
    EXPECTED_MANIFESTS=(05_scale.tsv 05_scale.2gpu.tsv)
    ;;
  06-08)
    ONE_MANIFESTS=(06_datasize.tsv 07_compute.tsv 08_precision.tsv)
    TWO_MANIFESTS=()
    EXPECTED_MANIFESTS=(06_datasize.tsv 07_compute.tsv 08_precision.tsv)
    ;;
esac

ONE_PATHS=()
for manifest in "${ONE_MANIFESTS[@]}"; do
  ONE_PATHS+=("experiments/manifests/$manifest")
done
awk 'NF && $1 !~ /^#/ {print $0}' "${ONE_PATHS[@]}" > "$ONE_QUEUE"

if [[ "${#TWO_MANIFESTS[@]}" -gt 0 ]]; then
  TWO_PATHS=()
  for manifest in "${TWO_MANIFESTS[@]}"; do
    TWO_PATHS+=("experiments/manifests/$manifest")
  done
  awk 'NF && $1 !~ /^#/ {print $0}' "${TWO_PATHS[@]}" > "$TWO_QUEUE"
else
  : > "$TWO_QUEUE"
fi

# Download 70B weights only for modes that include the scale experiment.
DOWNLOAD_PID=""
if [[ "$MODE" == "all" || "$MODE" == "scale" ]]; then
  log "BACKGROUND DOWNLOAD meta-llama/Llama-3.1-70B-Instruct cache=$LARGE_CACHE"
  (
    export FF_HF_HOME="$LARGE_CACHE" HF_HOME="$LARGE_CACHE"
    export HF_HUB_CACHE="$LARGE_CACHE/hub" HUGGINGFACE_HUB_CACHE="$LARGE_CACHE/hub"
    export TRANSFORMERS_CACHE="$LARGE_CACHE/hub"
    python -c 'from huggingface_hub import snapshot_download; snapshot_download("meta-llama/Llama-3.1-70B-Instruct"); print("70B download complete")'
  ) >>"$CONSOLE" 2>&1 &
  DOWNLOAD_PID=$!
else
  log "MODE 06-08: gated scale models and 70B download skipped"
fi

log "PHASE 1: six concurrent one-GPU workers"
printf '0\n' > "$TMP/one.state"
ONE_PIDS=()
for gpu in 0 1 2 3 4 5; do
  worker "$gpu" "$ONE_QUEUE" "$TMP/one.state" "$TMP/one.lock" &
  ONE_PIDS+=("$!")
done
for pid in "${ONE_PIDS[@]}"; do wait "$pid" || true; done
log "PHASE 1 FINISHED"

if [[ -n "$DOWNLOAD_PID" ]]; then
  if wait "$DOWNLOAD_PID"; then
    log "70B DOWNLOAD FINISHED"
  else
    rc=$?
    log "70B DOWNLOAD FAILED rc=$rc; two-GPU phase not started"
    exit "$rc"
  fi
fi

if [[ -s "$TWO_QUEUE" ]]; then
  log "PHASE 2: three concurrent two-GPU workers"
  printf '0\n' > "$TMP/two.state"
  TWO_PIDS=()
  for pair in 0,1 2,3 4,5; do
    worker "$pair" "$TWO_QUEUE" "$TMP/two.state" "$TMP/two.lock" &
    TWO_PIDS+=("$!")
  done
  for pid in "${TWO_PIDS[@]}"; do wait "$pid" || true; done
  log "PHASE 2 FINISHED"
else
  log "PHASE 2 SKIPPED: mode=$MODE has no two-GPU runs"
fi

: > "$MISSING"
EXPECTED=0
for manifest in "${EXPECTED_MANIFESTS[@]}"; do
  while IFS=$'\t' read -r exp run method gpus ov; do
    [[ -z "${exp:-}" || "$exp" == \#* ]] && continue
    EXPECTED=$((EXPECTED + 1))
    [[ -f "$FF_RESULTS/$exp/$run/DONE" ]] || printf '%s/%s\n' "$exp" "$run" >> "$MISSING"
  done < "experiments/manifests/$manifest"
done
DONE_COUNT=$((EXPECTED - $(wc -l < "$MISSING")))
log "RUNS COMPLETE $DONE_COUNT/$EXPECTED"

python analysis/collect.py >>"$CONSOLE" 2>&1 || log "analysis/collect.py failed"
python analysis/tables.py >>"$CONSOLE" 2>&1 || log "analysis/tables.py failed"

if [[ -s "$MISSING" ]]; then
  log "INCOMPLETE: $(wc -l < "$MISSING") run(s) missing; rerun this launcher after fixing failures"
  exit 1
fi
log "ALL REQUESTED FAMILIES COMPLETE mode=$MODE"
