#!/usr/bin/env bash
# Run separately after checking G1/G2 and priority-2 outcomes.
set -Eeuo pipefail
source "${FF_REPO:-/scratch2/$USER/Financial-AI-Benchmarking-arr}/experiments/reviews_arr/runtime_env.sh"
source experiments/reviews_arr/post_g2/storage.sh
results="$FF_REPO/results_v2/10_reviews"
status="$results/_status"
logs="$results/_logs"
mkdir -p "$status" "$logs"
jobs="$status/post_g2_priority3.env"
if [[ -f "$jobs" ]]; then
  source "$jobs"
  for id in "${A4_JOB_ID:-}" "${A5_JOB_ID:-}" "${G5_ARRAY_JOB_ID:-}" \
            "${G5_SUMMARY_JOB_ID:-}" "${G6_ARRAY_JOB_ID:-}"; do
    if [[ -n "$id" ]] && squeue -h -j "$id" 2>/dev/null | grep -q .; then
      echo "Existing P3 submission active ($id); monitor instead of duplicating" >&2
      exit 1
    fi
  done
fi
source "$status/post_g2_priority2.env"
depends=()
for pair in "post_g2_cpu:${A123_JOB_ID:-}" "g4_sentfin_three_shot:${G4_JOB_ID:-}"; do
  result=${pair%%:*}; id=${pair#*:}
  if [[ ! -f "$results/$result/DONE" ]]; then
    [[ "$id" =~ ^[0-9]+$ ]] || { echo "missing P2 predecessor for $result" >&2; exit 1; }
    depends+=("$id")
  fi
done
if [[ ! -f "$results/g3_prior_shift/DONE" ]]; then
  [[ "${G3_SUMMARY_JOB_ID:-}" =~ ^[0-9]+$ ]] || { echo 'missing P2 G3 summary predecessor' >&2; exit 1; }
  depends+=("$G3_SUMMARY_JOB_ID")
fi
args=(--parsable --account="${FF_SLURM_ACCOUNT:-yzhao010_1245}")
if ((${#depends[@]})); then
  IFS=:; dependency="afterok:${depends[*]}"; unset IFS
  args+=(--dependency="$dependency")
  echo "P3 waits for $dependency"
fi
cpu="${FF_CPU_PARTITION:-main}"; gpu="${FF_SLURM_PARTITION:-gpu}"
a4_id=""; a5_id=""; g5_id=""; g5sum_id=""; g6_id=""
persist_jobs() {
  tmp="$jobs.tmp.$$"
  {
    printf 'A4_JOB_ID=%q\n' "$a4_id"
    printf 'A5_JOB_ID=%q\n' "$a5_id"
    printf 'G5_ARRAY_JOB_ID=%q\n' "$g5_id"
    printf 'G5_SUMMARY_JOB_ID=%q\n' "$g5sum_id"
    printf 'G6_ARRAY_JOB_ID=%q\n' "$g6_id"
    printf 'SOURCE_COMMIT=%q\n' "$(git rev-parse HEAD)"
    printf 'SUBMITTED_UTC=%q\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  } > "$tmp"
  mv "$tmp" "$jobs"
}
trap persist_jobs ERR
if [[ ! -f "$results/a4_overlap/DONE" ]]; then
  a4_id=$(sbatch "${args[@]}" --partition="$cpu" --output="$logs/a4-%j.log" \
    --error="$logs/a4-%j.log" experiments/reviews_arr/post_g2/cpu_a4.sbatch)
fi
if [[ ! -f "$results/a5_timing/DONE" ]]; then
  a5_id=$(sbatch "${args[@]}" --partition="$cpu" --output="$logs/a5-%j.log" \
    --error="$logs/a5-%j.log" experiments/reviews_arr/post_g2/cpu_a5.sbatch)
fi
need_g5=0
for seed in 42 1 2 3; do
  [[ -f "$results/g5_small_encoder_s${seed}/DONE" ]] || need_g5=1
done
if ((need_g5)); then
  g5_id=$(sbatch "${args[@]}" --partition="$gpu" --output="$logs/g5-%A_%a.log" \
    --error="$logs/g5-%A_%a.log" experiments/reviews_arr/post_g2/g5_one.sbatch)
fi
if [[ ! -f "$results/g5_small_encoder/DONE" ]]; then
  summary_args=("${args[@]}")
  if [[ -n "$g5_id" ]]; then
    summary_args=(--parsable --account="${FF_SLURM_ACCOUNT:-yzhao010_1245}" \
                  --dependency="afterok:$g5_id")
  fi
  g5sum_id=$(sbatch "${summary_args[@]}" --partition="$cpu" \
    --output="$logs/g5sum-%j.log" --error="$logs/g5sum-%j.log" \
    experiments/reviews_arr/post_g2/cpu_g5_summary.sbatch)
fi
if [[ ! -f "$results/g6_merged_instruct_fingpt/DONE" || ! -f "$results/g6_merged_biofinbert/DONE" ]]; then
  g6_id=$(sbatch "${args[@]}" --partition="$gpu" --output="$logs/g6-%A_%a.log" \
    --error="$logs/g6-%A_%a.log" experiments/reviews_arr/post_g2/g6_one.sbatch)
fi
persist_jobs
trap - ERR
echo "P3 submitted: A4=${a4_id:-DONE} A5=${a5_id:-DONE} G5=${g5_id:-DONE} G5-summary=${g5sum_id:-DONE} G6=${g6_id:-DONE}"
