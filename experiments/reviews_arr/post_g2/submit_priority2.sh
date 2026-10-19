#!/usr/bin/env bash
# Idempotent P2 submission. G1/G2 successes gate all four jobs.
set -Eeuo pipefail
source "${FF_REPO:-/scratch2/$USER/Financial-AI-Benchmarking-arr}/experiments/reviews_arr/runtime_env.sh"
source experiments/reviews_arr/post_g2/storage.sh
python - <<'PY'
import peft, datasets
print('post-G2 packages present:', peft.__version__, datasets.__version__)
PY

results="$FF_REPO/results_v2/10_reviews"
status="$results/_status"
logs="$results/_logs"
mkdir -p "$status" "$logs"
jobs="$status/post_g2_priority2.env"
if [[ -f "$jobs" ]]; then
  # This file is produced by this script and contains Slurm integer IDs only.
  source "$jobs"
  for id in "${A123_JOB_ID:-}" "${G3_ARRAY_JOB_ID:-}" "${G3_SUMMARY_JOB_ID:-}" "${G4_JOB_ID:-}"; do
    if [[ -n "$id" ]] && squeue -h -j "$id" 2>/dev/null | grep -q .; then
      echo "Existing P2 submission still active ($id); monitor with squeue -j $id" >&2
      exit 1
    fi
  done
fi

source "$status/jobs.env"
depends=()
for pair in "g1_calibrated_prompting:${G1_JOB_ID:-}" "g2_frozen_probe:${G2_PROBE_JOB_ID:-}"; do
  result=${pair%%:*}
  id=${pair#*:}
  if [[ ! -f "$results/$result/DONE" ]]; then
    [[ "$id" =~ ^[0-9]+$ ]] || { echo "missing Slurm predecessor for $result" >&2; exit 1; }
    depends+=("$id")
  fi
done
args=(--parsable --account="${FF_SLURM_ACCOUNT:-yzhao010_1245}")
if ((${#depends[@]})); then
  IFS=:; dependency="afterok:${depends[*]}"; unset IFS
  args+=(--dependency="$dependency")
  echo "P2 jobs wait for $dependency"
else
  for name in g1_calibrated_prompting g2_frozen_probe; do
    [[ -f "$results/$name/DONE" ]] || { echo "missing prerequisite $name" >&2; exit 1; }
  done
fi

cpu_id=""; g3_id=""; g3sum_id=""; g4_id=""
persist_jobs() {
  tmp="$jobs.tmp.$$"
  {
    printf 'A123_JOB_ID=%q\n' "$cpu_id"
    printf 'G3_ARRAY_JOB_ID=%q\n' "$g3_id"
    printf 'G3_SUMMARY_JOB_ID=%q\n' "$g3sum_id"
    printf 'G4_JOB_ID=%q\n' "$g4_id"
    printf 'SOURCE_COMMIT=%q\n' "$(git rev-parse HEAD)"
    printf 'SUBMITTED_UTC=%q\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  } > "$tmp"
  mv "$tmp" "$jobs"
}
trap persist_jobs ERR
if [[ ! -f "$results/post_g2_cpu/DONE" ]]; then
  cpu_id=$(sbatch "${args[@]}" --partition="${FF_CPU_PARTITION:-main}" \
    --output="$logs/a123-%j.log" --error="$logs/a123-%j.log" \
    experiments/reviews_arr/post_g2/cpu_a1_a3.sbatch)
fi
if [[ ! -f "$results/g4_sentfin_three_shot/DONE" ]]; then
  g4_id=$(sbatch "${args[@]}" --partition="${FF_SLURM_PARTITION:-gpu}" \
    --output="$logs/g4-%j.log" --error="$logs/g4-%j.log" \
    experiments/reviews_arr/post_g2/g4.sbatch)
fi
need_g3=0
for method in instruct_fingpt biofinbert; do
  for source in tfns fiqa_2018; do
    [[ -f "$results/g3_prior_shift/${method}_wo_${source}/DONE" ]] || need_g3=1
  done
done
if ((need_g3)); then
  g3_id=$(sbatch "${args[@]}" --partition="${FF_SLURM_PARTITION:-gpu}" \
    --output="$logs/g3-%A_%a.log" --error="$logs/g3-%A_%a.log" \
    experiments/reviews_arr/post_g2/g3_one.sbatch)
fi
if [[ ! -f "$results/g3_prior_shift/DONE" ]]; then
  if [[ -n "$g3_id" ]]; then
    summary_args=(--parsable --account="${FF_SLURM_ACCOUNT:-yzhao010_1245}" \
                  --dependency="afterok:$g3_id")
  else
    summary_args=("${args[@]}")
  fi
  g3sum_id=$(sbatch "${summary_args[@]}" --partition="${FF_CPU_PARTITION:-main}" \
    --output="$logs/g3sum-%j.log" --error="$logs/g3sum-%j.log" \
    experiments/reviews_arr/post_g2/cpu_g3_summary.sbatch)
fi
persist_jobs
trap - ERR
echo "P2 submitted: A1-A3=${cpu_id:-DONE}, G3=${g3_id:-DONE}, G3-summary=${g3sum_id:-DONE}, G4=${g4_id:-DONE}"
echo "Results and logs: $results"
