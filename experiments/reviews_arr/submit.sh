#!/usr/bin/env bash
set -Eeuo pipefail

REPO="${FF_REPO:-/scratch2/$USER/Financial-AI-Benchmarking-arr}"
ACCOUNT="${FF_SLURM_ACCOUNT:-yzhao010_1245}"
GPU_PARTITION="${FF_SLURM_PARTITION:-gpu}"
CPU_PARTITION="${FF_CPU_PARTITION:-main}"
STATUS="$REPO/results_v2/10_reviews/_status"
LOGS="$REPO/results_v2/10_reviews/_logs"
JOBS="$STATUS/jobs.env"

cd "$REPO"
mkdir -p "$STATUS" "$LOGS"

source experiments/reviews_arr/runtime_env.sh
python experiments/reviews_arr/preflight.py --repo "$REPO" --require-cache

if [[ -f "$JOBS" ]]; then
  # jobs.env is generated locally by this script and contains integer Slurm ids only.
  source "$JOBS"
  active=()
  for job_id in "${SMOKE_JOB_ID:-}" "${G1_JOB_ID:-}" "${G2_JOB_ID:-}" "${G2_PROBE_JOB_ID:-}"; do
    [[ -n "$job_id" ]] || continue
    if squeue -h -j "$job_id" 2>/dev/null | grep -q .; then
      active+=("$job_id")
    fi
  done
  if ((${#active[@]})); then
    echo "FATAL: an earlier G1/G2 submission is still active: ${active[*]}" >&2
    echo "Use experiments/reviews_arr/monitor.sh instead of submitting duplicates." >&2
    exit 1
  fi
fi

SBATCH=(sbatch --parsable --account="$ACCOUNT")
smoke_job_id=$("${SBATCH[@]}" \
  --partition="$GPU_PARTITION" \
  --output="$LOGS/smoke-%j.log" \
  --error="$LOGS/smoke-%j.log" \
  experiments/reviews_arr/smoke.sbatch)

g1_job_id=""
if [[ ! -f results_v2/10_reviews/g1_calibrated_prompting/DONE ]]; then
  g1_job_id=$("${SBATCH[@]}" \
    --partition="$GPU_PARTITION" \
    --dependency="afterok:$smoke_job_id" \
    --output="$LOGS/g1-%j.log" \
    --error="$LOGS/g1-%j.log" \
    experiments/reviews_arr/g1.sbatch)
fi

g2_job_id=""
g2_probe_job_id=""
if [[ ! -f results_v2/10_reviews/g2_frozen_probe/DONE ]]; then
  g2_embeddings="$REPO/results_v2/10_reviews/g2_frozen_probe/embeddings"
  g2_dependency="$smoke_job_id"
  if [[ ! -f "$g2_embeddings/train_manifest.json" || \
        ! -f "$g2_embeddings/val_manifest.json" || \
        ! -f "$g2_embeddings/test_manifest.json" ]]; then
    g2_job_id=$("${SBATCH[@]}" \
      --partition="$GPU_PARTITION" \
      --dependency="afterok:$smoke_job_id" \
      --output="$LOGS/g2-extract-%j.log" \
      --error="$LOGS/g2-extract-%j.log" \
      experiments/reviews_arr/g2.sbatch)
    g2_dependency="$g2_job_id"
  fi
  g2_probe_job_id=$("${SBATCH[@]}" \
    --partition="$CPU_PARTITION" \
    --dependency="afterok:$g2_dependency" \
    --output="$LOGS/g2-probe-%j.log" \
    --error="$LOGS/g2-probe-%j.log" \
    experiments/reviews_arr/g2_probe.sbatch)
fi

tmp="$JOBS.tmp.$$"
{
  printf 'SMOKE_JOB_ID=%q\n' "$smoke_job_id"
  printf 'G1_JOB_ID=%q\n' "$g1_job_id"
  printf 'G2_JOB_ID=%q\n' "$g2_job_id"
  printf 'G2_PROBE_JOB_ID=%q\n' "$g2_probe_job_id"
  printf 'SUBMITTED_UTC=%q\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf 'SOURCE_COMMIT=%q\n' "$(git rev-parse HEAD)"
} > "$tmp"
mv "$tmp" "$JOBS"

echo "SUBMISSION COMPLETE"
echo "Smoke: $smoke_job_id"
echo "G1:    ${g1_job_id:-already complete}"
echo "G2 extraction: ${g2_job_id:-already complete or reusable}"
echo "G2 CPU probe:  ${g2_probe_job_id:-already complete}"
echo "These jobs belong to Slurm and survive SSH/laptop disconnection."
echo "Monitor with: bash experiments/reviews_arr/monitor.sh"
