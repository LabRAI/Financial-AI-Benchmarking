#!/usr/bin/env bash
set -Eeuo pipefail

scope="${1:-}"
if [[ "$scope" != "g1" && "$scope" != "g2" && "$scope" != "g2probe" ]]; then
  echo "Usage: $0 g1|g2|g2probe" >&2
  exit 2
fi

REPO="${FF_REPO:-/scratch2/$USER/Financial-AI-Benchmarking-arr}"
ACCOUNT="${FF_SLURM_ACCOUNT:-yzhao010_1245}"
GPU_PARTITION="${FF_SLURM_PARTITION:-gpu}"
CPU_PARTITION="${FF_CPU_PARTITION:-main}"
LOGS="$REPO/results_v2/10_reviews/_logs"
JOBS="$REPO/results_v2/10_reviews/_status/jobs.env"
cd "$REPO"
mkdir -p "$LOGS" "$(dirname "$JOBS")"
source experiments/reviews_arr/runtime_env.sh

job_names="ff-arr-g2-extract,ff-arr-g2-probe"
[[ "$scope" == "g1" ]] && job_names="ff-arr-g1"
if squeue -h -u "$USER" -n "$job_names" 2>/dev/null | grep -q .; then
  echo "FATAL: a job for $scope is already active; inspect monitor.sh first" >&2
  exit 1
fi

job_id=""
probe_job_id=""
if [[ "$scope" == "g1" ]]; then
  job_id=$(sbatch --parsable --account="$ACCOUNT" --partition="$GPU_PARTITION" \
    --output="$LOGS/g1-%j.log" --error="$LOGS/g1-%j.log" \
    experiments/reviews_arr/g1.sbatch)
elif [[ "$scope" == "g2" ]]; then
  job_id=$(sbatch --parsable --account="$ACCOUNT" --partition="$GPU_PARTITION" \
    --output="$LOGS/g2-extract-%j.log" --error="$LOGS/g2-extract-%j.log" \
    experiments/reviews_arr/g2.sbatch)
fi
if [[ "$scope" == "g2" || "$scope" == "g2probe" ]]; then
  dependency=()
  [[ -z "$job_id" ]] || dependency=("--dependency=afterok:$job_id")
  probe_job_id=$(sbatch --parsable --account="$ACCOUNT" --partition="$CPU_PARTITION" \
    "${dependency[@]}" \
    --output="$LOGS/g2-probe-%j.log" --error="$LOGS/g2-probe-%j.log" \
    experiments/reviews_arr/g2_probe.sbatch)
fi

SMOKE_JOB_ID=""
G1_JOB_ID=""
G2_JOB_ID=""
G2_PROBE_JOB_ID=""
SUBMITTED_UTC=""
SOURCE_COMMIT=""
[[ -f "$JOBS" ]] && source "$JOBS"
if [[ "$scope" == "g1" ]]; then
  G1_JOB_ID="$job_id"
else
  G2_JOB_ID="$job_id"
  G2_PROBE_JOB_ID="$probe_job_id"
fi
tmp="$JOBS.tmp.$$"
{
  printf 'SMOKE_JOB_ID=%q\n' "$SMOKE_JOB_ID"
  printf 'G1_JOB_ID=%q\n' "$G1_JOB_ID"
  printf 'G2_JOB_ID=%q\n' "$G2_JOB_ID"
  printf 'G2_PROBE_JOB_ID=%q\n' "$G2_PROBE_JOB_ID"
  printf 'SUBMITTED_UTC=%q\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf 'SOURCE_COMMIT=%q\n' "$(git rev-parse HEAD)"
} > "$tmp"
mv "$tmp" "$JOBS"
echo "Resubmitted $scope: GPU=${job_id:-none} CPU=${probe_job_id:-none}; saved work will be resumed."
