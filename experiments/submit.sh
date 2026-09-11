#!/usr/bin/env bash
# Submit one manifest as a SLURM job array.
#   experiments/submit.sh <manifest.tsv> [max_concurrent=6] [dependency_jobid]
# Prints the job id. 2-GPU manifests (file name contains ".2gpu.") get the 2-GPU resource profile.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
cd "$FF_REPO"; mkdir -p logs
MAN="${1:?manifest}"; CONC="${2:-6}"; DEP="${3:-}"
N="$(grep -vc '^#' "$MAN" || true)"
[[ "$N" -gt 0 ]] || { echo "empty manifest $MAN" >&2; exit 1; }
name="ff_$(basename "$MAN" .tsv)"
args=(--job-name="$name" --array="1-${N}%${CONC}" --account="$FF_SLURM_ACCOUNT" --partition="$FF_SLURM_PARTITION"
      --export=ALL,MANIFEST="$MAN")
if [[ "$MAN" == *".2gpu."* ]]; then
  args+=(--gres="$FF_SLURM_GRES2" --mem=160G --cpus-per-task=16 --time=36:00:00)
else
  args+=(--gres="$FF_SLURM_GRES1")
fi
[[ -n "$DEP" ]] && args+=(--dependency=afterok:"$DEP")
# shellcheck disable=SC2086
jid="$(sbatch --parsable "${args[@]}" $FF_SBATCH_EXTRA experiments/slurm/array.sbatch)"
echo "$jid"
echo "submitted $MAN as job $jid ($N tasks, %$CONC concurrent${DEP:+, after $DEP})" >&2
