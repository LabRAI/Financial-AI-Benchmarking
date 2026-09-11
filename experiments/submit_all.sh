#!/usr/bin/env bash
# Submit the whole revision plan in dependency order. Safe to re-run: finished runs (DONE marker)
# are skipped by array.sbatch, so a partial failure only re-runs what is missing.
#
#   bash experiments/submit_all.sh            # everything
#   bash experiments/submit_all.sh priority   # smoke + baselines + seeds + backbone + LOSO only
#   FF_SKIP_SMOKE=1 bash experiments/submit_all.sh   # if the smoke job already passed
#
# Order and rough A100-hours (one GPU unless noted):
#   00 smoke        0.4   every method on a tiny model (gate for everything else)
#   01 baselines   ~40    14 runs, Llama-3.1-8B-Instruct, bf16, seed 42, full test, production
#   02 seeds       ~30    8 adapted x seeds {1,2,3}
#   03 backbone    ~80    14 methods x {Qwen2.5-7B, Mistral-7B}
#   04 loso        ~45    10 methods x 5 held-out sources (no production)
#   05 scale       ~50    7 methods x {1B, 3B} + 7 x 70B (int4, 2 GPUs) + full-FT at 1B/3B
#   06 datasize    ~20    2 recipes x 5 sizes x 3 seeds
#   07 compute     ~25    CoT paths, HAD agents, ICL shots, I-RAG-RL k
#   08 precision   ~10    4 methods x {int8, int4} incl. production
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
cd "$FF_REPO"; mkdir -p logs
MODE="${1:-all}"

python pipeline/make_splits.py --loso all --subsample 100,300,1000,3000,10000 --seeds 1,2,3 >/dev/null
python experiments/gen_manifests.py >/dev/null
M="$HERE/manifests"

if [[ -z "${FF_SKIP_SMOKE:-}" ]]; then
  SMOKE="$(sbatch --parsable --account="$FF_SLURM_ACCOUNT" --partition="$FF_SLURM_PARTITION" \
           --gres="$FF_SLURM_GRES1" $FF_SBATCH_EXTRA experiments/slurm/smoke.sbatch)"
  echo "smoke job: $SMOKE"
else
  SMOKE=""
fi
sub() { bash "$HERE/submit.sh" "$@"; }

B="$(sub "$M/01_baselines.tsv" 8 "$SMOKE")"
S="$(sub "$M/02_seeds.tsv" 6 "$SMOKE")"
K="$(sub "$M/03_backbone.tsv" 6 "$SMOKE")"
L="$(sub "$M/04_loso.tsv" 8 "$SMOKE")"
if [[ "$MODE" == "priority" ]]; then
  echo "priority set submitted: baselines=$B seeds=$S backbone=$K loso=$L"; exit 0
fi
sub "$M/05_scale.tsv" 4 "$SMOKE" >/dev/null
sub "$M/05_scale.2gpu.tsv" 2 "$SMOKE" >/dev/null
sub "$M/06_datasize.tsv" 8 "$SMOKE" >/dev/null
sub "$M/07_compute.tsv" 4 "$B" >/dev/null          # reuses baseline adapters
sub "$M/08_precision.tsv" 4 "$B" >/dev/null        # reuses baseline adapters
echo "all submitted. squeue -u \$USER to watch; results in $FF_RESULTS/<exp>/<run>/"
