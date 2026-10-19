#!/usr/bin/env bash
# Source from post-G2 batch jobs after runtime_env.sh. The original harness has
# /scratch1 defaults; explicitly keep all checkpoints and caches on /scratch2.
export FF_SCRATCH="$FF_ARR_SCRATCH"
export FF_WORK="$FF_ARR_SCRATCH/ffwork"
export FF_RESULTS="$FF_REPO/results_v2"
export FF_HF_HOME="$HF_HOME"
export FF_HF_OFFLINE=1
export FF_NO_CONDA=1
export FF_SLURM_ACCOUNT="${FF_SLURM_ACCOUNT:-yzhao010_1245}"
export FF_GPU_COST=1.50
mkdir -p "$FF_WORK/checkpoints" "$FF_WORK/methods" "$FF_WORK/logs"
for path in "$FF_SCRATCH" "$FF_WORK" "$FF_RESULTS" "$FF_HF_HOME"; do
  [[ "$path" == "/scratch2/$USER/"* ]] || { echo "not on scratch2: $path" >&2; exit 1; }
done
