#!/bin/bash
# v2 (Sept 2026): this branch only carries the method file now. Train/eval/production for instruct_fingpt
# are driven from `main` by the shared runner, which pulls this file with `git show`:
#
#     git checkout main && git fetch --all
#     bash experiments/run_one.sh 01_baselines instruct_fingpt instruct_fingpt        # one run
#     bash experiments/submit_all.sh                                      # every experiment (SLURM)
#
# See experiments/README.md and METHODS.md on main. Recipe/hyperparameters live in the RECIPE dict
# of the method file; training is eval/train_lora.py; no per-branch trainer or SLURM script remains.
echo "See the comment block in this file: run from main via experiments/run_one.sh." >&2; exit 1
