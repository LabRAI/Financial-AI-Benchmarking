# ARR follow-up jobs on USC Discovery

The attached bundle extends the existing `arr-g1-g2-20261013` branch. It adds
only new files, preserving the submitted G1/G2 jobs and their source commit.
It does **not** resubmit those jobs. All results, model caches, logs and
checkpoints live under `/scratch2/$USER/`.

## Priority 2: G3, G4, A1–A3

On a Mac Terminal, after saving the bundle into `~/Downloads`:

```bash
scp ~/Downloads/finfrontier_arr_post_g2_063e0cdb_cachefix.tar.gz \
  xinyanx@discovery.usc.edu:/scratch2/xinyanx/
```

In a Discovery shell (an SSH session inside the Mac JupyterLab terminal works):

```bash
cd /scratch2/$USER/Financial-AI-Benchmarking-arr
test "$(git branch --show-current)" = arr-g1-g2-20261013
tar -tzf /scratch2/$USER/finfrontier_arr_post_g2_063e0cdb_cachefix.tar.gz | head
tar -xzf /scratch2/$USER/finfrontier_arr_post_g2_063e0cdb_cachefix.tar.gz
bash -n experiments/reviews_arr/post_g2/*.sh experiments/reviews_arr/post_g2/*.sbatch
python -m py_compile analysis/reviews_post_g2_cpu.py \
  analysis/reviews_g3_prior_shift.py experiments/reviews_arr/post_g2/sentfin_three_shot_method.py
git status --short
git add analysis/reviews_post_g2_cpu.py analysis/reviews_g3_prior_shift.py \
  analysis/reviews_g3_aggregate.py analysis/reviews_g6_merge.py analysis/reviews_a4_overlap.py \
  analysis/reviews_a5_timing.py analysis/reviews_g5_summary.py \
  experiments/reviews_arr/post_g2
git commit -m 'Add ARR post-G2 experiments and scratch2 jobs'
git push origin arr-g1-g2-20261013
```

The `test` command stops if this is not the ARR branch. GitHub authentication can use the user's
existing `gh` token login; the public G5 model needs no Hugging Face password.
Never paste a token into a notebook cell or a command stored in shell history.

Once G1 and G2 complete, run setup and submit P2:

```bash
cd /scratch2/$USER/Financial-AI-Benchmarking-arr
bash experiments/reviews_arr/monitor.sh
bash experiments/reviews_arr/post_g2/setup.sh
bash experiments/reviews_arr/post_g2/submit_priority2.sh
bash experiments/reviews_arr/post_g2/monitor.sh
```

Installing additional packages after G2 keeps the already submitted G1/G2
jobs on their known Python environment. The code can be transferred now.

`setup.sh` installs `peft==0.20.0` and `datasets==3.6.0` into the existing
scratch2 virtual environment, verifies saved results and method branches,
prepares LOSO training splits, and prints whether each G3 adapter will be
reused or retrained. If adapters exist elsewhere on `/scratch2/$USER`, set
`export FF_G3_CKPT_ROOT=/scratch2/$USER/<directory>/checkpoints/04_loso` **before**
running setup and submit. Each of the four directories must contain real
adapter weights plus `training_meta.json`. The archived metadata alone is
insufficient. If weights are on scratch1, this workflow retrains them into
scratch2; G3 may take longer than the stated 2–4 A100-hours once queue and
retraining are included. `G3_ARRAY_JOB_ID` is an array of four tasks, at most
two GPUs at once.

The priority-2 jobs wait for the successful G1 and G2 CPU probe jobs (`afterok`),
using the already submitted IDs in `results_v2/10_reviews/_status/jobs.env`.
A1–A3 use saved files on the `main` CPU partition and write separate
`a1_bootstrap`, `a2_balanced`, and `a3_breakeven` folders. G4 changes only the three
demonstrations, with their SEntFiN train IDs saved. G3 saves raw train and test
class logits, sample IDs, and six neutral-shift outcomes per adapter/source.
The G3 CPU summary combines all 24 rows into `g3_prior_shift/prior_shift.csv`.
Its `gap_recovered` denominator uses the originally published in-mix-versus-
held-out score gap; the numerator is the shift's gain under class-logit scoring.
This is recorded because the generative method's original readout may differ.

G1 and G2 should still be delivered when each is complete, using their existing
`commit_results.sh` and `package_results.sh`; do not wait for priority 2.

## Priority 3: G5, G6, A4, A5

Once priority-2 results have been reviewed, cache the public encoder on the
Discovery login node and submit the separate stage:

```bash
cd /scratch2/$USER/Financial-AI-Benchmarking-arr
bash experiments/reviews_arr/post_g2/setup_priority3.sh
bash experiments/reviews_arr/post_g2/submit_priority3.sh
bash experiments/reviews_arr/post_g2/monitor.sh
```

G5 fully fine-tunes `ProsusAI/finbert` at seeds 42, 1, 2 and 3, selects the
best epoch by validation macro-F1, and measures production on an A100. G6
reuses the original two baseline adapters if real weights are available under
`$FF_WORK/checkpoints/01_baselines`; otherwise it retrains them and then
merges each into full BF16 weights under scratch2. Set `FF_G6_CKPT_ROOT` to an
alternate `/scratch2/$USER/.../checkpoints/01_baselines` if needed. Merged
weights need roughly 32 GB for both methods combined. A4 computes train/test
embedding cosine overlap and a conservative ticker/company-name overlap; it
saves per-example flags to audit the name heuristic. A5 validates Table 11's
cost arithmetic and captures run-log evidence when available. The transferred
archive lacks `07_compute/clustering_icl_k2/run.log`, so if it is missing on
CARC too, the GPU node cannot be confirmed from that log; `production.json`
still records the GPU model, hostname, latency, tokens and batch throughput.

Logs and submission IDs:

```text
results_v2/10_reviews/_logs/
results_v2/10_reviews/_status/post_g2_priority2.env
results_v2/10_reviews/_status/post_g2_priority3.env
```

If a job fails, inspect its log and run `sacct` or `monitor.sh`. A subsequent
stage submission skips complete results, but an active submission is rejected
to prevent duplicate GPU work. Once all outputs are validated, commit only
the small result files and manifests to the ARR branch; keep checkpoint
weights and large overlap embeddings off GitHub.
