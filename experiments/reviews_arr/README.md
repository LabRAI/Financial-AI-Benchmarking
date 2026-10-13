# FinFrontier ARR priority 1 on USC Discovery

This bundle runs G1 calibrated prompting and G2 frozen-feature probes from the
`03093c17b3b34a92720a0928b34ac76afab98b5a` benchmark source. The experiment
repository, Python environment, model cache, Slurm logs, embeddings, and results
are under `/scratch2/$USER/`. The user's `/scratch2/xinyanx` directory was verified
mounted and owned by xinyanx on Discovery on October 13, 2026; setup checks write access.

G1 uses the saved 3-shot, Clustering-ICL, and LLaMA-RAG prompt definitions. It scores
the three label words on all 2,487 validation and 2,503 test examples; it also runs
the 1/3/2 negative/neutral/positive prior-matched six-demo variant. Contextual and
domain-context calibration use no labels, and the 100/300-label class offsets use
three validation draws. Test labels never fit calibration parameters. The domain
pseudo-texts use validation words, rather than Fei et al.'s unlabeled test words.

G2 extracts BF16 frozen hidden states from layers 8, 16, 24, and 32 on all 19,933
train examples plus validation/test. It saves float16 NPY shards, then runs L2
logistic regression at 100, 300, 1,000, and all training examples with C selected
on validation. Three draws match the existing 06_datasize sampling logic.
Qwen is optional in the spec and deferred from the initial delivery.

## 1. Transfer and install

On your Mac, after downloading the revised bundle to `~/Downloads` (while connected
to USC's secure network or VPN if off campus):

```bash
scp ~/Downloads/finfrontier_arr_g1_g2_scratch2_03093c1.tar.gz \
  xinyanx@discovery.usc.edu:/scratch2/xinyanx/
```

On Discovery, use the existing GitHub token login (`gh auth status`) or run
`gh auth login --git-protocol https` and select the token option. Then:

```bash
cd /scratch2/$USER
gh auth setup-git
git clone https://github.com/LabRAI/Financial-AI-Benchmarking.git \
  Financial-AI-Benchmarking-arr
cd Financial-AI-Benchmarking-arr
git switch -c arr-g1-g2-20261013 03093c17b3b34a92720a0928b34ac76afab98b5a
tar -xzf /scratch2/$USER/finfrontier_arr_g1_g2_scratch2_03093c1.tar.gz
bash -n experiments/reviews_arr/*.sh experiments/reviews_arr/*.sbatch
python3 -m py_compile analysis/reviews_common.py \
  analysis/reviews_g1_calibrated_prompting.py \
  analysis/reviews_g2_frozen_probe.py \
  experiments/reviews_arr/preflight.py \
  experiments/reviews_arr/validate_results.py
python3 experiments/reviews_arr/preflight.py --source-only
git status --short
```

The preflight must print `PREFLIGHT PASS`. The source archive supplied separately
contains saved outputs but not the Git branches or adapter weights; use this real
Git clone so source provenance and a review branch remain intact. Commit and push
the experiment code on `arr-g1-g2-20261013`, never on `main`:

```bash
git add analysis/reviews_common.py analysis/reviews_g1_calibrated_prompting.py \
  analysis/reviews_g2_frozen_probe.py experiments/reviews_arr
git commit -m "Add ARR G1 and G2 experiments on scratch2"
git push -u origin arr-g1-g2-20261013
```

## 2. Cache models and set up Python

Enter the Hugging Face token silently in the CARC terminal. It is used to download
the gated Llama model to `/scratch2/$USER/finfrontier_arr/hf_home`, and can be
unset before jobs are submitted. The account must have access to the Llama model.

```bash
cd /scratch2/$USER/Financial-AI-Benchmarking-arr
set -o pipefail
read -rsp "Hugging Face token: " HF_TOKEN; echo
export HF_TOKEN
bash experiments/reviews_arr/setup_carc.sh 2>&1 | \
  tee /scratch2/$USER/finfrontier_arr_setup.log
unset HF_TOKEN
```

Proceed only if the command prints `SETUP PASS`. The Slurm jobs use the offline
cache, not the token. `setup_carc.sh` installs the pinned Python environment and
checks the required cached models.

## 3. Submit and monitor

```bash
cd /scratch2/$USER/Financial-AI-Benchmarking-arr
bash experiments/reviews_arr/submit.sh
bash experiments/reviews_arr/monitor.sh
```

The submitter charges account `yzhao010_1245`: one A100 smoke job gates G1 and G2
GPU extraction, then a dependent CPU job fits G2 probes on the `main` partition.
G1 and G2 extraction can use separate A100s when available. All jobs survive SSH
disconnection. Job IDs live in `results_v2/10_reviews/_status/jobs.env`.

The original PDF estimates G1 as a few A100-hours and G2 as about one A100-hour
plus CPU work. These have not been measured on CARC. The limits are 45 minutes
for smoke, four hours for G1, three hours for G2 extraction, and eight hours
for its CPU probe, plus unpredictable queue time. A longer CPU probe does not
hold an A100 allocation.

If a job fails, check the latest log with `monitor.sh`. The checkpointed stages
can be resubmitted independently:

```bash
bash experiments/reviews_arr/resubmit.sh g1
bash experiments/reviews_arr/resubmit.sh g2
bash experiments/reviews_arr/resubmit.sh g2probe
```

Use only the failed stage; `g2probe` reuses the saved embeddings without booking
a GPU. If the smoke fails, its dependent jobs remain held. Cancel their job IDs
from `jobs.env` before running `submit.sh` again.

## 4. Send results as each finishes

G1 and G2 are independent deliverables. As soon as G1 has `DONE`, validate and
push G1 without waiting for G2:

```bash
bash experiments/reviews_arr/commit_results.sh g1
git push origin arr-g1-g2-20261013
bash experiments/reviews_arr/package_results.sh g1
```

After G2 has `DONE`, do the same for G2:

```bash
bash experiments/reviews_arr/commit_results.sh g2
git push origin arr-g1-g2-20261013
bash experiments/reviews_arr/package_results.sh g2
```

The result packages and checksum files are written directly to `/scratch2/$USER`.
G1 contains `logits_val.jsonl`, `logits_test.jsonl`, and `calibration.csv`; G2
contains `probe.csv`, source metrics, and NPY embeddings. G2 embeddings total
roughly 0.8 GB, with individual shards below GitHub's 100 MB file limit.

The source archive does not contain G3's LoRA adapter weights. To decide whether
G3 can reuse them, check the actual checkpoint directories on CARC after G1/G2
are underway. The four requested runs are `instruct_fingpt_wo_tfns`,
`instruct_fingpt_wo_fiqa_2018`, `biofinbert_wo_tfns`, and
`biofinbert_wo_fiqa_2018`. Each needs real adapter or model weights and
`training_meta.json`; the metadata copies in `results_v2/04_loso` alone do not
prove that the weights survive. Look only under `/scratch2/$USER` while
`/scratch1` is unavailable:

```bash
find /scratch2/$USER -type f -path '*/checkpoints/04_loso/*' \
  \( -name 'adapter_model.safetensors' -o -name 'adapter_model.bin' \
     -o -name 'model.safetensors' -o -name 'pytorch_model.bin' \) -print | \
  rg '/(instruct_fingpt|biofinbert)_wo_(tfns|fiqa_2018)/' || true
```

The A1-A3 analyses need saved predictions and production logs only.
