# FinFrontier v2 experiments — how to run

Everything runs from `main`. Method code stays on its `replicate/<method>` branch; the runner pulls
each branch's method file with `git show` at run time, so you never check branches out.

## One-time setup (CARC)

```bash
git fetch --all                       # all replicate/* branches must be present locally
conda activate finfrontier            # torch, transformers>=4.41, peft, accelerate, datasets,
                                      # sentence-transformers, scikit-learn, bitsandbytes, pandas, matplotlib
export HF_TOKEN=hf_...                # gated: meta-llama/*, mistralai/*  (or set FF_BASE_8B to the NousResearch mirror)
export FF_SCRATCH=/scratch1/$USER     # checkpoints + HF cache live here (see experiments/env.sh for every knob)
mkdir -p logs
```

Pre-download the models once on a login node with network (compute nodes may be offline):
```bash
python -c "from huggingface_hub import snapshot_download as d; [d(m) for m in [
 'meta-llama/Llama-3.1-8B-Instruct','meta-llama/Llama-3.2-1B-Instruct','meta-llama/Llama-3.2-3B-Instruct',
 'meta-llama/Llama-3.1-70B-Instruct','Qwen/Qwen2.5-7B-Instruct','mistralai/Mistral-7B-Instruct-v0.3',
 'HuggingFaceTB/SmolLM2-135M-Instruct','sentence-transformers/all-mpnet-base-v2']]"
```

## Submit

```bash
bash experiments/submit_all.sh priority   # smoke -> baselines, seeds, backbone, LOSO   (~200 GPU-h)
bash experiments/submit_all.sh            # everything, dependency-ordered            (~300 GPU-h)
squeue -u $USER
```

`submit_all.sh` regenerates `data/splits/` and `experiments/manifests/*.tsv`, submits the smoke job,
then one SLURM job array per manifest with `--dependency=afterok:<smoke>`. Finished runs leave a
`DONE` marker and are skipped on resubmission, so re-running `submit_all.sh` after a failure only
re-runs what is missing.

One run by hand (e.g. to debug):
```bash
bash experiments/run_one.sh 01_baselines had had                       # exactly what the array does
bash experiments/run_one.sh 03_backbone finbert_lc_qwen finbert_lc FF_BASE=Qwen/Qwen2.5-7B-Instruct
bash experiments/smoke.sh had palm_cot                                 # tiny model, 30 examples
```

## What each experiment answers

| manifest | runs | question | knob |
|---|---|---|---|
| 01_baselines | 14 | main table; everything fixed (8B-Instruct, bf16, seed 42, greedy) | — |
| 02_seeds | 24 | error bars for every adapted row | `FF_SEED` |
| 03_backbone | 28 | does adapted-vs-frozen hold on Qwen2.5-7B and Mistral-7B? | `FF_BASE` |
| 04_loso | 50 | does adaptation transfer to a source it never saw (all 5 holdouts)? | `FF_TRAIN`, `FF_TRAIN_POOL` |
| 05_scale (+2gpu) | 26 | does scale substitute for adaptation? 1B/3B/8B/70B, both regimes; true full-FT at 1B/3B | `FF_BASE`, `--full` |
| 06_datasize | 30 | where does adaptation saturate in labeled data? | `FF_TRAIN` |
| 07_compute | 14 | CoT paths, HAD agents, ICL shots, retrieval k | `PALM_COT_PATHS`, `HAD_AGENTS`, `ICL_K`, `I_RAG_RL_K` |
| 08_precision | 8 | serving in int8/int4: accuracy vs latency vs cost | `FF_PRECISION` |

Every run writes `results_v2/<exp>/<run>/{predictions.jsonl, quality.json, production.json, run.env, run.log}`.
`production.json` has latency p50/p95/p99, throughput at batch 1/8/32, tokens and model calls per
query, and training cost read from the adapter's `training_meta.json` (no hand-edited constants).

## Aggregate

```bash
python analysis/collect.py && python analysis/tables.py && python analysis/figures.py
# -> results_v2/summary.csv, per_source.csv, tables/*.{csv,tex}, figures/*.{pdf,png}
git add results_v2 && git commit -m "results: <what finished>"
```

## Hardware notes

* All 1-GPU jobs assume one A100 40 GB. 70B runs use int4 on 2 GPUs (`05_scale.2gpu.tsv`).
* `finbert_lc_fullft_8b` (true full fine-tuning of the 8B) is in the 2-GPU manifest and may OOM on
  2x40 GB; it is optional — the 1B/3B full-FT rows already give the full-FT data points.
* If CARC mixes A100 40/80 GB nodes, pin one type with `FF_SBATCH_EXTRA="--constraint=..."` so
  latency numbers are comparable; `run_meta.gpu` in every JSON records what actually ran.
* HAD is ~6 model calls/query (~8 h on the full test set at 8B); it is batched now, but still the
  slowest row. Its 70B run uses the 801-record subset (`data_subset_800.jsonl`).
