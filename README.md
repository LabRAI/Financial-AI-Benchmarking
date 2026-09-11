# Financial AI Benchmarking

> **v2 (Sept 2026) — start here:** every experiment is driven from `main` by
> `experiments/submit_all.sh` (SLURM) or `experiments/run_one.sh` (one run). Method code stays on
> the `replicate/<method>` branches under a single env-var contract; recipes and the list of what
> changed per method are in [`METHODS.md`](METHODS.md); how to run is in
> [`experiments/README.md`](experiments/README.md); results land in `results_v2/` and are turned into
> paper tables and figures by `analysis/collect.py`, `analysis/tables.py`, `analysis/figures.py`.
> The `results/` tables below are the **v1** numbers (mixed checkpoints, hardware and protocols —
> see METHODS.md) and are kept for reference only.


A benchmark comparing financial LLM **method classes** — prompt-optimization, inference-based, and tuning-based — on a cost-vs-performance frontier, plus production-readiness metrics. Built on the taxonomy from our financial LLM survey.

Unlike existing benchmarks (PIXIU, FinBen, FinMTEB) that rank individual *models*, we compare *method classes* on a unified dataset and report compute cost, latency, and risk-adjusted metrics.

## Core Principle: Unified Dataset as Control

Every method is evaluated on the **same unified dataset**, so any performance difference is attributable to the method, not the data. Each method reads the shared record through a tiny adapter — we **remap field keys, we do not restructure the method.** The **base model is also held fixed** (Llama-3.1-8B) across LLM-based methods, so a difference reflects the method, not the model.

**Unified FSA record** (contract in `pipeline/schema.json`):
```json
{
  "id": "fpb_00042",
  "text": "Operating profit rose to EUR 1.2 mn from EUR 0.8 mn.",
  "label": "positive",
  "label_id": 2,
  "split": "test"
}
```
Label map: `0 = negative`, `1 = neutral`, `2 = positive` (`label` is the string, `label_id` the int). An optional `meta` block carries provenance and `meta.sentiment_score` (float) for continuous-score sources like FiQA.

> Not all methods unify. FSA classification methods share the `text → label` shape. Trading/RL methods (return/Sharpe targets), rating regression, and non-English/event-structured sets are **excluded** from the unified set; multilingual/continuous methods run on a separate track. See the tracker's "Unifiable?" column.

## Repository Structure

```
main  (shared infrastructure only)
├── data/
│   ├── merged/            # unified dataset: merged.{train,val,test}.{jsonl,csv}
│   └── normalized/        # each source normalized to the unified record
├── pipeline/              # builds the unified dataset
│   ├── schema.json        # the record contract (JSON Schema 2020-12)
│   ├── normalizers/       # one per source (FPB, FiQA, TFNS, SEntFiN, BioPharma)
│   ├── merge.py           # dedup → resolve conflicts → stratified split
│   └── validate.py
├── eval/                  # shared evaluation harness
│   ├── evaluate.py        # Stage 1 quality      → results/<method>/quality.json
│   ├── production.py      # Stage 3 latency/throughput/cost → production.json
│   ├── frontier.py        # aggregate results/* → cost-performance frontier
│   └── metrics.py
├── examples/method_biofinbert.py   # template method to copy
├── DATASHEET.md
└── README.md
```

`main` holds **shared infrastructure only** — the unified dataset, build pipeline, and eval harness. Method code lives on its own `replicate/<method>` branch (isolates conflicting deps, keeps `main` clean); each branch merges `main` to pull the data + harness.

## Branch Workflow

### Branch naming
```
replicate/<short-name>        e.g. replicate/instruct-fingpt, replicate/finbert-lc
```

### Per-method steps
1. **Check out your branch and pull main's infra:**
   ```bash
   git checkout replicate/<method>
   git merge main            # brings in data/merged/ + eval/
   ```
2. **Add a `method.py`** (under `carc/`) exposing one function:
   ```python
   def predict(text):        # -> "negative" | "neutral" | "positive"
       ...
   # optional: predict_batch(texts), setup(), NAME, KLASS, TRAINING_GPU_HOURS
   ```
   The unified-record → method-input adapter lives inside `predict`. Copy `examples/method_biofinbert.py` as a template. Methods with released code vendor the repo and call its core from `predict`; prompt/inference methods build the prompt in `predict`.
3. **Hold the base model fixed.** LLM-based methods use **Llama-3.1-8B**; the technique is applied to that common base (so even the BERT-paper methods run as LoRA on Llama-3.1-8B). Original architectures are only reproduced in the optional replication check.
4. **Run through the shared harness** (one A100 on CARC so timings compare):
   ```bash
   python eval/evaluate.py   --method carc/method.py --name <method>
   python eval/production.py --method carc/method.py --name <method> --gpu-cost-per-hour 1.50
   ```
   Writes `results/<method>/{quality,production}.json` plus a free per-source breakdown.
5. **Commit code + result JSONs, push, and add your row to the table below.**

### Conventions
- One method per branch; keep `main` runnable.
- **Do not commit** `data/raw/`, `checkpoints/`, `logs/`, or model weights (see `.gitignore`). Result JSONs *are* committed.

## Results

Unified test set (n = 2,503), one A100 (80 GB, RunPod), base model Llama-3.1-8B. Teammates: fill in your row when your method lands.

| Method | Class | macro-F1 | Acc | MCC | Latency p50 (ms) | Throughput (q/s) | $/query | Train $ |
|---|---|---|---|---|---|---|---|---|
| Clustering-based ICL | Prompt-opt | 0.725 | 0.722 | 0.585 | 62.1 | 23.1 | 3.08e-05 | 0.00 |
| Six-part Prompt | Prompt-opt | 0.656 | 0.659 | 0.493 | 6492.9 | 1.8 | 2.91e-03 | 0.00 |
| Instruct-FinGPT | Prompt-opt | 0.896 | 0.901 | 0.838 | 82.5 | 12.1 | 3.4e-05 | 0.65 |
| LLaMA RAG | Prompt-opt | 0.716 | 0.711 | 0.563 | 176.8 | 16.5 | 6.73e-05 | 0.00 |
| PaLM CoT | Inference | 0.719 | 0.716 | 0.560 | 1358.1 | 0.7 | 6.0e-04 | 0.00 |
| HAD | Inference | 0.739 | 0.744 | 0.585 | 10382.5 | 0.09 | 4.51e-03 | 0.00 |
| Luo & Gong — base (few-shot) | Inference | 0.670 | 0.661 | 0.525 | 37.5 | 26.3 | 1.65e-05 | 0.00 |
| FinLlama LoRA | Tuning | 0.897 | 0.901 | 0.839 | 167.2 | 53.4 | 6.98e-05 | 5.96 |
| FinGPT LoRA+RLSP | Tuning | 0.899 | 0.903 | 0.841 | 84.9 | 11.7 | 3.6e-05 | 0.65 |
| I-RAG-RL | Tuning | 0.882 | 0.885 | 0.818 | 195.8 | 5.2 | 7.97e-05 | 0.66 |
| BioFinBERT | Tuning | 0.892 | 0.896 | 0.830 | 47.1 | 143.0 | 2.02e-05 | 0.78 |
| Luo & Gong — SFT (LoRA) | Tuning | 0.898 | 0.902 | 0.839 | 68.5 | 14.6 | 2.87e-05 | 2.81 |
| Luo & Gong — ClassHead (LoRA) | Tuning | 0.893 | 0.897 | 0.832 | 68.7 | 64.7 | 2.87e-05 | 2.99 |
| FinBERT-LC | Tuning | 0.891 | 0.896 | 0.830 | 40.9 | 149.4 | 1.7e-05 | 0.74 |

*Latency is batch=1 (the fair cross-method comparison). Throughput for generative methods is **not yet truly batched** — treat q/s as provisional. `Train $` = one-time training cost (0 for prompt/inference methods); `$/query` = inference only. Pull live numbers from `results/<method>/{quality,production}.json`.*

### Per-dataset macro-F1 (robustness view)

Each method's macro-F1 sliced by source (from `quality.json` → `per_source_macro_f1`). Shows where a method is strong vs weak, and exposes the contamination signature.

| Method | FPB | FiQA | TFNS | SEntFiN | BioPharma |
|---|---|---|---|---|---|
| Clustering-based ICL | 0.844 | 0.577 | 0.659 | 0.772 | 0.608 |
| Six-part Prompt | 0.789 | 0.514 | 0.598 | 0.697 | 0.507 |
| Instruct-FinGPT | 0.979 | 0.701 | 0.902 | 0.907 | 0.579 |
| LLaMA RAG | 0.824 | 0.596 | 0.667 | 0.745 | 0.556 |
| PaLM CoT | 0.860 | 0.653 | 0.689 | 0.717 | 0.565 |
| HAD | 0.728 | 0.539 | 0.707 | 0.792 | 0.574 |
| Luo & Gong — base (few-shot) | 0.751 | 0.627 | 0.591 | 0.735 | 0.562 |
| FinLlama LoRA | 0.988 | 0.659 | 0.899 | 0.913 | 0.560 |
| FinGPT LoRA+RLSP | 0.983 | 0.681 | 0.906 | 0.915 | 0.568 |
| I-RAG-RL | 0.981 | 0.729 | 0.875 | 0.911 | 0.559 |
| BioFinBERT | 0.983 | 0.701 | 0.900 | 0.896 | 0.569 |
| Luo & Gong — SFT (LoRA) | 0.988 | 0.657 | 0.904 | 0.902 | 0.573 |
| Luo & Gong — ClassHead (LoRA) | 0.983 | 0.596 | 0.895 | 0.913 | 0.538 |
| FinBERT-LC | 0.977 | 0.653 | 0.900 | 0.900 | 0.549 |

**Contamination signature:** every fine-tuned method scores near-perfect on Financial PhraseBank (~0.98, a 2014 set the base model has likely memorized), and every method — even the weak PaLM CoT baseline — peaks on FPB and bottoms out on the newest source (BioPharma-Dive ~0.55–0.58). The headline macro-F1 is inflated by the older sources — see `DATASHEET.md` and the leakage/ablation plan.

## Environment & Data

Methods may have conflicting dependencies — keep a per-method env (`conda`/`venv`). The unified dataset is built by `pipeline/` from public sources; proprietary sets (e.g. Refinitiv) are not redistributed. **Financial PhraseBank is CC BY-NC-SA**, so the merged set is non-commercial + share-alike with attribution. Model weights are pulled from HuggingFace at run time (cached on the cluster's scratch).

## Status

Method ownership, unifiability, and per-method schemas are tracked in the team spreadsheet (`Financial_Benchmark_Tracker.xlsx`, "Unified Schema" tab). Update status there as methods land.
