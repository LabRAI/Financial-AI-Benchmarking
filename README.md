# FinFrontier: Where Should a Financial Language Model Spend Its Compute?

FinFrontier re-implements 12 published financial sentiment methods (14 configurations) on one combined dataset with one base model (Llama-3.1-8B-Instruct), so differences in results come from the method rather than the data or model.

Every method is scored on accuracy (macro-F1, accuracy, MCC) and on cost (latency, throughput, $ per query, one-time training $), which lets us compare prompting methods (no training) against fine-tuning methods (LoRA training) on equal terms.

## Repository Layout

- `main`: shared data, pipeline, evaluation, experiment runner, analysis, and results.
- `replicate/<method>`: one branch per method. Each holds a `method.py` exposing `predict(text)`. The runner on `main` loads it with `git show`, so you never need to check these branches out.

```
main
├── data/
│   ├── normalized/      # one JSONL per source, unified schema
│   └── merged/          # combined train / val / test (JSONL + CSV)
├── pipeline/            # download, normalize, merge, validate, split
├── eval/                # metrics, latency/cost measurement, LoRA training
├── experiments/         # run_one.sh, submit_all.sh, env.sh, manifests
├── analysis/            # collect results, build tables and figures
├── results_v2/          # all run outputs, summary.csv, tables/
├── examples/            # minimal method templates
└── DATASHEET.md         # sources, licenses, label mapping
```

## Dataset

| Source | Genre | Sentences | Test |
|---|---|---:|---:|
| Financial PhraseBank (FPB) | financial news | 2,259 | 228 |
| SEntFiN 1.0 | news headlines | 7,841 | 786 |
| FiQA 2018 | microblog posts and headlines | 1,110 | 114 |
| Twitter Financial News Sentiment (TFNS) | finance tweets | 11,893 | 1,191 |
| BioPharma-Dive | biopharma news | 1,820 | 184 |
| **Total** | | **24,923** | **2,503** |

Split is 80 / 10 / 10 (train / val / test), stratified by source and label. Labels: `0 = negative`, `1 = neutral`, `2 = positive`.

```json
{"id": "fpb_00042", "text": "Operating profit rose to EUR 1.2 mn from EUR 0.8 mn.", "label": "positive", "label_id": 2, "split": "test"}
```

FPB is CC BY-NC-SA (non-commercial). See `DATASHEET.md` for every source's license.

## Methods

| Method | Branch | Type | Paper |
|---|---|---|---|
| Clustering-ICL | `replicate/clustering-icl` | Prompting | Wei & Liu, 2025 |
| Six-part prompt | `replicate/six-part-prompt` | Prompting | Du et al., 2024 |
| LLaMA-RAG | `replicate/llama-rag` | Prompting | Zhang et al., 2023b |
| PaLM-CoT | `replicate/palm-cot` | Prompting | Deng et al., 2022 |
| HAD | `replicate/had` | Prompting | Xing, 2025 |
| 3-shot logit | `replicate/llama2-luo-gong` | Prompting | Luo & Gong, 2024 |
| Instruct-FinGPT | `replicate/instruct-fingpt` | Fine-tuning | Zhang et al., 2023a |
| FinGPT (QLoRA) | `replicate/fingpt` | Fine-tuning | Liu et al., 2023 |
| I-RAG-RL | `replicate/i-rag-rl` | Fine-tuning | Zhao & Welsch, 2024 |
| FinLlama | `replicate/finllama` | Fine-tuning | Iacovides et al., 2024 |
| L&G SFT | `replicate/llama2-luo-gong` | Fine-tuning | Luo & Gong, 2024 |
| L&G ClassHead | `replicate/llama2-luo-gong` | Fine-tuning | Luo & Gong, 2024 |
| BioFinBERT | `replicate/biofinbert` | Fine-tuning | Aparicio et al., 2024 |
| FinBERT-LC | `replicate/finbert-lc` | Fine-tuning | Atsiwo, 2024 |

`experiments/methods.tsv` maps each method to its branch and file.

## Experiments

| Folder in `results_v2/` | Question |
|---|---|
| `01_baselines` | Main table: all methods, same model and settings |
| `02_seeds` | Seed variance for fine-tuned methods |
| `03_backbone` | Do results hold on Qwen2.5-7B and Mistral-7B? |
| `04_loso` | Leave-one-source-out: transfer to an unseen source |
| `05_scale` | Model size 1B / 3B / 8B / 70B |
| `06_datasize` | How much labeled data fine-tuning needs |
| `07_compute` | More prompting effort (CoT paths, agents, shots, retrieval k) |
| `08_precision` | int8 / int4 serving |
| `09_contamination` | Min-K% check for test-set exposure in pretraining |

Each run writes `predictions.jsonl`, `quality.json`, `production.json`, `run.env`, and `run.log`.

## Getting Started

```bash
git clone <repo-url> && cd Financial-AI-Benchmarking
git fetch --all                          # the runner reads replicate/* branches
export HF_TOKEN=hf_...                   # for gated Llama / Mistral models
# edit experiments/env.sh: SLURM account, partition, scratch path
```

Run one method, or everything:

```bash
bash experiments/smoke.sh had palm_cot                  # tiny model, 30 examples
bash experiments/run_one.sh 01_baselines had had        # one full run
bash experiments/submit_all.sh                          # all experiments as SLURM arrays
```

Rebuild tables and figures from the results:

```bash
python analysis/collect.py && python analysis/tables.py && python analysis/figures.py
```

To add a method, copy `examples/method_dummy.py`, implement `predict(text)`, push it to a new `replicate/<name>` branch, and add a row to `experiments/methods.tsv`.
