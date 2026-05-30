# Financial AI Benchmarking

A benchmark comparing financial LLM **method classes** — prompt optimization, inference-based, and tuning-based — on a cost-vs-performance frontier, plus production-readiness metrics. Built on the taxonomy from our financial LLM survey.

Unlike existing benchmarks (PIXIU, FinBen, FinMTEB) that rank individual *models*, we compare *method classes* under a unified dataset and report compute cost, latency, and risk-adjusted financial metrics.

## Core Principle: Unified Dataset as Control

Every method is evaluated on the **same unified dataset** so that any performance difference is attributable to the method, not the data. Each method's original loader is adapted to read the unified record — we **remap field keys, we do not restructure the method.**

Unified FSA record:

```json
{ "id": "...", "text": "...", "label": 0, "label_text": "negative" }
```

Label map: `0 = negative`, `1 = neutral`, `2 = positive`. Continuous-score datasets (e.g. FiQA) are kept in a parallel field `"score": float` and binned to the 3-class label where a method requires it.

> Not all methods unify. FSA classification methods share the `text → label` shape. Trading/RL methods (return/Sharpe targets) and rating regression are run as a **separate track**, not merged into the FSA set. See the tracker's "Unifiable?" column.

## Repository Structure

```
main
├── data/
│   ├── unified/            # unified dataset (train/val/test splits)
│   └── loaders/            # shared loader returning the unified record
├── eval/
│   ├── harness.py          # runs a method, collects predictions
│   └── metrics.py          # accuracy, F1, MCC + compute cost, latency
├── methods/                # one verified method per subdir (merged from branches)
│   └── <method-name>/
└── README.md
```

`main` holds **shared infrastructure only** — the unified dataset, loader, eval harness, and metrics. Method code lives on branches until it is replicated and verified, then merges into `methods/<method-name>/`.

## Branch Workflow

Each method is developed on its own branch. This isolates conflicting dependencies (full fine-tuning vs. API-only methods) and keeps `main` clean.

### Branch naming

```
method/<short-name>        e.g. method/instruct-fingpt, method/finllama-lora
```

### Per-method steps

1. **Branch off `main`:**
   ```bash
   git checkout main && git pull
   git checkout -b method/instruct-fingpt
   ```
2. **Add the method** under `methods/<name>/`: original replication code, a `requirements.txt` (env is method-local — do not change `main`'s), and a `README.md` noting source repo, paper, and how to run.
3. **Write the adapter** mapping the unified record to the method's expected keys. Remap only — no structural change to the method. Example for a loader that expects `instruction`/`input`/`output`:
   ```python
   def to_method_format(rec):
       return {
           "instruction": "Classify the sentiment as positive, negative, or neutral.",
           "input": rec["text"],
           "output": rec["label_text"],
       }
   ```
4. **Replicate first, then unify.** Reproduce the paper's reported numbers on its *original* data to confirm the implementation works, then switch the loader to the unified dataset.
5. **Run through the shared harness** so metrics are collected consistently:
   ```bash
   python eval/harness.py --method methods/instruct-fingpt --data data/unified
   ```
6. **Open a PR into `main`** when replicated + verified. PR description must include: replicated metrics vs. paper, unified-dataset metrics, and compute/latency numbers.

### Commit / PR conventions

- Commit prefix with the method: `[instruct-fingpt] add adapter + eval config`
- One method per PR. Keep `main` runnable at all times.
- Do not commit datasets or model weights — see below.

## Environment

Methods have conflicting dependencies, so each carries its own `requirements.txt`. Use a per-method virtual environment:

```bash
cd methods/instruct-fingpt
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Shared infra (`data/`, `eval/`) runs in the root environment.

## Data & Weights

Large files are **not** committed. The unified dataset is built by a script from public sources; proprietary datasets (e.g. Refinitiv) are not redistributed. Model weights are pulled from HuggingFace at run time. Add large artifacts to `.gitignore`.

## Status

Method ownership, dataset schemas (`Stored JSON` column), accessibility, and replicability scores are tracked in the team spreadsheet (`Financial_Benchmark_Tracker.xlsx`). Update status there as methods land.

## Citation

The benchmark builds on our financial LLM survey (taxonomy + three-stage evaluation framework). Citation to be added on survey publication.
