# I-RAG-RL on the unified control set

Method branch for **I-RAG-RL** — the most advanced model in *"Aligning LLMs with Human
Instructions and Stock Market Feedback in Financial Sentiment Analysis"* (arXiv:2410.14926).
This note documents how the paper's design maps onto the benchmark's fixed-base /
unified-data rules.

## What the paper does

I-RAG-RL stacks three components on a LLaMA base:

1. **I — Instruction tuning.** LoRA SFT so the model outputs a sentiment label given an
   instruction + text (the paper calls this "analogous to Instruct-FinGPT").
2. **RAG.** For each query, retrieve external context from a multi-source financial-news
   corpus and condition the prediction on it.
3. **RL.** A PPO agent refines the **per-source weights** of the RAG module, with the
   **reward derived from stock-market feedback** (alignment of predicted sentiment with
   next-day stock returns, ±1% bands).

## What we run here (Option A reduction)

On the unified control set, only **(I) + (RAG)** are reproducible; the **RL /
market-feedback source-weighting stage is reduced out** and documented:

- The control set is `{id, text, label}` only — there are **no stock prices**, **no
  per-source return signal**, and **no multi-source corpus with source identities** to
  weight. The benchmark also **explicitly excludes return/Sharpe targets** from the unified
  set (see the root `README.md`). So there is no market-feedback reward to optimize.
- This mirrors how the repo already handles FinGPT's RLSP stage on `replicate/fingpt`
  (a trading objective reduced out on the FSA control set) — **a documented simplification,
  not an omission.**

Concretely, I-RAG-RL on the control set =
**instruction-tuned LoRA (`carc/train_lora_sft.py`) + RAG retrieval at inference
(`carc/method.py`)**, base model held fixed at Llama-3.1-8B.

## Candidate-pool note

The paper builds its retrieval **candidate pool** from an external multi-source news corpus
(paper §3.3 / Table 1), pre-filtered by **stock symbol and date** via platform retrieval
APIs. That corpus is unavailable and out of scope for the unified control set. As the
substitute candidate pool we use the **unified train split** (`data/merged/merged.train.jsonl`)
and retrieve the **top-k = 3** most similar labeled examples per query (SBERT
`all-mpnet-base-v2`, cosine similarity), injected as context before the query.

Retrieval draws from the **train split only** — never the test split — so no gold label
leaks into the prompt. Training is **plain SFT** (no RAG context); RAG is applied **only at
inference**.

## Files

- `carc/train_lora_sft.py` — instruction-tuning stage (reused from the FinGPT-family SFT).
- `carc/method.py` — loads base + LoRA adapter, builds the SBERT retrieval index, and runs
  RAG-augmented `predict()`.
- `carc/run.sh` — SLURM A100 job: train → eval → production.

## v2 (Sept 2026)
The adapter is now trained WITH the retrieved-context block in the prompt (`RECIPE["context_k"]=3`
in `carc/method.py`, built by `eval/train_lora.py` from the train pool, excluding each record
itself), so inference-time retrieval no longer creates a train/test prompt mismatch. The
`I_RAG_RL_K=0` run in `experiments/manifests/07_compute.tsv` is the retrieval ablation on this
context-trained adapter. Run everything from `main` (`experiments/README.md`).
