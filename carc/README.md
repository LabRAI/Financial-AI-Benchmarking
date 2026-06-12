# BioFinBERT on the unified control set

Method branch for **BioFinBERT** — BioBERT (a biomedical-domain-pretrained encoder) fine-tuned
for financial sentiment analysis. This note documents how the original method maps onto the
benchmark's fixed-base / unified-data rules.

## The reduction (fixed-base rule)

BioFinBERT's defining trait is its **biomedical base encoder** (BioBERT). The benchmark holds
the base model fixed at **Llama-3.1-8B** ("even the BERT-paper methods run as LoRA on
Llama-3.1-8B"), so:

- The **biomedical base pretraining drops out** when the base is swapped — exactly as
  FinBERT-LC's BERT-specific NSP pretraining drops out on its branch.
- What remains on the control set is a **straight LoRA sequence-classification fine-tune** of
  Llama-3.1-8B on the unified train set (3 labels), so a score/cost gap reflects the method,
  not the base model.

**No synthetic augmentation.** FinBERT-LC adds synthetic long-sentence augmentation; BioFinBERT
does not. Leaving it out here is deliberate — it is the **one component that distinguishes the
two tuning methods** in this controlled comparison.

## Original-architecture artifact (optional replication)

The original BioBERT checkpoint (fine-tuned on Financial PhraseBank) is kept only as the
**optional replication sanity check**, not the benchmark number:

- Weights and config live under `replication/` (moved out of the repo root to keep it clean).
- The model card is at `replication/MODEL_CARD.md`.
- `examples/method_biofinbert.py` (the shared template) loads the BioBERT model from
  HuggingFace and can be used for the optional replication check.

The benchmark path never uses these weights — it uses Llama-3.1-8B via the LoRA adapter.

## Files

- `carc/train_biofinbert.py` — LoRA seq-cls fine-tune on the unified train set (no synthetic aug).
- `carc/method.py` — loads base + LoRA adapter and runs argmax `predict()`.
- `carc/run.sh` — SLURM A100 job: train → eval → production.
