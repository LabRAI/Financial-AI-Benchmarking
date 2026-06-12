"""I-RAG-RL (Aligning LLMs with Human Instructions and Stock Market Feedback in FSA,
arXiv:2410.14926) on the shared Llama-3.1-8B base -- predict wrapper.

I-RAG-RL stacks three components on LLaMA: (I) instruction tuning, (RAG) retrieval of
external context, and (RL) PPO refinement of the RAG *source weights* using stock-market
feedback. On the unified control set, only (I) + (RAG) are reproducible:

  * Instruction tuning: a LoRA adapter trained by carc/train_lora_sft.py on the unified
    train set (the paper calls this "analogous to Instruct-FinGPT").
  * RAG at inference: for each query we retrieve the top-k=3 most similar LABELED examples
    from the unified train pool (SBERT cosine) and inject them as context before the query.

The (RL) market-feedback source-weighting stage is REDUCED OUT and documented -- see
carc/README.md (Option A). Reason: the control set has no stock prices and no multi-source
corpus, and the benchmark excludes return/Sharpe targets, so there is no market-feedback
reward to optimize. This is a documented simplification, not an omission.

The paper retrieves from an external multi-source news corpus pre-filtered by stock symbol
and date (candidate pool, paper SS3.3 / Table 1). That corpus is unavailable and out of
scope for the unified control set; the unified train split is the substitute candidate pool,
which keeps the comparison on the shared data. Retrieval draws from merged.train.jsonl ONLY
(never the test split -> no label leakage into the prompt).

Decoding is greedy (deterministic) for reproducibility. Base model held fixed at
Llama-3.1-8B per the benchmark rule (paper used LLaMA 2 7B-70B).

Run on CARC (needs the LLM + adapter + embedder + a GPU):
    pip install transformers torch peft sentence-transformers numpy
    python eval/evaluate.py   --method carc/method.py --name i_rag_rl
    python eval/production.py --method carc/method.py --name i_rag_rl --gpu-cost-per-hour 1.50
"""
import json
import os

import numpy as np
import torch
from peft import PeftModel
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

NAME = "i_rag_rl"
KLASS = "tuning"
TRAINING_GPU_HOURS = float(os.environ.get("METHOD_TRAIN_GPU_HOURS", "0") or 0)

BASE = os.environ.get("LLAMA_BASE", "meta-llama/Llama-3.1-8B-Instruct")
ADAPTER = os.environ.get("METHOD_CKPT", "checkpoints/i_rag_rl")
# Local SBERT retriever (same embedder used by the clustering-icl method).
_EMBED_ID = os.environ.get("I_RAG_RL_EMBED", "sentence-transformers/all-mpnet-base-v2")
_RAG_POOL = os.environ.get("I_RAG_RL_POOL", "data/merged/merged.train.jsonl")
_K = int(os.environ.get("I_RAG_RL_K", "3"))          # top-k retrieved demonstrations

# Must match the instruction the LoRA adapter was trained on (carc/train_lora_sft.py).
INSTRUCTION = ("Classify the sentiment of the following financial text as positive, "
               "negative, or neutral. Answer with one word.")
LABELS = ("negative", "neutral", "positive")

_tok = _model = _device = None
_embedder = _pool = _pool_emb = None


def _load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def setup():
    global _tok, _model, _device, _embedder, _pool, _pool_emb
    _device = "cuda" if torch.cuda.is_available() else "cpu"

    # --- instruction-tuned generator (base + LoRA adapter) ---
    _tok = AutoTokenizer.from_pretrained(ADAPTER)
    if _tok.pad_token is None:
        _tok.pad_token = _tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16)
    _model = PeftModel.from_pretrained(base, ADAPTER).to(_device).eval()

    # --- RAG retrieval index over the unified train pool (the substitute candidate pool) ---
    _pool = _load_jsonl(_RAG_POOL)
    _embedder = SentenceTransformer(_EMBED_ID, device=_device)
    _pool_emb = _embedder.encode(
        [r["text"] for r in _pool], normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=False, batch_size=128)


def _retrieve(text):
    q = _embedder.encode([text], normalize_embeddings=True, convert_to_numpy=True)[0]
    sims = _pool_emb @ q                                  # cosine (vectors are normalized)
    idx = np.argpartition(-sims, _K)[:_K]
    idx = idx[np.argsort(-sims[idx])]
    return [_pool[i] for i in idx]


def _context_block(neighbors):
    lines = ["Here are some related labeled examples for reference:"]
    for r in neighbors:
        lines.append(f'- Text: "{r["text"]}" Sentiment: {r["label"]}')
    return "\n".join(lines)


def _parse(text):
    text = text.lower()
    for lab in LABELS:
        if lab in text:
            return lab
    return "neutral"


def predict(text):
    if _model is None:
        setup()
    content = (INSTRUCTION + "\n\n" + _context_block(_retrieve(text))
               + "\n\nNow classify the following.\nText: " + text)
    msgs = [{"role": "user", "content": content}]
    prompt = _tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = _tok(prompt, return_tensors="pt", truncation=True, max_length=2048).to(_device)
    with torch.no_grad():
        out = _model.generate(**enc, max_new_tokens=5, do_sample=False,
                              pad_token_id=_tok.pad_token_id)
    gen = _tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return _parse(gen)


def predict_batch(texts):
    if _model is None:
        setup()
    return [predict(t) for t in texts]
