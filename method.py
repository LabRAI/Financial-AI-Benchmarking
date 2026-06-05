"""METHOD file — Retrieval-Augmented LLaMA (Zhang et al. 2023, arXiv:2310.04027).

Replicates the *retrieval-augmentation* module of the FinGPT-RAG paper
("Enhancing Financial Sentiment Analysis via Retrieval Augmented LLMs") applied
to a FROZEN shared LLM. This branch isolates the RETRIEVAL contribution only:
there is no instruction tuning and no RL here (that full variant is `i-rag-rl`).
The LLM is held constant across the benchmark; only "retrieve context, then
classify" is "the method".

How the paper does it (§ Knowledge Retrieval):
    (a) Multi-Source Knowledge Query: scrape candidate snippets from external
        financial sources (news, filings, social) for each terse query.
    (b) Similarity-Based Retrieval: keep snippets whose *modified overlap
        coefficient* (Szymkiewicz-Simpson) with the query exceeds 0.8 -> a
        VARIABLE number of context passages (possibly zero), never a fixed top-k.
    Then concatenate the kept context with the query and classify.

Offline, reproducible substitutions (documented, like clustering-icl's embedder
swap). The paper's live web scraping is non-reproducible and a network/data
confound, so we replace the moving parts while preserving the *mechanism*
(threshold-gated, variable-count retrieval):
    retrieval corpus -> data/merged/merged.train.jsonl, LABELS WITHHELD, train
                        split only (so retrieved text is context, not few-shot
                        labels -> stays distinct from clustering-icl).
    similarity       -> cosine over all-mpnet-base-v2 embeddings (768-d, the same
                        local stand-in clustering-icl uses) instead of the
                        word-overlap coefficient. Cosine and the overlap
                        coefficient are NOT on the same scale, so the paper's
                        0.8 cutoff does not transfer; we gate on a cosine
                        threshold (_SIM_THRESHOLD) and keep the "variable count,
                        possibly zero" behaviour. Tune _SIM_THRESHOLD on
                        data/merged/merged.val.jsonl, never on test.
    leakage guard    -> drop hits with cosine >= _DUP_THRESHOLD (near-duplicates
                        of the query): they add no context and risk leaking the
                        item across the merged corpora's overlapping sources.
    length guard     -> cap kept passages at _MAX_CTX (prompt-length safety).

Adapter: a unified record {id,text,label,label_id,split,...} -> a 3-class prompt
whose only method-specific ingredient is the retrieved background context.

Run on CARC (needs the LLM + embedder + a GPU):
    pip install transformers torch sentence-transformers scikit-learn numpy
    python eval/evaluate.py   --method method.py --name llama-rag
    python eval/production.py --method method.py --name llama-rag --gpu-cost-per-hour 1.50
"""
import json

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

NAME = "llama-rag"
KLASS = "prompt-opt"          # "prompt-opt" | "inference" | "tuning"
TRAINING_GPU_HOURS = 0.0      # frozen LLM + retrieval only; no fine-tuning

# --- retrieval settings (paper-aligned mechanism; offline substitutions) ---
_SIM_THRESHOLD = 0.50         # cosine cutoff (stand-in for the paper's 0.8 overlap
                              # coefficient); keep passages at least this similar.
_DUP_THRESHOLD = 0.97         # >= this cosine == treat as the query itself -> skip.
_MAX_CTX = 5                  # cap on kept passages (the paper's count is variable).
TEMPERATURE = 1.0
LABELS = ("negative", "neutral", "positive")

# Shared benchmark LLM (held constant across all LLM-based methods) so a score
# gap reflects the *retrieval augmentation*, not the model. Same base used by the
# clustering-icl method on its branch.
_LLM_ID = "meta-llama/Llama-3.1-8B-Instruct"

# Local stand-in for the paper's external retrieval: all-mpnet-base-v2 (768-d,
# strongest general-purpose SBERT) runs fully offline -- no API/network at eval.
_EMBED_ID = "sentence-transformers/all-mpnet-base-v2"

_CORPUS = "data/merged/merged.train.jsonl"
_SEED = 42
_MAX_NEW_TOKENS = 5           # one label word is enough
_MAX_LEN = 2048               # retrieved context lengthens prompts

_tok = _model = _device = None
_embedder = None
_corpus_texts = None          # list[str], labels deliberately NOT stored
_corpus_emb = None            # (N, d) unit-normalized embeddings


def _load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def _build_corpus():
    """Load the train split as a label-free context corpus and embed it once.

    Only the `text` field is kept -- labels are withheld so retrieved passages
    are background CONTEXT, not few-shot demonstrations (that would collapse this
    method into in-context learning and conflate it with clustering-icl).
    """
    global _corpus_texts, _corpus_emb
    recs = _load_jsonl(_CORPUS)
    # de-duplicate identical strings so the corpus carries distinct context
    seen, texts = set(), []
    for r in recs:
        t = r["text"]
        if t not in seen:
            seen.add(t)
            texts.append(t)
    _corpus_texts = texts
    _corpus_emb = _embedder.encode(
        texts, normalize_embeddings=True, convert_to_numpy=True,
        show_progress_bar=False, batch_size=256,
    )


def setup():
    global _tok, _model, _device, _embedder
    _device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(_SEED)

    _embedder = SentenceTransformer(_EMBED_ID, device=_device)
    _build_corpus()

    _tok = AutoTokenizer.from_pretrained(_LLM_ID)
    if _tok.pad_token_id is None:
        _tok.pad_token = _tok.eos_token
    _tok.padding_side = "left"   # required for correct left-padded causal generation
    _model = AutoModelForCausalLM.from_pretrained(
        _LLM_ID, torch_dtype=torch.float16 if _device == "cuda" else torch.float32,
    ).to(_device).eval()


def _retrieve(texts):
    """For each query return a (variable, possibly empty) list of context strings.

    Threshold-gated like the paper: keep corpus passages with cosine in
    [_SIM_THRESHOLD, _DUP_THRESHOLD), sorted by descending similarity, capped at
    _MAX_CTX. Near-duplicates (>= _DUP_THRESHOLD) are dropped as leakage/echo.
    """
    q = _embedder.encode(texts, normalize_embeddings=True, convert_to_numpy=True,
                         show_progress_bar=False)
    sims = q @ _corpus_emb.T                     # cosine (both unit-normalized)
    out = []
    for row in sims:
        order = np.argsort(-row)                 # most similar first
        kept = []
        for j in order:
            s = row[j]
            if s >= _DUP_THRESHOLD:              # query itself / near-duplicate
                continue
            if s < _SIM_THRESHOLD:               # sorted desc -> nothing better left
                break
            kept.append(_corpus_texts[j])
            if len(kept) >= _MAX_CTX:
                break
        out.append(kept)
    return out


# Prompt mirrors the paper's framing: task background, then the retrieved context
# (clearly marked as possibly-irrelevant external info), then the target query.
_SYSTEM = (
    "You are an expert in financial sentiment analysis. Given a financial text "
    "(news, headline, tweet, or statement), determine the sentiment it expresses "
    "toward the relevant financial entity, event, or market. "
    "Answer with exactly one word: negative, neutral, or positive."
)


def _prompt(text, contexts):
    parts = []
    if contexts:
        parts.append("Background context retrieved from related financial texts "
                     "(may be partially irrelevant; use only if helpful):")
        for c in contexts:
            parts.append(f"- {c}")
        parts.append("")
    parts.append("Classify the sentiment of the following financial statement.")
    parts.append(f"Text: {text}")
    parts.append("Sentiment:")
    user = "\n".join(parts)
    return _tok.apply_chat_template(
        [{"role": "system", "content": _SYSTEM},
         {"role": "user", "content": user}],
        tokenize=False, add_generation_prompt=True,
    )


def _parse(generated):
    g = generated.lower()
    for lab in LABELS:                       # first canonical label mentioned wins
        if lab in g:
            return lab
    return "neutral"                         # documented fallback for off-format output


def _infer(texts):
    contexts = _retrieve(texts)
    prompts = [_prompt(t, c) for t, c in zip(texts, contexts)]
    enc = _tok(prompts, return_tensors="pt", padding=True,
               truncation=True, max_length=_MAX_LEN).to(_device)
    with torch.no_grad():
        out = _model.generate(
            **enc, max_new_tokens=_MAX_NEW_TOKENS, do_sample=True,
            temperature=TEMPERATURE, pad_token_id=_tok.pad_token_id,
        )
    new = out[:, enc["input_ids"].shape[1]:]
    decoded = _tok.batch_decode(new, skip_special_tokens=True)
    return [_parse(d) for d in decoded]


def predict(text):
    if _model is None:
        setup()
    return _infer([text])[0]


def predict_batch(texts, batch_size=16):
    if _model is None:
        setup()
    out = []
    for i in range(0, len(texts), batch_size):
        out.extend(_infer(texts[i:i + batch_size]))
    return out
