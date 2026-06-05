"""METHOD file — Clustering-based ICL (Wei & Liu 2025, arXiv:2503.04873).

Replicates the "Clustering-based Selection" in-context-learning strategy from
"Are LLMs Good In-context Learners for Financial Sentiment Analysis?". The method
is a *prompt-optimization* recipe: pick few-shot demonstrations by clustering a
labeled pool, then classify each query with a frozen LLM. The LLM is held constant
across the benchmark; only the demonstration-selection strategy is "the method".

Paper-locked hyperparameters (see §2.3 (iv), §3.1):
    K (# shots)   = 6
    selection     = class-stratified KMeans, sample nearest each centroid (STATIC)
    decoding temp = 1.0
    embedder      = Google text-embedding-004  -> substituted with a LOCAL equivalent
                    (all-mpnet-base-v2; 768-d, same dim/quality tier, no API needed)

Adapter: a unified record {id,text,label,label_id,split} -> a 3-class ICL prompt.
The demonstration pool is drawn from data/merged/merged.train.jsonl ONLY (the test
split is never used as a demo source -> no label leakage into the prompt).

Run on CARC (needs the LLM + embedder + a GPU):
    pip install transformers torch sentence-transformers scikit-learn numpy
    python eval/evaluate.py   --method method.py --name clustering-icl
    python eval/production.py --method method.py --name clustering-icl --gpu-cost-per-hour 1.50
"""
import json

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from transformers import AutoModelForCausalLM, AutoTokenizer

NAME = "clustering-icl"
KLASS = "prompt-opt"          # "prompt-opt" | "inference" | "tuning"
TRAINING_GPU_HOURS = 0.0      # inference-only; no fine-tuning

# --- paper-locked settings ---
K = 6                         # total demonstrations (§3.1 default shots = 6)
TEMPERATURE = 1.0             # §3.1 "temperature of LLMs is set to 1"
LABELS = ("negative", "neutral", "positive")

# Shared benchmark LLM (held constant across all LLM-based methods). The paper
# used 100B+ models (GPT-4, Llama-3.1-405B, ...); we use the team's shared base so
# a score gap reflects the *selection method*, not the model.
_LLM_ID = "meta-llama/Llama-3.1-8B-Instruct"

# Local stand-in for text-embedding-004: all-mpnet-base-v2 is the strongest
# general-purpose SBERT model (768-d, matching text-embedding-004's dimensionality
# and quality tier) and runs fully offline -- no API key / network at eval time.
_EMBED_ID = "sentence-transformers/all-mpnet-base-v2"

_TRAIN_POOL = "data/merged/merged.train.jsonl"
_SEED = 42
_MAX_NEW_TOKENS = 5           # one label word is enough

_tok = _model = _device = None
_demo_prefix = None           # static: built once, reused for every query


def _load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def _select_demonstrations():
    """Class-stratified clustering selection (paper §2.3 (iv)).

    For each class, KMeans the train embeddings into K/num_classes clusters and
    keep the sample nearest each centroid -> representative + diverse, and balanced
    across labels. K=6 over 3 classes -> 2 demonstrations per class.
    """
    pool = _load_jsonl(_TRAIN_POOL)
    embedder = SentenceTransformer(_EMBED_ID, device=_device)

    by_label = {lab: [r for r in pool if r["label"] == lab] for lab in LABELS}
    per_class = K // len(LABELS)
    extra = K % len(LABELS)   # hand any remainder to the first classes (K=6 -> 0)

    demos = []
    for i, lab in enumerate(LABELS):
        recs = by_label[lab]
        n_clusters = per_class + (1 if i < extra else 0)
        if not recs or n_clusters == 0:
            continue
        emb = embedder.encode([r["text"] for r in recs], normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False)
        n_clusters = min(n_clusters, len(recs))
        km = KMeans(n_clusters=n_clusters, random_state=_SEED, n_init=10).fit(emb)
        for c in range(n_clusters):
            members = np.where(km.labels_ == c)[0]
            d = np.linalg.norm(emb[members] - km.cluster_centers_[c], axis=1)
            demos.append(recs[members[int(d.argmin())]])
    return demos


def _build_demo_prefix(demos):
    lines = ["Here are some labeled examples:", ""]
    for d in demos:
        lines.append(f"Text: {d['text']}")
        lines.append(f"Sentiment: {d['label']}")
        lines.append("")
    return "\n".join(lines)


# Prompt template mirrors the paper's 3 parts (§2.2): task background, the FSA
# requirement, and a restriction to the three classes.
_SYSTEM = (
    "You are an expert in financial sentiment analysis. Given a financial text "
    "(news, headline, tweet, or statement), determine the sentiment it expresses "
    "toward the relevant financial entity, event, or market. "
    "Answer with exactly one word: negative, neutral, or positive."
)


def setup():
    global _tok, _model, _device, _demo_prefix
    _device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(_SEED)

    _demo_prefix = _build_demo_prefix(_select_demonstrations())

    _tok = AutoTokenizer.from_pretrained(_LLM_ID)
    if _tok.pad_token_id is None:
        _tok.pad_token = _tok.eos_token
    _tok.padding_side = "left"   # required for correct left-padded causal generation
    _model = AutoModelForCausalLM.from_pretrained(
        _LLM_ID, torch_dtype=torch.float16 if _device == "cuda" else torch.float32,
    ).to(_device).eval()


def _prompt(text):
    user = f"{_demo_prefix}\nClassify the following.\nText: {text}\nSentiment:"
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
    prompts = [_prompt(t) for t in texts]
    enc = _tok(prompts, return_tensors="pt", padding=True,
               truncation=True, max_length=2048).to(_device)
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


def predict_batch(texts, batch_size=32):
    if _model is None:
        setup()
    out = []
    for i in range(0, len(texts), batch_size):
        out.extend(_infer(texts[i:i + batch_size]))
    return out
