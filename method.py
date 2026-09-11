"""METHOD — Clustering-based ICL (Wei & Liu 2025, arXiv:2503.04873).  KLASS=frozen.

Prompt-optimization recipe: pick K few-shot demonstrations by class-stratified KMeans over
SBERT embeddings of the labeled pool (nearest-to-centroid per cluster), then classify with the
frozen shared base. Only the demonstration-selection strategy is "the method".

Paper-locked: K=6 (2 per class), static demonstrations, embedder = all-mpnet-base-v2 as the
offline stand-in for text-embedding-004. The paper decodes at temperature 1.0; the benchmark
default is greedy (FF_DECODING=greedy) so every frozen method is deterministic — set
FF_DECODING=sample to reproduce the paper's setting.

Knobs (env):  ICL_K  (total demonstrations; 0 = zero-shot)      default 6
              FF_TRAIN_POOL  labeled pool (train split; LOSO-safe) default data/merged/merged.train.jsonl
              FF_BASE / FF_PRECISION / FF_DECODING / FF_TEMPERATURE / FF_MAX_NEW  (see eval/ffcommon.py)
"""
import sys, pathlib
_p = pathlib.Path(__file__).resolve()
for _d in (_p.parent, *_p.parents):
    if (_d / "eval" / "ffcommon.py").exists():
        sys.path.insert(0, str(_d / "eval")); break
import ffcommon as ff  # noqa: E402

NAME = "clustering_icl"
KLASS = "frozen"
TIER = "prompt-opt"
RECIPE = None
TRAINING_GPU_HOURS = 0.0

K = ff.env("ICL_K", 6, int)
TEMPERATURE = ff.env("FF_TEMPERATURE", 1.0, float)
MAX_NEW = ff.env("FF_MAX_NEW", 5, int)
_EMBED_ID = "sentence-transformers/all-mpnet-base-v2"

_SYSTEM = ("You are an expert in financial sentiment analysis. Given a financial text "
           "(news, headline, tweet, or statement), determine the sentiment it expresses "
           "toward the relevant financial entity, event, or market. "
           "Answer with exactly one word: negative, neutral, or positive.")

_tok = _model = None
_demo_prefix = ""


def _select_demonstrations():
    """Class-stratified clustering selection (paper §2.3 (iv)): per class, KMeans the pool
    embeddings into K/3 clusters and keep the record nearest each centroid."""
    import numpy as np
    from sentence_transformers import SentenceTransformer
    from sklearn.cluster import KMeans
    pool = ff.load_jsonl(ff.train_pool())
    embedder = SentenceTransformer(_EMBED_ID)
    per_class, extra = divmod(K, len(ff.LABELS))
    demos = []
    for i, lab in enumerate(ff.LABELS):
        recs = [r for r in pool if r["label"] == lab]
        n_clusters = min(per_class + (1 if i < extra else 0), len(recs))
        if n_clusters == 0:
            continue
        emb = embedder.encode([r["text"] for r in recs], normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False, batch_size=256)
        km = KMeans(n_clusters=n_clusters, random_state=ff.seed(), n_init=10).fit(emb)
        for c in range(n_clusters):
            members = np.where(km.labels_ == c)[0]
            d = np.linalg.norm(emb[members] - km.cluster_centers_[c], axis=1)
            demos.append(recs[members[int(d.argmin())]])
    return demos


def setup():
    global _tok, _model, _demo_prefix
    ff.set_seed()
    if K > 0:
        lines = ["Here are some labeled examples:", ""]
        for d in _select_demonstrations():
            lines += [f"Text: {d['text']}", f"Sentiment: {d['label']}", ""]
        _demo_prefix = "\n".join(lines) + "\n"
    _tok, _model = ff.load_causal()


def _prompt(text):
    return ff.chat_prompt(_tok, f"{_demo_prefix}Classify the following.\nText: {text}\nSentiment:",
                          system=_SYSTEM)


def _infer(texts):
    outs = ff.generate(_tok, _model, [_prompt(t) for t in texts], max_new_tokens=MAX_NEW,
                       do_sample=(ff.decoding() == "sample"), temperature=TEMPERATURE)
    return [ff.parse_label(o, "first") for o in outs]


def predict(text):
    if _model is None:
        setup()
    return _infer([text])[0]


def predict_batch(texts, batch_size=32):
    if _model is None:
        setup()
    out = []
    for chunk in ff.chunks(texts, batch_size or 32):
        out.extend(_infer(chunk))
    return out
