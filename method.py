"""METHOD — Retrieval-augmented LLaMA (Zhang et al. 2023, arXiv:2310.04027).  KLASS=frozen.

Isolates the retrieval-augmentation module on the frozen shared base: threshold-gated,
variable-count retrieval of LABEL-FREE background passages from the train pool (SBERT cosine),
concatenated before the query. No instruction tuning, no RL (those are i_rag_rl). Labels are
withheld from retrieved passages so this stays distinct from in-context learning.

Offline substitutions (documented): paper's live web scraping -> train-split texts;
paper's 0.8 overlap coefficient -> cosine >= 0.50; near-duplicates (>= 0.97) dropped;
at most 5 passages. Greedy by default (FF_DECODING=sample reproduces the paper's T=1.0).

Knobs (env):  FF_TRAIN_POOL (LOSO-safe pool), RAG_SIM (0.50), RAG_DUP (0.97), RAG_MAX_CTX (5)
"""
import sys, pathlib
_p = pathlib.Path(__file__).resolve()
for _d in (_p.parent, *_p.parents):
    if (_d / "eval" / "ffcommon.py").exists():
        sys.path.insert(0, str(_d / "eval")); break
import ffcommon as ff  # noqa: E402

NAME = "llama_rag"
KLASS = "frozen"
TIER = "prompt-opt"
RECIPE = None
TRAINING_GPU_HOURS = 0.0

_SIM = ff.env("RAG_SIM", 0.50, float)
_DUP = ff.env("RAG_DUP", 0.97, float)
_MAX_CTX = ff.env("RAG_MAX_CTX", 5, int)
TEMPERATURE = ff.env("FF_TEMPERATURE", 1.0, float)
MAX_NEW = ff.env("FF_MAX_NEW", 5, int)
_EMBED_ID = "sentence-transformers/all-mpnet-base-v2"
_SYSTEM = ("You are an expert in financial sentiment analysis. Given a financial text "
           "(news, headline, tweet, or statement), determine the sentiment it expresses "
           "toward the relevant financial entity, event, or market. "
           "Answer with exactly one word: negative, neutral, or positive.")

_tok = _model = _embedder = None
_corpus_texts = None
_corpus_emb = None


def setup():
    global _tok, _model, _embedder, _corpus_texts, _corpus_emb
    from sentence_transformers import SentenceTransformer
    ff.set_seed()
    _embedder = SentenceTransformer(_EMBED_ID)
    seen, texts = set(), []
    for r in ff.load_jsonl(ff.train_pool()):
        if r["text"] not in seen:
            seen.add(r["text"]); texts.append(r["text"])        # labels deliberately dropped
    _corpus_texts = texts
    _corpus_emb = _embedder.encode(texts, normalize_embeddings=True, convert_to_numpy=True,
                                   show_progress_bar=False, batch_size=256)
    _tok, _model = ff.load_causal()


def _retrieve(texts):
    import numpy as np
    q = _embedder.encode(texts, normalize_embeddings=True, convert_to_numpy=True,
                         show_progress_bar=False)
    sims = q @ _corpus_emb.T
    out = []
    for row in sims:
        kept = []
        for j in np.argsort(-row):
            s = row[j]
            if s >= _DUP:
                continue
            if s < _SIM:
                break
            kept.append(_corpus_texts[j])
            if len(kept) >= _MAX_CTX:
                break
        out.append(kept)
    return out


def _prompt(text, ctx):
    parts = []
    if ctx:
        parts.append("Background context retrieved from related financial texts "
                     "(may be partially irrelevant; use only if helpful):")
        parts += [f"- {c}" for c in ctx]
        parts.append("")
    parts += ["Classify the sentiment of the following financial statement.",
              f"Text: {text}", "Sentiment:"]
    return ff.chat_prompt(_tok, "\n".join(parts), system=_SYSTEM)


def _infer(texts):
    prompts = [_prompt(t, c) for t, c in zip(texts, _retrieve(texts))]
    outs = ff.generate(_tok, _model, prompts, max_new_tokens=MAX_NEW,
                       do_sample=(ff.decoding() == "sample"), temperature=TEMPERATURE)
    return [ff.parse_label(o, "first") for o in outs]


def predict(text):
    if _model is None:
        setup()
    return _infer([text])[0]


def predict_batch(texts, batch_size=16):
    if _model is None:
        setup()
    out = []
    for chunk in ff.chunks(texts, batch_size or 16):
        out.extend(_infer(chunk))
    return out
