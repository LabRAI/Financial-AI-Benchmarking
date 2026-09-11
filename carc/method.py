"""METHOD — I-RAG-RL (Zhao & Welsch 2024, arXiv:2410.14926) on the shared base.  KLASS=adapted.

(I) instruction tuning + (RAG) retrieval of the top-k labeled train neighbours (SBERT cosine)
injected before the query. (RL) market-feedback re-weighting of retrieval sources is reduced
out: the control set has no prices and no multi-source corpus (documented, not omitted).

FIX vs. the previous version: the adapter is now trained WITH the same retrieved-context block
it sees at inference (RECIPE context_k=3, built by eval/train_lora.py from the train pool,
excluding each record itself). Previously the adapter was trained on context-free prompts and
context was injected only at test time, so "retrieval hurts" measured a train/inference prompt
mismatch. The I_RAG_RL_K=0 run in 07_compute now ablates retrieval on a context-trained model.

Knobs (env):  I_RAG_RL_K (3; 0 = no retrieval)  FF_TRAIN_POOL (LOSO-safe pool)  FF_CKPT
"""
import sys, pathlib
_p = pathlib.Path(__file__).resolve()
for _d in (_p.parent, *_p.parents):
    if (_d / "eval" / "ffcommon.py").exists():
        sys.path.insert(0, str(_d / "eval")); break
import ffcommon as ff  # noqa: E402

NAME = "i_rag_rl"
KLASS = "adapted"
TIER = "pe-tuning"
PRECISION = ff.precision()
RECIPE = dict(recipe="gen", context_k=3, epochs=2, bs=8, grad_accum=1, lr=1e-4, warmup_ratio=0.03,
              scheduler="cosine", max_length=512, lora_r=16, lora_alpha=32, lora_dropout=0.05,
              lora_targets="q_proj,k_proj,v_proj,o_proj", select_best=False)
TRAINING_GPU_HOURS = 0.0

INSTRUCTION = ("Classify the sentiment of the following financial text as positive, "
               "negative, or neutral. Answer with one word.")
K = ff.env("I_RAG_RL_K", 3, int)
MAX_NEW = ff.env("FF_MAX_NEW", 5, int)
_EMBED_ID = "sentence-transformers/all-mpnet-base-v2"
_tok = _model = _embedder = _pool = _pool_emb = None


def setup():
    global _tok, _model, _embedder, _pool, _pool_emb
    ff.set_seed()
    _tok, _model = ff.load_causal(adapter=ff.ckpt_dir(NAME), p=PRECISION)
    if K > 0:
        from sentence_transformers import SentenceTransformer
        _pool = ff.load_jsonl(ff.train_pool())
        _embedder = SentenceTransformer(_EMBED_ID)
        _pool_emb = _embedder.encode([r["text"] for r in _pool], normalize_embeddings=True,
                                     convert_to_numpy=True, show_progress_bar=False, batch_size=256)


def _context(texts):
    import numpy as np
    if K == 0:
        return [None] * len(texts)
    q = _embedder.encode(texts, normalize_embeddings=True, convert_to_numpy=True,
                         show_progress_bar=False)
    sims = q @ _pool_emb.T
    blocks = []
    for row in sims:
        idx = np.argpartition(-row, K)[:K]
        idx = idx[np.argsort(-row[idx])]
        lines = ["Here are some related labeled examples for reference:"]
        lines += [f'- Text: "{_pool[i]["text"]}" Sentiment: {_pool[i]["label"]}' for i in idx]
        blocks.append("\n".join(lines))
    return blocks


def _prompt(text, ctx):
    if ctx:
        user = INSTRUCTION + "\n\n" + ctx + "\n\nNow classify the following.\nText: " + text
    else:
        user = INSTRUCTION + "\n\nText: " + text
    return ff.chat_prompt(_tok, user)


def _infer(texts):
    prompts = [_prompt(t, c) for t, c in zip(texts, _context(texts))]
    outs = ff.generate(_tok, _model, prompts, max_new_tokens=MAX_NEW, do_sample=False)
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
