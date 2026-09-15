"""Shared helpers for every FinFrontier method file and trainer.

Import from a method file with:

    import sys, pathlib
    _p = pathlib.Path(__file__).resolve()
    for _d in (_p.parent, *_p.parents):
        if (_d / "eval" / "ffcommon.py").exists():
            sys.path.insert(0, str(_d / "eval")); break
    import ffcommon as ff

(When the harness runs a method it also puts eval/ on sys.path and sets
PYTHONPATH, so the bootstrap is only needed for running a file by hand.)

Environment contract (read by every method; all optional):
    FF_BASE        HF id of the base checkpoint            default: meta-llama/Llama-3.1-8B-Instruct
    FF_CKPT        LoRA adapter dir for adapted methods    default: checkpoints/<NAME>
    FF_SEED        int                                     default: 42
    FF_PRECISION   bf16 | fp16 | int8 | int4               default: bf16
    FF_DECODING    greedy | sample                         default: greedy   (frozen methods only)
    FF_TEMPERATURE float, used when FF_DECODING=sample     default: per method
    FF_TRAIN_POOL  jsonl used as demo/retrieval pool       default: data/merged/merged.train.jsonl
    FF_MAX_NEW     override max_new_tokens                 default: per method
Method-specific knobs are documented in each method file (ICL_K, PALM_COT_PATHS, HAD_AGENTS, I_RAG_RL_K, ...).
"""
from __future__ import annotations

import json
import os
import random
import re
import subprocess
import time
from pathlib import Path

LABELS = ("negative", "neutral", "positive")
L2I = {l: i for i, l in enumerate(LABELS)}
DEFAULT_BASE = "meta-llama/Llama-3.1-8B-Instruct"


# ----------------------------------------------------------------------------
# env
# ----------------------------------------------------------------------------
def env(name, default=None, cast=str):
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    return cast(v)


def base_id(default=DEFAULT_BASE):
    """FF_BASE wins; LLAMA_BASE kept for backward compatibility with old run.sh files."""
    return env("FF_BASE") or env("LLAMA_BASE") or default


def ckpt_dir(name):
    return env("FF_CKPT") or env("METHOD_CKPT") or f"checkpoints/{name}"


def seed():
    return env("FF_SEED", 42, int)


def precision():
    p = env("FF_PRECISION", "bf16").lower()
    assert p in ("bf16", "fp16", "fp32", "int8", "int4"), f"bad FF_PRECISION={p}"
    return p


def decoding(default="greedy"):
    d = env("FF_DECODING", default).lower()
    assert d in ("greedy", "sample"), f"bad FF_DECODING={d}"
    return d


def train_pool():
    return env("FF_TRAIN_POOL", "data/merged/merged.train.jsonl")


def set_seed(s=None):
    s = seed() if s is None else s
    random.seed(s)
    try:
        import numpy as np
        np.random.seed(s)
    except Exception:
        pass
    try:
        import torch
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)
    except Exception:
        pass
    return s


# ----------------------------------------------------------------------------
# call / token accounting (production.py reads these)
# ----------------------------------------------------------------------------
class _Stats:
    def __init__(self):
        self.reset()

    def reset(self):
        self.prompt_tokens = 0
        self.generated_tokens = 0
        self.model_calls = 0
        self.queries = 0

    def add(self, prompt_tokens=0, generated_tokens=0, model_calls=1):
        self.prompt_tokens += int(prompt_tokens)
        self.generated_tokens += int(generated_tokens)
        self.model_calls += int(model_calls)

    def query_done(self, n=1):
        self.queries += n

    def snapshot(self):
        q = max(self.queries, 1)
        return {
            "queries": self.queries,
            "prompt_tokens_total": self.prompt_tokens,
            "generated_tokens_total": self.generated_tokens,
            "model_calls_total": self.model_calls,
            "prompt_tokens_per_query": self.prompt_tokens / q,
            "generated_tokens_per_query": self.generated_tokens / q,
            "model_calls_per_query": self.model_calls / q,
        }


STATS = _Stats()


# ----------------------------------------------------------------------------
# model loading
# ----------------------------------------------------------------------------
def _dtype(p):
    import torch
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32,
            "int8": torch.bfloat16, "int4": torch.bfloat16}[p]


def load_kwargs(p=None, device_map="auto"):
    """from_pretrained kwargs for the requested precision."""
    import os
    import torch
    p = p or precision()
    device_map = os.environ.get("FF_DEVICE_MAP", device_map)
    if torch.cuda.is_available() and device_map == "auto" and int(os.environ.get("FF_GPUS", "1")) > 1:
        device_map = "balanced"
    if p in ("int8", "int4") and not torch.cuda.is_available():
        print(f"[ffcommon] {p} needs CUDA (bitsandbytes); falling back to fp32 on CPU")
        p = "fp32"
    if not torch.cuda.is_available():
        device_map = None
    kw = {"torch_dtype": _dtype(p), "device_map": device_map}
    if p in ("int8", "int4"):
        from transformers import BitsAndBytesConfig
        import torch
        if p == "int8":
            kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        else:
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    return kw


def load_tokenizer(path, padding_side="left"):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = padding_side
    return tok


def _resolve_ckpt(base, adapter):
    """A checkpoint dir holding FULL weights (config.json, no adapter_config.json — produced by
    train_lora.py --full) is loaded as the base itself; a LoRA dir is loaded on top of `base`."""
    if adapter:
        d = Path(adapter)
        if not (d / "adapter_config.json").exists() and (d / "config.json").exists():
            return str(d), None
    return base, adapter


def load_causal(base=None, adapter=None, p=None):
    """Causal LM (+ optional LoRA adapter). Returns (tok, model)."""
    from transformers import AutoModelForCausalLM
    base = base or base_id()
    base, adapter = _resolve_ckpt(base, adapter)
    tok = load_tokenizer(adapter or base, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(base, **load_kwargs(p))
    model.config.pad_token_id = tok.pad_token_id
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    return tok, model.eval()


def load_seqcls(base=None, adapter=None, p=None, num_labels=3):
    """Sequence-classification model (+ optional LoRA adapter and saved head)."""
    from transformers import AutoModelForSequenceClassification
    base = base or base_id()
    base, adapter = _resolve_ckpt(base, adapter)
    tok = load_tokenizer(adapter or base, padding_side="right")
    model = AutoModelForSequenceClassification.from_pretrained(
        base, num_labels=num_labels, **load_kwargs(p))
    model.config.pad_token_id = tok.pad_token_id
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
        head = Path(adapter) / "score_head.pt"
        if head.exists():          # belt and braces: PEFT normally restores the head (modules_to_save)
            import torch
            sd = torch.load(head, map_location="cpu")
            try:
                _score_module(model).load_state_dict(sd)
            except Exception as e:  # key layout differs across PEFT versions; PEFT's own restore stands
                print(f"[ffcommon] score_head.pt not applied ({e.__class__.__name__}); using adapter's head")
    return tok, model.eval()


def _score_module(model):
    """Locate the classification head on a (Peft-wrapped) seq-cls model."""
    for attr in ("score", "classifier"):
        m = model
        for name in ("base_model", "model"):
            if hasattr(m, name) and hasattr(getattr(m, name), attr):
                return getattr(getattr(m, name), attr)
        if hasattr(m, attr):
            return getattr(m, attr)
    # fall back: search modules
    for n, mod in model.named_modules():
        if n.endswith("score") or n.endswith("classifier"):
            return mod
    raise AttributeError("no classification head found")


def model_device(model):
    import torch
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------
# prompting / generation
# ----------------------------------------------------------------------------
def chat_prompt(tok, user, system=None, history=None):
    """Render a chat prompt; falls back to folding `system` into the user turn for
    templates that reject a system role (some Mistral/Gemma templates)."""
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    for u, a in (history or []):
        msgs.append({"role": "user", "content": u})
        msgs.append({"role": "assistant", "content": a})
    msgs.append({"role": "user", "content": user})
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:
        if system:
            msgs = [m for m in msgs if m["role"] != "system"]
            msgs[0]["content"] = system + "\n\n" + msgs[0]["content"]
            try:
                return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            except Exception:
                pass
        # no chat template at all (raw base model)
        return (system + "\n\n" if system else "") + user + "\n"


def generate(tok, model, prompts, max_new_tokens=5, do_sample=False, temperature=1.0,
             top_p=0.95, num_return_sequences=1, max_length=2048):
    """Batched generation with token accounting. Returns list of decoded strings
    (len = len(prompts) * num_return_sequences, grouped by prompt)."""
    import torch
    dev = model_device(model)
    enc = tok(prompts, return_tensors="pt", padding=True, truncation=True,
              max_length=max_length).to(dev)
    gen_kw = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
                  num_return_sequences=num_return_sequences)
    if do_sample:
        gen_kw.update(do_sample=True, temperature=temperature, top_p=top_p)
    else:
        gen_kw.update(do_sample=False)
    with torch.no_grad():
        out = model.generate(**enc, **gen_kw)
    new = out[:, enc["input_ids"].shape[1]:]
    n_gen = int((new != tok.pad_token_id).sum().item())
    # a "call" is one decoded sequence: self-consistency with 8 paths = 8 calls per prompt
    STATS.add(prompt_tokens=int(enc["attention_mask"].sum().item()) * num_return_sequences,
              generated_tokens=n_gen, model_calls=len(prompts) * num_return_sequences)
    return tok.batch_decode(new, skip_special_tokens=True)


def parse_label(text, mode="first", default="neutral", extra=None):
    """Find a canonical label in free text. mode: first|last occurrence."""
    g = text.lower()
    alias = {"bullish": "positive", "bearish": "negative"}
    if extra:
        alias.update(extra)
    pat = "|".join(list(LABELS) + list(alias))
    m = re.findall(rf"\b({pat})\b", g)
    if not m:
        return default
    w = m[0] if mode == "first" else m[-1]
    return alias.get(w, w)


def label_token_ids(tok):
    """First sub-token id of ' negative', ' neutral', ' positive' (for logit scoring)."""
    ids = []
    for lab in LABELS:
        t = tok.encode(" " + lab, add_special_tokens=False) or tok.encode(lab, add_special_tokens=False)
        ids.append(t[0])
    return ids


def logit_score(tok, model, prompts, ids, max_length=2048):
    """Single forward pass; argmax over the three label tokens at the next position.
    Handles left padding (looks at the last real token per row)."""
    import torch
    dev = model_device(model)
    enc = tok(prompts, return_tensors="pt", padding=True, truncation=True,
              max_length=max_length).to(dev)
    with torch.no_grad():
        logits = model(**enc).logits          # (B, T, V)
    if tok.padding_side == "left":
        last = logits[:, -1, :]
    else:
        idx = enc["attention_mask"].sum(1) - 1
        last = logits[torch.arange(logits.shape[0], device=dev), idx, :]
    scores = last[:, ids]
    STATS.add(prompt_tokens=int(enc["attention_mask"].sum().item()), generated_tokens=0,
              model_calls=len(prompts))
    return [LABELS[i] for i in scores.argmax(-1).tolist()]


def seqcls_predict(tok, model, texts, max_length=512):
    import torch
    dev = model_device(model)
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True,
              max_length=max_length).to(dev)
    with torch.no_grad():
        logits = model(**enc).logits
    STATS.add(prompt_tokens=int(enc["attention_mask"].sum().item()), generated_tokens=0,
              model_calls=len(texts))
    return [LABELS[i] for i in logits.argmax(-1).tolist()]


def chunks(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


# ----------------------------------------------------------------------------
# data / metadata
# ----------------------------------------------------------------------------
def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def run_meta(extra=None):
    """Provenance block written into every quality.json / production.json."""
    import platform
    meta = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "hostname": platform.node(),
        "git_commit": git_commit(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "ff_env": {k: v for k, v in os.environ.items() if k.startswith("FF_")},
    }
    try:
        import torch, transformers
        meta["torch"] = torch.__version__
        meta["transformers"] = transformers.__version__
        meta["cuda"] = torch.version.cuda
        meta["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        meta["gpu_count"] = torch.cuda.device_count()
    except Exception:
        pass
    try:
        import peft
        meta["peft"] = peft.__version__
    except Exception:
        pass
    if extra:
        meta.update(extra)
    return meta


def training_meta(adapter_dir):
    """training_meta.json written by eval/train_lora.py next to the adapter."""
    p = Path(adapter_dir) / "training_meta.json"
    if p.exists():
        return json.load(open(p))
    return {}


def training_gpu_hours(name, module_default=0.0):
    """Order: training_meta.json in FF_CKPT > METHOD_TRAIN_GPU_HOURS env > module constant."""
    tm = training_meta(ckpt_dir(name))
    if "gpu_hours" in tm:
        return float(tm["gpu_hours"])
    e = env("METHOD_TRAIN_GPU_HOURS") or env("FF_TRAIN_GPU_HOURS")
    if e:
        return float(e)
    return float(module_default or 0.0)
