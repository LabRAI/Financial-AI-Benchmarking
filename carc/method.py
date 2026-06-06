"""PaLM CoT (Deng et al. 2023) on the common Llama-3.1-8B base — inference method.

Reconstructed from the paper (no released code): in-context learning with
multi-path Chain-of-Thought + majority voting (self-consistency). The domain
proxy is "reason about the company's stock-price expectation, then map to
sentiment" (bullish->positive, bearish->negative). The original PaLM is swapped
for the shared Llama-3.1-8B base; the student-distillation stage (a deployment
optimization) is not part of the controlled inference-class comparison. No training.

predict(text): build a few-shot CoT prompt, sample N reasoning paths in one
generate() call, parse each path's final label, and majority-vote. N generations
per query -> high inference cost, which the production metrics will capture.
"""
import collections
import os
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NAME = "palm_cot"
KLASS = "inference"
TRAINING_GPU_HOURS = 0.0

BASE = os.environ.get("LLAMA_BASE", "meta-llama/Llama-3.1-8B-Instruct")
N_PATHS = int(os.environ.get("PALM_COT_PATHS", "8"))      # self-consistency paths
TEMPERATURE = float(os.environ.get("PALM_COT_TEMP", "0.7"))

INSTR = ("You are a financial sentiment classifier. For each financial post, reason "
         "briefly about whether the company's stock price is likely to go up, down, or "
         "stay flat, then give the sentiment. End your answer with exactly one of: "
         "'Answer: positive', 'Answer: negative', or 'Answer: neutral'.")

# ~6 Chain-of-Thought demonstrations (paper uses a handful), covering all 3 classes.
DEMOS = [
    ("Company X reported record quarterly profit, beating analyst expectations.",
     "Record profit beating expectations should push the stock up. Answer: positive"),
    ("The firm slashed its full-year guidance and warned of weak demand.",
     "Cut guidance and a weak-demand warning suggest the stock is likely to fall. Answer: negative"),
    ("The company announced its quarterly earnings call will be held next Tuesday.",
     "A scheduling announcement carries no directional signal. Answer: neutral"),
    ("Regulators approved the company's flagship drug ahead of schedule.",
     "An early regulatory approval is a positive catalyst likely to lift the stock. Answer: positive"),
    ("The CEO resigned abruptly amid an accounting investigation.",
     "An abrupt CEO exit during an accounting probe is bearish for the stock. Answer: negative"),
    ("The company will relocate its headquarters to a new city next year.",
     "A headquarters relocation has no clear effect on the stock. Answer: neutral"),
]

_tok = _model = _device = None


def _build_messages(text):
    msgs = [{"role": "system", "content": INSTR}]
    for q, a in DEMOS:
        msgs.append({"role": "user", "content": q})
        msgs.append({"role": "assistant", "content": a})
    msgs.append({"role": "user", "content": text})
    return msgs


def setup():
    global _tok, _model, _device
    _device = "cuda" if torch.cuda.is_available() else "cpu"
    _tok = AutoTokenizer.from_pretrained(BASE)
    if _tok.pad_token is None:
        _tok.pad_token = _tok.eos_token
    _model = AutoModelForCausalLM.from_pretrained(
        BASE, torch_dtype=torch.bfloat16).to(_device).eval()


def _parse(out_text):
    m = re.findall(r"answer\s*:\s*(positive|negative|neutral|bullish|bearish)", out_text.lower())
    if not m:
        for w in reversed(out_text.lower().split()):
            w = w.strip(".,!:'\"")
            if w in ("positive", "negative", "neutral", "bullish", "bearish"):
                m = [w]
                break
    if not m:
        return "neutral"
    return {"bullish": "positive", "bearish": "negative"}.get(m[-1], m[-1])


def predict(text):
    if _model is None:
        setup()
    prompt = _tok.apply_chat_template(_build_messages(text), tokenize=False,
                                      add_generation_prompt=True)
    enc = _tok(prompt, return_tensors="pt").to(_device)
    with torch.no_grad():
        out = _model.generate(
            **enc, do_sample=True, temperature=TEMPERATURE, top_p=0.95,
            max_new_tokens=120, num_return_sequences=N_PATHS,
            pad_token_id=_tok.pad_token_id)
    gen = out[:, enc["input_ids"].shape[1]:]
    votes = [_parse(_tok.decode(g, skip_special_tokens=True)) for g in gen]
    return collections.Counter(votes).most_common(1)[0][0]


def predict_batch(texts):
    return [predict(t) for t in texts]
