"""Six-part Prompt = Financial Attribute Prompting (FAP) on the shared Llama-3.1-8B base.

Replicates the FAP framework from "LLM Reasoning Capabilities in Financial Sentiment
Analysis" (Xing et al., Sentic). FAP is a *prompt-optimization* recipe: a single
structured zero-shot prompt that walks the model through six financial-attribute
reasoning steps -- semantic, numerical, temporal, comparative, causal, and risk --
wrapped by a "think step-by-step" prefix and a label-forcing suffix, then asks for one
holistic sentiment label. No fine-tuning; the LLM is frozen and held constant across the
benchmark, so a score/cost gap reflects the prompt design, not the model.

The paper used GPT-4 / GPT-3.5 / PaLM-2; here the shared Llama-3.1-8B-Instruct base is
substituted so the comparison isolates the method. Decoding is greedy (deterministic) for
reproducibility. One generation per query, but the six-step reasoning lengthens the output
-> higher inference cost than a bare zero-shot prompt, which the production metrics capture.

Adapter: a unified record {id,text,label,label_id,split} -> the FAP prompt (we read only
`text`; the gold `label` is never shown to the model).

Run on CARC (needs the LLM + a GPU):
    pip install transformers torch
    python eval/evaluate.py   --method carc/method.py --name six_part_prompt
    python eval/production.py --method carc/method.py --name six_part_prompt --gpu-cost-per-hour 1.50
"""
import os
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NAME = "six_part_prompt"
KLASS = "prompt-opt"          # "prompt-opt" | "inference" | "tuning"
TRAINING_GPU_HOURS = 0.0      # inference-only; no fine-tuning

# Shared benchmark LLM, held constant across all LLM-based methods so a gap reflects the
# prompt design, not the model. Paper used 100B+ models; we use the team's shared base.
BASE = os.environ.get("LLAMA_BASE", "meta-llama/Llama-3.1-8B-Instruct")

# The six-step reasoning needs room before the final label is emitted.
_MAX_NEW_TOKENS = int(os.environ.get("SIX_PART_MAX_NEW_TOKENS", "256"))
LABELS = ("negative", "neutral", "positive")

# The six financial attributes (paper SS III.A-F) -- the six "parts" of the prompt.
_SIX_PARTS = (
    "1. Semantic Overview: Summarize the overall meaning of the text and the general "
    "tone it expresses toward the relevant financial entity, event, or market.",
    "2. Numerical: Examine any numbers, percentages, ratios, or monetary amounts and "
    "judge whether they signal strong or weak financial performance.",
    "3. Temporal: Consider the time frame (past results, current state, or forward "
    "guidance/outlook) and how it shifts the sentiment.",
    "4. Comparative Analysis: Note any comparisons (vs. prior periods, expectations, or "
    "competitors) and whether they imply improvement or deterioration.",
    "5. Causal: Identify the causes described and their effects, and whether those "
    "consequences are favorable or unfavorable.",
    "6. Risk and Uncertainty: Assess any risk, uncertainty, or warning language and its "
    "impact on the sentiment.",
)

# Prefix (SS III.G): a widely-adopted "think step-by-step" lead-in.
_PREFIX = ("Analyze the sentiment of the provided financial text through a structured "
           "approach below:")
# Suffix (SS III.G): force a single canonical label at the end.
_SUFFIX = ("Please proceed through these steps, assess holistically, and provide a final "
           "sentiment classification as exactly one of: positive, neutral, or negative. "
           "End your answer with a line 'Final sentiment: <label>'.")

_SYSTEM = ("You are an expert financial sentiment analyst. You reason about a financial "
           "text across several attributes and then output a single sentiment label.")

_tok = _model = _device = None


def setup():
    global _tok, _model, _device
    _device = "cuda" if torch.cuda.is_available() else "cpu"
    _tok = AutoTokenizer.from_pretrained(BASE)
    if _tok.pad_token_id is None:
        _tok.pad_token = _tok.eos_token
    _tok.padding_side = "left"   # correct left-padding for causal batched generation
    _model = AutoModelForCausalLM.from_pretrained(
        BASE, torch_dtype=torch.float16 if _device == "cuda" else torch.float32,
    ).to(_device).eval()


def _prompt(text):
    body = "\n".join((
        _PREFIX, "",
        *_SIX_PARTS, "",
        f'Financial text: "{text}"', "",
        _SUFFIX,
    ))
    return _tok.apply_chat_template(
        [{"role": "system", "content": _SYSTEM},
         {"role": "user", "content": body}],
        tokenize=False, add_generation_prompt=True,
    )


def _parse(generated):
    g = generated.lower()
    m = re.findall(r"final sentiment\s*:\s*\**\s*(positive|negative|neutral)", g)
    if m:
        return m[-1]
    # Fallback: the holistic conclusion is last, so take the last canonical label mentioned.
    found = re.findall(r"(positive|negative|neutral)", g)
    return found[-1] if found else "neutral"


def _infer(texts):
    prompts = [_prompt(t) for t in texts]
    enc = _tok(prompts, return_tensors="pt", padding=True,
               truncation=True, max_length=2048).to(_device)
    with torch.no_grad():
        out = _model.generate(
            **enc, max_new_tokens=_MAX_NEW_TOKENS, do_sample=False,
            pad_token_id=_tok.pad_token_id,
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
