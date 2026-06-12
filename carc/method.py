"""HAD = Heterogeneous multi-Agent Discussion on the shared Llama-3.1-8B base.

Replicates the HAD framework from "Designing Heterogeneous LLM Agents for Financial
Sentiment Analysis" (Xing, 2024; arXiv:2401.05799 / TMIS). HAD is an *inference-class*
method (no fine-tuning): five specialized LLM agents each analyze the same financial
text while paying special attention to one common FSA error type, then a SUMMATIVE agent
reasons over the concatenated opinions to produce the final label.

Rooted in Minsky's "Society of Mind", each agent simulates a different mental resource.
Crucially (per the paper), HAD is NOT a majority vote of the agents -- the specialized
agents are deliberately biased, so voting underperforms; the gain comes from the
summative agent reasoning over the discussion. Per query = 5 agent calls + 1 summative
call = 6 generations, so inference cost is high (like PaLM CoT) -- production.py captures it.

The paper used GPT-3.5 / BLOOMZ; here the shared Llama-3.1-8B-Instruct base is substituted
so a score/cost gap reflects the method, not the model. Decoding is greedy (deterministic)
for reproducibility.

Adapter: a unified record {id,text,label,label_id,split} -> the agent/summative prompts
(we read only `text`; the gold `label` is never shown to the model).

Run on CARC (needs the LLM + a GPU):
    pip install transformers torch
    python eval/evaluate.py   --method carc/method.py --name had
    python eval/production.py --method carc/method.py --name had --gpu-cost-per-hour 1.50
"""
import os
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NAME = "had"
KLASS = "inference"           # "prompt-opt" | "inference" | "tuning"
TRAINING_GPU_HOURS = 0.0      # inference-only; no fine-tuning

# Shared benchmark LLM, held constant across all LLM-based methods.
BASE = os.environ.get("LLAMA_BASE", "meta-llama/Llama-3.1-8B-Instruct")

LABELS = ("negative", "neutral", "positive")
_AGENT_MAX_NEW_TOKENS = int(os.environ.get("HAD_AGENT_TOKENS", "128"))
_SUMM_MAX_NEW_TOKENS = int(os.environ.get("HAD_SUMM_TOKENS", "64"))

# The five heterogeneous agents (paper SS3): a base FSA instruction + one
# "please pay special attention to [error type]" line each.
_BASE_INSTR = ("You are a financial sentiment analyst. Analyze the sentiment expressed by "
               "the following financial text toward the relevant financial entity, event, "
               "or market, and briefly explain your reasoning.")
_AGENTS = (
    ("mood", "Please pay special attention to any irrealis mood used "
             "(hypothetical, conditional, or not-yet-realized statements)."),
    ("rhetoric", "Please pay special attention to any rhetorics used "
                 "(sarcasm, negative assertion, irony, etc.)."),
    ("dependency", "Please focus on the sentiment of the speaker, not that of a third party."),
    ("aspect", "Please focus on the sentiment toward the main stock ticker/tag/topic, "
               "not other entities mentioned in the text."),
    ("reference", "Please pay special attention to time expressions, prices, and other "
                  "unsaid facts that may affect the sentiment."),
)

# Summative agent (paper SS3): reasons over the agents' opinions for the final label.
_SUMM_SYSTEM = ("You are a senior financial sentiment analyst. Several expert analysts have "
                "given their opinions on a financial text. Weigh their opinions and decide "
                "the overall sentiment.")

_tok = _model = _device = None


def setup():
    global _tok, _model, _device
    _device = "cuda" if torch.cuda.is_available() else "cpu"
    _tok = AutoTokenizer.from_pretrained(BASE)
    if _tok.pad_token_id is None:
        _tok.pad_token = _tok.eos_token
    _tok.padding_side = "left"   # correct left-padding for causal generation
    _model = AutoModelForCausalLM.from_pretrained(
        BASE, torch_dtype=torch.float16 if _device == "cuda" else torch.float32,
    ).to(_device).eval()


def _generate(messages, max_new_tokens):
    prompt = _tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = _tok(prompt, return_tensors="pt", truncation=True, max_length=2048).to(_device)
    with torch.no_grad():
        out = _model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=_tok.pad_token_id,
        )
    return _tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def _agent_opinion(text, attention_line):
    msgs = [
        {"role": "system", "content": _BASE_INSTR + " " + attention_line},
        {"role": "user", "content": f'Financial text: "{text}"'},
    ]
    return _generate(msgs, _AGENT_MAX_NEW_TOKENS)


def _parse(generated):
    g = generated.lower()
    found = re.findall(r"(positive|negative|neutral)", g)
    return found[-1] if found else "neutral"


def _summative(text, opinions):
    expert_block = "\n".join(f"- Expert ({name}): {op}" for name, op in opinions)
    user = (f'Considering this message: "{text}"\n\n'
            f"and additional opinions from experts:\n{expert_block}\n\n"
            "What is the overall sentiment? Answer with exactly one word: "
            "positive, negative, or neutral.")
    msgs = [{"role": "system", "content": _SUMM_SYSTEM},
            {"role": "user", "content": user}]
    return _parse(_generate(msgs, _SUMM_MAX_NEW_TOKENS))


def predict(text):
    if _model is None:
        setup()
    opinions = [(name, _agent_opinion(text, line)) for name, line in _AGENTS]
    return _summative(text, opinions)


def predict_batch(texts):
    if _model is None:
        setup()
    return [predict(t) for t in texts]
