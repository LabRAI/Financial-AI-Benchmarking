"""FinGPT LoRA+RLSP (Liu et al. 2023) on the common Llama-3.1-8B base.

Generative LoRA instruction-tuning (FinGPT instruction format): the model is
trained to OUTPUT the sentiment label given an instruction + text. The RLSP
(Reinforcement Learning with Stock Prices) stage is a trading objective, not
sentiment, so for the FSA control it reduces to the same LoRA instruction-tuning
as Instruct-FinGPT (documented simplification). predict() builds the instruction
prompt, generates greedily, and parses the label. Adapter from carc/train_lora_sft.py.
"""
import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

NAME = "fingpt"
KLASS = "tuning"
TRAINING_GPU_HOURS = float(os.environ.get("METHOD_TRAIN_GPU_HOURS", "0") or 0)

BASE = os.environ.get("LLAMA_BASE", "meta-llama/Llama-3.1-8B-Instruct")
ADAPTER = os.environ.get("METHOD_CKPT", "checkpoints/fingpt")
INSTRUCTION = ("Classify the sentiment of the following financial text as positive, "
               "negative, or neutral. Answer with one word.")
_tok = _model = _device = None


def setup():
    global _tok, _model, _device
    _device = "cuda" if torch.cuda.is_available() else "cpu"
    _tok = AutoTokenizer.from_pretrained(ADAPTER)
    if _tok.pad_token is None:
        _tok.pad_token = _tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16)
    _model = PeftModel.from_pretrained(base, ADAPTER).to(_device).eval()


def _parse(text):
    text = text.lower()
    for lab in ("positive", "negative", "neutral"):
        if lab in text:
            return lab
    return "neutral"


def predict(text):
    if _model is None:
        setup()
    msgs = [{"role": "user", "content": INSTRUCTION + "\n\nText: " + text}]
    prompt = _tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = _tok(prompt, return_tensors="pt").to(_device)
    with torch.no_grad():
        out = _model.generate(**enc, max_new_tokens=5, do_sample=False,
                              pad_token_id=_tok.pad_token_id)
    gen = _tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return _parse(gen)


def predict_batch(texts):
    return [predict(t) for t in texts]
