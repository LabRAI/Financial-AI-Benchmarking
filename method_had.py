"""METHOD file — Heterogeneous Agent Discussion (Xing 2024, arXiv:2401.05799).

Replicates the HAD framework from "Designing Heterogeneous LLM Agents for
Financial Sentiment Analysis". The method is an *inference-only* zero-shot
approach: 5 specialised LLM agents each analyse the text for a specific type
of FSA error, then a summative agent aggregates their opinions into a final
sentiment label. No fine-tuning is performed.

Paper-locked design (§3):
    k = 5 agents, each prompted with a specific error-type attention cue
    A1 (mood):       "Please pay special attention to any irrealis mood used."
    A2 (rhetoric):   "Please pay special attention to any rhetorics (sarcasm,
                      negative assertion, etc.) used."
    A3 (dependency): "Please focus on the speaker sentiment, not a third party."
    A4 (aspect):     "Please focus on the stock ticker/tag/topic, not other entities."
    A5 (reference):  "Please pay special attention to the time expressions, prices,
                      and other unsaid facts."
    Summative prompt aggregates all five agent opinions + original text.

The paper used GPT-3.5-turbo and BLOOMZ-560m. We use the benchmark's shared
base model (Llama-3.1-8B-Instruct) so a score gap reflects the method, not
the model.

Adapter: a unified record {id, text, label, label_id, split} -> HAD pipeline.

Run on RunPod (A100 80 GB):
    pip install transformers torch accelerate
    python eval/evaluate.py   --method method_had.py --name had
    python eval/production.py --method method_had.py --name had --gpu-cost-per-hour 1.50
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NAME = "had"
KLASS = "inference"           # zero-shot, no fine-tuning
TRAINING_GPU_HOURS = 0.0      # inference-only

LABELS = ("negative", "neutral", "positive")

# Shared benchmark LLM (held constant across all LLM-based methods).
_LLM_ID = "meta-llama/Llama-3.1-8B-Instruct"

_SEED = 42
_MAX_NEW_TOKENS = 150         # agents produce short explanations
_SUMMARY_MAX_TOKENS = 20      # summative answer is short

_tok = _model = _device = None

# ---------------------------------------------------------------------------
# Agent definitions (paper §3, error types from Xing et al. 2020)
# ---------------------------------------------------------------------------

_AGENT_SYSTEM = (
    "You are an expert in financial sentiment analysis. Given a financial text "
    "(news, headline, tweet, or statement), determine the sentiment it expresses "
    "toward the relevant financial entity, event, or market."
)

# Each agent's specialisation prompt (appended to the user message).
_AGENT_SPECS = [
    # A1 — mood agent
    "Please pay special attention to any irrealis mood used.",
    # A2 — rhetoric agent
    "Please pay special attention to any rhetorics (sarcasm, negative assertion, etc.) used.",
    # A3 — dependency agent
    "Please focus on the speaker sentiment, not a third party.",
    # A4 — aspect agent
    "Please focus on the stock ticker/tag/topic, not other entities.",
    # A5 — reference agent
    "Please pay special attention to the time expressions, prices, and other unsaid facts.",
]

_SUMMATIVE_SYSTEM = (
    "You are a senior financial analyst. Based on the original message and "
    "additional expert opinions, determine the overall sentiment. "
    "Answer with exactly one word: negative, neutral, or positive."
)


def setup():
    global _tok, _model, _device
    _device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(_SEED)

    _tok = AutoTokenizer.from_pretrained(_LLM_ID)
    if _tok.pad_token_id is None:
        _tok.pad_token = _tok.eos_token
    _tok.padding_side = "left"

    _model = AutoModelForCausalLM.from_pretrained(
        _LLM_ID,
        torch_dtype=torch.float16 if _device == "cuda" else torch.float32,
        device_map="auto",
    ).eval()


def _generate(messages, max_new_tokens):
    """Generate a response from a list of chat messages."""
    prompt = _tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    enc = _tok(prompt, return_tensors="pt", truncation=True,
               max_length=2048).to(_device)
    with torch.no_grad():
        out = _model.generate(
            **enc, max_new_tokens=max_new_tokens,
            do_sample=False,                   # greedy for reproducibility
            pad_token_id=_tok.pad_token_id,
        )
    new_tokens = out[0, enc["input_ids"].shape[1]:]
    return _tok.decode(new_tokens, skip_special_tokens=True).strip()


def _agent_query(text, spec):
    """Run one specialised agent on the text."""
    user_msg = (
        f"Consider this message:\n'{text}'\n"
        f"What is the sentiment, positive, negative, or neutral?\n{spec}"
    )
    messages = [
        {"role": "system", "content": _AGENT_SYSTEM},
        {"role": "user", "content": user_msg},
    ]
    return _generate(messages, _MAX_NEW_TOKENS)


def _summative_query(text, opinions):
    """Aggregate agent opinions into a final sentiment label."""
    opinion_block = "\n".join(
        f"Expert {i+1}: {op}" for i, op in enumerate(opinions)
    )
    user_msg = (
        f"Considering this message:\n'{text}'\n\n"
        f"And additional opinions from experts:\n{opinion_block}\n\n"
        f"What is the sentiment, positive, negative, or neutral? "
        f"Answer with exactly one word."
    )
    messages = [
        {"role": "system", "content": _SUMMATIVE_SYSTEM},
        {"role": "user", "content": user_msg},
    ]
    return _generate(messages, _SUMMARY_MAX_TOKENS)


def _parse(generated):
    """Extract a canonical label from generated text."""
    g = generated.lower()
    for lab in LABELS:
        if lab in g:
            return lab
    return "neutral"          # fallback


def _classify_one(text):
    """Full HAD pipeline for a single text."""
    # Step 1: each agent analyses independently
    opinions = [_agent_query(text, spec) for spec in _AGENT_SPECS]
    # Step 2: summative agent aggregates
    summary = _summative_query(text, opinions)
    return _parse(summary)


def predict(text):
    if _model is None:
        setup()
    return _classify_one(text)


def predict_batch(texts, batch_size=1):
    """HAD is inherently sequential (6 serial LLM calls per sample).
    batch_size=1 is the natural unit; we loop over samples."""
    if _model is None:
        setup()
    return [_classify_one(t) for t in texts]
