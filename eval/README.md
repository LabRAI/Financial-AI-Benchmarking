# Evaluation harness

Two universal scripts score **any** method identically. A method is just a `.py`
that exposes one function:

```python
def predict(text):          # one sentence -> "negative" | "neutral" | "positive"
    ...
```

Optional extras: `predict_batch(texts) -> [labels]` (faster, enables true
throughput), `setup()` (one-time model load), and the metadata constants
`NAME`, `KLASS` (`"prompt-opt"|"inference"|"tuning"`), `TRAINING_GPU_HOURS`.

See `examples/method_biofinbert.py` for a working template — copy it to your
branch as `method.py` and adapt the body. The unified-record → method-input
adapter lives inside `predict`.

## Run

From the repo root, on your method's branch (after `git merge main` so you have
`data/merged/`):

```bash
# Stage 1 — quality (run anywhere)
python eval/evaluate.py   --method method.py --name <yourmethod>

# Stage 3 — production readiness (run ON the target A100, e.g. a CARC node)
python eval/production.py --method method.py --name <yourmethod> --gpu-cost-per-hour 1.50

# Aggregate everyone's results into the cost-performance frontier
python eval/frontier.py
```

Outputs land in `results/<name>/quality.json` and `results/<name>/production.json`.

## Rules that keep numbers comparable

- Everyone evaluates on the **unified control** (`data/merged/merged.test.jsonl`) — never your method's original dataset (that reintroduces the confound).
- Run `production.py` on the **same GPU model** as everyone else (a single A100 40GB on CARC) — latency/throughput are only comparable on identical hardware.
- The timing lives in `production.py`, not in your method, so it's measured the same way for all 12.

Requires `scikit-learn` and `numpy` (metrics); methods may need `torch`/`transformers`.
