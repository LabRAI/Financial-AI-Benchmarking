# Evaluation harness

Two scripts score any method the same way. A method is a `.py` file that exposes:

```python
def predict(text):          # one sentence -> "negative" | "neutral" | "positive"
    ...
```

Optional: `predict_batch(texts) -> [labels]` (enables batched throughput), `setup()` (one-time
model load), and the constants `NAME`, `KLASS`, `TRAINING_GPU_HOURS`. See
`examples/method_biofinbert.py` for a working template.

`experiments/run_one.sh` calls these scripts for every benchmark run. To score a method file directly:

```bash
python eval/evaluate.py   --method method.py --name <method>                           # quality
python eval/production.py --method method.py --name <method> --gpu-cost-per-hour 1.50   # latency, throughput, cost
```

## Rules that keep numbers comparable

- Every method is evaluated on `data/merged/merged.test.jsonl`, never on its original dataset.
- `production.py` runs on the same GPU type for every method (one A100 40GB), so latency and
  throughput are comparable.
- Timing is measured inside `production.py`, not inside the method, so it is identical for all methods.

Requires `scikit-learn` and `numpy`; methods may also need `torch` and `transformers`.
