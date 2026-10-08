# Min-K% contamination ablation

This experiment performs no training. It uses two A100 80GB GPUs:

- GPU 0: score the 2,503 originals with Llama-3.1-8B-Instruct.
- GPU 1: greedily paraphrase the same rows with Qwen2.5-7B-Instruct.
- GPU 0, after both first-stage jobs finish: score the paraphrases with Llama.
- CPU: compute per-source original/paraphrase means and AUROC, then join the six
  frozen Llama-8B baseline prediction files and calculate point-biserial
  correlations between original Min-K score and correctness.

The six baseline runs are `clustering_icl`, `six_part_prompt`, `llama_rag`,
`palm_cot`, `had`, and `untuned_base`. The preflight enforces their frozen class,
Llama-3.1-8B base, 2,503-row predictions, exact ID coverage, dataset agreement,
gold-label agreement, and valid prediction labels.

## RunPod setup

Start a pod with 2x A100 80GB. A 60GB container disk is sufficient when model
weights are not already cached; 80GB gives comfortable headroom. Results are
small (well below 100MB).

```bash
cd /workspace/Financial-AI-Benchmarking

test -n "${HF_TOKEN:-}" || {
  read -rsp "Hugging Face token: " HF_TOKEN
  echo
  export HF_TOKEN
}

bash experiments/contamination/setup_runpod.sh
```

The setup creates `/workspace/ffvenv`, installs the pinned inference/analysis
packages, verifies two A100 80GB devices, verifies access to both model configs,
and runs the full CPU-side data/prediction preflight.

## Smoke gate

The smoke uses two examples from each of the five sources (10 total), exercises
both models concurrently, scores the paraphrases, runs all analysis joins, and
requires 30 method/source correlation rows.

```bash
bash experiments/contamination/smoke.sh
test -f /workspace/contamination_smoke/SMOKE_PASS && echo "SMOKE VERIFIED"
```

Inspect the smoke outputs before starting the full run:

```bash
for log in /workspace/contamination_logs/smoke_*.log; do
  echo "=== $log ==="
  tail -20 "$log"
done

python - <<'PY'
import csv
from pathlib import Path
p = Path("/workspace/contamination_smoke/results")
print(*csv.DictReader((p / "per_source.csv").open()), sep="\n")
PY
```

## Full run

Run in detached tmux so closing Jupyter or SSH does not terminate it:

```bash
tmux new-session -d -s contamination \
  "cd /workspace/Financial-AI-Benchmarking && \
   source /workspace/ffvenv/bin/activate && \
   bash experiments/contamination/run.sh \
   > /workspace/contamination_console.log 2>&1"
```

Monitor from another terminal:

```bash
cd /workspace/Financial-AI-Benchmarking
watch -n 15 bash experiments/contamination/monitor.sh
```

The launcher is restart-safe. GPU commands checkpoint completed batches to
prefix-validated `.partial` JSONL files. Rerunning `run.sh` continues an
interrupted phase; it never silently accepts a partial final file.

## Completion and outputs

Success requires:

```bash
test -f results_v2/09_contamination/DONE && echo "COMPLETE"
python analysis/contamination_mink.py validate \
  --out results_v2/09_contamination \
  --expected-n 2503
```

Principal outputs:

- `scores.csv`: exactly the requested four columns and 2,503 rows.
- `paraphrases.jsonl`: auditable Qwen rewrites plus original text and lengths.
- `score_details.csv`: token counts, selected K counts, deltas, and exact-copy flags.
- `per_source.csv`: five sources plus an `ALL` row, means, deltas, and AUROC.
- `correlations.csv`: 6 methods x 5 sources = 30 point-biserial correlations.
- `summary.json`, `preflight.json`, `run.env`, and `DONE`.

Min-K uses causal next-token log probabilities, excludes padding and special-token
targets, chooses `ceil(0.20 * number_of_content_tokens)` lowest log probabilities,
and averages them. Higher (less negative) scores are treated as more
original/member-like for AUROC. This is a relative contamination diagnostic, not
proof that an individual sentence was in pretraining.
