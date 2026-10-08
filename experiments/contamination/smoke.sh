#!/usr/bin/env bash
set -Eeuo pipefail

REPO=${REPO:-/workspace/Financial-AI-Benchmarking}
VENV=${VENV:-/workspace/ffvenv}
SMOKE=${SMOKE:-/workspace/contamination_smoke}
TEST="$REPO/data/merged/merged.test.jsonl"
PRED_ROOT="$REPO/results_v2/01_baselines"
PY="$REPO/analysis/contamination_mink.py"

cd "$REPO"
source "$VENV/bin/activate"
export HF_HOME=${HF_HOME:-/root/hf_cache}
export HF_HUB_CACHE=${HF_HUB_CACHE:-$HF_HOME/hub}
export HUGGINGFACE_HUB_CACHE=${HUGGINGFACE_HUB_CACHE:-$HF_HUB_CACHE}
export HF_HUB_ENABLE_HF_TRANSFER=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8

mkdir -p "$SMOKE" /workspace/contamination_logs
rm -f "$SMOKE/SMOKE_PASS"

if [[ -f "$SMOKE/CODE_SHA256" ]] && \
   [[ "$(cat "$SMOKE/CODE_SHA256")" != "$(sha256sum "$PY" | cut -d' ' -f1)" ]]; then
  echo "STOP: smoke artifacts were created by a different code version." >&2
  echo "Use a new SMOKE directory or archive the old one before rerunning." >&2
  exit 1
fi
sha256sum "$PY" | cut -d' ' -f1 > "$SMOKE/CODE_SHA256"

python - "$TEST" "$SMOKE/test.jsonl" <<'PY'
import json, sys
from collections import defaultdict

source, target = sys.argv[1:]
groups = defaultdict(list)
for raw in open(source):
    if raw.strip():
        row = json.loads(raw)
        if len(groups[row["dataset"]]) < 2:
            groups[row["dataset"]].append(row)
rows = [row for dataset in sorted(groups) for row in groups[dataset]]
assert len(rows) == 10 and len(groups) == 5, (len(rows), groups.keys())
with open(target, "w") as handle:
    for row in rows:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
print("SMOKE TEST SET:", len(rows), {key: len(value) for key, value in groups.items()})
PY

python "$PY" preflight \
  --test "$SMOKE/test.jsonl" \
  --pred-root "$PRED_ROOT" \
  --json-out "$SMOKE/preflight.json"

CUDA_VISIBLE_DEVICES=0 python "$PY" score \
  --input "$SMOKE/test.jsonl" \
  --text-field text \
  --out "$SMOKE/original_scores.jsonl" \
  --batch-size 10 \
  > /workspace/contamination_logs/smoke_original.log 2>&1 &
P0=$!

CUDA_VISIBLE_DEVICES=1 python "$PY" paraphrase \
  --input "$SMOKE/test.jsonl" \
  --out "$SMOKE/paraphrases.jsonl" \
  --batch-size 10 \
  > /workspace/contamination_logs/smoke_paraphrase.log 2>&1 &
P1=$!

rc=0
wait "$P0" || rc=1
wait "$P1" || rc=1
if [[ "$rc" -ne 0 ]]; then
  echo "SMOKE GPU PHASE FAILED" >&2
  tail -80 /workspace/contamination_logs/smoke_original.log || true
  tail -80 /workspace/contamination_logs/smoke_paraphrase.log || true
  exit 1
fi

CUDA_VISIBLE_DEVICES=0 python "$PY" score \
  --input "$SMOKE/paraphrases.jsonl" \
  --text-field paraphrase \
  --out "$SMOKE/paraphrase_scores.jsonl" \
  --batch-size 10 \
  > /workspace/contamination_logs/smoke_paraphrase_score.log 2>&1

python "$PY" analyze \
  --test "$SMOKE/test.jsonl" \
  --original-scores "$SMOKE/original_scores.jsonl" \
  --paraphrases "$SMOKE/paraphrases.jsonl" \
  --paraphrase-scores "$SMOKE/paraphrase_scores.jsonl" \
  --pred-root "$PRED_ROOT" \
  --out "$SMOKE/results" \
  > /workspace/contamination_logs/smoke_analysis.log 2>&1

python - "$SMOKE" <<'PY'
import csv, json, math, sys
from pathlib import Path

root = Path(sys.argv[1])
for name in ("original_scores.jsonl", "paraphrases.jsonl", "paraphrase_scores.jsonl"):
    rows = [json.loads(x) for x in (root/name).read_text().splitlines() if x.strip()]
    assert len(rows) == 10, (name, len(rows))
scores = list(csv.DictReader((root/"results/scores.csv").open()))
assert len(scores) == 10
assert len({r["dataset"] for r in scores}) == 5
assert all(math.isfinite(float(r[k])) for r in scores for k in ("minK_original", "minK_paraphrase"))
corr = list(csv.DictReader((root/"results/correlations.csv").open()))
assert len(corr) == 30, len(corr)
print("SMOKE OUTPUT PASS: 10 examples, 5 sources, 30 method/source correlations")
PY

touch "$SMOKE/SMOKE_PASS"
echo "SMOKE PASS"
