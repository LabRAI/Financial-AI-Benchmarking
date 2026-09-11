#!/usr/bin/env bash
# Q2 ablations — the two red-TODO experiments in §7.2. Run on a RunPod A100 (8B: 1 GPU).
# Both are env-var toggles; no code edits except one guard patch (applied below).
# Total GPU time ≈ 60–80 min.
#
#   tmux new -s q2
#   bash analysis/run_q2_ablations.sh 2>&1 | tee q2_ablations.log
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

# ---------------------------------------------------------------------------
# A. PaLM CoT: does 8-path self-consistency change the label vs a single path?
#    (§7.2 inference-based TODO). Re-run eval with 1 path; compare per-example.
# ---------------------------------------------------------------------------
git checkout replicate/palm-cot
PALM_COT_PATHS=1 python eval/evaluate.py --method carc/method.py --name palm_cot_1path
# agreement rate + deltas (no GPU):
python - << 'PY'
import json
def load(p): return {r["id"]: r for r in map(json.loads, open(p))}
a = load("results/palm_cot/predictions.jsonl")        # 8-path (existing)
b = load("results/palm_cot_1path/predictions.jsonl")  # 1-path (new)
ids = a.keys() & b.keys()
agree = sum(a[i]["pred"] == b[i]["pred"] for i in ids) / len(ids)
flip_fix  = sum(a[i]["pred"] == a[i]["gold"] != b[i]["pred"] for i in ids)
flip_break= sum(b[i]["pred"] == b[i]["gold"] != a[i]["pred"] for i in ids)
print(f"agreement 1-path vs 8-path: {agree:.1%}  (n={len(ids)})")
print(f"votes fixed by 8-path: {flip_fix}   broken by 8-path: {flip_break}")
print("-> paste agreement + the two F1s (quality.json) into §7.2")
PY

# ---------------------------------------------------------------------------
# B. I-RAG-RL with retrieval disabled (§7.2 param-eff TODO).
#    K=0 works, but _context_block would emit a stray header — guard it first.
# ---------------------------------------------------------------------------
git checkout replicate/i-rag-rl
python - << 'PY'
import re, pathlib
p = pathlib.Path("carc/method.py"); s = p.read_text()
if "if not neighbors" not in s:
    s = s.replace("def _context_block(neighbors):\n",
                  "def _context_block(neighbors):\n    if not neighbors:\n        return \"\"\n")
    p.write_text(s); print("guard patched")
else:
    print("guard already present")
PY
I_RAG_RL_K=0 METHOD_CKPT=checkpoints/i_rag_rl \
  python eval/evaluate.py --method carc/method.py --name i_rag_rl_noret
echo "compare results/i_rag_rl_noret/quality.json vs results/i_rag_rl/quality.json"
echo "  (macro-F1 0.8822 with retrieval; if no-retrieval is within CI, the negative"
echo "   result 'retrieval adds latency, not accuracy' is confirmed)"
# NOTE: needs the i_rag_rl LoRA checkpoint. If checkpoints/ is empty on this pod,
# restore it first (it arrived via the adapters package) or retrain (~0.44 GPU-h).
