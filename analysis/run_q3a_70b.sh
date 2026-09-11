#!/usr/bin/env bash
# Q3a — base-model scale ablation (Dong's question verbatim, §7.3 TODO).
# Frozen methods move to Llama-3.1-70B-Instruct; tuned methods stay at 8B.
#
# HARDWARE: 2x A100 80GB (bf16, device_map=auto shards automatically), $3.00/hr.
#   Budget fallback: 1x A100 with 8-bit quantization — note the numerics caveat in the paper.
# EVAL SET: data_subset_800.jsonl (stratified n=801, seed 42, committed to repo root).
#   The 8B side on this subset is ALREADY COMPUTED from existing predictions — see
#   the table at the bottom. Only clustering-icl needs an 8B subset rerun (no stored
#   per-example predictions).
# ESTIMATED GPU TIME: icl/rag/cot ~1-1.5h each; HAD ~4h (6 calls/sample). Total ~8h, ~$24.
#
#   tmux new -s q3a
#   export HF_TOKEN=hf_xxx          # 70B is gated
#   bash analysis/run_q3a_70b.sh 2>&1 | tee q3a_70b.log
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
B70="meta-llama/Llama-3.1-70B-Instruct"
SUB="data_subset_800.jsonl"

run () {  # run <branch> <methodfile> <name70> [env...]
  local branch="$1" mf="$2" name="$3"; shift 3
  git checkout "$branch"
  # swap hardcoded 8B id if the method file has one (palm-cot reads LLAMA_BASE env)
  sed -i.bak "s|meta-llama/Llama-3.1-8B-Instruct|${B70}|" "$mf" || true
  env "$@" python eval/evaluate.py --method "$mf" --test "$SUB" --name "$name"
  mv "${mf}.bak" "$mf" 2>/dev/null || true          # restore 8B id
}

run replicate/clustering-icl  method.py       clustering_icl_70b
run replicate/llama-rag       method.py       llama_rag_70b
run replicate/palm-cot        carc/method.py  palm_cot_70b   LLAMA_BASE="$B70"
run replicate/had             method_had.py   had_70b

# 8B side of clustering-icl on the subset (only missing baseline), quick:
git checkout replicate/clustering-icl
python eval/evaluate.py --method method.py --test "$SUB" --name clustering_icl_8b_sub

# Optional mechanism metrics (paste into §7.3): hedge rate + prior tracking error
# on the 70B predictions — rerun analysis/step3_permethod.py & step4_prior.py
# pointing at results/<name70>/predictions.jsonl.

cat << 'EOF'

Pre-computed 8B baselines on data_subset_800.jsonl (from stored predictions):
    llama-rag        0.7333
    palm_cot         0.7172
    had              0.7506
    six_part_prompt  0.6642      (not rerun at 70B: weakest + $2.9e-3/q already)
    fingpt (tuned)   0.9095      <- the bar the 70B frozen methods must clear
    clustering-icl   (from the 8b_sub run above)

Cost accounting for the paper: 70B serving cost = wall-clock GPU-seconds x $3.00/hr
(2 GPUs). Latency multiple vs 8B comes from production-style timing of 50 warm
queries — or estimate 3.5x from generation length if time is short.

Pre-registered prediction (from Q2's mechanism): 70B closes part of the polar-
discrimination gap but prior-tracking error stays ~13-17% — scale cannot teach a
frozen model each source's label prior. If 70B matches the tuned 0.91: surprise,
tell Ojas to reframe.
EOF
