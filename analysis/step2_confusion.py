import json
from collections import Counter, defaultdict

LABELS = ["negative","neutral","positive"]
TIER = {
    "prompt-opt": ["six_part_prompt","instruct_fingpt","llama-rag"],
    "inference":  ["palm_cot","had"],
    "param-eff":  ["fingpt","i_rag_rl"],
    "full-ft":    ["biofinbert","finbert_lc"],
}
def load(n): return [json.loads(l) for l in open(f"preds/{n}.jsonl")]

def show_matrix(rows, title):
    m = {g: Counter() for g in LABELS}
    for r in rows: m[r["gold"]][r["pred"]] += 1
    gp = "gold\\pred"
    print(f"\n  {title}")
    print("  " + f"{gp:12}" + "".join(f"{p[:3]:>8}" for p in LABELS))
    for g in LABELS:
        s = sum(m[g].values()) or 1
        print("  " + f"{g:12}" + "".join(f"{m[g][p]/s:>8.0%}" for p in LABELS))

for tier, methods in TIER.items():
    pooled = [r for mth in methods for r in load(mth)]
    show_matrix(pooled, f"[{tier}]  (pooled over {methods})")

# The FiQA hypothesis check: neutral over-prediction rate on FiQA per tier
print("\n=== FiQA check: % of non-neutral gold predicted as neutral ===")
for tier, methods in TIER.items():
    hedge = tot = 0
    for mth in methods:
        for r in load(mth):
            if r["dataset"]=="fiqa_2018" and r["gold"]!="neutral":
                tot += 1
                if r["pred"]=="neutral": hedge += 1
    print(f"  {tier:12} {hedge}/{tot} = {hedge/tot:.0%}")
