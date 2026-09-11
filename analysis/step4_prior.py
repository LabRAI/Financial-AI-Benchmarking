import json
from collections import defaultdict

ALL = ["six_part_prompt","instruct_fingpt","llama-rag","palm_cot","had","fingpt","i_rag_rl","biofinbert","finbert_lc"]
SRC = ["fiqa_2018","sentfin_1_0","biopharma_dive","financial_phrasebank","tfns"]
def load(n): return [json.loads(l) for l in open(f"preds/{n}.jsonl")]

gold_share = {}
rows0 = load("had")
by_src = defaultdict(list)
for r in rows0: by_src[r["dataset"]].append(r)
for s in SRC:
    gold_share[s] = sum(1 for r in by_src[s] if r["gold"]=="neutral")/len(by_src[s])

print("Predicted-neutral share per source (gold share in header):")
hdr = "".join(f"{s.split('_')[0][:8]:>10}" for s in SRC)
print(f"{'':18}{hdr}")
print(f"{'GOLD':18}" + "".join(f"{gold_share[s]:>10.0%}" for s in SRC))
print("-"*70)
for m in ALL:
    rows = load(m); d = defaultdict(list)
    for r in rows: d[r["dataset"]].append(r)
    line = "".join(f"{sum(1 for r in d[s] if r['pred']=='neutral')/len(d[s]):>10.0%}" for s in SRC)
    print(f"{m:18}{line}")

# quantify: mean absolute deviation between predicted share and gold share
print("\nMean |predicted-neutral% - gold-neutral%| across sources (prior tracking error):")
for m in ALL:
    rows = load(m); d = defaultdict(list)
    for r in rows: d[r["dataset"]].append(r)
    errs = [abs(sum(1 for r in d[s] if r["pred"]=="neutral")/len(d[s]) - gold_share[s]) for s in SRC]
    print(f"  {m:18} {sum(errs)/len(errs):.1%}")
