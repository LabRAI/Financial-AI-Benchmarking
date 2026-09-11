import json
from collections import Counter

LABELS = ["negative","neutral","positive"]
ALL = ["six_part_prompt","instruct_fingpt","llama-rag","palm_cot","had","fingpt","i_rag_rl","biofinbert","finbert_lc"]
def load(n): return [json.loads(l) for l in open(f"preds/{n}.jsonl")]

def perclass_f1(rows):
    tp=Counter(); fp=Counter(); fn=Counter()
    for r in rows:
        if r["gold"]==r["pred"]: tp[r["gold"]]+=1
        else: fp[r["pred"]]+=1; fn[r["gold"]]+=1
    out={}
    for L in LABELS:
        P = tp[L]/(tp[L]+fp[L]) if tp[L]+fp[L] else 0.0
        R = tp[L]/(tp[L]+fn[L]) if tp[L]+fn[L] else 0.0
        out[L] = 2*P*R/(P+R) if P+R else 0.0
    return out

print("=== Per-method: overall hedge rate (non-neutral gold -> pred neutral) and neutral F1 ===")
print(f"{'method':18} {'hedge%':>7} {'F1-neg':>7} {'F1-neu':>7} {'F1-pos':>7}")
for m in ALL:
    rows = load(m)
    nn = [r for r in rows if r["gold"]!="neutral"]
    hedge = sum(1 for r in nn if r["pred"]=="neutral")/len(nn)
    f1 = perclass_f1(rows)
    print(f"{m:18} {hedge:>7.0%} {f1['negative']:>7.3f} {f1['neutral']:>7.3f} {f1['positive']:>7.3f}")

print("\n=== FiQA only: per-class F1 (neutral support = 2!) and macro ===")
print(f"{'method':18} {'F1-neg':>7} {'F1-neu':>7} {'F1-pos':>7} {'macro':>7}  {'neu-preds':>9}")
for m in ALL:
    rows = [r for r in load(m) if r["dataset"]=="fiqa_2018"]
    f1 = perclass_f1(rows)
    npred = sum(1 for r in rows if r["pred"]=="neutral")
    macro = sum(f1.values())/3
    print(f"{m:18} {f1['negative']:>7.3f} {f1['neutral']:>7.3f} {f1['positive']:>7.3f} {macro:>7.3f}  {npred:>9}")
