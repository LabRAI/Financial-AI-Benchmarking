import json, glob, os

# adapted = weights saw the merged train split; frozen = they did not
ADAPTED = {"fingpt","i_rag_rl","finllama","biofinbert","finbert_lc","luo-gong-sft","luo-gong-classhead","instruct_fingpt"}
FROZEN  = {"palm_cot","had","luo-gong-base","clustering-icl","llama-rag","six_part_prompt"}
SRC = [("financial_phrasebank",2014),("fiqa_2018",2018),("tfns",2022),("sentfin_1_0",2022),("biopharma_dive",2024)]

per={}
for f in glob.glob("qual/*.json"):
    n=os.path.basename(f)[:-5]
    per[n]=json.load(open(f))["per_source_macro_f1"]

def mean(xs): return sum(xs)/len(xs)
print(f"{'source':24} {'year':>5} {'frozen mean':>12} {'adapted mean':>13} {'ADAPT GAIN':>11}")
gains=[]
for s,yr in SRC:
    fz=mean([per[n][s] for n in FROZEN if n in per])
    ad=mean([per[n][s] for n in ADAPTED if n in per])
    gains.append((s,yr,fz,ad,ad-fz))
    print(f"{s:24} {yr:>5} {fz:>12.3f} {ad:>13.3f} {ad-fz:>+11.3f}")

print("\nSpread of adaptation gain: max-min =", f"{max(g[4] for g in gains)-min(g[4] for g in gains):+.3f}")
print("\nPer-method sanity (biopharma vs fpb gain):")
for n in sorted(ADAPTED & per.keys()):
    print(f"  {n:20} fpb={per[n]['financial_phrasebank']:.3f}  biopharma={per[n]['biopharma_dive']:.3f}")
