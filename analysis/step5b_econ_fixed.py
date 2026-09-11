import json, glob, os
FIX = {"finllama":5.96, "luo-gong-classhead":2.99}   # true costs from README/tracker
TIER = {
  "clustering-icl":"prompt-opt","six_part_prompt":"prompt-opt","instruct_fingpt":"prompt-opt","llama-rag":"prompt-opt",
  "palm_cot":"inference","had":"inference","luo-gong-base":"inference",
  "finllama":"param-eff","fingpt":"param-eff","i_rag_rl":"param-eff",
  "biofinbert":"full-ft","finbert_lc":"full-ft","luo-gong-sft":"full-ft","luo-gong-classhead":"full-ft",
}
rows={}
for f in glob.glob("qual/*.json"):
    n=os.path.basename(f)[:-5]
    q=json.load(open(f)); p=json.load(open(f.replace("qual/","prod/")))
    rows[n]=dict(f1=q["macro_f1"], tier=TIER.get(n,"?"),
                 serve=p["cost"]["inference_cost_per_query_usd"],
                 train=FIX.get(n, p["cost"]["training_cost_usd"]))

base=rows["luo-gong-base"]
print("=== F1 points gained over untuned base, per dollar, three deployment scales ===")
print(f"{'method':20} {'tier':10} {'@1k':>8} {'@100k':>8} {'@10M':>8}")
for n,r in sorted(rows.items(), key=lambda x:-x[1]['f1']):
    d=(r["f1"]-base["f1"])*100
    o=[]
    for N in (1_000,100_000,10_000_000):
        c=r["train"]+N*r["serve"]
        o.append(f"{d/c:>8.2f}" if c>0 else f"{'inf':>8}")
    print(f"{n:20} {r['tier']:10} {''.join(o)}   dF1={d:+.1f}")

print("\n=== Cost of 22.7 F1 points (SFT) vs staying frozen, total $ at scale ===")
T=rows["luo-gong-sft"]
for n in ["had","palm_cot","clustering-icl","luo-gong-base"]:
    F=rows[n]
    for N in (10_000, 1_000_000):
        cf=F["train"]+N*F["serve"]; ct=T["train"]+N*T["serve"]
        print(f"  n={N:>9,}  {n:16} ${cf:>9.2f}   vs SFT ${ct:>7.2f}   frozen {'cheaper' if cf<ct else 'COSTLIER'}")
    print()
