import json, glob, os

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
                 train=p["cost"]["training_cost_usd"])

print(f"{'method':20} {'tier':10} {'F1':>6} {'serve $/q':>10} {'train $':>8}")
for n,r in sorted(rows.items(), key=lambda x:(x[1]['tier'],-x[1]['f1'])):
    print(f"{n:20} {r['tier']:10} {r['f1']:>6.3f} {r['serve']:>10.2e} {r['train']:>8.2f}")

# Tier representatives: best-F1 member of each tier
best={}
for n,r in rows.items():
    t=r["tier"]
    if t not in best or r["f1"]>rows[best[t]]["f1"]: best[t]=n
print("\nTier representatives (best F1):", best)

order=["inference","prompt-opt","param-eff","full-ft"]  # ascending F1 roughly
print("\n=== Adjacent-tier upgrade economics (using tier-best) ===")
print(f"{'upgrade':34} {'dF1':>7} {'d train$':>9} {'d serve$/q':>11} {'break-even n':>13}")
for a,b in zip(order,order[1:]):
    A,B=rows[best[a]],rows[best[b]]
    dF1=B["f1"]-A["f1"]; dtr=B["train"]-A["train"]; dsv=B["serve"]-A["serve"]
    if dsv<0:  be="immediately" if dtr<=0 else f"{dtr/(-dsv):,.0f}"
    elif dtr<=0: be="immediately"
    else: be="never (both worse)" if dF1<0 else "n/a (serve costlier)"
    print(f"{best[a]+' -> '+best[b]:34} {dF1:>+7.3f} {dtr:>+9.2f} {dsv:>+11.2e} {be:>13}")

print("\n=== Break-even vs every frozen method (tuned rep = luo-gong-sft) ===")
T=rows["luo-gong-sft"]
for n in ["clustering-icl","six_part_prompt","llama-rag","palm_cot","had","luo-gong-base"]:
    F=rows[n]; dsv=F["serve"]-T["serve"]
    be = T["train"]/dsv if dsv>0 else float("inf")
    tag = f"{be:,.0f} queries" if be!=float("inf") else "never (frozen serves cheaper)"
    print(f"  vs {n:18} serve gap={dsv:+.2e}/q  ->  break-even at {tag}   (dF1={T['f1']-F['f1']:+.3f})")

print("\n=== F1 points per dollar, two budgets ===")
print(f"{'method':20} {'@10k queries':>14} {'@1M queries':>14}")
base=rows["luo-gong-base"]
for n,r in sorted(rows.items(), key=lambda x:-x[1]['f1']):
    for N,label in ((10_000,'a'),(1_000_000,'b')):
        pass
    c10=r["train"]+10_000*r["serve"]; c1m=r["train"]+1_000_000*r["serve"]
    d=(r["f1"]-base["f1"])*100
    print(f"{n:20} {d/c10 if c10>0 else 0:>14.2f} {d/c1m if c1m>0 else 0:>14.2f}   (dF1={d:+.1f}pts)")
