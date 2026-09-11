import json, glob, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIX = {"finllama":5.96, "luo-gong-classhead":2.99}
TIER = {
  "clustering-icl":("prompt-opt","o","#3C3489"),"six_part_prompt":("prompt-opt","o","#3C3489"),
  "instruct_fingpt":("prompt-opt","o","#3C3489"),"llama-rag":("prompt-opt","o","#3C3489"),
  "palm_cot":("inference","^","#185FA5"),"had":("inference","^","#185FA5"),"luo-gong-base":("inference","^","#185FA5"),
  "finllama":("param-eff","s","#3B6D11"),"fingpt":("param-eff","s","#3B6D11"),"i_rag_rl":("param-eff","s","#3B6D11"),
  "biofinbert":("full-ft","D","#993C1D"),"finbert_lc":("full-ft","D","#993C1D"),
  "luo-gong-sft":("full-ft","D","#993C1D"),"luo-gong-classhead":("full-ft","D","#993C1D"),
}
NICE = {"clustering-icl":"ICL","six_part_prompt":"6-part","instruct_fingpt":"I-FinGPT","llama-rag":"RAG",
        "palm_cot":"CoT","had":"HAD","luo-gong-base":"Base","finllama":"FinLlama","fingpt":"FinGPT",
        "i_rag_rl":"I-RAG-RL","biofinbert":"BioFinB","finbert_lc":"FinB-LC","luo-gong-sft":"SFT","luo-gong-classhead":"ClsHead"}

pts=[]
for f in glob.glob("qual/*.json"):
    n=os.path.basename(f)[:-5]
    q=json.load(open(f)); p=json.load(open(f.replace("qual/","prod/")))
    pts.append((n, p["cost"]["inference_cost_per_query_usd"], q["macro_f1"]))

# Pareto frontier: lowest cost for each F1 level (maximize F1, minimize cost)
srt=sorted(pts,key=lambda x:x[1])
front=[]; best=-1
for n,c,f in srt:
    if f>best: front.append((c,f)); best=f

plt.rcParams.update({"font.size":7,"axes.linewidth":0.5,"pdf.fonttype":42})
fig,ax=plt.subplots(figsize=(3.25,2.5))
seen=set()
for n,c,f in pts:
    t,mk,col=TIER[n]
    ax.scatter(c,f,marker=mk,s=16,color=col,zorder=3,label=t if t not in seen else None)
    seen.add(t)
    dx,dy = 4,0
    off={"fingpt":(6,5),"instruct_fingpt":(9,-12),"luo-gong-sft":(-4,7),"finllama":(5,-1),
         "biofinbert":(-14,7),"finbert_lc":(-22,-3),"luo-gong-classhead":(-14,-12),"i_rag_rl":(5,-5),
         "clustering-icl":(4,2),"luo-gong-base":(4,-3),"llama-rag":(4,-2),"palm_cot":(4,0),
         "had":(4,0),"six_part_prompt":(-14,-7)}.get(n,(4,0))
    ax.annotate(NICE[n],(c,f),textcoords="offset points",xytext=off,fontsize=5.5)
fx=[c for c,_ in front]; fy=[f for _,f in front]
ax.step(fx,fy,where="post",lw=0.8,color="#888",ls="--",zorder=1)
ax.set_xscale("log")
ax.set_xlabel("Serving cost per query (USD, log scale)",fontsize=7)
ax.set_ylabel("Macro-F1",fontsize=7)
ax.set_ylim(0.62,0.93)
ax.tick_params(length=2,labelsize=6)
ax.legend(fontsize=5.5,frameon=False,loc="upper right",handletextpad=0.1,borderaxespad=0.2)
ax.grid(alpha=0.2,lw=0.3)
fig.tight_layout(pad=0.3)
fig.savefig("/sessions/jolly-eager-einstein/mnt/Financial-AI-Benchmarking/frontier.pdf")
fig.savefig("/sessions/jolly-eager-einstein/mnt/Financial-AI-Benchmarking/frontier_preview.png",dpi=200)
print("wrote frontier.pdf + preview; frontier methods:",[NICE.get(n) for n,c,f in srt if (c,f) in front])
