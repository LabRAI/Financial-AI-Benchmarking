import json
from collections import defaultdict, Counter

# Gold labels are identical across methods; read them from any one file.
rows = [json.loads(l) for l in open("preds/had.jsonl")]
dist = defaultdict(Counter)
for r in rows:
    dist[r["dataset"]][r["gold"]] += 1

print(f"{'source':22} {'n':>5} {'neg':>6} {'neu':>6} {'pos':>6}   majority-class baseline acc")
for s, c in sorted(dist.items()):
    tot = sum(c.values())
    shares = {L: c[L]/tot for L in ("negative","neutral","positive")}
    maj = max(shares.values())
    print(f"{s:22} {tot:>5} {shares['negative']:>6.0%} {shares['neutral']:>6.0%} {shares['positive']:>6.0%}   {maj:.0%}")
