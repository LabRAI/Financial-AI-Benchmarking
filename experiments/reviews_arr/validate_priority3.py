"""Validate ARR priority-3 saved outputs and local checkpoint/tokenizer evidence.

Reads existing files only; never loads model weights or starts GPU work.
The optional JSON report must be saved outside the repository result folders.
"""
from pathlib import Path
from collections import Counter
import argparse
import csv
import hashlib
import json
import math
import os
import re
import statistics
import struct

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["USE_TORCH"] = "0"
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"

from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_recall_fscore_support)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo", type=Path, default=Path.cwd())
parser.add_argument("--archive-only", action="store_true", help="Validate the portable audit archive; explicitly skip CARC-only evidence.")
parser.add_argument("--report", type=Path, help="Optional path to a JSON audit report.")
args = parser.parse_args()
ROOT = args.repo.resolve()
RESULTS = ROOT / "results_v2/10_reviews"
LABELS = ["negative", "neutral", "positive"]
checks = 0

def check(condition, message):
    global checks
    checks += 1
    if not condition:
        raise AssertionError(message)

def close(actual, expected, name, tolerance=1e-12):
    check(math.isfinite(float(actual)) and abs(float(actual)-float(expected)) <= tolerance,
          f"{name}: {actual!r} != {expected!r}")

def read_json(path):
    return json.loads(path.read_text())

def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def finite_tree(value, path):
    if isinstance(value, float):
        check(math.isfinite(value), f"Nonfinite number in {path}")
    elif isinstance(value, dict):
        for key, item in value.items():
            finite_tree(item, f"{path}.{key}")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            finite_tree(item, f"{path}[{i}]")

for path in RESULTS.rglob("*.json"):
    finite_tree(read_json(path), str(path.relative_to(ROOT)))
for path in RESULTS.rglob("*.jsonl"):
    for row in read_jsonl(path):
        finite_tree(row, str(path.relative_to(ROOT)))

truth_path = ROOT / "data/merged/merged.test.jsonl"
truth = read_jsonl(truth_path)
check(len(truth) == 2503, "Wrong test size")
ids = [r["id"] for r in truth]
check(len(set(ids)) == len(ids), "Duplicate test IDs")
check(Counter(r["label"] for r in truth) == {"negative":510,"neutral":1288,"positive":705}, "Gold label counts")
check(Counter(r["dataset"] for r in truth) == {"biopharma_dive":184,"financial_phrasebank":228,"fiqa_2018":114,"sentfin_1_0":786,"tfns":1191}, "Gold source counts")
check(hashlib.sha256(truth_path.read_bytes()).hexdigest() == "3eaebadaf4c4690bef517fa89f9e286e2339615f285362cc95de9863f9d65848", "Test file changed from preflight")

def metrics(actual, predicted, saved, name):
    check(saved["n"] == len(actual), name+": n")
    values = {
        "accuracy": accuracy_score(actual,predicted),
        "macro_f1": f1_score(actual,predicted,labels=LABELS,average="macro",zero_division=0),
        "weighted_f1": f1_score(actual,predicted,labels=LABELS,average="weighted",zero_division=0),
        "mcc": matthews_corrcoef(actual,predicted),
        "gold_neutral_share": sum(x=="neutral" for x in actual)/len(actual),
        "pred_neutral_share": sum(x=="neutral" for x in predicted)/len(predicted),
        "hedge_rate": sum(a!="neutral" and b=="neutral" for a,b in zip(actual,predicted))/max(1,sum(a!="neutral" for a in actual)),
    }
    for k,v in values.items(): close(saved[k],v,name+":"+k)
    check(saved["confusion_matrix"] == confusion_matrix(actual,predicted,labels=LABELS).tolist(), name+": confusion matrix")
    pr,rc,f1,support = precision_recall_fscore_support(actual,predicted,labels=LABELS,zero_division=0)
    for i,label in enumerate(LABELS):
        for k,v in (("precision",pr[i]),("recall",rc[i]),("f1",f1[i]),("support",support[i])):
            close(saved["per_class"][label][k],v,name+":"+label+":"+k)
    return float(values["macro_f1"])

summary = {"scope":"archive_only" if args.archive_only else "carc_full",
           "prediction_runs":{}, "production_runs":{}, "g6":{}, "limitations":[]}
predictions = {}
run_names = [f"g5_small_encoder_s{s}" for s in (42,1,2,3)] + [f"g6_merged_{m}/{v}" for m in ("instruct_fingpt","biofinbert") for v in ("unmerged","merged")]
for name in run_names:
    path = RESULTS / name
    rows = read_jsonl(path/"predictions.jsonl")
    check(len(rows)==2503 and [r["id"] for r in rows]==ids, name+": IDs/order/coverage")
    for i,(r,t) in enumerate(zip(rows,truth)):
        check(r["gold"]==t["label"] and r["dataset"]==t["dataset"] and r["text"]==t["text"],f"{name}: gold/source/text row {i}")
        check(r["pred"] in LABELS,f"{name}: invalid predicted label row {i}")
    q = read_json(path/"quality.json")
    f1 = metrics([r["gold"] for r in rows],[r["pred"] for r in rows],q,name)
    for source in sorted({r["dataset"] for r in truth}):
        subset=[r for r in rows if r["dataset"]==source]
        mf=metrics([r["gold"] for r in subset],[r["pred"] for r in subset],q["per_source"][source],name+":"+source)
        close(q["per_source_macro_f1"][source],mf,name+":"+source+":macro-F1")
        close(q["per_source_weighted_f1"][source],q["per_source"][source]["weighted_f1"],name+":"+source+":weighted-F1")
    boot=q["bootstrap"]
    check(0<=boot["ci95_low"]<=boot["macro_f1_mean"]<=boot["ci95_high"]<=1,name+": bootstrap bounds")
    check(boot["n_resamples"]==1000,name+": bootstrap resamples")
    summary["prediction_runs"][name]={"n":len(rows),"macro_f1":f1,"accuracy":q["accuracy"]}
    predictions[name]=rows

for name in run_names:
    path=RESULTS/name/"production.json"
    if not path.exists(): continue
    p=read_json(path)
    gpu=p["run_meta"]["gpu"]
    check("A100" in gpu,name+": hardware")
    close(p["cost"]["inference_cost_per_query_usd"], p["latency"]["mean_ms"]/1000*p["cost"]["gpu_cost_per_hour_usd"]/3600*p["cost"]["gpus"],name+": inference cost")
    close(p["cost"]["training_cost_usd"],p["cost"]["training_gpu_hours"]*p["cost"]["gpu_cost_per_hour_usd"],name+": training cost")
    check(p["config"]["n"]==500,name+": production sample size")
    check(p["latency"]["n_samples"]==1440,name+": latency measurements")
    check(0<p["latency"]["p50_ms"]<=p["latency"]["p95_ms"]<=p["latency"]["p99_ms"],name+": latency quantiles")
    qps={}
    for batch in (1,8,32):
        b=p["throughput_by_batch"][f"b{batch}"]
        check(b["batch_size"]==batch and b["n_queries"]==500 and b["mode"]=="batched" and b["queries_per_sec"]>0,name+": throughput")
        qps[batch]=b["queries_per_sec"]
    close(p["throughput"]["queries_per_sec"],max(qps.values()),name+": best throughput")
    check(p["throughput"]["best_batch_size"]==max(qps,key=qps.get),name+": best batch")
    if name.startswith("g5_"):
        seed=int(name.rsplit("s",1)[1])
        tm=p["cost"]["training_meta"]
        check(tm["seed"]==seed and tm["full_finetune"] is True and tm["n_train"]==19933,name+": training metadata")
        check(tm["config"]["select_best"] is True and tm["config"]["val"].endswith("merged.val.jsonl"),name+": validation selection config")
    summary["production_runs"][name]={"gpu":gpu,"p50_ms":p["latency"]["p50_ms"],"mean_ms":p["latency"]["mean_ms"],"qps":qps,"cost_per_query_usd":p["cost"]["inference_cost_per_query_usd"]}

with (RESULTS/"g5_small_encoder/seeds.csv").open() as f: seed_rows=list(csv.DictReader(f))
check([int(r["seed"]) for r in seed_rows]==[42,1,2,3],"G5 seeds/order")
for row in seed_rows:
    seed=int(row["seed"]); name=f"g5_small_encoder_s{seed}"
    q=read_json(RESULTS/name/"quality.json"); p=read_json(RESULTS/name/"production.json")
    expected={"macro_f1":q["macro_f1"],"weighted_f1":q["weighted_f1"],"accuracy":q["accuracy"],"p50_ms":p["latency"]["p50_ms"],"train_cost_usd":p["cost"]["training_cost_usd"],"cost_per_query_usd":p["cost"]["inference_cost_per_query_usd"]}
    expected.update({f"qps_b{b}":p["throughput_by_batch"][f"b{b}"]["queries_per_sec"] for b in (1,8,32)})
    for k,v in expected.items(): close(row[k],v,f"G5 seed {seed}: {k}")
s=read_json(RESULTS/"g5_small_encoder/summary.json")
check(s["n_seeds"]==4 and s["primary_seed"]==42,"G5 summary seeds")
scores=[float(r["macro_f1"]) for r in seed_rows]
close(s["mean_macro_f1"],statistics.mean(scores),"G5 mean")
close(s["std_macro_f1"],statistics.stdev(scores),"G5 sample standard deviation")
for k,v in s["primary_table3_row"].items(): close(v,seed_rows[0][k],"G5 primary:"+k)
summary["g5"]={"mean_macro_f1":statistics.mean(scores),"sample_std":statistics.stdev(scores)}

for method in ("instruct_fingpt","biofinbert"):
    path=RESULTS/f"g6_merged_{method}"
    c=read_json(path/"comparison.json")
    f1s=[summary["prediction_runs"][f"g6_merged_{method}/{v}"]["macro_f1"] for v in ("unmerged","merged")]
    close(c["f1_unmerged"],f1s[0],method+": unmerged comparison")
    close(c["f1_merged"],f1s[1],method+": merged comparison")
    close(c["abs_f1_diff"],abs(f1s[0]-f1s[1]),method+": delta")
    n=sum(a["pred"]!=b["pred"] for a,b in zip(predictions[f"g6_merged_{method}/unmerged"],predictions[f"g6_merged_{method}/merged"]))
    check(c["disagreements"]==n,method+": disagreements")
    check(c["abs_f1_diff"]<=0.005,method+": configured merge tolerance")
    summary["g6"][method]=dict(c,agreement=1-n/2503)

flags=read_jsonl(RESULTS/"a4_overlap/flags.jsonl")
check(len(flags)==2503 and [r["id"] for r in flags]==ids,"A4 IDs/order/coverage")
counts=Counter()
for r,t in zip(flags,truth):
    check(r["dataset"]==t["dataset"],"A4 source")
    check(-1.000001<=r["nearest_story_cosine"]<=1.000001,"A4 cosine bounds")
    check(r["story_overlap"]==(r["nearest_story_cosine"]>0.9),"A4 story threshold")
    check(r["flagged"]==bool(r["company_keys"] or r["story_overlap"]),"A4 flag union")
    check(bool(r["company_match_train_id"])==bool(r["company_keys"]),"A4 company train ID")
    check(r["nearest_story_train_id"] not in ids,"A4 nearest ID belongs to test")
    counts["flagged"]+=r["flagged"];counts["story"]+=r["story_overlap"];counts["company"]+=bool(r["company_keys"])
    counts["both"]+=bool(r["company_keys"] and r["story_overlap"])
with (RESULTS/"a4_overlap/overlap.csv").open() as f: overlap=list(csv.DictReader(f))
m=read_json(RESULTS/"a4_overlap/manifest.json")
for row in overlap:
    check(int(row["n_test"])==2503 and int(row["n_unflagged"])==2503-counts["flagged"],"A4 counts")
    close(row["share_flagged"],counts["flagged"]/2503,"A4 flagged share")
    for saved,part in (("f1_all","all"),("f1_unflagged","unflagged")):
        values=m["method_scores"][row["family"]][part]
        check(set(values)==set(m["family_methods"][row["family"]]),"A4 family members")
        close(row[saved],statistics.mean(values.values()),"A4 family mean")
summary["a4"]={"counts":dict(counts),"rows":overlap}
if args.archive_only:
    summary["limitations"].append("A4 baseline predictions and training records were not included in the portable archive.")

a5=read_json(RESULTS/"a5_timing/timing_check.json")
for key in ("two_demo","six_demo"):
    v=a5[key]
    close(v["reported_cost_usd"],v["mean_ms"]/1000*1.5/3600,"A5 cost "+key)
    close(v["recomputed_cost_usd"],v["reported_cost_usd"],"A5 saved arithmetic "+key)
    check(v["gpu_model"]=="NVIDIA A100-SXM4-80GB","A5 GPU")
    check(all(qps>0 for qps in v["qps"].values()),"A5 positive throughput")
summary["a5"]={"two_demo_mean_ms":a5["two_demo"]["mean_ms"],"six_demo_mean_ms":a5["six_demo"]["mean_ms"],"two_demo_log_present":a5["two_demo"]["run_log_present"]}
if args.archive_only:
    summary["limitations"].append("A5 original production.json/run.env and local checkpoint/tokenizer files were not included in the portable archive.")
else:
    # A4: recompute both family means directly from the original prediction files.
    train_path=ROOT/"data/merged/merged.train.jsonl"
    train=read_jsonl(train_path)
    check(len(train)==19933,"A4 training rows")
    check(hashlib.sha256(train_path.read_bytes()).hexdigest()=="5ac006889b0605e161f6d16adb8e20d78749de3d3c8b8e0d4d5aa8fb77cbad34","Training data changed from preflight")
    train_map={r["id"]:r for r in train}
    check(len(train_map)==19933 and not(set(ids)&set(train_map)),"Training IDs are unique and disjoint from test")
    ticker=re.compile(r"(?<![\w])\$([A-Za-z]{1,6})\b")
    org=re.compile(r"\b((?:[A-Z][a-zA-Z&.'-]+\s+){1,4}(?:Corporation|Corp\.?|Inc\.?|Ltd\.?|LLC|PLC|Plc|Group|Bank|Motors|Holdings))\b")
    def company_keys(record):
        out={"ticker:"+s.upper() for s in ticker.findall(record["text"])}
        aspect=str(record.get("meta",{}).get("aspect") or "")
        if re.fullmatch(r"[A-Z]{1,6}",aspect):out.add("ticker:"+aspect)
        out.update("name:"+re.sub(r"\s+"," ",s.lower()).strip(" .") for s in org.findall(record["text"]))
        return out
    index={}
    for record in train:
        for key in company_keys(record):index.setdefault(key,record["id"])
    for r,t in zip(flags,truth):
        check(r["nearest_story_train_id"] in train_map,"A4 nearest story exists in training")
        matches=sorted(company_keys(t)&index.keys())
        check(r["company_keys"]==matches,"A4 actual company keys")
        check(r["company_match_train_id"]==(index[matches[0]] if matches else None),"A4 actual matched company training ID")
    clean=[not r["flagged"] for r in flags]
    for family,names in m["family_methods"].items():
        for name in names:
            rows=read_jsonl(ROOT/"results_v2/01_baselines"/name/"predictions.jsonl")
            lookup={r["id"]:r for r in rows}
            check(len(rows)==len(lookup)==2503 and set(lookup)==set(ids),"A4 baseline coverage: "+name)
            ordered=[lookup[i] for i in ids]
            check(all(r["gold"]==t["label"] for r,t in zip(ordered,truth)),"A4 baseline gold: "+name)
            for part,mask in (("all",[True]*2503),("unflagged",clean)):
                actual=[t["label"] for t,keep in zip(truth,mask) if keep]
                predicted=[r["pred"] for r,keep in zip(ordered,mask) if keep]
                check(all(x in LABELS for x in predicted),"A4 valid baseline predictions: "+name)
                value=f1_score(actual,predicted,labels=LABELS,average="macro",zero_division=0)
                close(m["method_scores"][family][part][name],value,"A4 recomputed "+name+":"+part)
    summary["a4"]["original_predictions_recomputed"]=True
    summary["limitations"].append("A4 overlap is a company/ticker heuristic and cosine threshold screen. The embedding nearest-neighbor search was not repeated by this validator.")

    # A5: reconcile the analysis with its original saved production evidence.
    for key,relative in (("two_demo","07_compute/clustering_icl_k2"),("six_demo","01_baselines/clustering_icl")):
        source=ROOT/"results_v2"/relative
        p=read_json(source/"production.json");v=a5[key]
        for k,expected in (("mean_ms",p["latency"]["mean_ms"]),("p50_ms",p["latency"]["p50_ms"]),("p95_ms",p["latency"]["p95_ms"]),("prompt_tokens",p["tokens"]["prompt_tokens_per_query"]),("generated_tokens",p["tokens"]["generated_tokens_per_query"]),("reported_cost_usd",p["cost"]["inference_cost_per_query_usd"])):
            close(v[k],expected,"A5 original "+key+":"+k)
        close(v["recomputed_cost_usd"],p["latency"]["mean_ms"]/1000*p["cost"]["gpu_cost_per_hour_usd"]/3600*p["cost"]["gpus"],"A5 original cost formula "+key)
        check(v["gpu_model"]==p["run_meta"].get("gpu") and v["hostname"]==p["run_meta"].get("hostname"),"A5 source hardware "+key)
        for batch in ("b1","b8","b32"):
            close(v["qps"][batch],p["throughput_by_batch"][batch]["queries_per_sec"],"A5 source qps "+key+batch)
            check(v["batch_path"][batch]==p["throughput_by_batch"][batch].get("mode"),"A5 source batch mode "+key+batch)
        env=dict(line.split("=",1) for line in (source/"run.env").read_text().splitlines() if "=" in line)
        check(v["max_new_tokens_env"]==env.get("FF_MAX_NEW"),"A5 source generation setting "+key)
        check(v["run_log_present"]==(source/"run.log").is_file(),"A5 run.log availability changed; rerun the A5 CPU analysis")
    summary["a5"]["original_production_evidence_reconciled"]=True
    if not a5["two_demo"]["run_log_present"]:
        summary["limitations"].append("A5 two-demo run.log is missing. Its measured cost is retained; its physical node and the cause of its long latency tail remain unconfirmed.")

    # Validate safetensors headers and index/shard completeness without loading tensors.
    def tensor_headers(directory,adapter=False):
        if adapter:
            single=directory/"adapter_model.safetensors"
            check(single.is_file(),"Expected safetensors adapter: "+str(directory))
            shards=[single];mapping=None
        elif (directory/"model.safetensors.index.json").is_file():
            index=read_json(directory/"model.safetensors.index.json")
            mapping=index["weight_map"]
            check(bool(mapping),"Empty shard map: "+str(directory))
            names=sorted(set(mapping.values()))
            check(all(Path(n).name==n for n in names),"Invalid shard filename: "+str(directory))
            shards=[directory/n for n in names]
        else:
            single=directory/"model.safetensors"
            check(single.is_file(),"Missing full-model safetensors: "+str(directory))
            shards=[single];mapping=None
        tensors={};total=0
        for shard in shards:
            check(shard.is_file(),"Missing weight shard: "+str(shard))
            size=shard.stat().st_size;total+=size
            with shard.open("rb") as handle:
                raw=handle.read(8)
                check(len(raw)==8,"Truncated safetensors header: "+str(shard))
                length=struct.unpack("<Q",raw)[0]
                check(0<length<=64*1024*1024 and length+8<=size,"Invalid safetensors header length: "+str(shard))
                header=json.loads(handle.read(length))
            end=0
            for name,item in header.items():
                if name=="__metadata__":continue
                offsets=item["data_offsets"]
                check(0<=offsets[0]<=offsets[1]<=size-length-8,"Tensor offsets outside shard: "+name)
                check(name not in tensors,"Duplicate tensor: "+name)
                tensors[name]=item
                end=max(end,offsets[1])
                if mapping is not None:check(mapping.get(name)==shard.name,"Incorrect shard index: "+name)
            check(end==size-length-8,"Weight shard size disagrees with tensor header: "+str(shard))
        if mapping is not None:check(set(mapping)==set(tensors),"Incomplete model shard index: "+str(directory))
        return tensors,total,len(shards)

    checkpoint_report={}
    missing_selection_states=[]
    for seed in (42,1,2,3):
        name=f"g5_small_encoder_s{seed}"
        q=read_json(RESULTS/name/"quality.json")
        directory=Path(q["config"]["ckpt"])
        check((directory/"config.json").is_file() and (directory/"training_meta.json").is_file(),"G5 saved config/training metadata: "+name)
        tensors,size,nshards=tensor_headers(directory)
        tm=read_json(directory/"training_meta.json")
        check(tm["seed"]==seed and tm["full_finetune"] is True and tm["config"]["select_best"] is True,"G5 on-disk training metadata: "+name)
        states=list(directory.rglob("trainer_state.json"))
        evidence=[]
        for state_file in states:
            state=read_json(state_file)
            if state.get("best_metric") is not None:
                history=[h["eval_macro_f1"] for h in state.get("log_history",[]) if "eval_macro_f1" in h]
                if history:close(state["best_metric"],max(history),"G5 validation-best trainer state: "+name,tolerance=1e-7)
                evidence.append({"file":str(state_file),"best_metric":state["best_metric"],"best_model_checkpoint":state.get("best_model_checkpoint")})
        checkpoint_report[name]={"bytes":size,"shards":nshards,"trainer_selection_evidence":evidence}
        if not evidence:missing_selection_states.append(seed)
    if missing_selection_states:
        summary["limitations"].append("G5 selection-on-validation is enabled in saved training configs, but no trainer_state best-metric evidence remains for seeds "+str(missing_selection_states)+".")

    from transformers import AutoTokenizer
    for method in ("instruct_fingpt","biofinbert"):
        directory=RESULTS/f"g6_merged_{method}"
        src=Path(read_json(directory/"unmerged/quality.json")["config"]["ckpt"])
        dst=Path(read_json(directory/"merged/quality.json")["config"]["ckpt"])
        check((src/"adapter_config.json").is_file() and (src/"training_meta.json").is_file(),"G6 source adapter config/meta: "+method)
        adapter_tensors,adapter_bytes,_=tensor_headers(src,adapter=True)
        check((dst/"MERGED_DONE").is_file() and (dst/"merge_manifest.json").is_file(),"G6 merged completion files: "+method)
        merge=read_json(dst/"merge_manifest.json")
        check(Path(merge["source"]).resolve()==src.resolve() and Path(merge["dest"]).resolve()==dst.resolve(),"G6 merge provenance paths: "+method)
        check(read_json(src/"training_meta.json")==read_json(dst/"training_meta.json"),"G6 source/merged training metadata: "+method)
        check((dst/"config.json").is_file() and not(dst/"adapter_config.json").exists(),"G6 merged directory must be a full model: "+method)
        tensors,size,nshards=tensor_headers(dst)
        check(not any("lora_" in key for key in tensors),"G6 full model still has LoRA tensors: "+method)
        check(any(item["dtype"]=="BF16" for key,item in tensors.items() if key.endswith("q_proj.weight")),"G6 BF16 merged attention weights: "+method)
        if method=="biofinbert":
            check("score.weight" in tensors and tensors["score.weight"]["shape"]==[3,4096],"G6 saved classification head")
            check(any("score" in key for key in adapter_tensors) or (src/"score_head.pt").is_file(),"G6 source saved classification head")
        a=AutoTokenizer.from_pretrained(str(src),local_files_only=True)
        b=AutoTokenizer.from_pretrained(str(dst),local_files_only=True)
        for tok in (a,b):
            if tok.pad_token_id is None:tok.pad_token=tok.eos_token
            tok.padding_side="left" if method=="instruct_fingpt" else "right"
        backends=[json.loads(t.backend_tokenizer.to_str()) for t in (a,b)]
        for backend in backends:
            backend.pop("padding",None);backend.pop("truncation",None)
        check(backends[0]==backends[1],"G6 tokenizer backend changed: "+method)
        check(a.special_tokens_map==b.special_tokens_map and a.chat_template==b.chat_template,"G6 tokenizer special tokens/chat template changed: "+method)
        texts=[r["text"] for r in truth]
        for start in range(0,len(texts),128):
            batch=texts[start:start+128]
            check(a(batch,padding=False,truncation=False)["input_ids"]==b(batch,padding=False,truncation=False)["input_ids"],"G6 token IDs differ: "+method)
        summary["g6"][method]["tokenizer_backend_and_test_ids_identical"]=True
        checkpoint_report[method]={"adapter_bytes":adapter_bytes,"merged_bytes":size,"merged_shards":nshards}
    summary["checkpoint_evidence"]=checkpoint_report
    summary["limitations"].append("Checkpoint headers, tensor offsets and shard indexes were checked without hashing full tensor payloads. Mac backup checksums are a separate verification.")

summary["status"]="PASS_ARCHIVE_CHECKS" if args.archive_only else "PASS_CARC_RECORDED_OUTPUT_CHECKS"
if args.report:
    report_path=args.report.expanduser().resolve()
    report_path.parent.mkdir(parents=True,exist_ok=True)
    report_path.write_text(json.dumps(summary,indent=2)+"\n")
print(summary["status"])
print("G5/G6 prediction IDs, labels, pooled/per-source metrics, summaries and cost formulas agree.")
print(f"G5 mean macro-F1: {summary['g5']['mean_macro_f1']:.6f}; sample SD: {summary['g5']['sample_std']:.6f}")
for method,item in summary["g6"].items():
    print(f"G6 {method}: abs F1 delta={item['abs_f1_diff']:.8f}; disagreements={item['disagreements']}")
if not args.archive_only:print("A4 original predictions, A5 original production evidence, G6 tokenizers and checkpoint structure agree.")
for limitation in summary["limitations"]:print("LIMIT: "+limitation)
if args.report:print("Report: "+str(report_path))
