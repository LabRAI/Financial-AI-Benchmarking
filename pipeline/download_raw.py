"""
Download raw datasets for the unified FSA control set.

Run this on a machine WITH network access (the build sandbox is firewalled from
HuggingFace). It populates data/raw/<source>/*.jsonl. data/raw/ is gitignored,
so raw data never enters git history; it is reproduced on demand by this script.

Usage:
    pip install datasets huggingface_hub
    python pipeline/download_raw.py            # core: fpb, fiqa, tfns
    python pipeline/download_raw.py fpb fiqa tfns biopharma   # explicit / opt-in

Source IDs:
    fpb       financial_phrasebank            (HF) - 4 agreement configs
    fiqa      pauri32/fiqa-2018               (HF) - continuous sentiment score
    tfns      zeroshot/twitter-financial-news-sentiment (HF)
    biopharma daniel-gordon/biopharma-dive    (HF) - OPT-IN (biotech niche)

Not on HF (drop the file in data/raw/<source>/ yourself, normalizer will pick it up):
    sentfin_1_0   SEntFiN 1.0 (entity-aware headlines) - GitHub/Kaggle CSV
    stocksen      StockTwits-based (opt-in, binary)
    cmc           CoinMarketCap (opt-in, binary)
"""
import json
import sys
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def dump(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  wrote {len(rows):>6}  ->  {path.relative_to(RAW.parent.parent)}")


def fpb():
    from datasets import load_dataset
    for cfg in ["sentences_allagree", "sentences_75agree",
                "sentences_66agree", "sentences_50agree"]:
        ds = load_dataset("financial_phrasebank", cfg, split="train")
        names = ds.features["label"].names  # ['negative','neutral','positive']
        rows = [{"sentence": x["sentence"],
                 "label_int": int(x["label"]),
                 "label_name": names[x["label"]],
                 "config": cfg} for x in ds]
        dump(rows, RAW / "financial_phrasebank" / f"{cfg}.jsonl")


def fiqa():
    from datasets import load_dataset
    ds = load_dataset("pauri32/fiqa-2018")
    for split in ds:
        dump([dict(x) for x in ds[split]], RAW / "fiqa_2018" / f"{split}.jsonl")


def tfns():
    from datasets import load_dataset
    ds = load_dataset("zeroshot/twitter-financial-news-sentiment")
    for split in ds:  # train, validation
        names = ds[split].features["label"].names  # ['Bearish','Bullish','Neutral']
        rows = [{"text": x["text"],
                 "label_int": int(x["label"]),
                 "label_name": names[x["label"]],
                 "orig_split": split} for x in ds[split]]
        dump(rows, RAW / "tfns" / f"{split}.jsonl")


def biopharma():  # OPT-IN
    from datasets import load_dataset
    ds = load_dataset("daniel-gordon/biopharma-dive")
    for split in ds:
        dump([dict(x) for x in ds[split]], RAW / "biopharma_dive" / f"{split}.jsonl")


SOURCES = {"fpb": fpb, "fiqa": fiqa, "tfns": tfns, "biopharma": biopharma}

if __name__ == "__main__":
    pick = sys.argv[1:] or ["fpb", "fiqa", "tfns"]
    for name in pick:
        if name not in SOURCES:
            print(f"[{name}] unknown source; skipping")
            continue
        print(f"[{name}]")
        SOURCES[name]()
    print("done.")
