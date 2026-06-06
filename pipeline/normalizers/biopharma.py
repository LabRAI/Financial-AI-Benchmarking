"""BioPharma-Dive -> unified records.

Raw format: data/*.parquet with columns sentence,label (int 0/1/2).
The label class NAMES are NOT documented in the dataset (parquet stores label as
a plain int). The set was built to mirror Financial PhraseBank, so we adopt FPB's
convention: 0=negative, 1=neutral, 2=positive -- and tag every record
meta.label_mapping="inferred_fpb_convention" so it can be audited/corrected.
License: Apache-2.0.  ~40% of labels were GPT-3.5 pseudo-labeled (see DATASHEET).
"""
from pathlib import Path
from .base import record, ID2NAME

DATASET = "biopharma_dive"
DIR = ("biopharma-dive", "data")


def normalize(raw_root):
    import pandas as pd
    out = []
    d = Path(raw_root).joinpath(*DIR)
    for p in sorted(d.glob("*.parquet")):
        split = p.stem.split("-")[0]   # train / validation / test
        df = pd.read_parquet(p)
        for _, row in df.iterrows():
            try:
                lid = int(row["label"])
            except (KeyError, ValueError, TypeError):
                continue
            if lid not in ID2NAME:
                continue
            out.append(record(
                DATASET, str(row["sentence"]), lid, genre="news",
                meta={"orig_split": split,
                      "label_mapping": "inferred_fpb_convention"},
            ))
    return out
