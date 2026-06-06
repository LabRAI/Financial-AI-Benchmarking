"""Financial PhraseBank -> unified records.

Raw format: Sentences_*.txt, latin-1 encoded, one record per line as
    <sentence>@<label>        where label in {negative, neutral, positive}.
Only the 100%-agreement file enters the CORE control by default.
License: CC BY-NC-SA 3.0 (attribution, non-commercial, share-alike).
"""
from pathlib import Path
from .base import record, NAME2ID

DATASET = "financial_phrasebank"
SUBDIR = ("financial_phrasebank", "data", "FinancialPhraseBank-v1.0")
FILES = {"Sentences_AllAgree.txt": "100pct"}  # core = 100%-agreement only


def normalize(raw_root):
    out = []
    base = Path(raw_root).joinpath(*SUBDIR)
    for fname, agree in FILES.items():
        p = base / fname
        if not p.exists():
            continue
        for line in open(p, encoding="latin-1"):
            line = line.rstrip("\r\n")
            if "@" not in line:
                continue
            text, lab = line.rsplit("@", 1)
            lab = lab.strip().lower()
            if lab not in NAME2ID:
                continue
            out.append(record(DATASET, text, NAME2ID[lab], genre="news",
                              meta={"agreement": agree, "orig_label": lab}))
    return out
