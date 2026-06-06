# Unified Financial Sentiment Control — Datasheet

The merged control set that every schema-compatible (green) method is replicated on.
One record format (`pipeline/schema.json`): `{id, text, label, label_id, split, ...}`,
label ∈ {negative=0, neutral=1, positive=2}. Built by `pipeline/` from the raw sources
below. Raw data is **not** committed (gitignored); reproduce with `pipeline/download_raw.py`
or by dropping the sources into `data/raw/` and running `normalize_all.py` then `merge.py`.

## Sources

| Source (`dataset` id) | Genre | License | In core | Label handling |
|---|---|---|---|---|
| Financial PhraseBank (`financial_phrasebank`) | news | **CC BY-NC-SA 3.0** | yes | 100%-agreement subset; `sentence@label` → canonical |
| FiQA-2018 (`fiqa_2018`) | post / headline | not bundled — **confirm** | yes | **sign of `sentiment_score`** (bundled `label` col is inverted; ignored) |
| TFNS (`tfns`) | social | MIT | yes | int `0=Bearish→neg, 1=Bullish→pos, 2=Neutral→neu` |
| SEntFiN 1.0 (`sentfin_1_0`) | headline | not bundled — **confirm** | yes | entity-dict; **single-entity headlines only**; multi-entity dropped |
| BioPharma-Dive (`biopharma_dive`) | news | Apache-2.0 | yes | int 0/1/2; class names **inferred** (FPB convention), tagged `meta.label_mapping` |

### Licensing note (must resolve before any public release)
FPB is **CC BY-NC-SA 3.0**. ShareAlike is copyleft, so the merged set — a derivative of FPB —
must be released **NonCommercial + ShareAlike with attribution** (i.e. CC BY-NC-SA), not under a
permissive license, and not for commercial use. FiQA and SEntFiN ship **no license file**; confirm
their terms permit redistribution before publishing. StockSen and CMC were excluded precisely
because they are request-only / non-redistributable.

## Build statistics (this run)

- Normalized per source: FPB 2,264 · FiQA 1,213 · TFNS 11,931 · SEntFiN 7,903 (single-entity) · BioPharma 1,939
- Pooled input: 25,250 → **dropped 267 exact/near duplicates**, **24 cross-source label conflicts** → **24,923 kept**
- Dedup + conflict resolution run **before** splitting (no train/test leakage).
- Re-split **80/10/10, stratified by label × dataset** (seed 20260605).

| Split | n | negative | neutral | positive |
|---|---|---|---|---|
| train | 19,933 | 4,050 | 10,264 | 5,619 |
| val | 2,487 | 505 | 1,280 | 702 |
| test | 2,503 | 510 | 1,288 | 705 |
| **total** | **24,923** | 5,065 (20.3%) | 12,832 (51.5%) | 7,026 (28.2%) |

Per-source totals (kept): TFNS 11,893 · SEntFiN 7,841 · FPB 2,259 · BioPharma 1,820 · FiQA 1,110.

## Outputs (committed)
- `data/normalized/<source>.jsonl` — each source transformed to the unified schema.
- `data/merged/merged.{train,val,test}.jsonl` — the control set (full records incl. `meta`).
- `data/merged/merged.{train,val,test}.csv` — flat convenience view (`id,text,label,label_id,dataset,split`).

## Known caveats
- **BioPharma label names are inferred** (not documented upstream); ~40% of its labels were GPT-3.5 pseudo-labeled. Every BioPharma record carries `meta.label_mapping="inferred_fpb_convention"`. Verify against the source model card before relying on it.
- **FiQA contributes ~no neutrals** (sign-only on a near-continuous score; only 4 exact zeros).
- Adapters (per method branch) reshape these records into method-specific inputs at load time; the stored data is identical for every method.
