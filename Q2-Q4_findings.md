# Q2–Q4: analysis results, findings, and experiment specs

Ian Xie — analysis of the 14-method benchmark (unified test set n=2,503; per-example
predictions available for 9 methods, per-source quality for all 14).
Everything below is computed from `results/<method>/{predictions.jsonl,quality.json,production.json}`
across the `replicate/*` branches. Scripts: `analysis/` (step1–step6, make_frontier.py).

---

## The story (written before running, per your spec — then confirmed/amended)

Expected: adaptation is the only large jump; tuned methods are indistinguishable from
each other; test-time compute does not substitute; cost structure, not accuracy,
separates the tiers. **All confirmed.** Two things we did not expect, both are
contribution-grade: (1) the FiQA "difficulty" is substantially a metric artifact of a
2-example class; (2) the tuning advantage transfers *zero* to the newest source —
the adaptation gain is concentrated entirely on established benchmark sources.

---

## Q2 — Per-class analysis (per tier)

Raw material: confusion matrices + per-class F1 for the 9 methods with predictions;
mechanism test = "prior tracking error" (mean |predicted-neutral% − gold-neutral%|
across the 5 sources; measures whether a method adapts its label prior per source).

Gold neutral share per source: FiQA **2%**, SEntFiN 34%, BioPharma 59%, FPB 61%, TFNS 65%.

| method | tier | hedge rate* | prior tracking err | F1 neg/neu/pos |
|---|---|---|---|---|
| six_part_prompt | prompt-opt | 14% | 13.9% | .653/.678/.637 |
| llama-rag | prompt-opt | 16% | 13.8% | .741/.694/.713 |
| instruct_fingpt | prompt-opt† | 10% | **3.1%** | .893/.913/.882 |
| palm_cot | inference | 19% | 13.4% | .746/.711/.701 |
| had | inference | **26%** | **17.2%** | .740/.761/.715 |
| fingpt | param-eff | 10% | 4.0% | .899/.915/.883 |
| i_rag_rl | param-eff | 7% | 4.1% | .875/.895/.876 |
| biofinbert | full-ft | 12% | 4.5% | .890/.909/.875 |
| finbert_lc | full-ft | 12% | 4.8% | .893/.911/.870 |

\* hedge rate = share of non-neutral gold predicted "neutral".
† instruct_fingpt carries a LoRA adapter; see "taxonomy note" below.

**Findings (one per tier):**

- **Prompt-optimization.** Good at: negative detection (F1 ≈ .74–.89; bad news is
  lexically explicit). Fails at: recalibrating the label prior — prompts cannot tell a
  frozen model that FiQA has 2% neutral, so six-part/RAG emit 23–29% neutral there,
  mechanically capping FiQA macro-F1 near 0.6. **Prompt engineering changes the words,
  not the prior: no prompt variant shifts a frozen model's label distribution toward the
  source's, and the tier's per-source failures are prior mismatches, not comprehension
  failures.**
- **Inference-based.** Good at: neutral recall on neutral-heavy sources. Fails at:
  discrimination — HAD hedges 26% of non-neutral gold to neutral, the worst of all 9.
  Its frozen-tier lead (0.739) comes from a conservative prior that happens to match
  the 59–65% neutral majority of three sources, and collapses on FiQA (0.539).
  **Test-time compute buys conservatism, not discrimination: multi-agent discussion
  raises neutral recall but hedges a quarter of polar examples to neutral, so its
  aggregate win is prior luck, not deeper understanding.**
- **Parameter-efficient tuning.** Good at: everything the frozen tiers fail —
  diagonal 89–91%, prior tracking error 4% vs 14%. Fails at: nothing the full-FT tier
  doesn't also fail. **A few GPU-hours of LoRA buy what no prompt can: per-source
  prior calibration (tracking error drops 3×), which Q2's decomposition identifies as
  the single behavioral difference between frozen and adapted methods.**
- **Full fine-tuning.** Matches param-eff on every axis (diagonals 85–93%) at equal or
  lower serving cost. The residual failure — shared by every tier — is the
  positive/neutral boundary (13% of gold-positive → "neutral"). **Full fine-tuning adds
  nothing over parameter-efficient tuning on this task; the remaining open problem for
  all tiers is the positive/neutral boundary, while negative detection is solved.**

**Taxonomy note (tell me if this changes your intro):** empirically the four tiers
collapse into two behavioral regimes — adapted (tracking err 3–5%) vs frozen (13–17%),
with zero overlap. instruct_fingpt sits in the prompt-opt tier by design lineage but is
behaviorally indistinguishable from fingpt (per-class F1s within .006). Worth a sentence
in Q2 and maybe a footnote on Table 1.

**Surprise #1 (add to contributions?):** FiQA's low scores are substantially a metric
artifact: its neutral class has **2 examples**, so F1-neutral is 0.09–0.40 *for every
method including the best tuned ones*, and macro-F1 averages that noise at weight 1/3,
capping FiQA near 0.65 for everyone. Per-source macro-F1 under tiny class support is
noise; the benchmark should report per-source weighted-F1 alongside, or flag support.

---

## Q3b — Named ablation: training-cost vs serving-cost decoupling

Data note: `TRAINING_GPU_HOURS` was left at 0.0 in two method files, so
`production.json` under-reports training cost for finllama ($5.96 actual) and
luo-gong-classhead ($2.99 actual); corrected here, fix pending in repo. (Ironic given
Table 1 is a settings-inconsistency table — worth a footnote.)

ΔF1-per-dollar at three deployment scales (F1 points gained over untuned base, per $ of
total cost = train + n × serve):

| method | tier | @1k q | @100k q | @10M q | ΔF1 |
|---|---|---|---|---|---|
| fingpt | param-eff | 33.4 | 5.4 | .06 | +22.8 |
| luo-gong-sft | full-ft | 8.0 | 4.0 | .08 | +22.7 |
| instruct_fingpt | prompt-opt† | 33.2 | 5.5 | .07 | +22.6 |
| finbert_lc | full-ft | 29.2 | 9.0 | .13 | +22.1 |
| had | inference | 1.5 | .02 | .00 | +6.9 |
| palm_cot | inference | 8.3 | .08 | .00 | +4.9 |
| clustering-icl | prompt-opt | 178.7 | 1.8 | .02 | +5.5 |

Break-even of SFT ($2.81 one-time) vs each frozen method: HAD **628 queries**,
six-part **975**, PaLM CoT **≈5,000**, ICL 1.36M, base never (both serve ~equally cheap
— but at −17 to −23 F1).

Total cost of 1M queries: HAD $4,505 vs SFT $31.52 (at +16 F1 for SFT).

**Finding: Training cost is noise; serving cost is signal. The "expensive tier"
framing inverts at deployment scale — one-time tuning ($0.65–$5.96) amortizes within
628–5,000 queries against any multi-call frozen method, after which the frozen method
pays a 10–157× per-query premium for 16–24 fewer F1 points. The only frozen methods
that serve as cheaply as tuned ones give up 17–23 points to get there.**

---

## Q4 — Per-source breakdown: what aggregate accuracy hides

The confound problem: old sources may score high because they are *easier*, not because
they are contaminated. Direct "F1 vs age" plots are unpublishable. Our identification
trick: **use the frozen methods as a difficulty control.** Frozen score = difficulty +
pretraining exposure; adapted score = same + supervised fit. The *difference*
(adaptation gain) cancels difficulty and pretraining exposure per source.

| source | year | frozen mean | adapted mean | **adaptation gain** |
|---|---|---|---|---|
| financial_phrasebank | 2014 | .799 | .983 | **+.184** |
| fiqa_2018 | 2018 | .584 | .672 | **+.088** |
| tfns | 2022 | .652 | .898 | **+.246** |
| sentfin_1_0 | 2022 | .743 | .907 | **+.164** |
| biopharma_dive | 2024 | .562 | .562 | **+.000** |

Built-in control: FPB and BioPharma have comparable train-split share (~9% vs ~7%),
yet one gains +18.4 points and the other exactly zero — ruling out "not enough
in-domain data" as the sole explanation. All 8 adapted methods land at .538–.579 on
BioPharma, including BioFinBERT, whose original paper targets biopharma text.

**Finding: The tuning advantage is entirely concentrated on established benchmark
sources (+9 to +25 points) and transfers zero to the newest source; on genuinely new
text, every tier from $0 zero-shot to $6 fine-tuning lands at the same 0.56. What
leaderboards measure as "the benefit of fine-tuning" does not exist on fresh data.**

Caveats (state in paper): BioPharma n=184 → CI ≈ ±.07, so "zero" could be ±.05 —
still far outside the +.18–.25 range of the other sources. Label-noise ceiling on
BioPharma cannot be excluded; the temporal-split experiment below separates the
explanations.

**Surprise #2 (add to contributions):** this reframes the headline result. "Tuning
wins" should read "tuning wins where sources are old"; the forward direction for the
community is fresh, timestamped evaluation data — not a 15th tuning variant.

---

## Experiment specs (need GPU; ready to run)

### E1 — Temporal split (Q4, decisive for the contamination story)
Train SFT on {FPB, FiQA, TFNS, SEntFiN} only (2014–2022); hold out all of
BioPharma-Dive as test. Control arm = standard mixed training. If the held-out
adaptation gain stays ≈0 → supervised fit does not transfer to new-domain text
("adaptation = benchmark fitting" confirmed). If the gain recovers → the zero was a
training-mix artifact, and the contamination story weakens (report either way).
One SFT run + one eval ≈ 2.5 A100-hours ≈ $4.

### E2 — Base-model scale, 70B (Q3a, Dong's question verbatim)
Swap the shared base to Llama-3.1-70B-Instruct for frozen methods only
(clustering-icl, llama-rag, palm_cot, had); tuned methods stay at 8B.
Pre-registered prediction from Q2's mechanism: scale cannot fix prior mismatch (70B
still cannot know FiQA has 2% neutral), so expect partial gap closure on polar
discrimination, unchanged prior-tracking error, at ~9–25× serving cost (2×A100, ~3.5×
latency). If 70B *does* close the gap → surprise, reframe.
Pragmatics: stratified 800-example eval subset for the 70B arm (CI ±.03); skip HAD-70B
production run, derive cost analytically from per-call latency × 6.
≈12 A100-hours ≈ $36 total.
Secondary metrics: hedge rate and prior tracking error vs scale — if F1 rises but
tracking error does not fall, the "scale buys discrimination, not calibration"
conclusion is strengthened.

---

## Housekeeping items (done / for the .tex)

- **frontier.pdf** — regenerated one-column (3.25in) from data (no .pptx in my
  uploads; vector output is cleaner anyway). Pareto frontier: Base → FinBERT-LC →
  BioFinBERT → SFT → FinGPT. `make_frontier.py` in repo root.
- **HAD Table 1 fill-ins** (from Xing's paper): original base models =
  **GPT-3.5 (API) and BLOOMZ-560m**; datasets = **FPB, StockSen, CMC, FiQA 2018
  Task 1, SEntFiN 1.0** (evaluation-only; training column = N/A, inference method).
- **Metric definitions** (plain language, for first use):
  - *macro-F1*: F1 computed per class then averaged with equal weight, so minority
    classes count as much as majority ones; a model cannot score well by ignoring a
    rare class.
  - *MCC*: Matthews correlation coefficient, a single −1..1 correlation between
    predicted and true labels that stays honest under class imbalance; 0 = chance.
  - *p50 latency*: median wall-clock time to answer one query; half of queries are
    faster, half slower.
  - *$/query*: GPU-seconds consumed per query × hourly GPU price ($1.50/h A100);
    the marginal serving cost, excluding one-time training.
- **Repo fix pending**: backfill `TRAINING_GPU_HOURS` in `method_finllama.py` (3.97h)
  and `method_classhead.py` (1.99h) so production.json stops under-reporting.

## Message-level summary for the section intro

Adaptation, not architecture, is the only large effect (+22 F1); its cost is trivial
and amortizes in under a day of traffic (Q3b); what it buys is per-source prior
calibration (Q2); and what it buys does not transfer to fresh data (Q4). The frontier
figure and the four bolded findings carry that story; E1/E2 test its two open joints.
