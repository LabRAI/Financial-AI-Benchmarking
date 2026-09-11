# Benchmarked methods — v2 contract and recipes

Every method file (on its `replicate/<method>` branch, path in `experiments/methods.tsv`) exposes:

```
NAME, KLASS ("frozen" | "adapted"), TIER (survey tier), RECIPE (dict for adapted, None for frozen)
setup(); predict(text) -> label; predict_batch(texts, batch_size=None) -> [labels]
```
and reads its configuration from the environment (`eval/ffcommon.py`): `FF_BASE`, `FF_CKPT`, `FF_SEED`,
`FF_PRECISION`, `FF_DECODING`, `FF_TRAIN_POOL`, plus method knobs. Adapted methods are trained by
`eval/train_lora.py` from their `RECIPE`; training cost is written to `<ckpt>/training_meta.json`.

| method | klass | survey tier | recipe (paper-locked) | inference | v2 change |
|---|---|---|---|---|---|
| clustering_icl | frozen | prompt-opt | K=6 class-stratified KMeans demos (mpnet) | generate <=5 tok, greedy | greedy by default (was T=1.0 sampling); `ICL_K`; pool via `FF_TRAIN_POOL` |
| six_part_prompt | frozen | prompt-opt | FAP six-attribute zero-shot prompt (Xing) | generate <=256 tok | **cite FAP, not Ahmed et al.** |
| llama_rag | frozen | prompt-opt | cosine>=.5 label-free retrieval, <=5 passages | generate <=5 tok | greedy default; LOSO-safe pool |
| palm_cot | frozen | inference | 6-shot CoT, 8 paths, T=.7, majority vote | generate 120 tok x paths | `PALM_COT_PATHS`; batched |
| had | frozen | inference | 5 agents + summative (6 calls) | generate 128+16 tok | **one implementation** (old `method_had.py` removed); `HAD_AGENTS`; batched per agent |
| untuned_base | frozen | baseline | 3-shot, logit-scored | 1 forward pass | **Instruct base** (was non-Instruct) |
| instruct_fingpt | adapted | prompt-opt | gen LoRA r16 qkvo, 2 ep, lr 1e-4, bs 8 | generate <=5 tok | unchanged recipe |
| fingpt | adapted | pe-tuning | same as above **in 4-bit QLoRA** | generate <=5 tok | **was byte-identical to instruct_fingpt** |
| i_rag_rl | adapted | pe-tuning | gen LoRA, **trained with k=3 retrieved context** | generate <=5 tok | context now in training prompt (was inference-only) |
| finllama | adapted | pe-tuning | seq-cls head, LoRA r8 q/v, 5 ep, lr 2e-4, wd .01 | 1 forward pass | **Instruct base, bf16** (was non-Instruct 8-bit); 8-bit variant in 08_precision |
| luo_gong_sft | adapted | head-tuning | logit SFT, LoRA r16 x7 proj, 3 ep, lr 2e-4 | 1 forward pass (logit) | Instruct base; batched |
| luo_gong_classhead | adapted | head-tuning | seq-cls head, LoRA r16 x7 proj, 3 ep, lr 1e-4 | 1 forward pass | Instruct base |
| biofinbert | adapted | head-tuning | seq-cls head, LoRA r16 qkvo, 2 ep, max_len 128 | 1 forward pass | **no biomedical component** — do not claim one |
| finbert_lc | adapted | head-tuning | biofinbert + 2,000/label synthetic concatenations | 1 forward pass | unchanged |

"head-tuning" replaces the old "full fine-tuning" tier name: none of these rows update all weights.
True full fine-tuning is measured separately (`05_scale`: `*_fullft_{1b,3b}`, optional `_8b`).

Frozen methods decode greedily unless `FF_DECODING=sample`; every frozen number is therefore
deterministic and the frozen-tier ranking is not sampling noise.
