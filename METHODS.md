# Benchmarked methods: contract and recipes

Every method file (path in `experiments/methods.tsv`) exposes:

```
NAME, KLASS ("frozen" | "adapted"), TIER (survey tier), RECIPE (dict for adapted, None for frozen)
setup(); predict(text) -> label; predict_batch(texts, batch_size=None) -> [labels]
```
and reads its configuration from the environment (`eval/ffcommon.py`): `FF_BASE`, `FF_CKPT`, `FF_SEED`,
`FF_PRECISION`, `FF_DECODING`, `FF_TRAIN_POOL`, plus method knobs. Adapted methods are trained by
`eval/train_lora.py` from their `RECIPE`; training cost is written to `<ckpt>/training_meta.json`.

| method | klass | survey tier | recipe (paper-locked) | inference |
|---|---|---|---|---|
| clustering_icl | frozen | prompt-opt | K=6 class-stratified KMeans demos (mpnet) | generate <=5 tok, greedy |
| six_part_prompt | frozen | prompt-opt | FAP six-attribute zero-shot prompt (Xing) | generate <=256 tok |
| llama_rag | frozen | prompt-opt | cosine>=.5 label-free retrieval, <=5 passages | generate <=5 tok |
| palm_cot | frozen | inference | 6-shot CoT, 8 paths, T=.7, majority vote | generate 120 tok x paths |
| had | frozen | inference | 5 agents + summative (6 calls) | generate 128+16 tok |
| untuned_base | frozen | baseline | 3-shot, logit-scored | 1 forward pass |
| instruct_fingpt | adapted | prompt-opt | gen LoRA r16 qkvo, 2 ep, lr 1e-4, bs 8 | generate <=5 tok |
| fingpt | adapted | pe-tuning | same as above **in 4-bit QLoRA** | generate <=5 tok |
| i_rag_rl | adapted | pe-tuning | gen LoRA, **trained with k=3 retrieved context** | generate <=5 tok |
| finllama | adapted | pe-tuning | seq-cls head, LoRA r8 q/v, 5 ep, lr 2e-4, wd .01 | 1 forward pass |
| luo_gong_sft | adapted | head-tuning | logit SFT, LoRA r16 x7 proj, 3 ep, lr 2e-4 | 1 forward pass (logit) |
| luo_gong_classhead | adapted | head-tuning | seq-cls head, LoRA r16 x7 proj, 3 ep, lr 1e-4 | 1 forward pass |
| biofinbert | adapted | head-tuning | seq-cls head, LoRA r16 qkvo, 2 ep, max_len 128 | 1 forward pass |
| finbert_lc | adapted | head-tuning | biofinbert + 2,000/label synthetic concatenations | 1 forward pass |

"head-tuning": none of these rows update all weights.
True full fine-tuning is measured separately (`05_scale`: `*_fullft_{1b,3b}`, optional `_8b`).

Frozen methods decode greedily unless `FF_DECODING=sample`; every frozen number is therefore
deterministic and the frozen-tier ranking is not sampling noise.
