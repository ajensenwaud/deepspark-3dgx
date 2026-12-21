---
license: mit
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1214
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: tensorfold
tags:
- tfq
- moe
- tensorfold
- dgx-spark
- gb10
---

# DeepSeek-V4.1-Flash-1214, TFQ6 experts at 2.5 bits

[deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (mixture of
experts, 384 experts with six active a token) with its routed experts in TFQ6 for TensorFold, made to run on three
NVIDIA DGX Sparks (GB10) with tensor parallelism at a 1M-token window, with its own DSpark drafter. The project that
serves it: [ajensenwaud/deepspark-3dgx](https://github.com/ajensenwaud/deepspark-3dgx).

| | |
|---|---|
| Weights | 190 GB in 50 files; about 60 GiB on each of three Sparks |
| Routed experts | 2.5 bits, TFQ6 with int8 activations, one file a layer (`moe_L00`-`moe_L39.tffp6`) |
| Attention, shared experts, other dense layers | FP8 as released, copied byte for byte from `8108c1f4` |
| Kept as released | BF16 head and vision tower, the DSpark drafter (MXFP4 experts, FP8 dense) |
| Engram tables | Not in this pack: read from the release's own shards, packed per Spark by the recipe |
| Vision | Served: the BF16 tower and aligner run beside the engine (the recipe's `tools/vision/`) |

## Quality

<!-- quality -->
Settings: three Sparks, thinking off, greedy, four streams, 500 questions each.

| Task | Score |
|---|---|
| GSM8K | 96.6 % (±1.6) |
| MMLU-Pro | 79.8 % (±3.5) |
<!-- /quality -->

## Speed (three DGX Sparks)

<!-- speed -->
One conversation, short prompts, 512-token replies, thinking off:

| Sampling | With the drafter | Plain |
|---|---|---|
| Greedy | 42.4 tok/s | 28.0 tok/s |
| Temperature 1.0 | 28.6 tok/s | 23.2 tok/s |

With the drafter, greedy, by kind of prompt:

| Chat | Code | Agent | Report |
|---|---|---|---|
| 34.3 tok/s | 51.8 tok/s | 43.7 tok/s | 41.5 tok/s |

Four conversations at once, short prompts, 512-token replies, drafter on:

| Sampling | Each stream | In total |
|---|---|---|
| Greedy | 19.4 tok/s | 65.5 tok/s |
| Temperature 1.0 | 12.2 tok/s | 41.5 tok/s |

Three facts planted in one long prompt (1M window), asked for at the end:

| Prompt | Found | Reading the prompt, cold |
|---|---|---|
| 496,907 tokens | 3 of 3 | 1,691 tok/s (4.9 min) |
| 995,465 tokens | 3 of 3 | 1,293 tok/s (12.8 min) |
<!-- /speed -->

Performance varies for cold long prompts.

## Use

With [DeepSpark](https://github.com/ajensenwaud/deepspark-3dgx): `scripts/fetch_pack.sh`, `scripts/prepare.sh`, then
`./start.sh`. The pack needs TensorFold main at `49ed677c` plus the recipe's `patches-zig/` (TFQ experts at three
ranks); released TensorFold loads TFQ experts on one GPU only.

## Acknowledgements

DeepSeek for the model and its DSpark drafter; Ash Hart for TensorFold and TFQ, which made the experts; Christopher
Maher for three-rank serving; Mia's AI Lab for the float Engram projection, the CUDA base image and image input.
Evaluation data: GSM8K (MIT), MMLU-Pro (MIT).

## Licence

MIT, as the source model.
