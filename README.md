# DeepSpark: DeepSeek-V4.1-Flash-1214 on 3x DGX Spark (GB10) with TensorFold

DeepSeek's V4.1-Flash-1214 (mixture of experts, 384 experts with six active a token, plus Engram n-gram tables) served
across three DGX Sparks with tensor parallelism, from a TFQ6 quant, on TensorFold, using DSpark as the drafter.

Default settings: experts at 2.5 bpw, 1M context window, drafter on, images on.

## Running it

What you need:
- Three GB10 DGX Sparks, each joined to the other two by a CX7 cable (a ring, no switch)
- Docker with the NVIDIA runtime on all three
- SSH from the head to the other two
- About 300 GB free disk on each Spark, and about 630 GB on the one that packs the Engram tables (`ENGRAM_RANK`);
  
Ports: 8888 (API, on the head), 29630 (between the Sparks).

Set `RANK_HOSTS`, `ENGRAM_RANK` and `BOOT_IF` in `scripts/local.sh` (copy `scripts/local.sh.example`).

Commands, run on the head:
```bash
scripts/fetch_pack.sh     # the pack from Hugging Face (pinned, 190 GB) on every Spark, verified; Engram source tables
scripts/prepare.sh        # the image (TensorFold 49ed677c + patches-zig/), assets and Engram rows on every Spark
./start.sh                # OpenAI API on :8888, model id DeepSeek-V4.1-Flash-1214
./stop.sh
```

Link to the weights: [ajensenwaud/DeepSeek-V4.1-Flash-1214-TFQ6](https://huggingface.co/ajensenwaud/DeepSeek-V4.1-Flash-1214-TFQ6).

Settings in `scripts/config.sh` (override in `scripts/local.sh`): `CONTEXT` (1,048,576), `PARALLEL` (4 conversations
sharing the window), `DRAFTS=1|0`, `THINKING=1|0`, `IMAGES=1|0`, `SESSION_SLOTS=1|0` (the prompt cache),
`NON_BOS_GUARD=1|0` (the fix for garbled replies to very short prompts, a fault in the 1214 weights). The API listens on the head only; set `HOST` and `API_KEY_FILE` to
serve your network.

## Model

| | |
|---|---|
| Size | 190 GB, ~60 GiB of weights on each Spark |
| Routed experts | 2.5 bits (TensorFold-native TFQ6), each expert split three ways by width |
| Attention, shared experts, other dense layers | FP8 as released by DeepSeek |
| Head, vision tower | BF16 as released; images run through a small vision process beside the head's engine |
| Engram tables | FP8 as released, read by row from each Spark's SSD (63 GiB per Spark) |
| Drafter | DeepSeek's DSpark blocks, as released |

## Quality

<!-- quality -->
Settings: three Sparks, thinking off, greedy, four streams, 500 questions each.

| Task | Score |
|---|---|
| GSM8K | 96.6 % (±1.6) |
| MMLU-Pro | 79.8 % (±3.5) |
<!-- /quality -->

## Speed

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

Quality and speed were measured before the short-prompt fix was added.
Follow-up turns read only what is new: a 232K-token conversation takes 117 s to read once, then about 1 s a turn.
Performance varies for cold long prompts.

## Credits and licence

Thanks to DeepSeek for V4.1-Flash-1214 and its DSpark drafter; Ash Hart ([@ashxhart](https://x.com/ashxhart)) for
[TensorFold](https://github.com/ashhart/TensorFold) and TFQ; Christopher Maher ([Defilan](https://github.com/Defilan))
for three-rank serving (patch 0001, TensorFold #5540); Mia AI Lab for the float Engram projection (patch 0002), the
TensorFold CUDA base image, and image input (CUDA vision patches and vision sidecar, Apache-2.0); jayleaton for the
DeepSeek-V4.1 asset generators. Evaluation data: GSM8K (MIT), MMLU-Pro (MIT). Full list in `CREDITS.md`.

Recipe code: BSD 3-Clause. `patches-zig/` keep TensorFold's Apache-2.0; `tools/vision/` keeps Mia AI Lab's Apache-2.0.
The model is MIT.
