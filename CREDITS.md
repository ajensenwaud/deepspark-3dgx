# Credits

This recipe stands on other people's work. Thank you to:

- **DeepSeek** for [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MIT), the
  model this recipe serves, with its Engram tables, vision tower and DSpark drafter.
- **TensorFold** ([ashhart/TensorFold](https://github.com/ashhart/TensorFold), Apache-2.0) by Ash Hart. The engine,
  its DeepSeek-V4.1 family, server, kernels and build are TensorFold's, and so is TFQ, the format and converter that
  made the pack's experts. This recipe pins main at `49ed677c` and adds `patches-zig/`, which stay under Apache-2.0.
  Patch 0015, the fix for garbled short replies, is TensorFold's own (#11122), after marksunner's report (#10967).
- **Christopher Maher** ([Defilan](https://github.com/Defilan)) for serving this family on three tensor-parallel ranks
  (TensorFold #5540, carried as patch 0001).
- **Mia's AI Lab** ([MiaAI-Lab](https://github.com/MiaAI-Lab)) for the float Engram projection (patch 0002), the
  GLM-5.3 TensorFold image used as the CUDA base of `docker/Dockerfile.base`, and image input: the CUDA vision patches
  (`patches-zig/0008` on) and the vision sidecar in `tools/vision/`, carried from
  [DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks)
  (Apache-2.0; its `LICENSE` and `NOTICE` are kept in `tools/vision/`). Changes: rebased onto TensorFold `49ed677c`,
  made to serve three ranks, video left out. The sidecar comes from Andy Shu's
  [dsgx10](https://github.com/blaesus/dsgx10) and Pico's [pico-dgx-ds4](https://github.com/Picom-code/pico-dgx-ds4)
  (MIT), with fixes by NiloLemos, matrixfede, jds1-ai, Suoriks and luciusbono as Mia's credits list them.
  DeepSeek's reference vision modules in `tools/vision/inference/` are MIT.
- **jayleaton** ([deepseek-v41-tensorfold-spark](https://github.com/jayleaton/deepseek-v41-tensorfold-spark)) for the
  RoPE and Triton AOT asset generators the image runs at pinned commits.
- **xgrammar** ([mlc-ai/xgrammar](https://github.com/mlc-ai/xgrammar), Apache-2.0): structured output and tool calls.
- **Zig** ([ziglang.org](https://ziglang.org), MIT): the compiler TensorFold's engine is built with.
- **libjpeg-turbo** ([libjpeg-turbo.org](https://libjpeg-turbo.org), IJG/BSD-style) and **libwebp**
  ([chromium.googlesource.com/webm/libwebp](https://chromium.googlesource.com/webm/libwebp), BSD-3-Clause): built into
  the base image so the server decodes JPEG and WebP pictures.
- Evaluation data: [GSM8K](https://huggingface.co/datasets/openai/gsm8k) (MIT) and
  [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) (MIT), at the revisions in `results/evals/SOURCES.txt`.

Any errors in this recipe are mine, not theirs.
