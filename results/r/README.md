# Release run: pack R on three Sparks

Build: TensorFold 49ed677c + patches-zig/0001-0014 (tree ffa68111), image and serve settings in `serve-config.txt`.

| File | What | Verdict |
|---|---|---|
| `images.json` | PNG, JPEG, WebP picture; three text prompts against the text-only build's hashes | PASS |
| `parity.json` | Drafted == plain == four at once, greedy and T=1, 256 tokens | PASS 6/6 |
| `c*.json` | Decode grid: 1 and 4 streams, greedy and T=1, drafted and plain, 512 tokens, short prompts | numbers |
| `needle-1m.json` | Three codes planted at 10/50/90 % of a 497K and a 995K prompt | PASS 6/6 |
| `../evals/r-*.score.json` | GSM8K and MMLU-Pro, 500 each, greedy, thinking off, 4 streams | numbers |

Caveats:
- Task evals ran on the build before the vision patches (tree 6aee0e66). Text replies on this build are byte-identical
  to that build's on the parity prompts (`images.json`), so the scores stand.
- MMLU-Pro: 18 replies unparsed, 30 cut at 1,536 tokens; both count as wrong.
- The image check is one drawn picture in three formats, not an image benchmark.
