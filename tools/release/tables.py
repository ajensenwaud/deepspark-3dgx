#!/usr/bin/env python3
"""README and model card tables from the release run's JSON, so no number is typed by hand (stdlib only).

Fills the text between <!-- speed --> and <!-- /speed --> (and quality) in each file given; run it again after a rerun.

  tables.py results/r results/evals r README.md hf/MODEL_CARD.md
"""
import json
import re
import sys
from pathlib import Path


def tps(d, cell, key="decode_tps_median"):
    return json.loads((d / f"{cell}.json").read_text())["summary"][key]


def speed(run):
    out = ["One conversation, short prompts, 512-token replies, thinking off:", "",
           "| Sampling | With the drafter | Plain |", "|---|---|---|"]
    for t, name in (("t0", "Greedy"), ("t1", "Temperature 1.0")):
        out.append(f"| {name} | {tps(run, f'c1-drafted-{t}'):.1f} tok/s | {tps(run, f'c1-plain-{t}'):.1f} tok/s |")
    wl = json.loads((run / "c1-drafted-t0.json").read_text())["summary"]["by_workload"]
    out += ["", "With the drafter, greedy, by kind of prompt:", "",
            "| " + " | ".join(k.capitalize() for k in wl) + " |", "|" + "---|" * len(wl),
            "| " + " | ".join(f"{v:.1f} tok/s" for v in wl.values()) + " |"]
    out += ["", "Four conversations at once, short prompts, 512-token replies, drafter on:", "",
            "| Sampling | Each stream | In total |", "|---|---|---|"]
    for t, name in (("t0", "Greedy"), ("t1", "Temperature 1.0")):
        c = f"c4-drafted-{t}"
        out.append(f"| {name} | {tps(run, c):.1f} tok/s | {tps(run, c, 'aggregate_tps_median'):.1f} tok/s |")
    n = json.loads((run / "needle-1m.json").read_text())
    out += ["", "Three facts planted in one long prompt (1M window), asked for at the end:", "",
            "| Prompt | Found | Reading the prompt, cold |", "|---|---|---|"]
    for r in n["rows"]:
        out.append(f"| {r['prompt_tokens']:,} tokens | {r['found']} of {r['total']} | {r['prefill_tps']:,.0f} tok/s "
                   f"({r['ttft_s'] / 60:.1f} min) |")
    return "\n".join(out)


def quality(evals, tag):
    out = ["Settings: three Sparks, thinking off, greedy, four streams, 500 questions each.", "",
           "| Task | Score |", "|---|---|"]
    for task, name in (("gsm8k", "GSM8K"), ("mmlu_pro", "MMLU-Pro")):
        s = json.loads((evals / f"{tag}-{task}.score.json").read_text())
        out.append(f"| {name} | {100 * s['acc']:.1f} % (±{100 * s['ci95']:.1f}) |")
    return "\n".join(out)


def fill(path, name, body):
    t = path.read_text()
    new, n = re.subn(rf"<!-- {name} -->.*?<!-- /{name} -->", f"<!-- {name} -->\n{body}\n<!-- /{name} -->", t, flags=re.S)
    if n != 1:
        sys.exit(f"{path}: expected one <!-- {name} --> block, found {n}")
    path.write_text(new)


def main():
    run, evals, tag = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    s, q = speed(run), quality(evals, tag)
    for f in map(Path, sys.argv[4:]):
        fill(f, "speed", s)
        fill(f, "quality", q)
        print(f"filled {f}")
    if len(sys.argv) == 4:
        print(q + "\n\n" + s)


if __name__ == "__main__":
    main()
