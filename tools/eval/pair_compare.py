#!/usr/bin/env python3
"""Paired comparison of two packs (stdlib only).

  pair_compare.py tasks <dir> <task> <tagA> <tagB>   # eval_tasks.py replies on identical items: McNemar
  pair_compare.py ppl <a.json> <b.json>              # per-row NLLs from a perplexity run: rows better, mean delta

tasks: re-parses every saved reply with eval_tasks.parse (so a parser fix rescoring both arms is automatic), keeps
the ids both arms answered, and reports accuracy on those, the discordant counts (only A right / only B right) and a
two-sided McNemar normal approximation p. ppl: rows where B's NLL is lower, mean NLL delta (A - B, positive = B
better) with its standard error, and both perplexities.
"""

import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def load_tasks(path: Path, task: str) -> dict:
    from eval_tasks import correct, parse

    if task == "humaneval":                                # decided by humaneval_exec.py, beside the replies
        path = path.with_name(path.name.replace(".jsonl", ".exec.jsonl"))
        return {r["id"]: r["passed"] for r in map(json.loads, path.read_text().splitlines())}
    out = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if "error" in r:
            continue
        out[r["id"]] = correct(task, parse(task, r["text"]), r["gold"])
    return out


def tasks(d: str, task: str, a: str, b: str) -> None:
    ra = load_tasks(Path(d) / f"{a}-{task}.jsonl", task)
    rb = load_tasks(Path(d) / f"{b}-{task}.jsonl", task)
    ids = [i for i in ra if i in rb]
    if not ids:
        sys.exit("no items answered by both arms")
    only_a = sum(ra[i] and not rb[i] for i in ids)
    only_b = sum(rb[i] and not ra[i] for i in ids)
    z = (only_b - only_a) / math.sqrt(only_a + only_b) if only_a + only_b else 0.0
    p = math.erfc(abs(z) / math.sqrt(2))
    acc_a = sum(ra[i] for i in ids) / len(ids)
    acc_b = sum(rb[i] for i in ids) / len(ids)
    print(json.dumps({"task": task, "items": len(ids), a: round(acc_a, 4), b: round(acc_b, 4),
                      "delta_points": round(100 * (acc_b - acc_a), 2), f"only_{a}": only_a, f"only_{b}": only_b,
                      "mcnemar_z": round(z, 3), "p": round(p, 4)}))


def ppl(fa: str, fb: str) -> None:
    a, b = json.loads(Path(fa).read_text()), json.loads(Path(fb).read_text())
    na, nb = a["nll_rows"], b["nll_rows"]
    if len(na) != len(nb):
        sys.exit(f"row counts differ: {len(na)} vs {len(nb)}")
    d = [x - y for x, y in zip(na, nb)]
    se = statistics.stdev(d) / math.sqrt(len(d)) if len(d) > 1 else 0.0
    print(json.dumps({"rows": len(d), "b_better_rows": sum(x > 0 for x in d), "mean_nll_delta": round(statistics.mean(d), 5),
                      "se": round(se, 5), "ppl_a": round(math.exp(statistics.mean(na)), 4),
                      "ppl_b": round(math.exp(statistics.mean(nb)), 4)}))


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "tasks":
        tasks(*sys.argv[2:6])
    elif len(sys.argv) == 4 and sys.argv[1] == "ppl":
        ppl(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
