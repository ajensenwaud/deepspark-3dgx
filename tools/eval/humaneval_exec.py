#!/usr/bin/env python3
"""Run the HumanEval replies eval_tasks.py collected against each problem's tests, one subprocess per item.

Model-written code: run it only in a throwaway container without network, as a normal user, with the replies
mounted read-only, e.g.

  docker run --rm --network none --user $(id -u):$(id -g) --memory 4g --pids-limit 256 \
    -v $EVALS:/evals:ro -v $OUT:/out -v $REPO/tools/eval:/tools:ro python:3.12-slim \
    python /tools/humaneval_exec.py /evals /out --tag c2b

Writes /out/<tag>-humaneval.exec.jsonl (id, passed, why) and /out/<tag>-humaneval.score.json.
"""
import argparse, json, math, os, subprocess, sys, tempfile
from pathlib import Path


def program(item, code):
    # a reply that only gives the body or drops the imports still gets the prompt's signature and imports
    head = item["prompt"] if f"def {item['entry_point']}" not in code else ""
    imports = "\n".join(l for l in item["prompt"].splitlines() if l.startswith(("import ", "from ")))
    return f"{imports}\n{head}{code}\n\n{item['test']}\n\ncheck({item['entry_point']})\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("evals"); p.add_argument("out"); p.add_argument("--tag", required=True)
    p.add_argument("--timeout", type=float, default=15)
    a = p.parse_args()
    items = {it["id"]: it for it in json.loads((Path(a.evals) / "items-humaneval.json").read_text())}
    replies = {}
    for line in (Path(a.evals) / f"{a.tag}-humaneval.jsonl").read_text().splitlines():
        r = json.loads(line)
        if "error" not in r:
            replies[r["id"]] = r
    rows = []
    for i, it in sorted(items.items()):
        r = replies.get(i)
        if r is None or r["got"] is None:
            rows.append({"id": i, "passed": False, "why": "no reply" if r is None else "no code block"})
            continue
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "t.py")
            open(f, "w").write(program(it, r["got"]))
            try:
                run = subprocess.run([sys.executable, f], cwd=d, capture_output=True, text=True, timeout=a.timeout)
                ok, why = run.returncode == 0, (run.stderr.strip().splitlines() or [""])[-1][:200]
            except subprocess.TimeoutExpired:
                ok, why = False, "timeout"
        rows.append({"id": i, "passed": ok, "why": "" if ok else why})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.tag}-humaneval.exec.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    n, c = len(rows), sum(r["passed"] for r in rows)
    acc = c / n
    score = {"tag": a.tag, "task": "humaneval", "n": n, "correct": c, "acc": round(acc, 4),
             "ci95": round(1.96 * math.sqrt(acc * (1 - acc) / n), 4),
             "no_code": sum(r["why"] == "no code block" for r in rows),
             "truncated": sum(r.get("finish") == "length" for r in replies.values()),
             "settings": {"thinking": "off", "temperature": 0, "max_tokens": 1024, "timeout_s": a.timeout}}
    (out / f"{a.tag}-humaneval.score.json").write_text(json.dumps(score, indent=1))
    print(json.dumps(score))


if __name__ == "__main__":
    main()
