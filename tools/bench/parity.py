#!/usr/bin/env python3
"""Exactness on a live serve: drafted == plain and concurrent == solo, reply for reply (stdlib only).

Greedy and keyed sampling (T=1.0, fixed seed), 256 tokens each, ignore_eos. Every reply is compared by sha256 of
its text. Prints PARITY: PASS or FAIL and writes every hash to --out.

  parity.py --base-url http://127.0.0.1:8888 --out results/tfq/parity.json
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import sys
import urllib.request

PROMPTS = {
    "code": "Write a Python function that merges overlapping intervals, with a docstring and three doctests.",
    "prose": "Explain to a new engineer why a write-ahead log makes a database crash-safe. Use plain words.",
    "agent": "You are a coding agent. List, step by step, the shell commands you would run to find why a "
             "Python test suite became slow after a dependency upgrade, and why each one.",
}


def ask(url, model, prompt, temperature, draft):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 256,
            "ignore_eos": True, "temperature": temperature, "top_p": 1.0, "seed": 7, "draft": draft,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        j = json.load(r)
    text = j["choices"][0]["message"].get("content") or ""
    return {"sha": hashlib.sha256(text.encode()).hexdigest()[:16], "tokens": j["usage"]["completion_tokens"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8888")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    url = a.base_url.rstrip("/")
    model = json.load(urllib.request.urlopen(url + "/v1/models"))["data"][0]["id"]
    rows, fails = [], 0
    for temp in (0.0, 1.0):
        for name, p in PROMPTS.items():
            plain = ask(url, model, p, temp, False)
            drafted = ask(url, model, p, temp, True)
            with cf.ThreadPoolExecutor(4) as ex:  # the same request four at once, drafted
                together = list(ex.map(lambda _: ask(url, model, p, temp, True), range(4)))
            ok = drafted["sha"] == plain["sha"] and all(t["sha"] == plain["sha"] for t in together)
            fails += not ok
            rows.append({"prompt": name, "temperature": temp, "plain": plain, "drafted": drafted,
                         "concurrent": together, "equal": ok})
            print(f"T={temp} {name:5s} plain {plain['sha']} drafted {drafted['sha']} "
                  f"concurrent {' '.join(t['sha'] for t in together)} {'ok' if ok else 'DIFFERS'}", flush=True)
    json.dump({"model": model, "rows": rows}, open(a.out, "w"), indent=1)
    print(f"PARITY: {'PASS' if not fails else 'FAIL'} ({len(rows) - fails}/{len(rows)} equal)")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
