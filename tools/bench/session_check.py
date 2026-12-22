#!/usr/bin/env python3
"""Resumed turns equal fresh ones: the same multi-turn conversations on a serve without and with the prompt cache.

- Four conversations of three turns: two over a long document, one with thinking on, one with a picture.
- Each runs alone, then all four at once; greedy and T=1.0 with a fixed seed. Each turn carries the model's own reply.
- record: run on a serve with SESSION_SLOTS=0. check: run with it on; every reply must match the record, and turns
  2 and 3 must report cached tokens (the picture's conversation is only compared, not required to hit).

  session_check.py record --out results/r/sessions-ref.json
  session_check.py check --ref results/r/sessions-ref.json --out results/r/sessions.json
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import sys
import time
import urllib.request

from image_check import picture

ASK = ["In three sentences, what is the document about?", "Which unit has the highest reading, and what is it?",
       "Write a short Python function that would parse one line of it."]


def document(salt, lines):
    return "\n".join(f"unit {salt}-{i:04d} reading {(i * 7919 + salt * 104729) % 100003} status "
                     f"{'ok' if i % 7 else 'check'}" for i in range(lines))


def conversations(run):
    """Fresh text for every run, so no run can hit another's cache."""
    base = {"doc-a": (1, 400, False, None), "doc-b": (2, 900, False, None), "think": (3, 120, True, None),
            "image": (4, 60, False, "PNG")}
    return {n: (document(s + 10 * run, k), t, p) for n, (s, k, t, p) in base.items()}


def turn(url, model, msgs, think, temp):
    body = {"model": model, "messages": msgs, "max_tokens": 700 if think else 160, "temperature": temp, "top_p": 1.0,
            "seed": 7, "chat_template_kwargs": {"enable_thinking": think}}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        j = json.load(r)
    m, u = j["choices"][0]["message"], j["usage"]
    text = (m.get("reasoning_content") or "") + "\x00" + (m.get("content") or "")
    return m.get("content") or "", {"sha": hashlib.sha256(text.encode()).hexdigest()[:16],
                                    "prompt": u["prompt_tokens"], "tokens": u["completion_tokens"],
                                    "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                                    "wall_s": round(time.time() - t, 2)}


def converse(url, model, conv, temp):
    doc, think, pic = conv
    first = f"{doc}\n\n{ASK[0]}"
    if pic:
        first = [{"type": "text", "text": first}, {"type": "image_url", "image_url": {"url": picture(pic)}},
                 {"type": "text", "text": "Also name the colours in the picture."}]
    msgs, out = [{"role": "system", "content": "You are a careful assistant."}], []
    for i, q in enumerate(ASK):
        msgs.append({"role": "user", "content": first if i == 0 else q})
        text, row = turn(url, model, msgs, think, temp)
        msgs.append({"role": "assistant", "content": text})
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["record", "check"])
    ap.add_argument("--base-url", default="http://127.0.0.1:8888")
    ap.add_argument("--ref")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    url = a.base_url.rstrip("/")
    model = json.load(urllib.request.urlopen(url + "/v1/models"))["data"][0]["id"]
    res, run = {}, 0
    for temp in (0.0, 1.0):
        for how in ("alone", "together"):
            run += 1
            convs = conversations(run)
            with cf.ThreadPoolExecutor(1 if how == "alone" else 4) as ex:
                rows = list(ex.map(lambda c: converse(url, model, c, temp), convs.values()))
            for name, r in zip(convs, rows):
                res[f"T={temp} {how} {name}"] = r
    json.dump({"model": model, "rows": res}, open(a.out, "w"), indent=1)
    if a.mode == "record":
        hits = sum(t["cached"] > 0 for r in res.values() for t in r)
        print(f"RECORDED {len(res)} conversations, {hits} turns with cached tokens (expect 0)")
        sys.exit(1 if hits else 0)
    ref, bad = json.load(open(a.ref))["rows"], 0
    for k, r in res.items():
        same = [t["sha"] == f["sha"] and t["prompt"] == f["prompt"] for t, f in zip(r, ref[k])]
        hit = all(t["cached"] > 0 for t in r[1:]) or k.endswith("image")
        ok = all(same) and hit
        bad += not ok
        print(f"{k:24s} same {''.join('y' if s else 'N' for s in same)} cached "
              f"{'/'.join(str(t['cached']) for t in r)} of {'/'.join(str(t['prompt']) for t in r)} "
              f"{'ok' if ok else 'FAIL'}", flush=True)
    print(f"SESSIONS: {'PASS' if not bad else 'FAIL'} ({len(res) - bad}/{len(res)})")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
