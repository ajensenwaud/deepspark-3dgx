#!/usr/bin/env python3
"""Short prompts at the vendor's sampling: do replies break down? (TensorFold #10967, a fault in the 1214 weights.)

- Each prompt runs with seeds 1..N. Without a seed the server repeats one reply, which hides the fault.
- A reply is flagged for a stray script, a tag, a symbol or line break inside a sentence, or a doubled "can I".
- Flags miss things: read the printed replies too. The flagger is first run on known bad and good replies.

  short_replies.py --out results/r/short-replies.json [--seeds 12] [--show 2]
"""
import argparse
import concurrent.futures as cf
import json
import re
import sys
import urllib.request

PROMPTS = ["Hi", "hi", "Hello", "Hey there!", "Thanks!", "Good morning", "How are you?", "What can you do?",
           "Tell me a joke.", "Who are you?", "What is 2+2?", "Name a colour.", "Help"]
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\u0400-\u04ff\u0600-\u06ff]")
TAG = re.compile(r"</?[A-Za-z_][\w:]*>|<\{|<[|\uff5c]|package com\.|^import \w+", re.M)
SYMBOL = re.compile(r"\b(can|to|I|the|you|is|a|help|How|be|do)(?:\n+\s*[a-z]|\s?[#$^~{}\[\]<>|\\=]|[A-Z0-9]\b(?! ?\w*['\u2019]))")
DOUBLED = re.compile(r"\b(\w+)\s+\1\b|\bcan\W+\S{0,12}\s*can I\b", re.I)
BAD = ["Hey! How can\u91d1 can I help you today?", "Hello! How can# can I help you today?",
       "Hi there! How can<real_type>Assistant</real_type> can I help you today?", "Hello! How can\n can I help you?",
       "Hi there! How canQ can I help you today?"]
GOOD = ["Hey! How can I help you today?", "2 + 2 equals 4.", "Hi there! How can I help you today? \U0001f60a",
        "I can:\n- Write code\n- Explain ideas", "**Blue** is a colour.",
        "I'm DeepSeek, an AI assistant created by DeepSeek (\u6df1\u5ea6\u6c42\u7d22).",
        "\u4f60\u597d\uff01\u6211\u662f DeepSeek\uff0c\u6709\u4ec0\u4e48\u6211\u53ef\u4ee5\u5e2e\u4f60\u7684\u5417\uff1f"]


NAME = "\u6df1\u5ea6\u6c42\u7d22"  # DeepSeek's own name, right in "Who are you?"


def flags(text):
    text = text.replace(NAME, "")
    if len(CJK.findall(text)) > len(re.findall(r"[A-Za-z]", text)):  # a whole reply in Chinese is not this fault
        text = CJK.sub("", text)
    return [n for n, r in (("script", CJK), ("tag", TAG), ("symbol", SYMBOL), ("doubled", DOUBLED)) if r.search(text)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8888")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--show", type=int, default=2, help="replies printed for each prompt")
    a = ap.parse_args()
    if not all(map(flags, BAD)) or any(map(flags, GOOD)):
        sys.exit("the flagger fails its own controls")
    url = a.base_url.rstrip("/")
    model = json.load(urllib.request.urlopen(url + "/v1/models"))["data"][0]["id"]

    def ask(job):
        prompt, seed, think = job
        body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 1500 if think else 120,
                "temperature": 1.0, "top_p": 1.0, "seed": seed, "chat_template_kwargs": {"enable_thinking": think}}
        req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as r:
            text = json.load(r)["choices"][0]["message"].get("content") or ""
        return {"prompt": prompt, "seed": seed, "thinking": think, "reply": text, "flags": flags(text)}

    jobs = [(p, s, False) for p in PROMPTS for s in range(1, a.seeds + 1)]
    jobs += [(p, s, True) for p in PROMPTS[:6] for s in range(1, 4)]
    with cf.ThreadPoolExecutor(4) as ex:
        rows = list(ex.map(ask, jobs))
    json.dump({"model": model, "rows": rows}, open(a.out, "w"), indent=1, ensure_ascii=False)
    for p in PROMPTS:
        mine = [r for r in rows if r["prompt"] == p and not r["thinking"]]
        print(f"{p!r}: {sum(bool(r['flags']) for r in mine)} of {len(mine)} flagged")
        for r in mine[:a.show]:
            print(f"    {r['seed']}: {r['reply'][:150]!r}")
    think = [r for r in rows if r["thinking"]]
    print(f"thinking on: {sum(bool(r['flags']) for r in think)} of {len(think)} flagged")
    bad = sum(bool(r["flags"]) for r in rows)
    print(f"SHORT_REPLIES: {'PASS' if not bad else 'FAIL'} ({bad} of {len(rows)} flagged; read the replies too)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
