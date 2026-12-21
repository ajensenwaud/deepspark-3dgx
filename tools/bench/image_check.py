#!/usr/bin/env python3
"""Images on a live serve: a drawn picture as PNG, JPEG and WebP, and text replies unchanged with images on.

- Picture: a red circle on the left, a blue square on the right. Pass: every format's reply names both colours.
- Text: the parity prompts at greedy, plain; pass when each reply's sha256 equals --text-ref's (a parity.json from a
  serve with images off).

  image_check.py --base-url http://127.0.0.1:8888 --text-ref results/r/parity.json --out results/r/images.json
"""
import argparse
import base64
import hashlib
import io
import json
import sys
import urllib.request

from PIL import Image, ImageDraw

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from parity import PROMPTS  # noqa: E402


def picture(fmt):
    im = Image.new("RGB", (512, 256), "white")
    d = ImageDraw.Draw(im)
    d.ellipse((40, 40, 216, 216), fill=(220, 20, 20))
    d.rectangle((296, 40, 472, 216), fill=(20, 40, 220))
    b = io.BytesIO()
    im.save(b, fmt)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(b.getvalue()).decode()


def chat(url, model, content, tokens):
    body = {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": tokens,
            "temperature": 0, "draft": False, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)["choices"][0]["message"].get("content") or ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8888")
    ap.add_argument("--text-ref", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    url = a.base_url.rstrip("/")
    model = json.load(urllib.request.urlopen(url + "/v1/models"))["data"][0]["id"]
    rows, ok = [], True
    q = "What colour is the circle, and what colour is the square? Answer in one short sentence."
    for fmt in ("PNG", "JPEG", "WEBP"):
        text = chat(url, model, [{"type": "image_url", "image_url": {"url": picture(fmt)}},
                                 {"type": "text", "text": q}], 64)
        good = "red" in text.lower() and "blue" in text.lower()
        ok &= good
        rows.append({"check": f"image {fmt}", "reply": text, "pass": good})
        print(f"image {fmt}: {'ok' if good else 'FAIL'}: {text!r}", flush=True)
    ref = {(r["prompt"], r["temperature"]): r["plain"]["sha"] for r in json.load(open(a.text_ref))["rows"]}
    for name, p in PROMPTS.items():
        body = {"model": model, "messages": [{"role": "user", "content": p}], "max_tokens": 256, "ignore_eos": True,
                "temperature": 0.0, "top_p": 1.0, "seed": 7, "draft": False,
                "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=1800) as r:
            text = json.load(r)["choices"][0]["message"].get("content") or ""
        sha = hashlib.sha256(text.encode()).hexdigest()[:16]
        good = sha == ref[(name, 0.0)]
        ok &= good
        rows.append({"check": f"text {name}", "sha": sha, "ref": ref[(name, 0.0)], "pass": good})
        print(f"text {name}: {sha} vs {ref[(name, 0.0)]} {'ok' if good else 'DIFFERS'}", flush=True)
    json.dump({"model": model, "rows": rows}, open(a.out, "w"), indent=1)
    print(f"IMAGES: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
