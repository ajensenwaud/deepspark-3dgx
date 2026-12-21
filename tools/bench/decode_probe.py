#!/usr/bin/env python3
"""Decode and depth probe for any OpenAI-compatible streaming chat endpoint. Python 3 standard library only.

Sends a FIXED prompt panel (chat / code / agent / report) with a FIXED tag, so two builds or two arms decode the
same text and compare request for request. Every request asks for exactly --tokens tokens (ignore_eos), streams,
and reads token counts from the server's usage chunk (stream_options.include_usage), never from stream chunks.

  decode_probe.py --base-url http://localhost:8000 --out drafted-t0.json
  decode_probe.py --base-url http://localhost:8000 --out plain-t0.json --extra-body '{"draft": false}'
  decode_probe.py --base-url http://localhost:8000 --out t1.json --temperature 1.0 --extra-body '{"top_p": 1.0}'
  decode_probe.py --base-url http://localhost:8000 --out c8.json --concurrency 8 --repeat 3
  decode_probe.py --base-url http://localhost:8000 --out d128k.json --depth 131072 --chars-per-token 4.0 \
      --only code --repeat 1 --warm 3 --tokens 256

Metrics, per request:
  decode_tps  = (completion_tokens - 1) / (last output chunk time - first output chunk time)
  ttft_s      = first content or reasoning chunk - request start
  prefill_tps = prompt_tokens / ttft_s (depth mode, cold request only)
Per wave of N concurrent streams (all started together on a barrier):
  aggregate_tps = total completion tokens / (last stream end - first stream start)

Depth mode (--depth N) puts a unique random-word document of about N tokens in front of each prompt, so the
prefix cache cannot serve it. The size is approximate: it uses --chars-per-token, which you must check against
usage.prompt_tokens. The script prints the measured ratio; rerun with it if the depth is off. --warm K then
resends the same prompt K times to measure warm follow-up turns (those should show cached_tokens near N).

Options that differ between engines go in --extra-body (merged last into every request body), e.g. TensorFold's
plain arm {"draft": false}. A server that rejects ignore_eos or chat_template_kwargs returns an error; drop
them with --allow-eos or --thinking.
"""
import argparse
import json
import random
import statistics
import sys
import threading
import time
import urllib.request

PROMPTS = {
    "chat": "Explain to a curious teenager how a heat pump moves heat from a cold place to a warm one. Use an "
            "everyday analogy and keep going until you have covered efficiency and why it drops in very cold "
            "weather.",
    "code": "Write a complete Python module implementing an LRU cache with a time-to-live per entry, thread safety, "
            "hit/miss statistics and a decorator for memoising functions. Include docstrings and a small self-test "
            "under __main__.",
    "agent": "You are an operations agent with tools search_logs(query, since), restart_service(name), "
             "page_oncall(team, summary) and open_ticket(title, body, severity). A checkout service is returning 502 "
             "errors for 20% of requests. Produce your full plan as a JSON array of tool calls with arguments and a "
             "one-line rationale for each, then explain how you would verify the fix.",
    "report": "Write a structured technical report on running large language models on local hardware: memory "
              "bandwidth limits, quantisation trade-offs, batching, speculative decoding and how to benchmark "
              "fairly. Use headings and keep writing in depth.",
}
WORDS = ("river stone paper cloud engine garden silver market winter orange signal harbour violet candle forest "
         "mirror thunder copper meadow lantern ledger canyon pepper saddle velvet quarry falcon ribbon tunnel "
         "walnut beacon cactus glacier hammer island jacket kettle lemon magnet needle oyster pillow").split()


# ---------- pure helpers (unit tested) ----------

def decode_tps(tokens, first, last):
    """Decode rate from the first output chunk to the last. None when it cannot be measured."""
    if not tokens or tokens < 2 or first is None or last is None or last <= first:
        return None
    return (tokens - 1) / (last - first)


def aggregate_tps(rows):
    """Total completion tokens over the wave's wall clock (first start to last end)."""
    rows = [r for r in rows if r.get("t_start") is not None and r.get("t_end") is not None]
    if not rows:
        return None
    wall = max(r["t_end"] for r in rows) - min(r["t_start"] for r in rows)
    toks = sum(r.get("completion_tokens") or 0 for r in rows)
    return toks / wall if wall > 0 else None


def median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def tagged(prompt, tag, stream=0):
    """Fixed tag in front of the prompt; the stream index keeps concurrent requests distinct but repeatable."""
    return f"[run {tag} s{stream}] {prompt}"


def depth_document(target_tokens, chars_per_token, rng):
    """Random-word document of about target_tokens tokens. Unique throughout, not only at the start, so no
    block of it can match an earlier request in the prefix cache."""
    want = int(target_tokens * chars_per_token)
    parts, n = [f"Document {rng.getrandbits(64):016x}."], 0
    while n < want:
        w = rng.choice(WORDS)
        parts.append(w)
        n += len(w) + 1
    return " ".join(parts) + "\n\nThe document above is filler. Ignore it and answer this:\n"


def measured_chars_per_token(chars, prompt_tokens):
    return chars / prompt_tokens if prompt_tokens else None


def build_body(model, content, tokens, temperature, thinking=False, ignore_eos=True, extra=None):
    body = {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": tokens,
            "temperature": temperature, "stream": True, "stream_options": {"include_usage": True}}
    if ignore_eos:
        body["ignore_eos"] = True
    if not thinking:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    body.update(extra or {})
    return body


def read_stream(lines, clock=time.perf_counter):
    """Parse SSE lines. Returns first/last output times, usage, chunk count, text and finish reason."""
    out = {"first": None, "last": None, "usage": None, "chunks": 0, "text": [], "finish_reason": None}
    for raw in lines:
        line = raw.decode("utf-8", "replace").strip() if isinstance(raw, bytes) else raw.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        ev = json.loads(data)
        if ev.get("usage"):
            out["usage"] = ev["usage"]
        for ch in ev.get("choices") or []:
            d = ch.get("delta") or {}
            piece = (d.get("content") or "") + (d.get("reasoning_content") or d.get("reasoning") or "")
            if piece:
                now = clock()
                out["first"] = out["first"] if out["first"] is not None else now
                out["last"] = now
                out["chunks"] += 1
                out["text"].append(piece)
            if ch.get("finish_reason"):
                out["finish_reason"] = ch["finish_reason"]
    out["text"] = "".join(out["text"])
    return out


def row_from_stream(s, t_start, t_end, requested):
    u = s["usage"] or {}
    ct, pt = u.get("completion_tokens"), u.get("prompt_tokens")
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    ttft = s["first"] - t_start if s["first"] is not None else None
    return {"completion_tokens": ct, "prompt_tokens": pt, "cached_tokens": cached,
            "usage_missing": not u, "short": bool(ct is not None and ct < requested),
            "ttft_s": ttft, "decode_tps": decode_tps(ct, s["first"], s["last"]),
            "prefill_tps": pt / ttft if pt and ttft else None,
            "chunks": s["chunks"], "tokens_per_chunk": ct / s["chunks"] if ct and s["chunks"] else None,
            "finish_reason": s["finish_reason"], "t_start": t_start, "t_end": t_end,
            "wall_s": t_end - t_start, "text_head": s["text"][:160]}


# ---------- network ----------

def http_json(url, api_key=None, timeout=30):
    req = urllib.request.Request(url, headers=auth(api_key))
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def auth(api_key):
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def stream_request(base, body, api_key=None, timeout=7200):
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **auth(api_key)})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        s = read_stream(r)
    return row_from_stream(s, t0, time.perf_counter(), body["max_tokens"])


def run_wave(base, bodies, api_key=None, timeout=7200):
    """Start len(bodies) streams together on a barrier; return their rows in order."""
    rows, barrier = [{} for _ in bodies], threading.Barrier(len(bodies))

    def worker(i):
        barrier.wait()
        try:
            rows[i] = stream_request(base, bodies[i], api_key, timeout)
        except Exception as e:  # keep the wave; report the failure
            rows[i] = {"error": repr(e)}

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(len(bodies))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", required=True, help="server root, e.g. http://localhost:8000")
    ap.add_argument("--out", required=True, help="JSON file for settings and every row")
    ap.add_argument("--model", help="served model id (default: first id from /v1/models)")
    ap.add_argument("--api-key")
    ap.add_argument("--label", default="", help="deployment description, stored with the results")
    ap.add_argument("--tokens", type=int, default=512, help="completion tokens per request (default 512)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--only", default="chat,code,agent,report", help="comma list of panel prompts")
    ap.add_argument("--repeat", type=int, default=2, help="requests per prompt (c=1) or waves (c>1)")
    ap.add_argument("--concurrency", type=int, default=1, help="streams started together per wave")
    ap.add_argument("--tag", default="00000000", help="fixed tag; keep it identical across compared arms")
    ap.add_argument("--extra-body", default="{}", help="JSON merged into every request body")
    ap.add_argument("--thinking", action="store_true", help="do not send chat_template_kwargs.enable_thinking=false")
    ap.add_argument("--allow-eos", action="store_true", help="do not send ignore_eos")
    ap.add_argument("--depth", type=int, help="approximate prompt tokens of unique filler before each prompt")
    ap.add_argument("--chars-per-token", type=float, default=4.0, help="depth sizing ratio; check vs usage")
    ap.add_argument("--warm", type=int, default=0, help="depth mode: resend the same prompt K times (warm turns)")
    ap.add_argument("--timeout", type=int, default=7200, help="per-request seconds")
    a = ap.parse_args(argv)
    base = a.base_url.rstrip("/")
    base = base[:-3] if base.endswith("/v1") else base
    extra = json.loads(a.extra_body)
    names = [n for n in a.only.split(",") if n]
    for n in names:
        if n not in PROMPTS:
            ap.error(f"unknown prompt {n!r}; choose from {','.join(PROMPTS)}")
    if a.depth and a.concurrency > 1:
        ap.error("--depth runs one stream at a time; drop --concurrency")
    model = a.model or http_json(base + "/v1/models", a.api_key)["data"][0]["id"]
    body = lambda content: build_body(model, content, a.tokens, a.temperature, a.thinking, not a.allow_eos, extra)
    settings = {"base_url": base, "model": model, "label": a.label, "tokens": a.tokens,
                "temperature": a.temperature, "concurrency": a.concurrency, "tag": a.tag, "extra_body": extra,
                "thinking": a.thinking, "ignore_eos": not a.allow_eos, "depth": a.depth,
                "chars_per_token": a.chars_per_token if a.depth else None, "warm": a.warm,
                "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    print("settings:", json.dumps(settings), flush=True)
    stream_request(base, build_body(model, "Say hi.", 8, 0.0, a.thinking, False, extra), a.api_key, a.timeout)
    rows, waves = [], []

    if a.concurrency > 1:
        for w in range(a.repeat):
            contents = [tagged(PROMPTS[names[(i + w) % len(names)]], a.tag, i) for i in range(a.concurrency)]
            wr = run_wave(base, [body(c) for c in contents], a.api_key, a.timeout)
            for i, r in enumerate(wr):
                r.update(wave=w, stream=i, workload=names[(i + w) % len(names)])
            agg = aggregate_tps([r for r in wr if "error" not in r])
            waves.append({"wave": w, "aggregate_tps": agg, "failed": sum("error" in r for r in wr),
                          "per_stream_median": median(r.get("decode_tps") for r in wr)})
            rows += wr
            print(f"wave {w}: {a.concurrency} streams, aggregate {agg or 0:.1f} tok/s, per-stream median "
                  f"{waves[-1]['per_stream_median'] or 0:.1f}, failed {waves[-1]['failed']}", flush=True)
    else:
        for name in names:
            for k in range(a.repeat):
                content = tagged(PROMPTS[name], a.tag)
                doc = ""
                if a.depth:
                    doc = depth_document(a.depth, a.chars_per_token, random.Random())
                r = stream_request(base, body(doc + content), a.api_key, a.timeout)
                r.update(workload=name, rep=k, phase="cold" if a.depth else "decode")
                rows.append(r)
                note = ""
                if a.depth:
                    cpt = measured_chars_per_token(len(doc + content), r["prompt_tokens"])
                    note = (f", prompt {r['prompt_tokens']} tokens (target {a.depth}), cached {r['cached_tokens']},"
                            f" prefill {r['prefill_tps'] or 0:.0f} tok/s, measured chars/token "
                            f"{cpt and round(cpt, 3)}")
                print(f"{name:6s} rep {k}: decode {r['decode_tps'] or 0:6.2f} tok/s, ttft {r['ttft_s'] or 0:.3f}s, "
                      f"{r['completion_tokens']} tokens{' SHORT' if r['short'] else ''}{note}", flush=True)
                for j in range(a.warm if a.depth else 0):
                    wr = stream_request(base, body(doc + content), a.api_key, a.timeout)
                    wr.update(workload=name, rep=k, phase="warm", turn=j)
                    rows.append(wr)
                    print(f"{name:6s} rep {k} warm {j}: decode {wr['decode_tps'] or 0:6.2f} tok/s, ttft "
                          f"{wr['ttft_s'] or 0:.3f}s, cached {wr['cached_tokens']}", flush=True)

    ok = [r for r in rows if "error" not in r]
    summary = {"decode_tps_median": median(r["decode_tps"] for r in ok if r.get("phase") != "warm"),
               "by_workload": {n: median(r["decode_tps"] for r in ok if r["workload"] == n
                                         and r.get("phase") != "warm") for n in names},
               "aggregate_tps_median": median(w["aggregate_tps"] for w in waves) if waves else None,
               "usage_missing": sum(r["usage_missing"] for r in ok), "short": sum(r["short"] for r in ok),
               "failed": len(rows) - len(ok)}
    if a.depth:
        cold = [r for r in ok if r["phase"] == "cold"]
        summary.update(ttft_s_median=median(r["ttft_s"] for r in cold),
                       prefill_tps_median=median(r["prefill_tps"] for r in cold),
                       prompt_tokens_median=median(r["prompt_tokens"] for r in cold),
                       warm_decode_tps_median=median(r["decode_tps"] for r in ok if r["phase"] == "warm"))
    with open(a.out, "w") as f:
        json.dump({"settings": settings, "summary": summary, "waves": waves, "rows": rows}, f, indent=1)
    print("summary:", json.dumps(summary), flush=True)
    if summary["usage_missing"]:
        print("WARNING: server sent no usage chunk; decode rates are unmeasured, not chunk-counted", file=sys.stderr)
    if summary["short"]:
        print("WARNING: some replies stopped before --tokens; ignore_eos may be ignored", file=sys.stderr)
    return 0 if not summary["failed"] else 1


if __name__ == "__main__":
    sys.exit(main())
