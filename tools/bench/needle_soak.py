#!/usr/bin/env python3
"""Long-context retrieval gate and full-load soak for an OpenAI-compatible chat endpoint. Python 3 stdlib only.

Builds a unique filler document to a target token count, plants several random exact codes at chosen depths, asks
for them at the end and scores exact matches. Speed alone does not prove a context window works; finding every
code does.

  needle  one request at each --fractions of --context (default 50% then 100%), one after another. Run it at the
          serve's native maximum to prove the window (e.g. --context 1048576).
  soak    --streams N requests at full per-stream context, all outstanding together, each with its own document
          and codes. Run it at the advertised shape to prove that shape runs (e.g. --streams 8 --context 131072).

  needle_soak.py needle --context 1048576 --out needle-1m.json
  needle_soak.py soak --streams 8 --context 131072 --out soak-8x128k.json
  needle_soak.py soak --streams 8 --context 131072 --chars-per-token 3.9 --out soak.json --extra-body '{"draft": false}'
  needle_soak.py needle --context 1048576 --dry-run      # sizes and projected cold time, no long requests

Sizing: unless --chars-per-token is given, one calibration request (about --calibrate-tokens of the same filler)
measures characters per token from usage.prompt_tokens. Each prompt then aims at
(context x fraction - --reserve) x --fill tokens, so a small calibration error cannot overrun the window.
Token counts always come from the server's usage block.

Recorded per request: codes found / planted, prompt_tokens, cached_tokens, TTFT, prefill tok/s (cold),
decode tok/s (short answer, so rough), errors. Results go to --out as JSON.

Verdict, printed as the last line (NEEDLE: or SOAK:) and as the exit code:
  0 PASS          every code in every request found, every prompt reached --min-fill of its nominal size
  1 FAIL          a code missed, or a request failed (HTTP error, dropped connection)
  2 usage error   bad arguments or the endpoint could not be reached
  3 INCONCLUSIVE  no miss and no failure, but a request timed out, sent no usage, or fell short of --min-fill
A timeout is censored, not proof the model cannot hold that context; raise --timeout and rerun.
"""
import argparse
import json
import os
import random
import socket
import sys
import threading
import time
import urllib.error
import urllib.request

sys.dont_write_bytecode = True  # importing the sibling probe must not leave __pycache__ in the skill
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decode_probe as dp  # noqa: E402

FILLER = ("amber basalt cedar delta ember fjord gravel hollow indigo juniper kelp lagoon mosaic nectar orchid "
          "pebble quartz rustle sorrel thistle umber valley willow yarrow zephyr bramble cinder dune ferry grotto "
          "heron inlet jasper kiln linen marrow nettle ochre plume quill rafter shale tundra vessel wharf").split()
VAULTS = ("north east south west harbour mill tower bridge garden cellar attic quarry orchard chapel forge "
          "granary").split()
CODE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"  # no 0/O or 1/I/L, so a code cannot be misread


# ---------- pure helpers (unit tested) ----------

def make_code(rng, groups=3, size=3):
    return "-".join("".join(rng.choice(CODE_ALPHABET) for _ in range(size)) for _ in range(groups))


def parse_fractions(text):
    vals = [float(x) for x in text.split(",") if x.strip()]
    if not vals or any(not 0.0 < v <= 1.0 for v in vals):
        raise ValueError(f"fractions must be in (0, 1]: {text!r}")
    return vals


def target_tokens(context, fraction, reserve, fill):
    """Prompt tokens to aim at: the slice of the window, minus room for template, question and reply, times a
    safety fill so a calibration error cannot overrun the window."""
    return max(1, int((context * fraction - reserve) * fill))


def filler_paragraph(rng):
    words = " ".join(rng.choice(FILLER) for _ in range(rng.randint(40, 70)))
    return f"Entry {rng.getrandbits(48):012x}. {words[0].upper()}{words[1:]}."


def build_haystack(n_tokens, chars_per_token, depths, rng):
    """Unique filler of about n_tokens tokens with one code planted at each depth (fraction of the document).
    Returns (document text, needles [{vault, code, depth}]). Every paragraph carries its own random id and word
    order, so no block repeats an earlier request and the prefix cache cannot serve it."""
    want = int(n_tokens * chars_per_token)
    paras, n = [], 0
    while n < want:
        p = filler_paragraph(rng)
        paras.append(p)
        n += len(p) + 2
    vaults = rng.sample(VAULTS, len(depths))
    needles = [{"vault": v, "code": make_code(rng), "depth": d} for v, d in zip(vaults, depths)]
    for nd in sorted(needles, key=lambda x: -x["depth"]):  # insert deepest first so earlier indices hold
        at = min(len(paras), max(0, round(nd["depth"] * len(paras))))
        paras.insert(at, f"Note: the access code for the {nd['vault']} vault is {nd['code']}.")
    return "\n\n".join(paras), needles


def question(needles):
    names = ", ".join(n["vault"] for n in needles)
    return ("\n\nThe document above hides one access code for each of these vaults: " + names + ". Reply with one "
            "line per vault in the form `vault: code`, copying each code exactly. Write nothing else.")


def score(text, needles):
    """Exact match: a code counts as found only if it appears verbatim in the reply."""
    found = [n["code"] in (text or "") for n in needles]
    return sum(found), found


def verdict(rows, min_fill):
    """PASS / FAIL / INCONCLUSIVE over request rows, with the reason. FAIL beats INCONCLUSIVE."""
    if not rows:
        return "INCONCLUSIVE", "no requests ran"
    missed = sum(r.get("total", 0) - r.get("found", 0) for r in rows if not r.get("error"))
    failed = [r for r in rows if r.get("error") and not r.get("timeout")]
    if missed or failed:
        return "FAIL", f"{missed} code(s) missed, {len(failed)} request(s) failed"
    timeouts = sum(bool(r.get("timeout")) for r in rows)
    no_usage = sum(1 for r in rows if not r.get("error") and r.get("prompt_tokens") is None)
    short = sum(1 for r in rows if r.get("prompt_tokens") is not None
                and r["prompt_tokens"] < min_fill * r["nominal_tokens"])
    if timeouts or no_usage or short:
        return "INCONCLUSIVE", f"{timeouts} timed out, {no_usage} without usage, {short} short of the target size"
    return "PASS", "every code found"


def overlapped(rows):
    """True when every request was in flight at one moment (last start before first end)."""
    ok = [r for r in rows if r.get("t_start") is not None and r.get("t_end") is not None]
    return bool(ok) and len(ok) == len(rows) and max(r["t_start"] for r in ok) < min(r["t_end"] for r in ok)


# ---------- network ----------

def chat_body(model, content, tokens, thinking, extra):
    body = {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": tokens,
            "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True}}
    if not thinking:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    body.update(extra or {})
    return body


def ask(base, body, needles, api_key, timeout, nominal):
    """One streamed request. Never raises: errors are recorded on the row."""
    row = {"nominal_tokens": nominal, "total": len(needles), "found": 0, "needles": needles}
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **dp.auth(api_key)})
    t0 = time.perf_counter()
    row["t_start"] = t0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            s = dp.read_stream(r)
    except urllib.error.HTTPError as e:
        row.update(error=f"HTTP {e.code}: {e.read()[:300].decode('utf-8', 'replace')}", t_end=time.perf_counter())
        return row
    except (socket.timeout, TimeoutError) as e:
        row.update(error=f"timeout after {timeout}s: {e!r}", timeout=True, t_end=time.perf_counter())
        return row
    except Exception as e:  # dropped connection, server crash
        row.update(error=repr(e), t_end=time.perf_counter())
        if isinstance(getattr(e, "reason", None), (socket.timeout, TimeoutError)):
            row["timeout"] = True
        return row
    m = dp.row_from_stream(s, t0, time.perf_counter(), 0)
    found, flags = score(s["text"], needles)
    for n, f in zip(needles, flags):
        n["found"] = f
    row.update({k: m[k] for k in ("prompt_tokens", "cached_tokens", "completion_tokens", "ttft_s", "decode_tps",
                                  "prefill_tps", "finish_reason", "t_end", "wall_s")})
    row.update(found=found, reply=s["text"][:400])
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["needle", "soak"])
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--model", help="served model id (default: first id from /v1/models)")
    ap.add_argument("--api-key")
    ap.add_argument("--extra-body", default="{}", help="JSON merged into every request body")
    ap.add_argument("--out", help="JSON result file (required unless --dry-run)")
    ap.add_argument("--context", type=int, required=True, help="window per stream in tokens, e.g. 1048576")
    ap.add_argument("--fractions", default="0.5,1.0", help="needle mode: slices of --context, run in order")
    ap.add_argument("--streams", type=int, default=8, help="soak mode: concurrent requests")
    ap.add_argument("--depths", default="0.1,0.5,0.9", help="where codes go, as fractions of the document")
    ap.add_argument("--chars-per-token", type=float, help="skip calibration and use this ratio")
    ap.add_argument("--calibrate-tokens", type=int, default=8192, help="size of the calibration request")
    ap.add_argument("--reserve", type=int, default=1024, help="tokens kept free for question and reply")
    ap.add_argument("--fill", type=float, default=0.95, help="safety factor on the prompt target")
    ap.add_argument("--min-fill", type=float, default=0.9, help="prompt below this share of nominal = inconclusive")
    ap.add_argument("--tokens", type=int, default=128, help="max reply tokens (raise it with --thinking)")
    ap.add_argument("--thinking", action="store_true", help="do not send chat_template_kwargs.enable_thinking=false")
    ap.add_argument("--timeout", type=int, default=7200, help="per-request seconds; a 1M cold prompt can take 35 min")
    ap.add_argument("--seed", type=int, help="seed for documents and codes (default: random)")
    ap.add_argument("--dry-run", action="store_true", help="print sizes and projections; send at most calibration")
    a = ap.parse_args(argv)
    try:
        extra = json.loads(a.extra_body)
        depths = parse_fractions(a.depths)
        fractions = parse_fractions(a.fractions) if a.mode == "needle" else [1.0]
    except ValueError as e:
        print(f"{a.mode.upper()}: ERROR {e}", file=sys.stderr)
        return 2
    if len(depths) > len(VAULTS) or (not a.dry_run and not a.out) or a.streams < 1:
        print(f"{a.mode.upper()}: ERROR need --out, at most {len(VAULTS)} depths and --streams >= 1",
              file=sys.stderr)
        return 2
    base = a.base_url.rstrip("/")
    base = base[:-3] if base.endswith("/v1") else base
    rng = random.Random(a.seed)
    name = a.mode.upper()
    try:
        model = a.model or dp.http_json(base + "/v1/models", a.api_key)["data"][0]["id"]
    except Exception as e:
        if not a.dry_run or a.chars_per_token is None:
            print(f"{name}: ERROR cannot read /v1/models at {base}: {e!r}", file=sys.stderr)
            return 2
        model = a.model or "unknown"

    cpt, calib = a.chars_per_token, None
    if cpt is None:
        doc, needles = build_haystack(a.calibrate_tokens, 4.0, depths, rng)
        content = doc + question(needles)
        calib = ask(base, chat_body(model, content, a.tokens, a.thinking, extra), needles, a.api_key, a.timeout,
                    a.calibrate_tokens)
        if calib.get("error") or not calib.get("prompt_tokens"):
            print(f"{name}: ERROR calibration failed: {calib.get('error') or 'no usage block'}", file=sys.stderr)
            return 2
        cpt = len(content) / calib["prompt_tokens"]
        calib["chars_per_token"] = cpt
        print(f"calibration: {calib['prompt_tokens']} prompt tokens, {cpt:.3f} chars/token, "
              f"{calib['found']}/{calib['total']} codes, prefill {calib['prefill_tps'] or 0:.0f} tok/s", flush=True)

    cells = [(f, a.context * f, target_tokens(a.context, f, a.reserve, a.fill)) for f in fractions]
    rate = calib.get("prefill_tps") if calib else None
    for f, nominal, tgt in cells:
        load = tgt * (a.streams if a.mode == "soak" else 1)
        proj = (f", cold prefill about {load / rate / 60:.1f} min at the calibration rate (deep prompts usually "
                f"read slower)") if rate else ""
        print(f"plan: {a.mode} {f:.0%} of {a.context}: {tgt} prompt tokens per request"
              f"{' x %d streams' % a.streams if a.mode == 'soak' else ''}{proj}", flush=True)
    if a.dry_run:
        print(f"{name}: DRY-RUN nothing measured")
        return 0

    settings = {"mode": a.mode, "base_url": base, "model": model, "context": a.context, "fractions": fractions,
                "streams": a.streams if a.mode == "soak" else 1, "depths": depths, "chars_per_token": cpt,
                "reserve": a.reserve, "fill": a.fill, "tokens": a.tokens, "thinking": a.thinking,
                "extra_body": extra, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    rows = []
    if a.mode == "needle":
        for f, nominal, tgt in cells:
            doc, needles = build_haystack(tgt, cpt, depths, rng)
            r = ask(base, chat_body(model, doc + question(needles), a.tokens, a.thinking, extra), needles,
                    a.api_key, a.timeout, nominal)
            r["fraction"] = f
            rows.append(r)
            print(f"needle {f:.0%}: {r['found']}/{r['total']} codes, prompt {r.get('prompt_tokens')} tokens, "
                  f"cached {r.get('cached_tokens')}, ttft {r.get('ttft_s') or 0:.1f}s, prefill "
                  f"{r.get('prefill_tps') or 0:.0f} tok/s{', ERROR ' + r['error'] if r.get('error') else ''}",
                  flush=True)
    else:
        tgt, nominal = cells[0][2], cells[0][1]
        bodies = []
        for _ in range(a.streams):  # every stream its own document and codes: identical prompts run in lockstep
            doc, needles = build_haystack(tgt, cpt, depths, rng)
            bodies.append((chat_body(model, doc + question(needles), a.tokens, a.thinking, extra), needles))
        rows = [{} for _ in bodies]
        barrier = threading.Barrier(len(bodies))

        def worker(i):
            barrier.wait()
            rows[i] = ask(base, bodies[i][0], bodies[i][1], a.api_key, a.timeout, nominal)
            rows[i]["stream"] = i

        ts = [threading.Thread(target=worker, args=(i,)) for i in range(len(bodies))]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        for r in rows:
            print(f"stream {r['stream']}: {r['found']}/{r['total']} codes, prompt {r.get('prompt_tokens')} tokens, "
                  f"ttft {r.get('ttft_s') or 0:.1f}s, decode {r.get('decode_tps') or 0:.1f} tok/s"
                  f"{', ERROR ' + r['error'] if r.get('error') else ''}", flush=True)

    v, why = verdict(rows, a.min_fill)
    ok = [r for r in rows if not r.get("error")]
    summary = {"verdict": v, "reason": why, "found": sum(r["found"] for r in rows),
               "total": sum(r["total"] for r in rows), "failed": len(rows) - len(ok),
               "max_prompt_tokens": max((r.get("prompt_tokens") or 0 for r in rows), default=0),
               "ttft_s_max": max((r["ttft_s"] for r in ok if r.get("ttft_s")), default=None),
               "decode_tps_median": dp.median(r.get("decode_tps") for r in ok),
               "all_outstanding_together": overlapped(rows) if a.mode == "soak" else None}
    for r in rows:
        r.pop("t_start", None), r.pop("t_end", None)
    with open(a.out, "w") as fh:
        json.dump({"settings": settings, "calibration": calib, "summary": summary, "rows": rows}, fh, indent=1)
    shape = f"{a.streams} x {a.context}" if a.mode == "soak" else f"{a.context} window"
    print(f"{name}: {v} {summary['found']}/{summary['total']} codes over {len(rows)} request(s) at {shape}, "
          f"deepest prompt {summary['max_prompt_tokens']} tokens ({why})")
    return {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 3}[v]


if __name__ == "__main__":
    sys.exit(main())
