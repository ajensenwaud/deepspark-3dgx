#!/usr/bin/env python3
"""Mirrored A/B verdict for a speed metric. Python 3 standard library only.

Plain A, B, A runs let drift land on one arm. A mirrored round runs base, candidate, candidate, base: drift that
grows across the round hits both arms equally, and the round value of each arm is the mean of its two runs. A
separate base-vs-base noise run under the same protocol sets the noise floor: the largest gap two copies of the
same arm showed.

Verdict rule (gaps are relative to base, signed so that positive means the candidate is better):
  FASTER        the candidate wins every kept round AND the median gap exceeds the noise floor
  SLOWER        the mirror rule: the candidate loses every kept round AND the median loss exceeds the floor
  WITHIN NOISE  anything else
Rounds flagged "throttled" are dropped before judging. Fewer than --min-rounds kept rounds is inconclusive.

judge mode reads a JSON file:
  {"metric": "decode tok/s", "higher_is_better": true,
   "rounds": [{"runs": [["base", 50.1], ["candidate", 52.3], ["candidate", 52.0], ["base", 49.8]]},
              {"runs": [...], "throttled": true}],
   "noise":  [{"runs": [["base", 50.0], ["base2", 50.3], ["base2", 50.1], ["base", 49.9]]}]}
Each round must be mirrored, X Y Y X: rounds use the arms "base" and "candidate", noise rounds any two labels.
Use "higher_is_better": false for seconds (TTFT, wall time); a lower value then counts as a win.

  ab_verdict.py judge ab.json
  ab_verdict.py judge ab.json --min-rounds 3

run mode executes two shell commands, reads one number from each run's output with --metric-regex (first group of
the last match), and does the protocol itself: --warmup unmeasured runs of each command, --noise-rounds mirrored
base-vs-base rounds, then --rounds mirrored base/candidate rounds. --throttle-cmd, if given, runs after each round;
a non-zero exit flags that round throttled. The collected JSON (same shape as above) goes to --out.

  ab_verdict.py run --out ab.json --rounds 3 --noise-rounds 2 \\
      --base-cmd 'python3 decode_probe.py --base-url http://localhost:8000 --out b.json --only code --repeat 1' \\
      --candidate-cmd 'python3 decode_probe.py --base-url http://localhost:8001 --out c.json --only code --repeat 1' \\
      --metric-regex '"decode_tps_median": ([0-9.]+)'

run mode only fits arms that are live at once (two ports, or one serve with a per-request switch). Arms that need
a restart between runs are collected by hand into the JSON and judged.

The last line is "AB: <VERDICT> ...". Exit codes: 0 FASTER, 1 SLOWER, 2 usage or input error (bad JSON, order not
mirrored, command failed or metric not found), 3 WITHIN NOISE or too few rounds.
"""
import argparse
import json
import re
import statistics
import subprocess
import sys

EXIT = {"FASTER": 0, "SLOWER": 1, "WITHIN NOISE": 3, "INCONCLUSIVE": 3}


class InputError(ValueError):
    pass


# ---------- pure helpers (unit tested) ----------

def mirrored_pair(runs, arms=None):
    """Check runs are X Y Y X with two distinct labels (and, if arms is given, exactly those labels).
    Returns (first label, second label, mean of first, mean of second)."""
    if not isinstance(runs, list) or len(runs) != 4 or any(len(r) != 2 for r in runs):
        raise InputError(f"a round needs four [arm, value] runs, got {runs!r}")
    labels = [r[0] for r in runs]
    x, y = labels[0], labels[1]
    if x == y or labels != [x, y, y, x]:
        raise InputError(f"round not mirrored (want X Y Y X): {labels}")
    if arms and {x, y} != set(arms):
        raise InputError(f"round arms {sorted({x, y})} are not {sorted(arms)}")
    try:
        vals = [float(r[1]) for r in runs]
    except (TypeError, ValueError):
        raise InputError(f"non-numeric value in {runs!r}")
    return x, y, (vals[0] + vals[3]) / 2, (vals[1] + vals[2]) / 2


def round_gap(round_, higher_is_better=True):
    """Signed relative gap of candidate over base; positive = candidate better."""
    x, y, mx, my = mirrored_pair(round_["runs"], ("base", "candidate"))
    base, cand = (mx, my) if x == "base" else (my, mx)
    if base == 0:
        raise InputError("base value is zero")
    g = (cand - base) / base
    return g if higher_is_better else -g


def noise_gap(round_):
    _, _, mx, my = mirrored_pair(round_["runs"])
    if mx == 0:
        raise InputError("noise base value is zero")
    return abs(my - mx) / mx


def judge(data, min_rounds=3):
    """Return a result dict with verdict, gaps, floor and counts. Raises InputError on malformed input."""
    if not isinstance(data, dict) or not data.get("rounds") or not data.get("noise"):
        raise InputError("input needs non-empty 'rounds' and 'noise' lists")
    hib = bool(data.get("higher_is_better", True))
    kept = [r for r in data["rounds"] if not r.get("throttled")]
    nkept = [r for r in data["noise"] if not r.get("throttled")]
    for r in data["rounds"]:  # validate dropped rounds too: a bad order is an input error either way
        round_gap(r, hib)
    for r in data["noise"]:
        noise_gap(r)
    gaps = [round_gap(r, hib) for r in kept]
    floor = max((noise_gap(r) for r in nkept), default=None)
    res = {"metric": data.get("metric", "metric"), "higher_is_better": hib, "gaps": gaps, "noise_floor": floor,
           "rounds_kept": len(kept), "rounds_dropped": len(data["rounds"]) - len(kept),
           "noise_kept": len(nkept), "wins": sum(g > 0 for g in gaps), "losses": sum(g < 0 for g in gaps),
           "median_gap": statistics.median(gaps) if gaps else None}
    if len(kept) < min_rounds or floor is None:
        res["verdict"] = "INCONCLUSIVE"
        res["reason"] = f"{len(kept)} kept round(s) (need {min_rounds}) and {len(nkept)} kept noise round(s)"
        return res
    med = res["median_gap"]
    if all(g > 0 for g in gaps) and med > floor:
        res["verdict"], res["reason"] = "FASTER", "candidate won every round beyond the noise floor"
    elif all(g < 0 for g in gaps) and -med > floor:
        res["verdict"], res["reason"] = "SLOWER", "candidate lost every round beyond the noise floor"
    else:
        res["verdict"] = "WITHIN NOISE"
        res["reason"] = "rounds split" if res["wins"] and res["losses"] else "median gap inside the noise floor"
    return res


def summary_line(res):
    pct = lambda v: "n/a" if v is None else f"{v * 100:+.1f}%"
    floor = "n/a" if res["noise_floor"] is None else f"{res['noise_floor'] * 100:.1f}%"
    return (f"AB: {res['verdict']} median {pct(res['median_gap'])} vs noise floor {floor} on {res['metric']} "
            f"(candidate won {res['wins']}/{res['rounds_kept']} rounds, {res['rounds_dropped']} dropped as "
            f"throttled; {res['reason']})")


def extract_metric(text, pattern):
    """First group (or whole match) of the LAST match of pattern in text, as float; None when absent."""
    hits = list(re.finditer(pattern, text, re.M))
    if not hits:
        return None
    m = hits[-1]
    return float(m.group(1) if m.groups() else m.group(0))


# ---------- run mode ----------

def run_once(cmd, pattern, timeout):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    out = p.stdout + "\n" + p.stderr
    v = extract_metric(out, pattern)
    if v is None:
        raise InputError(f"metric not found (exit {p.returncode}) in output of: {cmd}\n{out[-600:]}")
    return v


def throttled(cmd, timeout):
    return bool(cmd) and subprocess.run(cmd, shell=True, capture_output=True, timeout=timeout).returncode != 0


def collect(a, log=print):
    cmds = {"base": a.base_cmd, "candidate": a.candidate_cmd}
    for i in range(a.warmup):
        for arm in ("base", "candidate"):
            log(f"warm-up {i} {arm}: {run_once(cmds[arm], a.metric_regex, a.timeout)}")
    data = {"metric": a.metric_name, "higher_is_better": not a.lower_is_better, "noise": [], "rounds": []}
    for i in range(a.noise_rounds):
        runs = [[lab, run_once(a.base_cmd, a.metric_regex, a.timeout)] for lab in ("base", "base2", "base2", "base")]
        data["noise"].append({"runs": runs, "throttled": throttled(a.throttle_cmd, a.timeout)})
        log(f"noise {i}: {runs}{' THROTTLED' if data['noise'][-1]['throttled'] else ''}")
    for i in range(a.rounds):
        runs = [[arm, run_once(cmds[arm], a.metric_regex, a.timeout)]
                for arm in ("base", "candidate", "candidate", "base")]
        data["rounds"].append({"runs": runs, "throttled": throttled(a.throttle_cmd, a.timeout)})
        log(f"round {i}: {runs}{' THROTTLED' if data['rounds'][-1]['throttled'] else ''}")
    return data


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    j = sub.add_parser("judge", help="judge a collected JSON file")
    j.add_argument("input", help="JSON with rounds and noise")
    r = sub.add_parser("run", help="run two commands in mirrored rounds, then judge")
    r.add_argument("--base-cmd", required=True)
    r.add_argument("--candidate-cmd", required=True)
    r.add_argument("--metric-regex", required=True, help="regex; first group of the last match is the value")
    r.add_argument("--metric-name", default="metric", help="label stored with the results")
    r.add_argument("--lower-is-better", action="store_true", help="metric is seconds, not a rate")
    r.add_argument("--rounds", type=int, default=3, help="mirrored base/candidate rounds (default 3)")
    r.add_argument("--noise-rounds", type=int, default=2, help="mirrored base/base rounds (default 2)")
    r.add_argument("--warmup", type=int, default=1, help="unmeasured runs of each command first (default 1)")
    r.add_argument("--throttle-cmd", help="command run after each round; non-zero exit flags it throttled")
    r.add_argument("--timeout", type=int, default=3600, help="seconds per command run")
    r.add_argument("--out", required=True, help="write the collected JSON and verdict here")
    for p in (j, r):
        p.add_argument("--min-rounds", type=int, default=3, help="kept rounds needed for a verdict (default 3)")
    a = ap.parse_args(argv)
    try:
        if a.mode == "judge":
            with open(a.input) as fh:
                data = json.load(fh)
        else:
            data = collect(a)
        res = judge(data, a.min_rounds)
    except (InputError, OSError, json.JSONDecodeError, subprocess.TimeoutExpired) as e:
        print(f"AB: ERROR {e}", file=sys.stderr)
        return 2
    if a.mode == "run":
        with open(a.out, "w") as fh:
            json.dump({**data, "result": res}, fh, indent=1)
    print(summary_line(res))
    return EXIT[res["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
