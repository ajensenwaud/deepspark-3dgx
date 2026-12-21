#!/usr/bin/env python3
"""Unified-memory watchdog: sample MemAvailable, record the low point, stop the serve before the host runs out.
Python 3 standard library only. Linux (reads /proc/meminfo).

Why: on unified-memory machines such as GB10 (DGX Spark) the CPU and GPU share one pool. GPU allocations do not
show in the container's cgroup counters and nvidia-smi reports memory as N/A, so neither can warn you. Running the
pool dry may freeze the whole host instead of failing one allocation cleanly. MemAvailable in /proc/meminfo is
the one number that sees the whole pool, so this script watches it and stops the serve at a floor.

  mem_watch.py --floor-gib 8 --out mem.json --stop-cmd 'docker stop -t 60 <serve-container>'
  mem_watch.py --floor-gib 8 --out mem.json --stop-cmd 'docker stop -t 60 <serve-container>' -- \\
      python3 needle_soak.py soak --streams 8 --context 131072 --out soak.json
  mem_watch.py --floor-gib 8 --out mem.json --duration 600          # watch only, ten minutes

Every --interval seconds it reads MemAvailable, keeps the minimum and when it happened, and rewrites --out (so a
killed run still leaves its record). When MemAvailable falls below --floor-gib it runs --stop-cmd once, terminates
the wrapped command, writes the breach to --out and exits 1. Without a wrapped command it runs until --duration
ends or it is interrupted.

The last line is "MEMWATCH: OK ..." or "MEMWATCH: BREACH ...". Exit codes: 1 on a breach; otherwise the wrapped
command's own exit code (0 when nothing was wrapped); 2 on a usage error. Read the last line or the JSON's
"breach" field to tell a breach from a wrapped command that failed on its own.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time

KIB_PER_GIB = 1024 * 1024


# ---------- pure helpers (unit tested) ----------

def mem_available_gib(path="/proc/meminfo"):
    with open(path) as fh:
        for line in fh:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / KIB_PER_GIB  # value is in kB (KiB)
    raise ValueError(f"no MemAvailable line in {path}")


class Record:
    def __init__(self, floor_gib, meminfo, command, stop_cmd):
        self.d = {"floor_gib": floor_gib, "meminfo": meminfo, "command": command, "stop_cmd": stop_cmd,
                  "start": now(), "end": None, "samples": 0, "first_gib": None, "last_gib": None,
                  "min_gib": None, "min_at": None, "breach": None, "trail": []}

    def add(self, gib, ts=None, keep_every=1):
        d, ts = self.d, ts or now()
        if d["first_gib"] is None:
            d["first_gib"] = gib
        if d["min_gib"] is None or gib < d["min_gib"]:
            d["min_gib"], d["min_at"] = gib, ts
        if d["samples"] % keep_every == 0:
            d["trail"].append([ts, round(gib, 2)])
        d["samples"] += 1
        d["last_gib"] = gib
        return gib < d["floor_gib"]

    def write(self, path):
        tmp = path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(self.d, fh, indent=1)
        os.replace(tmp, path)


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def stop_child(proc, grace=30):
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(grace)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    command = []
    if "--" in argv:
        i = argv.index("--")
        argv, command = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 usage="%(prog)s --floor-gib N --out FILE [options] [-- command ...]")
    ap.add_argument("--floor-gib", type=float, required=True, help="stop when MemAvailable falls below this")
    ap.add_argument("--out", required=True, help="JSON record, rewritten every sample")
    ap.add_argument("--interval", type=float, default=5.0, help="seconds between samples (default 5)")
    ap.add_argument("--stop-cmd", help="shell command run once on a breach, e.g. 'docker stop -t 60 <name>'")
    ap.add_argument("--stop-timeout", type=int, default=120, help="seconds allowed for --stop-cmd")
    ap.add_argument("--duration", type=float, help="watch-only mode: stop after this many seconds")
    ap.add_argument("--keep-every", type=int, default=1, help="keep every Nth sample in the trail (default all)")
    ap.add_argument("--meminfo", default="/proc/meminfo", help="meminfo path (override for tests)")
    a = ap.parse_args(argv)
    if a.interval <= 0 or a.keep_every < 1:
        ap.error("--interval must be > 0 and --keep-every >= 1")
    try:
        mem_available_gib(a.meminfo)
    except (OSError, ValueError) as e:
        print(f"MEMWATCH: ERROR {e}", file=sys.stderr)
        return 2
    rec = Record(a.floor_gib, a.meminfo, command or None, a.stop_cmd)
    proc = subprocess.Popen(command) if command else None
    stop = {"flag": False}
    old = {sig: signal.signal(sig, lambda *_: stop.update(flag=True)) for sig in (signal.SIGINT, signal.SIGTERM)}
    t0, rc = time.monotonic(), 0
    try:
        while not stop["flag"]:
            gib = mem_available_gib(a.meminfo)
            if rec.add(gib, keep_every=a.keep_every):
                rec.d["breach"] = {"at": now(), "available_gib": gib, "stop_cmd_rc": None}
                print(f"memory floor breached: {gib:.1f} GiB available < {a.floor_gib} GiB", flush=True)
                if a.stop_cmd:
                    try:
                        p = subprocess.run(a.stop_cmd, shell=True, timeout=a.stop_timeout)
                        rec.d["breach"]["stop_cmd_rc"] = p.returncode
                    except subprocess.TimeoutExpired:
                        rec.d["breach"]["stop_cmd_rc"] = "timeout"
                stop_child(proc)
                rc = 1
                break
            rec.write(a.out)
            if proc is not None and proc.poll() is not None:
                rc = proc.returncode
                break
            if a.duration is not None and time.monotonic() - t0 >= a.duration:
                break
            time.sleep(a.interval)
    finally:
        if stop["flag"]:
            stop_child(proc)
        for sig, handler in old.items():
            signal.signal(sig, handler)
        rec.d["end"] = now()
        rec.d["exit_code"] = rc
        rec.write(a.out)
    d = rec.d
    state = "BREACH" if d["breach"] else "OK"
    print(f"MEMWATCH: {state} min {d['min_gib']:.1f} GiB available at {d['min_at']} (floor {a.floor_gib} GiB, "
          f"{d['samples']} samples)" + (f", stop command exit {d['breach']['stop_cmd_rc']}" if d["breach"] else ""))
    return rc


if __name__ == "__main__":
    sys.exit(main())
