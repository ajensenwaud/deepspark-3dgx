#!/usr/bin/env python3
"""Scan a recipe tree for things that must not ship: host names, private addresses, home paths, emails, tokens.

Run it on the staged public snapshot (or the repo) before every push. Python 3 standard library only.

Usage:
  scrub_check.py [PATH ...] [--hosts a,b] [--words x,y] [--allow REGEX] [--files-from FILE]
                 [--patch-bodies] [--max-kb 1024]

  PATH          files or directories to scan (default: .). .git/ and __pycache__/ are skipped.
  --hosts       machine names that must not appear (whole words, any case). Also read from SCRUB_HOSTS.
  --words       private words: project, company or people's names. Also read from SCRUB_WORDS.
                Keep both lists out of shipped files: pass them on the command line or in the environment.
  --allow       a regex; lines matching it are not reported (repeatable).
  --files-from  read the file list from FILE ('-' for stdin), e.g. `git ls-files` output.
  --patch-bodies  scan whole *.patch files. By default only the message part is scanned (From:, Subject:, the body
                up to the first '---' line): diff bodies quote paths on purpose, commit messages are published text.
  --max-kb      report files larger than this (default 1024; 0 turns it off). A recipe snapshot is a few hundred KB,
                so a large file is usually a mistake (a log, a cache, a pack shard).

Always flagged: private IPv4 addresses (the RFC 1918 ranges and 100.64/10), paths into a user's home directory
under home or Users, emails other than noreply/example addresses, Hugging Face / GitHub / OpenAI / AWS style tokens, and
.lan/.local/.internal/.ts.net host names. Documentation addresses (192.0.2.x, 198.51.100.x, 203.0.113.x) pass.

Exit status: 0 clean, 1 findings, 2 bad arguments.
"""
import argparse
import os
import re
import sys

OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
RULES = [
    ("private-ip", re.compile(
        r"(?<![\d.])(?:10\." + OCTET + r"|172\.(?:1[6-9]|2\d|3[01])|192\.168|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7]))"
        r"\." + OCTET + r"\." + OCTET + r"(?!\.?\d)")),
    ("home-path", re.compile(r"/(?:home|Users)/[A-Za-z_][\w.-]*")),
    ("email", re.compile(r"[\w.+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")),
    ("token", re.compile(r"\b(?:hf_[A-Za-z0-9]{10,}|ghp_[A-Za-z0-9]{10,}|github_pat_\w{20,}|sk-[A-Za-z0-9]{20,}"
                         r"|AKIA[0-9A-Z]{16})\b")),
    ("local-host", re.compile(r"\b[A-Za-z0-9-]+\.(?:lan|local|internal|ts\.net)\b")),
]
EMAIL_OK = re.compile(r"noreply|@example\.(?:com|org|net)$", re.I)
SKIP_DIRS = {".git", "__pycache__"}


def word_rule(name, words):
    words = [w.strip() for w in words if w.strip()]
    if not words:
        return None
    return (name, re.compile(r"(?<![\w-])(?:" + "|".join(re.escape(w) for w in words) + r")(?![\w-])", re.I))


def iter_files(paths):
    for p in paths:
        if os.path.isdir(p):
            for d, dirs, files in os.walk(p):
                dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS)
                for f in sorted(files):
                    yield os.path.join(d, f)
        elif os.path.isfile(p):
            yield p


def patch_message(text):
    """The part of a git format-patch file before the diffstat separator."""
    m = re.search(r"^---$", text, re.M)
    return text[: m.start()] if m else text


def scan_text(text, rules, allow=()):
    """Yield (line number, rule name, matched text) for each finding in text."""
    for n, line in enumerate(text.splitlines(), 1):
        if any(a.search(line) for a in allow):
            continue
        for name, rx in rules:
            for m in rx.finditer(line):
                if name == "email" and EMAIL_OK.search(m.group(0)):
                    continue
                yield n, name, m.group(0)


def scan_file(path, rules, allow=(), patch_bodies=False, max_kb=1024):
    """Return a list of 'path:line: rule: match' findings for one file."""
    out = []
    size = os.path.getsize(path)
    if max_kb and size > max_kb * 1024:
        out.append(f"{path}:0: large-file: {size // 1024} KB")
    with open(path, "rb") as f:
        data = f.read()
    if b"\0" in data[:8192]:
        return out
    text = data.decode("utf-8", errors="replace")
    if path.endswith(".patch") and not patch_bodies:
        text = patch_message(text)
    out += [f"{path}:{n}: {name}: {hit}" for n, name, hit in scan_text(text, rules, allow)]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--hosts", default=os.environ.get("SCRUB_HOSTS", ""))
    ap.add_argument("--words", default=os.environ.get("SCRUB_WORDS", ""))
    ap.add_argument("--allow", action="append", default=[])
    ap.add_argument("--files-from")
    ap.add_argument("--patch-bodies", action="store_true")
    ap.add_argument("--max-kb", type=int, default=1024)
    args = ap.parse_args(argv)

    try:
        allow = [re.compile(a) for a in args.allow]
    except re.error as e:
        print(f"error: bad --allow regex: {e}", file=sys.stderr)
        return 2
    rules = list(RULES)
    for r in (word_rule("host", args.hosts.split(",")), word_rule("private-word", args.words.split(","))):
        if r:
            rules.append(r)

    paths = list(args.paths)
    if args.files_from:
        if args.files_from == "-":
            paths += [line.strip() for line in sys.stdin if line.strip()]
        else:
            with open(args.files_from) as src:
                paths += [line.strip() for line in src if line.strip()]
    if not paths:
        paths = ["."]

    findings, n = [], 0
    for f in iter_files(paths):
        n += 1
        findings += scan_file(f, rules, allow, args.patch_bodies, args.max_kb)
    for x in findings:
        print(x)
    print(f"{'CLEAN' if not findings else 'FOUND'} {n} files scanned, {len(findings)} findings", file=sys.stderr)
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
