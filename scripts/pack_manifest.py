#!/usr/bin/env python3
"""Write and check a pack manifest (path, size, sha256 per file) and compare a Hugging Face tree against it.

A manifest proves three things about a published pack: the upload holds the bytes you measured, a download on a
fresh machine holds them too, and nothing extra rode along. Python 3 standard library only.

Usage:
  pack_manifest.py make  <pack dir> [-o MANIFEST.json] [--repo ORG/NAME] [--revision SHA]
  pack_manifest.py check <pack dir> <MANIFEST.json> [--sizes-only] [--strict]
  pack_manifest.py hub   <tree.json> <MANIFEST.json> [--ignore README.md,.gitattributes]

  make   hashes every file under the pack dir. Dot files and dot dirs (.cache/, the fetcher's .tree.json) are skipped.
  check  verifies a local copy: every listed file present with its size and sha256. Extra files are listed;
         --strict makes them a failure. --sizes-only skips hashing (fast, weaker).
  hub    compares the Hub's listing at the pinned revision with the manifest: sizes for every file, sha256 for every
         LFS file. Save the listing first, for example:
           curl -sfL "https://huggingface.co/api/models/<repo>/tree/<rev>?recursive=1" > tree.json
         README.md and .gitattributes are ignored by default: the model card and the Hub's own file.

Exit status: 0 when everything matches, 1 on any mismatch, 2 on a malformed manifest, tree or arguments.
"""
import argparse
import hashlib
import json
import os
import re
import sys

SHA256 = re.compile(r"^[0-9a-f]{64}$")


def sha256_file(path, bufsize=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(bufsize), b""):
            h.update(chunk)
    return h.hexdigest()


def walk_pack(root):
    """Relative POSIX paths of every regular file under root, skipping dot files and dot dirs, sorted."""
    out = []
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if not x.startswith("."))
        for f in files:
            if f.startswith("."):
                continue
            full = os.path.join(d, f)
            if os.path.isfile(full):
                out.append(os.path.relpath(full, root).replace(os.sep, "/"))
    return sorted(out)


def make_manifest(root, repo=None, revision=None):
    files = [{"path": p, "size": os.path.getsize(os.path.join(root, p)), "sha256": sha256_file(os.path.join(root, p))}
             for p in walk_pack(root)]
    if not files:
        raise ValueError(f"no files under {root}")
    m = {"version": 1, "files": files}
    if repo:
        m["repo"] = repo
    if revision:
        m["revision"] = revision
    return m


def validate_manifest(m):
    """Return the file entries of a manifest dict, or raise ValueError saying what is wrong."""
    if not isinstance(m, dict):
        raise ValueError("manifest must be a JSON object")
    files = m.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("manifest 'files' must be a non-empty list")
    seen = set()
    for i, e in enumerate(files):
        if not isinstance(e, dict):
            raise ValueError(f"files[{i}] must be an object")
        p = e.get("path")
        if not isinstance(p, str) or not p:
            raise ValueError(f"files[{i}].path must be a non-empty string")
        if p.startswith("/") or "\\" in p or ".." in p.split("/") or "" in p.split("/"):
            raise ValueError(f"files[{i}].path {p!r} must be a plain relative path")
        if p in seen:
            raise ValueError(f"files[{i}].path {p!r} is listed twice")
        seen.add(p)
        size = e.get("size")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError(f"files[{i}].size must be a non-negative integer, got {size!r}")
        sha = e.get("sha256")
        if not isinstance(sha, str) or not SHA256.match(sha):
            raise ValueError(f"files[{i}].sha256 must be 64 lowercase hex characters")
    return files


def load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        raise ValueError(f"cannot read {path}: {e}") from e


def check_dir(root, files, sizes_only=False, strict=False):
    """Compare a local pack dir with manifest entries. Returns (problems, extras)."""
    problems = []
    for e in files:
        full = os.path.join(root, e["path"])
        if not os.path.isfile(full):
            problems.append(f"MISSING {e['path']}")
            continue
        have = os.path.getsize(full)
        if have != e["size"]:
            problems.append(f"SIZE {e['path']} have {have} want {e['size']}")
        elif not sizes_only and sha256_file(full) != e["sha256"]:
            problems.append(f"SHA256 {e['path']}")
    listed = {e["path"] for e in files}
    extras = [f"EXTRA {p}" for p in walk_pack(root) if p not in listed]
    if strict:
        problems += extras
    return problems, extras


def compare_hub(tree, files, ignore=("README.md", ".gitattributes")):
    """Compare a Hub tree listing with manifest entries. Returns a list of problems."""
    if not isinstance(tree, list):
        raise ValueError("tree must be the JSON list the Hub's tree endpoint returns")
    hub = {}
    for x in tree:
        if not isinstance(x, dict) or "path" not in x:
            raise ValueError("tree entries must be objects with a 'path'")
        if x.get("type") == "file":
            hub[x["path"]] = x
    problems = []
    for e in files:
        x = hub.get(e["path"])
        if x is None:
            problems.append(f"MISSING {e['path']}")
            continue
        lfs = x.get("lfs") or {}
        size = lfs.get("size", x.get("size"))
        if size != e["size"]:
            problems.append(f"SIZE {e['path']} hub {size} want {e['size']}")
        elif lfs and lfs.get("oid") != e["sha256"]:
            problems.append(f"SHA256 {e['path']} hub {lfs.get('oid')}")
    listed = {e["path"] for e in files}
    problems += [f"EXTRA {p}" for p in sorted(hub) if p not in listed and p not in ignore]
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("make", help="hash a pack dir into a manifest")
    a.add_argument("dir")
    a.add_argument("-o", "--output", help="write here instead of stdout")
    a.add_argument("--repo")
    a.add_argument("--revision")
    c = sub.add_parser("check", help="verify a local pack dir against a manifest")
    c.add_argument("dir")
    c.add_argument("manifest")
    c.add_argument("--sizes-only", action="store_true")
    c.add_argument("--strict", action="store_true")
    h = sub.add_parser("hub", help="compare a saved Hub tree listing with a manifest")
    h.add_argument("tree")
    h.add_argument("manifest")
    h.add_argument("--ignore", default="README.md,.gitattributes", help="comma-separated paths the Hub may add")
    args = ap.parse_args(argv)

    try:
        if args.cmd == "make":
            if not os.path.isdir(args.dir):
                raise ValueError(f"{args.dir} is not a directory")
            text = json.dumps(make_manifest(args.dir, args.repo, args.revision), indent=1) + "\n"
            if args.output:
                with open(args.output, "w") as f:
                    f.write(text)
            else:
                sys.stdout.write(text)
            return 0
        files = validate_manifest(load_json(args.manifest))
        if args.cmd == "check":
            problems, extras = check_dir(args.dir, files, args.sizes_only, args.strict)
            if not args.strict:
                for x in extras:
                    print(x, "(not in the manifest)")
        else:
            ignore = tuple(x for x in args.ignore.split(",") if x)
            problems = compare_hub(load_json(args.tree), files, ignore)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    for p in problems:
        print(p)
    total = sum(e["size"] for e in files)
    print(f"{'OK' if not problems else 'FAIL'} {len(files)} files, {total / 1e9:.2f} GB, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
