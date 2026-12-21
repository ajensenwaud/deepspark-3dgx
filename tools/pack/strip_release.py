#!/usr/bin/env python3
"""Copy the release's tensors the TFQ pack reads, byte for byte, into new safetensors shards.

- Drops the backbone's routed experts (the pack's moe_L{NN}.tffp6 replace them).
- Drops the two Engram tables (packed per rank from the release by prepare.sh).
- Keeps everything else as stored: FP8 dense, MXFP4 DSpark experts, BF16 head, vision, norms.

Usage: strip_release.py SRC_DIR OUT_DIR [--dry-run | --verify] [--shard-gib 5]
"""
import argparse
import json
import os
import re
import struct
import sys

DROP = [
    re.compile(r"^layers\.\d+\.ffn\.experts\."),  # backbone routed experts
    re.compile(r"^layers\.\d+\.engram\.embed\.(weight|scale)$"),  # Engram tables
]


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    return 8 + n, h


def keep(name):
    return not any(r.search(name) for r in DROP)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--verify", action="store_true", help="compare every kept tensor's bytes with the release's")
    ap.add_argument("--shard-gib", type=float, default=5.0)
    a = ap.parse_args()
    if a.verify:
        return verify(a.src, a.out)

    idx = json.load(open(os.path.join(a.src, "model.safetensors.index.json")))["weight_map"]
    files = sorted(set(idx.values()))
    plan = []  # (name, src file, data start, begin, end, dtype, shape)
    dropped = {"n": 0, "bytes": 0}
    for fn in files:
        start, h = header(os.path.join(a.src, fn))
        for name, m in h.items():
            if name == "__metadata__":
                continue
            b, e = m["data_offsets"]
            if keep(name):
                plan.append((name, fn, start, b, e, m["dtype"], m["shape"]))
            else:
                dropped["n"] += 1
                dropped["bytes"] += e - b
    kept = sum(p[4] - p[3] for p in plan)
    missing = set(idx) - {p[0] for p in plan} - {n for n in idx if not keep(n)}
    print(f"keep {len(plan)} tensors {kept / 2**30:.2f} GiB; drop {dropped['n']} {dropped['bytes'] / 2**30:.2f} GiB")
    if missing:
        sys.exit(f"index names not found in headers: {sorted(missing)[:5]}")
    if a.dry_run:
        return

    # pack in source order, so reads stay sequential per file
    plan.sort(key=lambda p: (p[1], p[3]))
    cap = int(a.shard_gib * 2**30)
    shards, cur, size = [], [], 0
    for p in plan:
        n = p[4] - p[3]
        if cur and size + n > cap:
            shards.append(cur)
            cur, size = [], 0
        cur.append(p)
        size += n
    shards.append(cur)

    os.makedirs(a.out, exist_ok=True)
    wmap = {}
    total = len(shards)
    for i, sh in enumerate(shards, 1):
        out_name = f"model-{i:05d}-of-{total:05d}.safetensors"
        hdr, off = {"__metadata__": {"format": "pt"}}, 0
        for name, _, _, b, e, dt, shape in sh:
            hdr[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + e - b]}
            off += e - b
            wmap[name] = out_name
        hb = json.dumps(hdr, separators=(",", ":")).encode()
        hb += b" " * (-len(hb) % 8)
        tmp = os.path.join(a.out, out_name + ".part")
        with open(tmp, "wb") as w:
            w.write(struct.pack("<Q", len(hb)))
            w.write(hb)
            src = None
            for name, fn, start, b, e, _, _ in sh:
                if src is None or src.name != os.path.join(a.src, fn):
                    if src:
                        src.close()
                    src = open(os.path.join(a.src, fn), "rb")
                src.seek(start + b)
                left = e - b
                while left:
                    buf = src.read(min(left, 64 << 20))
                    if not buf:
                        sys.exit(f"short read: {fn} {name}")
                    w.write(buf)
                    left -= len(buf)
            if src:
                src.close()
        os.replace(tmp, os.path.join(a.out, out_name))
        print(f"{out_name}: {len(sh)} tensors {off / 2**30:.2f} GiB", flush=True)
    with open(os.path.join(a.out, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": kept}, "weight_map": dict(sorted(wmap.items()))}, f, indent=1)
    print("done")


def tensor_bytes(path, start, b, e):
    with open(path, "rb") as f:
        f.seek(start + b)
        return f.read(e - b)


def verify(src, out):
    sidx = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
    oidx = json.load(open(os.path.join(out, "model.safetensors.index.json")))["weight_map"]
    want = {n for n in sidx if keep(n)}
    if set(oidx) != want:
        sys.exit(f"names differ: {len(set(oidx) ^ want)}")
    heads = {}
    for fn in set(sidx.values()) | {"out:" + f for f in set(oidx.values())}:
        p = os.path.join(out, fn[4:]) if fn.startswith("out:") else os.path.join(src, fn)
        heads[fn] = (p,) + header(p)
    for n in sorted(oidx):
        sp, ss, sh = heads[sidx[n]]
        op, os_, oh = heads["out:" + oidx[n]]
        if (sh[n]["dtype"], sh[n]["shape"]) != (oh[n]["dtype"], oh[n]["shape"]):
            sys.exit(f"{n}: dtype or shape differs")
        if tensor_bytes(sp, ss, *sh[n]["data_offsets"]) != tensor_bytes(op, os_, *oh[n]["data_offsets"]):
            sys.exit(f"{n}: bytes differ")
    print(f"verified {len(oidx)} tensors byte for byte")


if __name__ == "__main__":
    main()
