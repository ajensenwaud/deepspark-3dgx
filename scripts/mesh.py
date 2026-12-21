#!/usr/bin/env python3
"""Plan each rank's RoCE links on a switchless mesh: one ConnectX-7 port to each neighbour, paired by IPv4 /24.

Usage: mesh.py HOST0 HOST1 ...   (one ssh target a rank; '-' is this host)
Prints shell assignments for every rank r: R<r>_HCA (TF_TP_ROCE_HCA, name:gid a neighbour, in peer order),
R<r>_NCCL (NCCL_IB_HCA), R<r>_MASTER (rank 0's address on the /24 it shares with r), R<r>_TO<p> (rank p's address
on the link from r, for bulk copies). Read-only: /sys and ip.
"""
import json
import subprocess
import sys

PROBE = r"""
import json, os, subprocess
out = []
for a in json.loads(subprocess.check_output(["ip", "-j", "-4", "addr"])):
    dev = a["ifname"]
    ib = f"/sys/class/net/{dev}/device/infiniband"
    if a.get("operstate") != "UP" or not os.path.isdir(ib):
        continue
    hca = sorted(os.listdir(ib))[0]
    for x in a.get("addr_info", []):
        ip = x["local"]
        want = ":ffff:" + "%02x%02x:%02x%02x" % tuple(int(p) for p in ip.split("."))
        gids = f"/sys/class/infiniband/{hca}/ports/1"
        for g in sorted(os.listdir(gids + "/gids"), key=int):
            try:
                kind = open(f"{gids}/gid_attrs/types/{g}").read()
            except OSError:
                continue
            if open(f"{gids}/gids/{g}").read().strip().endswith(want) and "v2" in kind:
                out.append({"dev": dev, "hca": hca, "ip": ip, "gid": int(g)})
print(json.dumps(out))
"""


def probe(host):
    cmd = ["python3", "-c", PROBE] if host == "-" else ["ssh", "-o", "BatchMode=yes", host, "python3", "-"]
    r = subprocess.run(cmd, input=None if host == "-" else PROBE, capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def net(ip):
    return ip.rsplit(".", 1)[0]


def main():
    hosts = sys.argv[1:]
    if len(hosts) < 2:
        sys.exit(__doc__)
    ports = [probe(h) for h in hosts]
    for r, mine in enumerate(ports):
        hcas, nccl, to = [], [], []
        for p, theirs in enumerate(ports):
            if p == r:
                continue
            shared = sorted((m for m in mine if any(net(m["ip"]) == net(t["ip"]) for t in theirs)), key=lambda m: m["ip"])
            if not shared:
                sys.exit(f"rank {r} ({hosts[r]}) has no port on a /24 rank {p} ({hosts[p]}) also has")
            hcas.append(f"{shared[0]['hca']}:{shared[0]['gid']}")
            nccl.append(shared[0]["hca"])
            to.append(f"R{r}_TO{p}=" + next(t["ip"] for t in theirs if net(t["ip"]) == net(shared[0]["ip"])))
        if r == 0:
            master = sorted(ports[0], key=lambda m: m["ip"])
            master = next(m["ip"] for m in master if any(net(m["ip"]) == net(t["ip"]) for t in ports[1]))
        else:
            master = next(m["ip"] for m in sorted(ports[0], key=lambda m: m["ip"])
                          if any(net(m["ip"]) == net(t["ip"]) for t in mine))
        print(f"R{r}_HCA={','.join(hcas)} R{r}_NCCL={','.join(nccl)} R{r}_MASTER={master} {' '.join(to)}")


if __name__ == "__main__":
    main()
