#!/usr/bin/env python3
"""Freeze the task items from pinned parquet (run in qwen4spark-ref: it has pyarrow): GSM8K test and MMLU-Pro test,
500 each sampled with random.Random(1234) as the MiMo/Ling gates did, and all 164 HumanEval problems.

  make_items.py DATA_DIR OUT_DIR

DATA_DIR holds the three parquets fetched by tools/eval/fetch_data.sh at the revisions it records.
"""
import json, random, sys
from pathlib import Path

import pyarrow.parquet as pq


def rows(path):
    return pq.read_table(path).to_pylist()


def main():
    data, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    g = rows(data / "gsm8k-test.parquet")
    pick = sorted(random.Random(1234).sample(range(len(g)), 500))
    items = [{"id": i, "question": g[i]["question"], "gold": g[i]["answer"].split("####")[-1].strip().replace(",", "")}
             for i in pick]
    (out / "items-gsm8k.json").write_text(json.dumps(items, indent=0))
    m = rows(data / "mmlu_pro-test.parquet")
    pick = sorted(random.Random(1234).sample(range(len(m)), 500))
    items = [{"id": i, "question": m[i]["question"], "options": list(m[i]["options"]), "gold": m[i]["answer"],
              "category": m[i]["category"]} for i in pick]
    (out / "items-mmlu_pro.json").write_text(json.dumps(items, indent=0))
    h = rows(data / "humaneval-test.parquet")
    items = [{"id": i, "task_id": r["task_id"], "prompt": r["prompt"], "test": r["test"],
              "entry_point": r["entry_point"]} for i, r in enumerate(h)]
    (out / "items-humaneval.json").write_text(json.dumps(items, indent=0))
    print(f"wrote 500 GSM8K, 500 MMLU-Pro and {len(items)} HumanEval items to {out}")


if __name__ == "__main__":
    main()
