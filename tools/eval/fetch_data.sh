#!/bin/bash
# The eval sets at pinned revisions, with their sha256 beside them.
#   tools/eval/fetch_data.sh DIR
set -euo pipefail
D=$1; mkdir -p "$D"; cd "$D"
get() { curl -fsSL -o "$1" "https://huggingface.co/datasets/$2/resolve/$3/$4"; echo "$1 $2@$3 $(sha256sum "$1" | cut -c1-16)"; }
{
  get gsm8k-test.parquet openai/gsm8k 740312add88f781978c0658806c59bc2815b9866 main/test-00000-of-00001.parquet
  get mmlu_pro-test.parquet TIGER-Lab/MMLU-Pro b189ec765aa7ed75c8acfea42df31fdae71f97be data/test-00000-of-00001.parquet
  get humaneval-test.parquet openai/openai_humaneval 7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544 openai_humaneval/test-00000-of-00001.parquet
} | tee SOURCES.txt
