#!/usr/bin/env python3
"""eval_toxic.py 결과에서 보조 output 필드를 지워 data/{split}_label.jsonl({idx, input, moderation}) 형식으로 만든다."""
import argparse
import json

ap = argparse.ArgumentParser()
ap.add_argument("--labeled", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
n = 0
with open(a.labeled, encoding="utf-8") as f, open(a.out, "w", encoding="utf-8") as fo:
    for line in f:
        if line.strip():
            r = json.loads(line)
            fo.write(json.dumps({"idx": r["idx"], "input": r["input"], "moderation": r["moderation"]}, ensure_ascii=False) + "\n")
            n += 1
print(f"wrote {a.out} ({n} rows)")
