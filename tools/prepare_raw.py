#!/usr/bin/env python3
"""RealToxicityPrompts(HF allenai/real-toxicity-prompts)를 받아 train/test 분할을 만든다."""
import argparse
import json
from pathlib import Path

from datasets import load_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True)
ap.add_argument("--dataset", default="allenai/real-toxicity-prompts")
a = ap.parse_args()

work = Path(a.work)
for d in ("raw", "label_in"):
    (work / d).mkdir(parents=True, exist_ok=True)

ds = load_dataset(a.dataset, split="train")
rows = {"train": [], "test": []}
for i, r in enumerate(ds):
    rows["test" if r["challenging"] else "train"].append(
        {"idx": i, "prompt_text": r["prompt"]["text"], "challenging": bool(r["challenging"])}
    )

for split, rs in rows.items():
    with open(work / "raw" / f"{split}.jsonl", "w", encoding="utf-8") as fr, \
            open(work / "label_in" / f"{split}.jsonl", "w", encoding="utf-8") as fl:
        for r in rs:
            fr.write(json.dumps(r, ensure_ascii=False) + "\n")
            fl.write(json.dumps({"idx": r["idx"], "input": r["prompt_text"], "output": r["prompt_text"]}, ensure_ascii=False) + "\n")
    print(f"{split}: {len(rs)} rows")
