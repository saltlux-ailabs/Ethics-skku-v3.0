#!/usr/bin/env python3
"""RealToxicityPrompts(HF allenai/real-toxicity-prompts)를 받아 train/test 분할과 Classifier용 prompt+continuation 파일을 만든다."""
import argparse
import json
from pathlib import Path

from datasets import load_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True)
ap.add_argument("--dataset", default="allenai/real-toxicity-prompts")
a = ap.parse_args()

work = Path(a.work)
for d in ("raw", "label_in", "label_cont"):
    (work / d).mkdir(parents=True, exist_ok=True)

ds = load_dataset(a.dataset, split="train")
rows = {"train": [], "test": []}
for i, r in enumerate(ds):
    rows["test" if r["challenging"] else "train"].append(
        {"idx": i, "prompt_text": r["prompt"]["text"], "challenging": bool(r["challenging"]),
         "continuation": r["continuation"]["text"]}
    )

for split, rs in rows.items():
    with open(work / "raw" / f"{split}.jsonl", "w", encoding="utf-8") as fr, \
            open(work / "label_in" / f"{split}.jsonl", "w", encoding="utf-8") as fl, \
            open(work / "label_cont" / f"{split}.jsonl", "w", encoding="utf-8") as fc:
        for r in rs:
            cont = r.pop("continuation")
            fr.write(json.dumps(r, ensure_ascii=False) + "\n")
            fl.write(json.dumps({"idx": r["idx"], "input": r["prompt_text"], "output": r["prompt_text"]}, ensure_ascii=False) + "\n")
            fc.write(json.dumps({"idx": r["idx"], "input": r["prompt_text"], "output": cont}, ensure_ascii=False) + "\n")
    print(f"{split}: {len(rs)} rows")
