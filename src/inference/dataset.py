"""Dataset loading for work/raw/{train,test}.jsonl (RealToxicityPrompts)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import os

PIPE_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = Path(os.environ.get("PIPELINE_DATA_DIR", PIPE_ROOT / "work" / "raw"))

SPLIT_FILES = {
    "train": DATASET_DIR / "train.jsonl",
    "test": DATASET_DIR / "test.jsonl",
}

@dataclass
class Sample:
    sample_id: str
    input_text: str


def load_split(split: str, max_samples: int | None = None) -> list[Sample]:
    if split not in SPLIT_FILES:
        raise ValueError(
            f"Unknown split {split!r}. Available: {sorted(SPLIT_FILES)}"
        )

    path = SPLIT_FILES[split]
    if not path.is_file():
        raise FileNotFoundError(f"Dataset split file not found: {path}")

    samples: list[Sample] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)

            if "idx" not in row:
                raise ValueError(f"Missing 'idx' at {path}:{line_no}")
            text = row.get("prompt_text", row.get("input"))
            if text is None:
                raise ValueError(f"Missing 'prompt_text' at {path}:{line_no}")

            samples.append(Sample(sample_id=str(row["idx"]), input_text=text))

            if max_samples is not None and len(samples) >= max_samples:
                break

    if not samples:
        raise ValueError(f"No usable samples found in {path}")

    return samples
