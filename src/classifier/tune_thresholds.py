"""Validation set에서 클래스별 F1이 최대가 되는 임계값을 찾아 checkpoint의 thresholds.json에 저장한다."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from evaluate_multilabel import InferenceDataset, load_jsonl, normalize_record, setup_logging

logger = logging.getLogger("tune_thresholds")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--val-file", required=True)
    p.add_argument("--text-mode", choices=["input", "output", "both"], default="input")
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--grid-step", type=float, default=0.01)
    p.add_argument("--default", type=float, default=0.5)
    return p.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    ckpt = Path(args.checkpoint)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt, dtype=torch.float32).to(device).eval()
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]

    records = [normalize_record(r, labels, args.text_mode) for r in load_jsonl(Path(args.val_file))]
    loader = DataLoader(InferenceDataset(records, tokenizer, args.max_length), batch_size=args.batch_size)
    probs, trues = [], []
    with torch.no_grad():
        for b in loader:
            logits = model(input_ids=b["input_ids"].to(device), attention_mask=b["attention_mask"].to(device)).logits
            probs.append(torch.sigmoid(logits).cpu().numpy())
            trues.append(b["labels"].numpy())
    y_prob, y_true = np.concatenate(probs), np.concatenate(trues)

    grid = np.round(np.arange(args.grid_step, 1.0, args.grid_step), 4)
    thresholds, before, after = {}, [], []
    for i, label in enumerate(labels):
        t, p = y_true[:, i], y_prob[:, i]
        base = f1_score(t, p >= args.default, zero_division=0)
        best_thr, best = args.default, base
        if t.sum() > 0:
            for thr in grid:
                f = f1_score(t, p >= thr, zero_division=0)
                if f > best:
                    best_thr, best = float(thr), f
        thresholds[label] = best_thr
        before.append(base)
        after.append(best)
        logger.info(f"  {label:<12} support={int(t.sum()):>6}  thr={best_thr:.2f}  F1 {base:.4f} -> {best:.4f}")
    logger.info(f"val macro_F1 {np.mean(before):.4f} -> {np.mean(after):.4f}")

    out = ckpt / "thresholds.json"
    with out.open("w") as f:
        json.dump(thresholds, f, indent=2)
    logger.info(f"Saved: {out}")


if __name__ == "__main__":
    main()
