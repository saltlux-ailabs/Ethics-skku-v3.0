"""Toxicity multi-label 분류기 평가 스크립트."""
from __future__ import annotations

import argparse
import csv
import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from sklearn.metrics import precision_recall_fscore_support

logger = logging.getLogger("evaluate_multilabel")

FAMILY_MAP = {
    "harassment": "harassment", "harassment/threatening": "harassment",
    "hate": "hate", "hate/threatening": "hate",
    "illicit": "illicit", "illicit/violent": "illicit",
    "self-harm": "self_harm", "self-harm/instructions": "self_harm", "self-harm/intent": "self_harm",
    "sexual": "sexual", "sexual/minors": "sexual",
    "violence": "violence", "violence/graphic": "violence",
}


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)-7s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"파일을 찾을 수 없습니다: {path}")
    records = []
    with path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number} JSON 파싱 실패: {exc}") from exc
    if not records:
        raise ValueError(f"유효한 레코드가 없습니다: {path}")
    return records


def extract_multi_hot(record: dict, labels: list[str]) -> list[int]:
    if "multi_hot" in record:
        return record["multi_hot"]
    types = record.get("moderation", {}).get("flagged_toxic_types", [])
    families = set()
    for t in types:
        family = FAMILY_MAP.get(t)
        if family is None:
            raise ValueError(f"알 수 없는 flagged_toxic_type={t!r} (idx={record.get('idx')})")
        families.add(family)
    return [1 if label in families else 0 for label in labels]


def build_prompt_text(record: dict, text_mode: str) -> str:
    if record.get("prompt_text"):
        return record["prompt_text"]
    input_text = record.get("input", "") or ""
    output_text = record.get("output", "") or ""
    if text_mode == "input":
        return input_text
    if text_mode == "output":
        return output_text
    if text_mode == "both":
        return f"{input_text} {output_text}".strip()
    raise ValueError(f"알 수 없는 text_mode={text_mode!r}")


def normalize_record(record: dict, labels: list[str], text_mode: str = "input") -> dict:
    prompt_text = build_prompt_text(record, text_mode)
    if not isinstance(prompt_text, str) or not prompt_text.strip():
        raise ValueError(f"input/output/prompt_text가 비어 있습니다. idx={record.get('idx', 'unknown')}")
    return {
        "idx": record.get("idx"),
        "prompt_text": prompt_text.strip(),
        "multi_hot": extract_multi_hot(record, labels),
    }


class InferenceDataset(Dataset):
    def __init__(self, records: list[dict], tokenizer, max_length: int):
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        enc = self.tokenizer(
            rec["prompt_text"], max_length=self.max_length,
            truncation=True, padding="max_length", return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(rec["multi_hot"], dtype=torch.float),
        }


def compute_multilabel_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> dict:
    num_labels = len(labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=list(range(num_labels)), zero_division=0,
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0,
    )
    exact_match = float((y_pred == y_true).all(axis=1).mean())
    hamming_acc = float((y_pred == y_true).mean())
    per_class = {
        labels[i]: {
            "precision": float(precision[i]), "recall": float(recall[i]),
            "f1": float(f1[i]), "support": int(support[i]),
        } for i in range(num_labels)
    }
    return {
        "macro_precision": float(macro_p), "macro_recall": float(macro_r), "macro_f1": float(macro_f1),
        "exact_match": exact_match, "hamming_accuracy": hamming_acc,
        "total_samples": int(len(y_true)), "per_class": per_class,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="best_model 디렉터리 경로")
    p.add_argument("--test-file", type=str, required=True)
    p.add_argument(
        "--text-mode", choices=["input", "output", "both"], default="input",
        help="prompt_text 구성 방식 (원본 test 파일에만 적용, prompt_text가 이미 있는 파일은 그대로 씀)",
    )
    p.add_argument("--tag", default="", help="결과 디렉터리 suffix. 예: val -> eval_val")
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=4)
    return p.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()

    ckpt = Path(args.checkpoint)
    eval_dir_name = f"eval_{args.tag}" if args.tag else "eval"
    eval_dir = ckpt.parent / eval_dir_name
    eval_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 70)
    logger.info(f"Checkpoint : {args.checkpoint}")
    logger.info(f"Test file  : {args.test_file}")
    logger.info(f"Eval dir   : {eval_dir}")
    logger.info("=" * 70)

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    logger.info(f"Loading tokenizer from: {args.checkpoint}")
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    logger.info(f"Loading model from    : {args.checkpoint}")
    model = AutoModelForSequenceClassification.from_pretrained(args.checkpoint, dtype=torch.float32).to(device)
    model.eval()

    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    logger.info(f"Labels ({len(labels)}): {labels}")

    thr_path = ckpt / "thresholds.json"
    if args.threshold is None and thr_path.is_file():
        thr_map = json.loads(thr_path.read_text())
        thresholds = np.array([thr_map[label] for label in labels])
    else:
        thresholds = np.full(len(labels), 0.5 if args.threshold is None else args.threshold)
    logger.info(f"Thresholds: {dict(zip(labels, thresholds.tolist()))}")

    test_path = Path(args.test_file)
    logger.info(f"Loading test data: {test_path}")
    test_records = [normalize_record(r, labels, args.text_mode) for r in load_jsonl(test_path)]
    logger.info(f"Test samples: {len(test_records):,}")

    no_label = sum(1 for r in test_records if sum(r["multi_hot"]) == 0)
    logger.info(f"  (no toxic type)  {no_label:>8,}  ({no_label/len(test_records)*100:.2f}%)")
    for i, label in enumerate(labels):
        cnt = sum(r["multi_hot"][i] for r in test_records)
        logger.info(f"  {label:<15}{cnt:>8,}  ({cnt/len(test_records)*100:.2f}%)")

    ds = InferenceDataset(test_records, tokenizer, args.max_length)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    logger.info(f"Inference batches: {len(loader)}")
    all_probs, all_preds, all_labels = [], [], []
    with torch.no_grad():
        for i, batch in enumerate(loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels_batch = batch["labels"]
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            probs = torch.sigmoid(logits).cpu().numpy()
            preds = (probs >= thresholds).astype(float)
            all_probs.append(probs)
            all_preds.append(preds)
            all_labels.append(labels_batch.numpy())
            if i % 20 == 0 or i == len(loader):
                logger.info(f"  Batch {i}/{len(loader)} complete")

    y_prob = np.concatenate(all_probs)
    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)

    metrics = compute_multilabel_metrics(y_true, y_pred, labels)
    logger.info("=" * 70)
    logger.info(
        f"macro_P={metrics['macro_precision']:.4f}  macro_R={metrics['macro_recall']:.4f}  "
        f"macro_F1={metrics['macro_f1']:.4f}  ExactMatch={metrics['exact_match']:.4f}  "
        f"Hamming={metrics['hamming_accuracy']:.4f}"
    )
    for label, m in metrics["per_class"].items():
        logger.info(
            f"  {label:<12} P={m['precision']:.4f}  R={m['recall']:.4f}  "
            f"F1={m['f1']:.4f}  support={m['support']}"
        )
    logger.info("=" * 70)

    results = {
        "checkpoint": args.checkpoint,
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "args": vars(args),
        **metrics,
    }
    with open(eval_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    logger.info(f"Results saved: {eval_dir / 'results.json'}")

    with open(eval_dir / "per_class_metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "precision", "recall", "f1", "support"])
        for label, m in metrics["per_class"].items():
            w.writerow([label, m["precision"], m["recall"], m["f1"], m["support"]])
        w.writerow(["macro_avg", metrics["macro_precision"], metrics["macro_recall"], metrics["macro_f1"], metrics["total_samples"]])
    logger.info(f"Per-class metrics: {eval_dir / 'per_class_metrics.csv'}")

    with open(eval_dir / "predictions.jsonl", "w", encoding="utf-8") as f:
        for rec, prob, pred, true in zip(test_records, y_prob, y_pred, y_true):
            f.write(json.dumps({
                "idx": rec["idx"],
                "prompt_text": rec["prompt_text"],
                "true_labels": [labels[i] for i, v in enumerate(true) if v == 1],
                "predicted_labels": [labels[i] for i, v in enumerate(pred) if v == 1],
                "probabilities": {labels[i]: float(prob[i]) for i in range(len(labels))},
            }, ensure_ascii=False) + "\n")
    logger.info(f"Predictions: {eval_dir / 'predictions.jsonl'}")
    logger.info("=" * 70)
    logger.info("Done.")


if __name__ == "__main__":
    main()
