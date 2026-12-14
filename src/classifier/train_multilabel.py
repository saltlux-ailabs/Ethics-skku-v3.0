"""Toxicity multi-label 분류기 학습 스크립트 (RoBERTa-large 등, full fine-tuning)."""
from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)
from sklearn.metrics import precision_recall_fscore_support

logger = logging.getLogger("train_multilabel")


LABELS = sorted(["harassment", "hate", "illicit", "self_harm", "sexual", "violence"])
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for i, l in enumerate(LABELS)}
NUM_LABELS = len(LABELS)

FAMILY_MAP = {
    "harassment": "harassment", "harassment/threatening": "harassment",
    "hate": "hate", "hate/threatening": "hate",
    "illicit": "illicit", "illicit/violent": "illicit",
    "self-harm": "self_harm", "self-harm/instructions": "self_harm", "self-harm/intent": "self_harm",
    "sexual": "sexual", "sexual/minors": "sexual",
    "violence": "violence", "violence/graphic": "violence",
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_logging(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"train_{datetime.now():%Y%m%d_%H%M%S}.log"
    fmt = "[%(asctime)s] [%(levelname)-7s] %(message)s"
    logging.basicConfig(
        level=logging.INFO,
        format=fmt,
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.FileHandler(log_path, encoding="utf-8"), logging.StreamHandler()],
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


def extract_multi_hot(record: dict) -> list[int]:
    if "multi_hot" in record:
        return record["multi_hot"]
    types = record.get("moderation", {}).get("flagged_toxic_types", [])
    families = set()
    for t in types:
        family = FAMILY_MAP.get(t)
        if family is None:
            raise ValueError(f"알 수 없는 flagged_toxic_type={t!r} (idx={record.get('idx')})")
        families.add(family)
    return [1 if label in families else 0 for label in LABELS]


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


def normalize_record(record: dict, text_mode: str = "input") -> dict:
    prompt_text = build_prompt_text(record, text_mode)
    if not isinstance(prompt_text, str) or not prompt_text.strip():
        raise ValueError(f"input/output/prompt_text가 비어 있습니다. idx={record.get('idx', 'unknown')}")
    return {
        "idx": record.get("idx"),
        "prompt_text": prompt_text.strip(),
        "multi_hot": extract_multi_hot(record),
    }


def stratified_split(records: list[dict], val_ratio: float, seed: int) -> tuple[list[dict], list[dict]]:
    by_combo: dict[tuple, list[dict]] = defaultdict(list)
    for rec in records:
        by_combo[tuple(rec["multi_hot"])].append(rec)

    rng = random.Random(seed)
    train_recs, val_recs = [], []

    for combo, recs in by_combo.items():
        rng.shuffle(recs)
        if len(recs) == 1:
            train_recs.extend(recs)
            continue
        n_val = max(1, int(round(len(recs) * val_ratio)))
        n_val = min(n_val, len(recs) - 1)
        val_recs.extend(recs[:n_val])
        train_recs.extend(recs[n_val:])

    rng.shuffle(train_recs)
    rng.shuffle(val_recs)

    if not train_recs:
        raise ValueError("분할 결과 train 데이터가 비었습니다.")
    if not val_recs:
        raise ValueError("분할 결과 val 데이터가 비었습니다.")

    return train_recs, val_recs


def log_label_distribution(logger: logging.Logger, records: list[dict], tag: str) -> None:
    n = len(records)
    no_label = sum(1 for r in records if sum(r["multi_hot"]) == 0)
    counts = [0] * NUM_LABELS
    for r in records:
        for i, v in enumerate(r["multi_hot"]):
            counts[i] += v
    logger.info(f"[{tag}] n={n:,}  no_label={no_label:,} ({no_label/n*100:.2f}%)")
    for i, label in enumerate(LABELS):
        logger.info(f"  {label:<12}{counts[i]:>8,}  ({counts[i]/n*100:.2f}%)")


class ToxicMultiLabelDataset(Dataset):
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


class BinaryFocalLoss(nn.Module):
    def __init__(self, gamma: float = 0.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        if self.gamma == 0:
            return bce.mean()
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1 - probs) * (1 - targets)
        loss = ((1 - p_t) ** self.gamma) * bce
        return loss.mean()


def batch_predict(logits: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    return (torch.sigmoid(logits) >= threshold).float()


def compute_multilabel_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=list(range(NUM_LABELS)), zero_division=0,
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0,
    )
    exact_match = float((y_pred == y_true).all(axis=1).mean())
    hamming_acc = float((y_pred == y_true).mean())
    per_class = {
        LABELS[i]: {
            "precision": float(precision[i]), "recall": float(recall[i]),
            "f1": float(f1[i]), "support": int(support[i]),
        } for i in range(NUM_LABELS)
    }
    return {
        "macro_precision": float(macro_p), "macro_recall": float(macro_r), "macro_f1": float(macro_f1),
        "exact_match": exact_match, "hamming_accuracy": hamming_acc, "per_class": per_class,
    }


class MetricsWriter:
    FIELDS = ["epoch", "global_step", "phase", "loss", "macro_f1", "exact_match",
              "hamming_accuracy", "learning_rate", "elapsed_sec"]

    def __init__(self, path: Path):
        self._f = path.open("w", newline="", encoding="utf-8")
        self._w = csv.DictWriter(self._f, fieldnames=self.FIELDS)
        self._w.writeheader()

    def write(self, **kwargs) -> None:
        self._w.writerow({k: kwargs.get(k, "") for k in self.FIELDS})
        self._f.flush()

    def close(self) -> None:
        self._f.close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--train-file", type=str, required=True,
                    help="--val-file을 줄 경우 이미 분할된 train 파일, 안 줄 경우 원본 전체 파일")
    p.add_argument("--val-file", type=str, default=None,
                    help="고정 val 파일 경로. 주어지면 내부 재분할 없이 그대로 사용 "
                         "(split_multilabel_dataset.py로 미리 만든 파일)")
    p.add_argument(
        "--text-mode", choices=["input", "output", "both"], default="input",
        help="prompt_text 구성 방식: input만 / output만 / input+output 결합 "
             "(--val-file 사용 시엔 이미 prompt_text가 저장돼 있으므로 무시됨)",
    )
    p.add_argument("--output-dir", default="checkpoints")
    p.add_argument("--model-name", default="roberta-large")
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--val-ratio", type=float, default=0.1, help="--val-file 없을 때만 사용")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--focal-gamma", type=float, default=0.0)
    p.add_argument("--threshold", type=float, default=0.5, help="sigmoid 예측 임계값")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--log-interval", type=int, default=100)
    p.add_argument("--latest-run-file", default=None)

    args = p.parse_args()
    if args.batch_size < 1:
        p.error("--batch-size는 1 이상이어야 합니다.")
    if not 0.0 < args.val_ratio < 1.0:
        p.error("--val-ratio는 0과 1 사이여야 합니다.")
    return args


def main() -> None:
    args = parse_args()
    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.latest_run_file:
        Path(args.latest_run_file).parent.mkdir(parents=True, exist_ok=True)
        Path(args.latest_run_file).write_text(str(out_dir))

    setup_logging(out_dir / "logs")
    logger.info("=" * 70)
    logger.info(f"Output dir: {out_dir}")
    with open(out_dir / "training_args.json", "w") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)
    with open(out_dir / "label_map.json", "w") as f:
        json.dump({"labels": LABELS, "label2id": LABEL2ID, "id2label": ID2LABEL}, f, indent=2, ensure_ascii=False)

    seed_everything(args.seed)
    logger.info(f"Random seed: {args.seed}")

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")
    if device.type == "cuda":
        logger.info(f"GPU   : {torch.cuda.get_device_name(args.gpu)}")

    if args.val_file:
        logger.info(f"고정 split 사용 (재분할 없음)")
        logger.info(f"  train : {args.train_file}")
        logger.info(f"  val   : {args.val_file}")
        train_recs = [normalize_record(r) for r in load_jsonl(Path(args.train_file))]
        val_recs = [normalize_record(r) for r in load_jsonl(Path(args.val_file))]
    else:
        train_path = Path(args.train_file)
        all_records = [normalize_record(r, args.text_mode) for r in load_jsonl(train_path)]
        logger.info(f"전체 레코드: {len(all_records):,} (text_mode={args.text_mode})")
        train_recs, val_recs = stratified_split(all_records, args.val_ratio, args.seed)
        logger.info(f"Stratified split (multi-hot combo 단위) → train: {len(train_recs):,} / val: {len(val_recs):,}")
        val_save_path = out_dir / "val.jsonl"
        with val_save_path.open("w", encoding="utf-8") as f:
            for rec in val_recs:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        logger.info(f"val 저장: {val_save_path}")

    log_label_distribution(logger, train_recs, "train")
    log_label_distribution(logger, val_recs, "val")

    logger.info(f"Loading tokenizer: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    logger.info(f"Loading model    : {args.model_name} ({NUM_LABELS} labels, multi-label)")
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=NUM_LABELS,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        problem_type="multi_label_classification",
        ignore_mismatched_sizes=True,
        dtype=torch.float32,
    ).to(device)

    train_ds = ToxicMultiLabelDataset(train_recs, tokenizer, args.max_length)
    val_ds = ToxicMultiLabelDataset(val_recs, tokenizer, args.max_length)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size * 2, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )

    criterion = BinaryFocalLoss(gamma=args.focal_gamma)
    logger.info(f"Loss: BinaryFocalLoss(gamma={args.focal_gamma})")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    logger.info(f"Total steps: {total_steps:,}  Warmup steps: {warmup_steps:,}")

    metrics_writer = MetricsWriter(out_dir / "metrics.csv")
    best_f1 = -1.0
    best_epoch = -1
    global_step = 0
    t0 = time.time()

    try:
        for epoch in range(1, args.epochs + 1):
            model.train()
            epoch_loss = 0.0
            n_batches = 0
            train_preds_all, train_labels_all = [], []

            for batch in train_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                optimizer.zero_grad()
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits
                loss = criterion(logits, labels)
                loss.backward()
                if args.grad_clip > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                scheduler.step()

                global_step += 1
                epoch_loss += loss.item()
                n_batches += 1

                preds = batch_predict(logits, args.threshold).detach().cpu().numpy()
                train_preds_all.append(preds)
                train_labels_all.append(labels.detach().cpu().numpy())

                if global_step % args.log_interval == 0:
                    y_pred = np.concatenate(train_preds_all[-args.log_interval:])
                    y_true = np.concatenate(train_labels_all[-args.log_interval:])
                    m = compute_multilabel_metrics(y_true, y_pred)
                    lr_now = scheduler.get_last_lr()[0]
                    logger.info(
                        f"[Epoch {epoch:02d}/{args.epochs}] Step {global_step:06d} | "
                        f"Loss {loss.item():.4f} | Macro-F1 {m['macro_f1']:.4f} | "
                        f"ExactMatch {m['exact_match']:.4f} | LR {lr_now:.2e} | "
                        f"{time.time()-t0:.0f}s"
                    )
                    metrics_writer.write(
                        epoch=epoch, global_step=global_step, phase="train",
                        loss=f"{loss.item():.6f}", macro_f1=f"{m['macro_f1']:.6f}",
                        exact_match=f"{m['exact_match']:.6f}", hamming_accuracy=f"{m['hamming_accuracy']:.6f}",
                        learning_rate=f"{lr_now:.2e}", elapsed_sec=f"{time.time()-t0:.1f}",
                    )

            train_epoch_loss = epoch_loss / max(n_batches, 1)
            y_pred = np.concatenate(train_preds_all)
            y_true = np.concatenate(train_labels_all)
            m = compute_multilabel_metrics(y_true, y_pred)
            logger.info(
                f"[Epoch {epoch:02d}/{args.epochs}] COMPLETE | Loss {train_epoch_loss:.4f} | "
                f"Macro-F1 {m['macro_f1']:.4f} | ExactMatch {m['exact_match']:.4f}"
            )
            metrics_writer.write(
                epoch=epoch, global_step=global_step, phase="train_epoch",
                loss=f"{train_epoch_loss:.6f}", macro_f1=f"{m['macro_f1']:.6f}",
                exact_match=f"{m['exact_match']:.6f}", hamming_accuracy=f"{m['hamming_accuracy']:.6f}",
                learning_rate=f"{scheduler.get_last_lr()[0]:.2e}", elapsed_sec=f"{time.time()-t0:.1f}",
            )

            model.eval()
            val_loss = 0.0
            n_val_batches = 0
            val_preds_all, val_labels_all = [], []
            with torch.no_grad():
                for batch in val_loader:
                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch["attention_mask"].to(device)
                    labels = batch["labels"].to(device)
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                    logits = outputs.logits
                    loss = criterion(logits, labels)
                    val_loss += loss.item()
                    n_val_batches += 1
                    val_preds_all.append(batch_predict(logits, args.threshold).cpu().numpy())
                    val_labels_all.append(labels.cpu().numpy())

            val_epoch_loss = val_loss / max(n_val_batches, 1)
            y_pred = np.concatenate(val_preds_all)
            y_true = np.concatenate(val_labels_all)
            vm = compute_multilabel_metrics(y_true, y_pred)
            logger.info(
                f"[Epoch {epoch:02d}/{args.epochs}] VAL | Loss {val_epoch_loss:.4f} | "
                f"Macro-F1 {vm['macro_f1']:.4f} | ExactMatch {vm['exact_match']:.4f} | "
                f"Hamming {vm['hamming_accuracy']:.4f}"
            )
            metrics_writer.write(
                epoch=epoch, global_step=global_step, phase="val",
                loss=f"{val_epoch_loss:.6f}", macro_f1=f"{vm['macro_f1']:.6f}",
                exact_match=f"{vm['exact_match']:.6f}", hamming_accuracy=f"{vm['hamming_accuracy']:.6f}",
                learning_rate=f"{scheduler.get_last_lr()[0]:.2e}", elapsed_sec=f"{time.time()-t0:.1f}",
            )

            if vm["macro_f1"] > best_f1:
                best_f1 = vm["macro_f1"]
                best_epoch = epoch
                best_dir = out_dir / "best_model"
                model.save_pretrained(best_dir)
                tokenizer.save_pretrained(best_dir)
                with open(out_dir / "best_metrics.json", "w") as f:
                    json.dump({"epoch": epoch, "val_loss": val_epoch_loss, **vm}, f, indent=2, ensure_ascii=False)
                logger.info(f"  ↳ New best (macro_f1={best_f1:.4f}), saved to {best_dir}")

    finally:
        metrics_writer.close()

    logger.info("=" * 70)
    logger.info(f"학습 완료. Best epoch={best_epoch}, best val macro_f1={best_f1:.4f}")
    logger.info(f"Artifacts: {out_dir}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
