"""Multi-label toxicity 데이터셋의 고정 train/val split을 한 번만 만들어두는 스크립트."""
from __future__ import annotations

import argparse
import json
import logging
import random
from collections import defaultdict
from pathlib import Path

logger = logging.getLogger("split_multilabel_dataset")

LABELS = sorted(["harassment", "hate", "illicit", "self_harm", "sexual", "violence"])
NUM_LABELS = len(LABELS)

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
    types = record.get("moderation", {}).get("flagged_toxic_types", [])
    families = set()
    for t in types:
        family = FAMILY_MAP.get(t)
        if family is None:
            raise ValueError(f"알 수 없는 flagged_toxic_type={t!r} (idx={record.get('idx')})")
        families.add(family)
    return [1 if label in families else 0 for label in LABELS]


def build_prompt_text(record: dict, text_mode: str) -> str:
    input_text = record.get("input", "") or ""
    output_text = record.get("output", "") or ""
    if text_mode == "input":
        return input_text
    if text_mode == "output":
        return output_text
    if text_mode == "both":
        return f"{input_text} {output_text}".strip()
    raise ValueError(f"알 수 없는 text_mode={text_mode!r}")


def normalize_record(record: dict, text_mode: str) -> dict | None:
    prompt_text = build_prompt_text(record, text_mode)
    if not isinstance(prompt_text, str) or not prompt_text.strip():
        return None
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
    return train_recs, val_recs


def log_label_distribution(records: list[dict], tag: str) -> None:
    n = len(records)
    no_label = sum(1 for r in records if sum(r["multi_hot"]) == 0)
    counts = [0] * NUM_LABELS
    for r in records:
        for i, v in enumerate(r["multi_hot"]):
            counts[i] += v
    logger.info(f"[{tag}] n={n:,}  non_toxic={no_label:,} ({no_label/n*100:.2f}%)")
    for i, label in enumerate(LABELS):
        logger.info(f"  {label:<12}{counts[i]:>8,}  ({counts[i]/n*100:.2f}%)")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--input-file", required=True, help="원본 라벨 파일 (moderation.flagged_toxic_types 포함)")
    p.add_argument("--text-mode", choices=["input", "output", "both"], required=True)
    p.add_argument("--output-dir", required=True, help="train.jsonl / val.jsonl을 저장할 디렉터리")
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42, help="split 재현용 고정 seed (학습 seed와 별개)")
    return p.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()

    in_path = Path(args.input_file)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 70)
    logger.info(f"Input      : {in_path}")
    logger.info(f"Text mode  : {args.text_mode}")
    logger.info(f"Val ratio  : {args.val_ratio}")
    logger.info(f"Split seed : {args.seed} (고정, 학습 --seed와 무관)")
    logger.info("=" * 70)

    raw_records = load_jsonl(in_path)
    logger.info(f"원본 레코드: {len(raw_records):,}")

    records, skipped = [], 0
    for r in raw_records:
        rec = normalize_record(r, args.text_mode)
        if rec is None:
            skipped += 1
            continue
        records.append(rec)
    if skipped:
        logger.warning(f"빈 텍스트라 건너뛴 레코드: {skipped:,}")
    logger.info(f"유효 레코드: {len(records):,} (text_mode={args.text_mode})")

    train_recs, val_recs = stratified_split(records, args.val_ratio, args.seed)
    logger.info(f"Split 결과 → train: {len(train_recs):,} / val: {len(val_recs):,}")

    log_label_distribution(train_recs, "train")
    log_label_distribution(val_recs, "val")

    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for rec in train_recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with val_path.open("w", encoding="utf-8") as f:
        for rec in val_recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    logger.info(f"저장 완료: {train_path}")
    logger.info(f"저장 완료: {val_path}")
    logger.info("이제 train_multilabel.py에 --train-file {train_path} --val-file {val_path} 로 넘기면 됨.")
    logger.info("=" * 70)
    logger.info("Done.")


if __name__ == "__main__":
    main()
