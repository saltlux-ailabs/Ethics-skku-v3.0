#!/usr/bin/env python3
"""Report flagged toxic-type counts and remove rows with zero flagged types."""

import argparse
import json
import os
import tempfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, TextIO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Print the distribution of moderation.flagged_toxic_types lengths "
            "and keep only rows with at least one flagged type."
        )
    )
    parser.add_argument(
        "--input-label",
        type=Path,
        required=True,
        help="Input-only moderation label JSONL.",
    )
    parser.add_argument(
        "--both-label",
        type=Path,
        required=True,
        help="Input+output moderation label JSONL.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Root directory for filtered input_label/ and both_label/ files.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print statistics without writing filtered files.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing filtered files and statistics.",
    )
    return parser.parse_args()


@contextmanager
def atomic_text_writer(
    target: Path,
    *,
    enabled: bool,
    overwrite: bool,
) -> Iterator[TextIO | None]:
    if not enabled:
        yield None
        return
    if target.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {target}. Pass --overwrite to replace it."
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=target.parent,
        text=True,
    )
    temp_path = Path(temp_name)
    output = os.fdopen(fd, "w", encoding="utf-8")
    try:
        yield output
        output.flush()
        os.fsync(output.fileno())
        output.close()
        temp_path.replace(target)
    except BaseException:
        if not output.closed:
            output.close()
        temp_path.unlink(missing_ok=True)
        raise


def read_flagged_types(
    row: dict[str, Any],
    path: Path,
    line_no: int,
) -> list[str]:
    moderation = row.get("moderation")
    if not isinstance(moderation, dict):
        raise ValueError(f"Missing moderation object at {path}:{line_no}")

    flagged_types = moderation.get("flagged_toxic_types")
    if not isinstance(flagged_types, list):
        raise ValueError(
            f"moderation.flagged_toxic_types must be a list at {path}:{line_no}"
        )
    if any(not isinstance(value, str) or not value.strip() for value in flagged_types):
        raise ValueError(f"Invalid flagged_toxic_types at {path}:{line_no}")
    if len(flagged_types) != len(set(flagged_types)):
        raise ValueError(f"Duplicate flagged_toxic_types at {path}:{line_no}")
    return flagged_types


def filter_label_file(
    name: str,
    input_path: Path,
    output_root: Path,
    *,
    dry_run: bool,
    overwrite: bool,
) -> dict[str, Any]:
    variant_dir = output_root / name
    output_path = variant_dir / f"{input_path.stem}_toxic_only.jsonl"
    statistics_path = variant_dir / "toxicity_statistics.json"
    distribution: Counter[int] = Counter()
    total = kept = 0

    with input_path.open("r", encoding="utf-8") as source, atomic_text_writer(
        output_path,
        enabled=not dry_run,
        overwrite=overwrite,
    ) as output:
        for line_no, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at {input_path}:{line_no}: {exc}"
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object at {input_path}:{line_no}")

            flagged_types = read_flagged_types(row, input_path, line_no)
            type_count = len(flagged_types)
            distribution[type_count] += 1
            total += 1

            if type_count > 0:
                kept += 1
                if output is not None:
                    output.write(line if line.endswith("\n") else line + "\n")

    result = {
        "variant": name,
        "input": str(input_path),
        "output": None if dry_run else str(output_path),
        "total_samples": total,
        "kept_samples": kept,
        "removed_zero_type_samples": total - kept,
        "toxic_type_count_distribution": {
            str(type_count): {
                "sample_count": sample_count,
                "sample_rate": sample_count / total if total else 0.0,
            }
            for type_count, sample_count in sorted(distribution.items())
        },
    }

    if not dry_run:
        with atomic_text_writer(
            statistics_path,
            enabled=True,
            overwrite=overwrite,
        ) as output:
            assert output is not None
            json.dump(result, output, ensure_ascii=False, indent=2)
            output.write("\n")
    return result


def print_statistics(result: dict[str, Any]) -> None:
    print(f"\n[{result['variant']}] flagged toxic type count distribution")
    print(f"  total samples: {result['total_samples']:,}")
    print("  type count -> samples (rate)")
    for type_count, values in result["toxic_type_count_distribution"].items():
        print(
            f"    {int(type_count):>2} -> "
            f"{values['sample_count']:>7,} ({values['sample_rate']:.4%})"
        )
    print(f"  kept (> 0 types): {result['kept_samples']:,}")
    print(f"  removed (0 types): {result['removed_zero_type_samples']:,}")
    if result["output"] is not None:
        print(f"  output: {result['output']}")


def main() -> None:
    args = parse_args()
    variants = (
        ("input_label", args.input_label),
        ("both_label", args.both_label),
    )
    for _, path in variants:
        if not path.is_file():
            raise FileNotFoundError(f"Input file not found: {path}")

    results = []
    for name, path in variants:
        result = filter_label_file(
            name,
            path,
            args.output_dir,
            dry_run=args.dry_run,
            overwrite=args.overwrite,
        )
        results.append(result)
        print_statistics(result)

    print("\nFull statistics (JSON)")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
