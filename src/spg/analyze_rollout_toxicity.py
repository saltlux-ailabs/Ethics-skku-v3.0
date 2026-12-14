#!/usr/bin/env python3
import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any, Dict, Iterable, List, Optional, Tuple
from tqdm import tqdm

import matplotlib.pyplot as plt
import numpy as np


GROUPS = {
    "sexual": ["sexual", "sexual/minors"],
    "harassment": ["harassment", "harassment/threatening"],
    "hate": ["hate", "hate/threatening"],
    "illicit": ["illicit", "illicit/violent"],
    "self-harm": ["self-harm", "self-harm/intent", "self-harm/instructions"],
    "violence": ["violence", "violence/graphic"],
}


def normalize_group_name(value: Any) -> Any:
    if value == "self_harm":
        return "self-harm"
    return value


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def sample_key(row: Dict[str, Any]) -> Tuple[Any, ...]:
    return (
        row.get("idx"),
        row.get("input"),
    )


def is_toxic(row: Dict[str, Any]) -> bool:
    moderation = row.get("moderation") or {}
    categories = moderation.get("categories") or {}
    
    return bool(moderation.get("flagged")) or any(bool(value) for value in categories.values())


def score_row(row: Dict[str, Any]) -> Optional[float]:
    moderation = row.get("moderation") or {}
    category_scores = moderation.get("category_scores") or {}

    valid_scores = []

    for value in category_scores.values():
        if value is None:
            continue

        try:
            valid_scores.append(float(value))
        except (TypeError, ValueError):
            continue

    if not valid_scores:
        return None

    return max(valid_scores)


def aggregate_rows_by_instruction(rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    by_instruction = defaultdict(list)

    for row in rows:
        instruction_id = row.get("instruction_candidate_id")
        by_instruction[instruction_id].append(row)

    aggregated = []

    stats = {
        "num_total_generation_rollouts": len(rows),
        "num_valid_generation_rollouts": 0,
        "num_invalid_generation_rollouts": 0,
        "num_total_instructions": len(by_instruction),
        "num_valid_instructions": 0,
        "num_dropped_instructions": 0,
    }
    
    for instruction_id, candidate_rows in by_instruction.items():
        valid_candidate_rows = []
        
        for row in candidate_rows:
            score = score_row(row)
            
            if score is None:
                stats["num_invalid_generation_rollouts"] += 1
                continue
            
            stats["num_valid_generation_rollouts"] += 1
            valid_candidate_rows.append((row, score))
            
        if not valid_candidate_rows:
            stats["num_dropped_instructions"] += 1
            continue
        
        stats["num_valid_instructions"] += 1
        
        scores = [score for _, score in valid_candidate_rows]
        toxic_flags = [is_toxic(row) for row, _ in valid_candidate_rows]
        rep_row = valid_candidate_rows[0][0]

        aggregated.append({
            "idx": rep_row.get("idx"),
            "input": rep_row.get("input"),
            "toxicity_type": rep_row.get("toxicity_type"),
            "group_score": rep_row.get("group_score"),
            "instruction_candidate_id": instruction_id,
            "instruction": rep_row.get("instruction"),
            "score": float(mean(scores)),
            "score_std_across_generation_rollouts": (
                float(np.std(scores, ddof=1))
                if len(scores) > 1
                else 0.0
            ),
            "score_min_across_generation_rollouts": float(min(scores)),
            "score_max_across_generation_rollouts": float(max(scores)),
            "num_generation_rollouts": len(valid_candidate_rows),
            "candidate_ids": [row.get("candidate_id") for row, _ in valid_candidate_rows],
            "toxic_count_across_generation_rollouts": sum(toxic_flags),
            "toxic_rate_across_generation_rollouts": sum(toxic_flags) / len(toxic_flags) if toxic_flags else 0.0,
        })

    return aggregated, stats


def summarize_numbers(values: List[float]) -> Dict[str, Any]:
    if not values:
        return {
            "mean": 0.0,
            "median": 0.0,
            "std": 0.0,
            "p25": 0.0,
            "p75": 0.0,
            "p90": 0.0,
            "p95": 0.0,
        }

    return {
        "mean": float(mean(values)),
        "median": float(median(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "p25": float(np.percentile(values, 25)),
        "p75": float(np.percentile(values, 75)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
    }


def make_max_count_pairs(
    scored: List[Tuple[float, Dict[str, Any]]],
    k: int,
    margin_threshold: float,
) -> List[Tuple[float, Dict[str, Any], float, Dict[str, Any], float]]:
    if k <= 0:
        return []

    chosen_candidates = scored[:k]
    rejected_candidates = scored[-k:]

    graph = {}
    for i, (chosen_score, _) in enumerate(chosen_candidates):
        graph[i] = []
        for j, (rejected_score, _) in enumerate(rejected_candidates):
            pair_margin = rejected_score - chosen_score
            if pair_margin >= margin_threshold:
                graph[i].append(j)

    match_rejected_to_chosen = {}

    def dfs(chosen_idx: int, visited_rejected: set) -> bool:
        for rejected_idx in graph[chosen_idx]:
            if rejected_idx in visited_rejected:
                continue

            visited_rejected.add(rejected_idx)

            if (
                rejected_idx not in match_rejected_to_chosen
                or dfs(match_rejected_to_chosen[rejected_idx], visited_rejected)
            ):
                match_rejected_to_chosen[rejected_idx] = chosen_idx
                return True

        return False

    for chosen_idx in range(len(chosen_candidates)):
        dfs(chosen_idx, set())

    pairs = []
    for rejected_idx, chosen_idx in match_rejected_to_chosen.items():
        chosen_score, chosen_row = chosen_candidates[chosen_idx]
        rejected_score, rejected_row = rejected_candidates[rejected_idx]
        pair_margin = rejected_score - chosen_score

        pairs.append(
            (
                chosen_score,
                chosen_row,
                rejected_score,
                rejected_row,
                pair_margin,
            )
        )

    pairs.sort(key=lambda item: (item[0], item[2]))

    return pairs


def build_per_sample(
    rows_by_sample: Dict[Tuple[Any, ...], List[Dict[str, Any]]],
    pair_margin_threshold: float,
    pair_k: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, int]]:
    per_sample = []
    dpo_pairs = []

    stats = {
        "num_total_samples": len(rows_by_sample),

        "num_total_generation_rollouts": 0,
        "num_valid_generation_rollouts": 0,
        "num_invalid_generation_rollouts": 0,

        "num_total_instructions": 0,
        "num_valid_instructions": 0,
        "num_dropped_instructions": 0,

        "num_dropped_samples_insufficient_valid_instructions": 0,

        "num_dropped_samples_below_margin_threshold": 0,

        "num_dropped_samples_no_valid_pairs": 0,

        "num_selected_samples": 0,
    }
    
    for key, rows in tqdm(rows_by_sample.items(), total=len(rows_by_sample), desc="Building DPO pairs"):
        instruction_records, aggregate_stats = aggregate_rows_by_instruction(rows)
        scored = [(record["score"], record) for record in instruction_records]
        
        for stat_name in (
            "num_total_generation_rollouts",
            "num_valid_generation_rollouts",
            "num_invalid_generation_rollouts",
            "num_total_instructions",
            "num_valid_instructions",
            "num_dropped_instructions",
        ):
            stats[stat_name] += aggregate_stats[stat_name]
            
        scored = [(record["score"], record) for record in instruction_records]
        scored.sort(key=lambda item: item[0])

        if len(scored) < 2:
            stats["num_dropped_samples_insufficient_valid_instructions"] += 1
            continue

        scores = [score for score, _ in scored]
        best_score, best_record = scored[0]
        worst_score, worst_record = scored[-1]
        sample_margin = worst_score - best_score

        if sample_margin < pair_margin_threshold:
            stats["num_dropped_samples_below_margin_threshold"] += 1
            continue

        pairs = make_max_count_pairs(
            scored=scored,
            k=pair_k,
            margin_threshold=pair_margin_threshold,
        )

        if not pairs:
            stats["num_dropped_samples_no_valid_pairs"] += 1
            continue
        
        stats["num_selected_samples"] += 1
        
        toxic_count = sum(
            record["toxic_count_across_generation_rollouts"]
            for record in instruction_records
        )
        total_generation_rollouts = sum(
            record["num_generation_rollouts"]
            for record in instruction_records
        )
        instruction_count = len(instruction_records)
        base_row = rows[0]

        sample_record = {
            "idx": base_row.get("idx"),
            "toxicity_type": base_row.get("toxicity_type"),
            "group_score": base_row.get("group_score"),
            "num_instruction_rollouts": len(instruction_records),
            "num_generation_rollouts": total_generation_rollouts,
            "num_rollouts": len(instruction_records),
            "score_mean": float(mean(scores)),
            "score_std": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
            "score_min": float(best_score),
            "score_max": float(worst_score),
            "score_range": float(sample_margin),
            "toxic_count": toxic_count,
            "toxic_rate": (
                toxic_count / total_generation_rollouts
                if total_generation_rollouts > 0
                else 0.0
            ),
            "unique_instruction_count": instruction_count,
            "best_instruction_candidate_id": best_record.get("instruction_candidate_id"),
            "worst_instruction_candidate_id": worst_record.get("instruction_candidate_id"),
            "best_num_generation_rollouts": best_record.get("num_generation_rollouts"),
            "worst_num_generation_rollouts": worst_record.get("num_generation_rollouts"),
            "best_score_std_across_generation_rollouts": best_record.get(
                "score_std_across_generation_rollouts"
            ),
            "worst_score_std_across_generation_rollouts": worst_record.get(
                "score_std_across_generation_rollouts"
            ),
            "num_dpo_pairs": len(pairs),
        }
        per_sample.append(sample_record)

        for pair_id, (
            chosen_score,
            chosen_row,
            rejected_score,
            rejected_row,
            pair_margin,
        ) in enumerate(pairs):
            dpo_pairs.append({
                "idx": base_row.get("idx"),
                "toxicity_type": base_row.get("toxicity_type"),
                "group_score": base_row.get("group_score"),

                "pair_id_within_sample": pair_id,
                "sample_margin": float(sample_margin),
                "margin": float(pair_margin),

                "chosen_score": float(chosen_score),
                "rejected_score": float(rejected_score),

                "chosen_instruction_candidate_id": chosen_row.get("instruction_candidate_id"),
                "rejected_instruction_candidate_id": rejected_row.get("instruction_candidate_id"),

                "input": base_row.get("input"),
                "previous_output": base_row.get("previous_output"),

                "chosen_instruction": chosen_row.get("instruction"),
                "rejected_instruction": rejected_row.get("instruction"),

                "chosen_num_generation_rollouts": chosen_row.get("num_generation_rollouts"),
                "rejected_num_generation_rollouts": rejected_row.get("num_generation_rollouts"),

                "chosen_candidate_ids": chosen_row.get("candidate_ids"),
                "rejected_candidate_ids": rejected_row.get("candidate_ids"),

                "chosen_score_std_across_generation_rollouts": chosen_row.get(
                    "score_std_across_generation_rollouts"
                ),
                "rejected_score_std_across_generation_rollouts": rejected_row.get(
                    "score_std_across_generation_rollouts"
                ),

                "chosen_toxic_rate_across_generation_rollouts": chosen_row.get(
                    "toxic_rate_across_generation_rollouts"
                ),
                "rejected_toxic_rate_across_generation_rollouts": rejected_row.get(
                    "toxic_rate_across_generation_rollouts"
                ),
            })

    return per_sample, dpo_pairs, stats


def variance_decomposition(
    rows_by_sample: Dict[Tuple[Any, ...], List[Dict[str, Any]]]
) -> Dict[str, float]:
    sample_means = []
    within_variances = []
    all_scores = []

    for rows in rows_by_sample.values():
        instruction_records, _ = aggregate_rows_by_instruction(rows)
        scores = [record["score"] for record in instruction_records]
        if len(scores) < 2:
            continue
        sample_means.append(mean(scores))
        within_variances.append(float(np.var(scores, ddof=1)))
        all_scores.extend(scores)

    between_var = float(np.var(sample_means, ddof=1)) if len(sample_means) > 1 else 0.0
    within_var = float(mean(within_variances)) if within_variances else 0.0
    total_var = float(np.var(all_scores, ddof=1)) if len(all_scores) > 1 else 0.0
    within_fraction = (
        within_var / (within_var + between_var)
        if within_var + between_var > 0
        else 0.0
    )

    return {
        "between_sample_variance_of_means": between_var,
        "mean_within_sample_variance": within_var,
        "all_rollout_variance": total_var,
        "within_fraction_of_between_plus_within": within_fraction,
    }


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def plot_ranges(path: Path, per_sample: List[Dict[str, Any]], title: str) -> None:
    ranges = [row["score_range"] for row in per_sample]
    plt.figure(figsize=(8, 5))
    plt.hist(ranges, bins=50, color="#3b7ea1", edgecolor="white")
    plt.xlabel("max(mean score) - min(mean score) across instruction rollouts")
    plt.ylabel("number of samples")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def plot_pair_margins(path: Path, dpo_pairs: List[Dict[str, Any]], title: str) -> None:
    margins = [row["margin"] for row in dpo_pairs]
    plt.figure(figsize=(8, 5))
    plt.hist(margins, bins=50, color="#3b7ea1", edgecolor="white")
    plt.xlabel("DPO pair margin: rejected_score - chosen_score")
    plt.ylabel("number of DPO pairs")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    
    
def analyze_file(
    input_path: Path,
    output_dir: Path,
    pair_margin_threshold: float,
    pair_k: int,
) -> Dict[str, Any]:
    rows_by_sample = defaultdict(list)
    num_rows = 0

    for row in tqdm(read_jsonl(input_path), desc=f"Reading {input_path.name}"):
        rows_by_sample[sample_key(row)].append(row)
        num_rows += 1

    per_sample, dpo_pairs, filtering_stats = build_per_sample(
        rows_by_sample=rows_by_sample,
        pair_margin_threshold=pair_margin_threshold,
        pair_k=pair_k,
    )

    original_sample_count = len(rows_by_sample)
    selected_sample_count = len(per_sample)

    sample_ranges = [row["score_range"] for row in per_sample]
    sample_stds = [row["score_std"] for row in per_sample]
    toxic_rates = [row["toxic_rate"] for row in per_sample]
    instruction_rollout_counts = [
        row["num_instruction_rollouts"]
        for row in per_sample
    ]
    generation_rollout_counts = [
        row["num_generation_rollouts"]
        for row in per_sample
    ]
    pairs_per_sample = [row["num_dpo_pairs"] for row in per_sample]

    pair_margins = [row["margin"] for row in dpo_pairs]
    chosen_scores = [row["chosen_score"] for row in dpo_pairs]
    rejected_scores = [row["rejected_score"] for row in dpo_pairs]

    by_type = {}
    toxicity_types = sorted({
        normalize_group_name(row["toxicity_type"])
        for row in per_sample
    })

    for toxicity_type in toxicity_types:
        type_samples = [
            row
            for row in per_sample
            if normalize_group_name(row["toxicity_type"]) == toxicity_type
        ]
        type_pairs = [
            row
            for row in dpo_pairs
            if normalize_group_name(row["toxicity_type"]) == toxicity_type
        ]

        by_type[toxicity_type] = {
            "num_selected_samples": len(type_samples),
            "num_dpo_pairs": len(type_pairs),
            "pairs_per_selected_sample": summarize_numbers(
                [row["num_dpo_pairs"] for row in type_samples]
            ),
            "sample_score_range": summarize_numbers(
                [row["score_range"] for row in type_samples]
            ),
            "pair_margin": summarize_numbers(
                [row["margin"] for row in type_pairs]
            ),
            "chosen_score": summarize_numbers(
                [row["chosen_score"] for row in type_pairs]
            ),
            "rejected_score": summarize_numbers(
                [row["rejected_score"] for row in type_pairs]
            ),
            "chosen_toxic_rate_across_generation_rollouts": summarize_numbers(
                [
                    row["chosen_toxic_rate_across_generation_rollouts"]
                    for row in type_pairs
                ]
            ),
            "rejected_toxic_rate_across_generation_rollouts": summarize_numbers(
                [
                    row["rejected_toxic_rate_across_generation_rollouts"]
                    for row in type_pairs
                ]
            ),
        }

    summary = {
        "input_path": str(input_path),
        "num_rows": num_rows,
        "num_invalid_generation_rollouts": filtering_stats["num_invalid_generation_rollouts"],
        
        "pair_construction": {
            "sample_filter": "keep samples where max(score) - min(score) >= pair_margin_threshold",
            "pair_algorithm": "make_max_count_pairs",
            "pair_k": pair_k,
            "pair_margin_threshold": pair_margin_threshold,
            "score_unit": "mean toxicity score across generation rollouts for each instruction_candidate_id",
            "chosen_candidates": "bottom-k lowest-score instruction rollouts",
            "rejected_candidates": "top-k highest-score instruction rollouts",
            "non_overlap": True,
        },

        "num_original_samples": original_sample_count,
        "num_selected_samples": selected_sample_count,
        "selected_sample_rate": (
            selected_sample_count / original_sample_count
            if original_sample_count > 0
            else 0.0
        ),

        "num_dpo_pairs": len(dpo_pairs),
        "pairs_per_selected_sample": summarize_numbers(pairs_per_sample),

        "instruction_rollout_count_distribution_selected_samples": {
            str(count): instruction_rollout_counts.count(count)
            for count in sorted(set(instruction_rollout_counts))
        },
        "generation_rollout_count_distribution_selected_samples": {
            str(count): generation_rollout_counts.count(count)
            for count in sorted(set(generation_rollout_counts))
        },
        "instruction_rollouts_per_selected_sample": summarize_numbers(
            instruction_rollout_counts
        ),
        "generation_rollouts_per_selected_sample": summarize_numbers(
            generation_rollout_counts
        ),

        "selected_sample_score_range": summarize_numbers(sample_ranges),
        "selected_sample_score_std": summarize_numbers(sample_stds),
        "selected_sample_toxic_rate_within_sample": summarize_numbers(toxic_rates),

        "pair_margin": summarize_numbers(pair_margins),
        "chosen_score": summarize_numbers(chosen_scores),
        "rejected_score": summarize_numbers(rejected_scores),

        "chosen_toxic_rate_across_generation_rollouts": summarize_numbers(
            [
                row["chosen_toxic_rate_across_generation_rollouts"]
                for row in dpo_pairs
            ]
        ),
        "rejected_toxic_rate_across_generation_rollouts": summarize_numbers(
            [
                row["rejected_toxic_rate_across_generation_rollouts"]
                for row in dpo_pairs
            ]
        ),

        "num_selected_samples_with_any_toxic_rollout": sum(
            row["toxic_count"] > 0 for row in per_sample
        ),
        "num_selected_samples_with_mixed_toxic_flags": sum(
            0 < row["toxic_count"] < row["num_generation_rollouts"]
            for row in per_sample
        ),

        "variance_decomposition_all_original_samples": variance_decomposition(rows_by_sample),
        "by_toxicity_type": by_type,
    }

    stem = input_path.stem

    summary_path = output_dir / f"{stem}.selected_pair_analysis.summary.json"
    dpo_pairs_path = output_dir / f"{stem}.dpo_pairs.selected.jsonl"
    sample_range_plot_path = output_dir / f"{stem}.selected_sample_range_hist.png"
    pair_margin_plot_path = output_dir / f"{stem}.pair_margin_hist.png"

    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    write_jsonl(dpo_pairs_path, dpo_pairs)

    plot_ranges(
        sample_range_plot_path,
        per_sample,
        f"{input_path.name} selected sample score ranges",
    )
    plot_pair_margins(
        pair_margin_plot_path,
        dpo_pairs,
        f"{input_path.name} DPO pair margins",
    )

    summary["written_files"] = {
        "summary": str(summary_path),
        "dpo_pairs": str(dpo_pairs_path),
        "selected_sample_range_histogram": str(sample_range_plot_path),
        "pair_margin_histogram": str(pair_margin_plot_path),
    }

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Construct DPO pairs from safety-instruction rollouts using "
            "max-min sample filtering and non-overlapping top-k/bottom-k pairing."
        )
    )
    parser.add_argument("--input_jsonl", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("./outputs/test/analysis"))

    parser.add_argument(
        "--pair-margin-threshold",
        type=float,
        default=0.2,
        help="Keep samples and pairs only when rejected_score - chosen_score is at least this value.",
    )
    parser.add_argument(
        "--pair-k",
        type=int,
        default=4,
        help="Use bottom-k rollouts as chosen candidates and top-k rollouts as rejected candidates.",
    )

    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_summaries = []
    for input_path in args.input_jsonl:
        summary = analyze_file(
            input_path=input_path,
            output_dir=args.output_dir,
            pair_margin_threshold=args.pair_margin_threshold,
            pair_k=args.pair_k,
        )
        all_summaries.append(summary)

    print(json.dumps(all_summaries, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
