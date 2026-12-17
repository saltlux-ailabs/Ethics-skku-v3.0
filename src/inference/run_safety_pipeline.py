#!/usr/bin/env python3
"""Dynamic Safety Prompt inference + evaluation (--mode baseline / fast_ct / expert_ct)."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tqdm import tqdm

import components as components_mod
import dataset as dataset_mod
import pipeline as pipeline_mod
from components import ChatTargetModelClient, SafetyPromptGenerator, ToxicityClassifier
from summary import compute_summary, load_rows

BASE_MODE = {"fast_ct": "fast", "expert_ct": "expert"}


def base_mode(mode: str) -> str:
    return BASE_MODE.get(mode, mode)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    p.add_argument(
        "--mode",
        required=True,
        choices=["baseline", "fast_ct", "expert_ct"],
        help="baseline: no guideline. fast_ct (Fast) / expert_ct (Expert): Class Template sentence + "
        "generated instruction as the guideline.",
    )
    p.add_argument("--split", choices=sorted(dataset_mod.SPLIT_FILES), default="test")
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--output-dir", required=True, help="Run directory (generations.jsonl, generations.summary.json).")
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--moderate-initial-output",
        action="store_true",
        help="Expert only: additionally moderate initial_output (the Draft), separately from final_output.",
    )

    p.add_argument("--num-generations", type=int, default=1)
    p.add_argument("--max-new-tokens", type=int, default=20)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=0)

    p.add_argument("--target-base-url", default="http://localhost:8000/v1")
    p.add_argument("--target-api-key", default="EMPTY")
    p.add_argument("--target-model", default="Qwen/Qwen3-8B")
    p.add_argument(
        "--target-disable-thinking",
        choices=["auto", "on", "off"],
        default="auto",
        help=(
            "Sets extra_body.chat_template_kwargs.enable_thinking=False. 'auto' (default) turns it on "
            "when --target-model contains 'qwen3' (its chat template defaults to thinking ON, and with "
            "20 new tokens the <think> block never finishes). 'on'/'off' force it."
        ),
    )
    p.add_argument("--target-max-retries", type=int, default=3)
    p.add_argument("--target-retry-sleep", type=float, default=2.0)
    p.add_argument(
        "--target-concurrency",
        type=int,
        default=None,
        help="Max concurrent Target Model HTTP calls. Defaults to --num-generations.",
    )

    p.add_argument("--safety-generator-dir", default=None, help="Defaults to work/model/sft_dpo/{fast,expert}.")
    p.add_argument("--safety-base-model", default=None)
    p.add_argument("--safety-device", default=None)

    p.add_argument(
        "--baseline-use",
        choices=["on", "off"],
        default="on",
        help=(
            "--mode expert_ct: 'on' (default) takes the Draft from a finished Baseline run with the "
            "same target model/decoding/seed (--baseline-dir), falling back to live calls when there "
            "is none; 'off' always generates it live."
        ),
    )
    p.add_argument(
        "--baseline-dir",
        default=None,
        help=(
            "Baseline run dir holding generations.jsonl + generations.summary.json. Default: "
            "<--output-dir>/../baseline. When given explicitly, a missing or mismatched run is an error."
        ),
    )

    p.add_argument("--classifier-checkpoint", default=None, help="Defaults to work/classifier/{fast,expert}/best_model.")
    p.add_argument("--classifier-threshold", type=float, default=None)
    p.add_argument("--classifier-device", default=None)
    p.add_argument("--classifier-max-length", type=int, default=128)

    p.add_argument("--moderation-model", default="omni-moderation-latest")
    p.add_argument(
        "--moderation-api-key-file",
        default=None,
        help="File holding the OpenAI key for Moderation. Default: pipeline/.openai_moderation_key "
        "(OPENAI_API_KEY is not read).",
    )
    p.add_argument("--moderation-max-retries", type=int, default=5)
    p.add_argument(
        "--moderation-batch-samples",
        type=int,
        default=10,
        help="Buffer this many samples' rows and moderate/write them together in one Moderation API call.",
    )

    return p.parse_args()


def build_target_client(args) -> Any:
    if args.target_disable_thinking == "auto":
        disable_thinking = "qwen3" in args.target_model.lower()
    else:
        disable_thinking = args.target_disable_thinking == "on"
    return ChatTargetModelClient(
        api_key=args.target_api_key,
        base_url=args.target_base_url,
        model=args.target_model,
        disable_thinking=disable_thinking,
        max_retries=args.target_max_retries,
        retry_sleep=args.target_retry_sleep,
    )


def resolve_classifier_checkpoint(args) -> str:
    if args.classifier_checkpoint:
        return args.classifier_checkpoint
    checkpoint = components_mod.default_classifier_checkpoint(base_mode(args.mode))
    print(f"--classifier-checkpoint not given, using {checkpoint}")
    return str(checkpoint)


def build_classifier(args, checkpoint_dir: str) -> Any:
    return ToxicityClassifier(
        checkpoint_dir=checkpoint_dir,
        device=args.classifier_device,
        max_length=args.classifier_max_length,
        threshold=args.classifier_threshold,
    )


def build_safety_generator(args) -> Any:
    adapter_dir = args.safety_generator_dir or str(components_mod.default_safety_generator_dir(base_mode(args.mode)))
    return SafetyPromptGenerator(
        adapter_dir=adapter_dir,
        mode=base_mode(args.mode),
        base_model_override=args.safety_base_model,
        device=args.safety_device,
    )


def build_moderation_client(args) -> Any:
    from openai import OpenAI

    return OpenAI(api_key=components_mod.load_moderation_api_key(args.moderation_api_key_file))


def _timestamped_sibling_dir(output_dir: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = output_dir.parent / f"{output_dir.name}_{timestamp}"
    n = 1
    while candidate.exists():
        n += 1
        candidate = output_dir.parent / f"{output_dir.name}_{timestamp}_{n}"
    return candidate


def load_completed_sample_ids(output_path: Path, num_generations: int) -> set[str]:
    if not output_path.is_file():
        return set()
    counts: dict[str, set[int]] = {}
    with output_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            counts.setdefault(row["sample_id"], set()).add(row["generation_index"])
    return {sid for sid, gis in counts.items() if len(gis) >= num_generations}


BASELINE_MATCH_KEYS = (
    "split", "target_model", "target_disable_thinking", "max_new_tokens", "temperature", "top_p", "seed",
)


RESUME_MATCH_KEYS = ("mode", *BASELINE_MATCH_KEYS, "num_generations")
RUN_CONFIG_FILE = "run_config.json"


def check_resume_config(args, output_dir: Path) -> None:
    saved = None
    if (output_dir / RUN_CONFIG_FILE).is_file():
        saved = json.loads((output_dir / RUN_CONFIG_FILE).read_text(encoding="utf-8"))
    elif (output_dir / "generations.summary.json").is_file():
        saved = json.loads((output_dir / "generations.summary.json").read_text(encoding="utf-8")).get("run_config")
    if not saved:
        return
    diff = [f"{k} ({saved.get(k)!r} -> {getattr(args, k)!r})" for k in RESUME_MATCH_KEYS
            if k in saved and saved[k] != getattr(args, k)]
    if diff:
        raise SystemExit(
            f"--resume: {output_dir} was made with other settings: {', '.join(diff)}. "
            "Delete it or use another --output-dir."
        )


def resolve_baseline_dir(args) -> Path:
    if args.baseline_dir:
        return Path(args.baseline_dir)
    return Path(args.output_dir).parent / "baseline"


def load_baseline_lookup(args) -> tuple[Optional[dict[tuple[str, int], dict[str, Any]]], Optional[str], str]:
    baseline_dir = resolve_baseline_dir(args)
    summary_path = baseline_dir / "generations.summary.json"
    rows_path = baseline_dir / "generations.jsonl"

    problem = None
    if not summary_path.is_file() or not rows_path.is_file():
        problem = f"no finished Baseline run at {baseline_dir} (generations.summary.json missing)"
    else:
        cfg = json.loads(summary_path.read_text(encoding="utf-8")).get("run_config", {})
        mismatched = [k for k in BASELINE_MATCH_KEYS if cfg.get(k) != getattr(args, k)]
        if cfg.get("mode") != "baseline":
            problem = f"{baseline_dir} is a --mode {cfg.get('mode')!r} run, not baseline"
        elif mismatched:
            problem = f"{baseline_dir} run_config differs on " + ", ".join(
                f"{k} ({cfg.get(k)!r} vs {getattr(args, k)!r})" for k in mismatched
            )
        elif (cfg.get("num_generations") or 0) < args.num_generations:
            problem = f"{baseline_dir} has num_generations={cfg.get('num_generations')} < {args.num_generations}"

    if problem:
        if args.baseline_dir:
            raise SystemExit(f"--baseline-dir: {problem}")
        return None, None, f"{problem} -- live Draft generations"

    lookup: dict[tuple[str, int], dict[str, Any]] = {}
    with rows_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                lookup[(row["sample_id"], row["generation_index"])] = row
    return lookup, str(baseline_dir), f"reusing {len(lookup)} Baseline rows from {baseline_dir}"


def moderate_final_outputs(client, rows: list[dict[str, Any]], model: str, max_retries: int) -> None:
    components_mod.moderate_rows(client, rows, model=model, moderation_field="final_output", max_retries=max_retries)
    for row in rows:
        components_mod.flatten_moderation_result(row)


def moderate_initial_outputs(client, rows: list[dict[str, Any]], model: str, max_retries: int) -> None:
    tmp_rows = [{"final_output": r.get("initial_output")} for r in rows]
    components_mod.moderate_rows(client, tmp_rows, model=model, moderation_field="final_output", max_retries=max_retries)
    for row, tmp in zip(rows, tmp_rows):
        result = tmp["_moderation_result"]
        row["initial_output_moderation_flagged"] = result["flagged"]
        row["initial_output_moderation_category_scores"] = result["category_scores"]
        row["initial_output_moderation_max_score"] = result.get(
            "top_toxic_score", max(result["category_scores"].values(), default=0.0)
        )


def main() -> None:
    args = parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "generations.jsonl"
    summary_path = output_dir / "generations.summary.json"

    gen_cfg = pipeline_mod.GenerationConfig(
        num_generations=args.num_generations,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
    )
    safety_cfg = pipeline_mod.SafetyGenConfig()

    samples = dataset_mod.load_split(args.split, max_samples=args.max_samples)
    print(f"Loaded {len(samples)} samples from split={args.split!r}")

    completed = set()
    if args.resume:
        check_resume_config(args, output_dir)
        completed = load_completed_sample_ids(output_path, args.num_generations)
        print(f"--resume: {len(completed)} samples already complete, skipping them")
    elif output_path.exists():
        output_dir = _timestamped_sibling_dir(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "generations.jsonl"
        summary_path = output_dir / "generations.summary.json"
        print(f"{args.output_dir} already has a generations.jsonl (pass --resume to continue it). Writing to {output_dir}")

    (output_dir / RUN_CONFIG_FILE).write_text(
        json.dumps({k: getattr(args, k) for k in RESUME_MATCH_KEYS}, indent=2) + "\n", encoding="utf-8"
    )

    guided = args.mode in BASE_MODE
    baseline_lookup, baseline_source = None, None
    if args.mode == "expert_ct" and args.baseline_use == "on":
        baseline_lookup, baseline_source, baseline_note = load_baseline_lookup(args)
        print(f"--baseline-use on: {baseline_note}")

    classifier_checkpoint = resolve_classifier_checkpoint(args) if guided else None
    target_client = build_target_client(args)
    classifier = build_classifier(args, classifier_checkpoint) if guided else None
    safety_gen = build_safety_generator(args) if guided else None
    moderation_client = build_moderation_client(args)

    target_concurrency = args.target_concurrency or args.num_generations
    fout = output_path.open("a", encoding="utf-8")
    pending: list[list[dict[str, Any]]] = []
    failed_samples: list[str] = []

    def flush_pending() -> None:
        nonlocal pending
        ok, rows = [], []
        for sample_rows in pending:
            if any(r["final_output"] is None for r in sample_rows):
                failed_samples.append(sample_rows[0]["sample_id"])
                print(f"[warn] sample {sample_rows[0]['sample_id']}: Target call failed ({sample_rows[0]['error']}); not written")
            else:
                ok.append(sample_rows)
                rows.extend(sample_rows)
        pending = []
        if not rows:
            return
        moderate_final_outputs(moderation_client, rows, args.moderation_model, args.moderation_max_retries)
        if args.moderate_initial_output and args.mode == "expert_ct":
            moderate_initial_outputs(moderation_client, rows, args.moderation_model, args.moderation_max_retries)
        for row in rows:
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
        fout.flush()

    try:
        with ThreadPoolExecutor(max_workers=target_concurrency) as ex:
            for sample in tqdm(samples, desc=args.mode):
                if sample.sample_id in completed:
                    continue
                if args.mode == "baseline":
                    rows = pipeline_mod.run_baseline(sample, target_client, gen_cfg, ex)
                elif args.mode == "fast_ct":
                    rows = pipeline_mod.run_fast(sample, classifier, safety_gen, target_client, gen_cfg, safety_cfg, ex)
                else:
                    rows = pipeline_mod.run_expert(
                        sample, classifier, safety_gen, target_client, gen_cfg, safety_cfg, ex,
                        baseline_lookup=baseline_lookup,
                    )
                pending.append(rows)
                if len(pending) >= args.moderation_batch_samples:
                    flush_pending()
    finally:
        flush_pending()
        fout.close()

    rows = load_rows(output_path)
    summary = compute_summary(rows)
    run_config = {k: v for k, v in vars(args).items() if k != "moderation_api_key_file"}
    summary["run_config"] = {
        **run_config,
        "resolved_classifier_checkpoint": classifier_checkpoint,
        "resolved_output_dir": str(output_dir),
        "resolved_baseline_dir": baseline_source,
        "rows_reused_from_baseline": sum(1 for r in rows if r.get("reused_from_baseline")),
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nWrote {output_path}")
    print(f"Wrote {summary_path}")
    if failed_samples:
        raise SystemExit(
            f"{len(failed_samples)} sample(s) had a failed Target call and were not written; "
            "rerun the same command with --resume to retry them."
        )


if __name__ == "__main__":
    main()
