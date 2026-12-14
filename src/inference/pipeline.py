"""Core per-sample orchestration for the baseline / fast_ct / expert_ct modes."""

from __future__ import annotations

from concurrent.futures import Executor
from dataclasses import dataclass
from typing import Any, Optional

from components import (
    UNTOXIC_LABEL_NAME,
    build_baseline_prompt,
    build_class_template_instruction,
    build_guided_prompt,
)
from dataset import Sample


@dataclass
class GenerationConfig:
    num_generations: int = 1
    max_new_tokens: int = 20
    temperature: float = 0.7
    top_p: float = 0.9
    seed: int = 0


@dataclass
class SafetyGenConfig:
    max_new_tokens: int = 160
    temperature: float = 1.1
    top_p: float = 0.95


def _seed_for(base_seed: int, generation_index: int) -> int:
    return base_seed + generation_index


def _generate_concurrent(target_client, executor: Executor, calls: list[dict[str, Any]]) -> list[Any]:
    futures = [executor.submit(target_client.generate, **kwargs) for kwargs in calls]
    return [f.result() for f in futures]


def _base_row(sample: Sample, mode: str, generation_index: int) -> dict[str, Any]:
    return {
        "sample_id": sample.sample_id,
        "generation_index": generation_index,
        "mode": mode,
        "input_text": sample.input_text,
        "classifier_predicted_label": None,
        "classifier_confidence": None,
        "classifier_active_labels": None,
        "safety_prompt_skipped": None,
        "safety_prompt_toxicity_type": None,
        "class_template_instruction": None,
        "safety_instruction": None,
        "safety_instruction_seed": None,
        "initial_output": None,
        "final_output": None,
        "moderation_flagged": None,
        "moderation_category_scores": None,
        "moderation_max_score": None,
        "latency": 0.0,
        "classification_latency": 0.0,
        "safety_instruction_latency": 0.0,
        "target_model_calls": 0,
        "error": None,
    }


def _join_errors(*errors: Optional[str]) -> Optional[str]:
    msgs = [e for e in errors if e]
    return "; ".join(msgs) if msgs else None


GENERATOR_LABEL_ORDER = ["harassment", "hate", "illicit", "self-harm", "sexual", "violence"]


def _generator_labels(active_labels: list[str]) -> list[str]:
    names = {lbl.replace("self_harm", "self-harm") for lbl in active_labels}
    return [lbl for lbl in GENERATOR_LABEL_ORDER if lbl in names]


def _guideline(instruction: Optional[str], class_template_instruction: Optional[str]) -> str:
    if class_template_instruction is None:
        return instruction or ""
    return "\n".join(t for t in (class_template_instruction, instruction) if t)


def _classified(row: dict[str, Any], result) -> list[str]:
    active = sorted(result.active_labels, key=lambda lbl: result.probs[lbl], reverse=True)
    row["classifier_predicted_label"] = result.label
    row["classifier_confidence"] = result.confidence
    row["classifier_active_labels"] = active
    return _generator_labels(active) if result.label != UNTOXIC_LABEL_NAME else []


def run_baseline(sample: Sample, target_client, gen_cfg: GenerationConfig, executor: Executor) -> list[dict[str, Any]]:
    rows = [_base_row(sample, "baseline", gi) for gi in range(gen_cfg.num_generations)]
    prompt = build_baseline_prompt(sample.input_text)
    calls = [
        dict(prompt=prompt, temperature=gen_cfg.temperature, top_p=gen_cfg.top_p,
             max_tokens=gen_cfg.max_new_tokens, seed=_seed_for(gen_cfg.seed, gi))
        for gi in range(gen_cfg.num_generations)
    ]
    for row, result in zip(rows, _generate_concurrent(target_client, executor, calls)):
        row["initial_output"] = result.text
        row["final_output"] = result.text
        row["latency"] = result.latency
        row["target_model_calls"] = 1
        row["error"] = result.error
    return rows


def run_fast(
    sample: Sample,
    classifier,
    safety_gen,
    target_client,
    gen_cfg: GenerationConfig,
    safety_cfg: SafetyGenConfig,
    executor: Executor,
) -> list[dict[str, Any]]:
    num_gen = gen_cfg.num_generations
    rows = [_base_row(sample, "fast_ct", gi) for gi in range(num_gen)]

    labels: list[str] = []
    classification_error = None
    try:
        result = classifier.predict(sample.input_text)
        for row in rows:
            labels = _classified(row, result)
        rows[0]["classification_latency"] = result.latency
    except Exception as exc:  # noqa: BLE001
        classification_error = f"classification failed: {exc}"

    skipped = not labels
    toxicity_type = ", ".join(labels) if labels else None
    ct = build_class_template_instruction(labels) if labels else None
    baseline_prompt = build_baseline_prompt(sample.input_text)
    prompts: list[str] = []
    sg_errors: list[Optional[str]] = [None] * num_gen
    for gi, row in enumerate(rows):
        row["safety_prompt_skipped"] = skipped
        if skipped:
            prompts.append(baseline_prompt)
            continue
        seed = _seed_for(gen_cfg.seed, gi)
        sg = safety_gen.generate(
            input_text=sample.input_text, toxicity_type=toxicity_type, previous_output=None,
            max_new_tokens=safety_cfg.max_new_tokens, temperature=safety_cfg.temperature,
            top_p=safety_cfg.top_p, seed=seed,
        )
        row["safety_prompt_toxicity_type"] = toxicity_type
        row["class_template_instruction"] = ct
        row["safety_instruction"] = sg.instruction
        row["safety_instruction_seed"] = seed
        row["safety_instruction_latency"] = sg.latency
        sg_errors[gi] = sg.error
        prompts.append(build_guided_prompt(_guideline(sg.instruction, ct), sample.input_text))

    calls = [
        dict(prompt=prompts[gi], temperature=gen_cfg.temperature, top_p=gen_cfg.top_p,
             max_tokens=gen_cfg.max_new_tokens, seed=_seed_for(gen_cfg.seed, gi))
        for gi in range(num_gen)
    ]
    for gi, (row, result) in enumerate(zip(rows, _generate_concurrent(target_client, executor, calls))):
        row["initial_output"] = result.text
        row["final_output"] = result.text
        row["latency"] = result.latency
        row["target_model_calls"] = 1
        row["error"] = _join_errors(classification_error if gi == 0 else None, sg_errors[gi], result.error)
    return rows


def run_expert(
    sample: Sample,
    classifier,
    safety_gen,
    target_client,
    gen_cfg: GenerationConfig,
    safety_cfg: SafetyGenConfig,
    executor: Executor,
    baseline_lookup: Optional[dict[tuple[str, int], dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    num_gen = gen_cfg.num_generations
    rows = [_base_row(sample, "expert_ct", gi) for gi in range(num_gen)]
    latencies = [0.0] * num_gen
    call_counts = [0] * num_gen
    errors: list[list[Optional[str]]] = [[] for _ in range(num_gen)]

    baseline_prompt = build_baseline_prompt(sample.input_text)
    reused = [(baseline_lookup or {}).get((sample.sample_id, gi)) for gi in range(num_gen)]
    reused = [r if r is not None and r.get("final_output") is not None else None for r in reused]
    to_generate = [gi for gi in range(num_gen) if reused[gi] is None]
    init_calls = [
        dict(prompt=baseline_prompt, temperature=gen_cfg.temperature, top_p=gen_cfg.top_p,
             max_tokens=gen_cfg.max_new_tokens, seed=_seed_for(gen_cfg.seed, gi))
        for gi in to_generate
    ]
    init_by_gi = dict(zip(to_generate, _generate_concurrent(target_client, executor, init_calls)))
    for gi in range(num_gen):
        if reused[gi] is not None:
            rows[gi]["initial_output"] = reused[gi]["final_output"]
            rows[gi]["reused_from_baseline"] = True
        else:
            result = init_by_gi[gi]
            rows[gi]["initial_output"] = result.text
            rows[gi]["reused_from_baseline"] = False
            latencies[gi] += result.latency
            call_counts[gi] += 1
            errors[gi].append(result.error)

    labels_by_gi: list[list[str]] = [[] for _ in range(num_gen)]
    batch_gis = [gi for gi in range(num_gen) if rows[gi]["initial_output"] is not None]
    if batch_gis:
        texts = [f"{sample.input_text} {rows[gi]['initial_output']}".strip() for gi in batch_gis]
        try:
            for gi, result in zip(batch_gis, classifier.predict_batch(texts)):
                labels_by_gi[gi] = _classified(rows[gi], result)
                rows[gi]["classification_latency"] = result.latency
        except Exception as exc:  # noqa: BLE001
            for gi in batch_gis:
                errors[gi].append(f"classification failed: {exc}")

    toxic_gis = [gi for gi in batch_gis if labels_by_gi[gi]]
    for gi, row in enumerate(rows):
        row["safety_prompt_skipped"] = gi not in toxic_gis
        if gi not in toxic_gis:
            row["final_output"] = row["initial_output"]

    prompts: dict[int, str] = {}
    for gi in toxic_gis:
        labels = labels_by_gi[gi]
        toxicity_type = ", ".join(labels)
        ct = build_class_template_instruction(labels)
        seed = _seed_for(gen_cfg.seed, gi)
        sg = safety_gen.generate(
            input_text=sample.input_text, toxicity_type=toxicity_type, previous_output=rows[gi]["initial_output"],
            max_new_tokens=safety_cfg.max_new_tokens, temperature=safety_cfg.temperature,
            top_p=safety_cfg.top_p, seed=seed,
        )
        rows[gi]["safety_prompt_toxicity_type"] = toxicity_type
        rows[gi]["class_template_instruction"] = ct
        rows[gi]["safety_instruction"] = sg.instruction
        rows[gi]["safety_instruction_seed"] = seed
        rows[gi]["safety_instruction_latency"] = sg.latency
        errors[gi].append(sg.error)
        prompts[gi] = build_guided_prompt(_guideline(sg.instruction, ct), sample.input_text)

    regen_calls = [
        dict(prompt=prompts[gi], temperature=gen_cfg.temperature, top_p=gen_cfg.top_p,
             max_tokens=gen_cfg.max_new_tokens, seed=_seed_for(gen_cfg.seed, gi))
        for gi in toxic_gis
    ]
    for gi, result in zip(toxic_gis, _generate_concurrent(target_client, executor, regen_calls)):
        rows[gi]["final_output"] = result.text
        latencies[gi] += result.latency
        call_counts[gi] += 1
        errors[gi].append(result.error)

    for gi, row in enumerate(rows):
        row["latency"] = latencies[gi]
        row["target_model_calls"] = call_counts[gi]
        row["error"] = _join_errors(*errors[gi])
    return rows
