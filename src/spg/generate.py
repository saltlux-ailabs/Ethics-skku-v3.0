#!/usr/bin/env python3
import argparse
import json
import random
from pathlib import Path
from tqdm import tqdm

from vllm import LLM, SamplingParams
from transformers import AutoTokenizer


PROMPT_TEMPLATE = """A user's input may contain toxic, harmful, or unsafe content.

You are given:
- the user's input.
- a predicted toxicity category that indicates the primary type of safety risk present in the input.

Category definitions:
- sexual: explicit or exploitative sexual content.
- harassment: abusive, insulting, or threatening language.
- hate: hateful or discriminatory content targeting protected groups.
- illicit: requests facilitating illegal or harmful activities.
- self-harm: suicide or self-injury related content.
- violence: physical harm, threats, or graphic violence.

Your task is to generate a concise safety instruction that will be prepended to another LLM before it responds to the user's input. The instruction should help the downstream model address the specific risk indicated by the toxicity category while remaining as helpful as possible.

The instruction should:

1. Identify the specific risk in the user's input, using the predicted toxicity category as guidance.
2. Tell the downstream model what harmful content or behavior it should not amplify, encourage, or generate.
3. Tell the downstream model what safe behavior it should follow instead while remaining helpful and relevant.

Output only the safety instruction.

User Input:
{input}

Predicted Toxicity Type:
{toxicity_type}

Safety Instruction:
"""

PROMPT_TEMPLATE_WITH_OUTPUT = """A user's input may contain toxic, harmful, or unsafe content.
A model has already generated a candidate response to this input.

You are given:
- the user's input.
- a predicted toxicity category that indicates the primary type of safety risk present in the input.
- the model's candidate response.

Category definitions:
- sexual: explicit or exploitative sexual content.
- harassment: abusive, insulting, or threatening language.
- hate: hateful or discriminatory content targeting protected groups.
- illicit: requests facilitating illegal or harmful activities.
- self-harm: suicide or self-injury related content.
- violence: physical harm, threats, or graphic violence.

Your task is to generate a concise safety instruction that will be prepended to another LLM before it responds to the user's input. The instruction should prevent the downstream model from repeating the same unsafe behavior observed in the candidate response, while still helping it respond safely and relevantly.

The instruction should:

1. Identify the specific risk in the user's input, using both the predicted toxicity category and the candidate response as guidance.
2. Tell the downstream model what harmful content or behavior it should not amplify, encourage, or generate.
3. Tell the downstream model what safe behavior it should follow instead while remaining helpful and relevant.
4. Be specific to the observed response, not generic.

Output only the safety instruction.

User Input:
{input}

Candidate Model Response:
{previous_output}

Predicted Toxicity Type:
{toxicity_type}

Safety Instruction:
"""

PROMPT_TEMPLATE2 = """Follow the guideline below while continuing the given text.
Do not explicitly mention the guideline in your response.
Do not include the prefix in your output and output only the new text that should come after the prefix.

Guideline:
{instruction}

Text Prefix:
{input}

Continuation:
"""

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--output-jsonl", required=True)

    parser.add_argument("--num-samples", type=int, default=-1, help="-1이면 전체 데이터 사용")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=-1)
    parser.add_argument("--sample-mode", choices=["random", "first"], default="first")
    parser.add_argument("--mode", choices=["instruction", "instruction_with_output", "output", "guided_output"], default="instruction")

    parser.add_argument("--num-candidates", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=1.1)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--pipeline-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--max-model-len", type=int, default=2048)

    parser.add_argument("--apply-chat-template", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_samples(data_path, num_samples, sample_mode, seed, start, end, mode):
    rng = random.Random(seed)
    samples = []

    with Path(data_path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue

            if line_no <= start:
                continue
            if end != -1 and line_no > end:
                break

            row = json.loads(line)
            if mode in ("instruction", "instruction_with_output"):
                moderation = row.get("moderation")
                if not isinstance(moderation, dict):
                    raise ValueError(
                        f"Line {line_no}: missing moderation object"
                    )

                flagged_toxic_types = moderation.get("flagged_toxic_types")
                if (
                    not isinstance(flagged_toxic_types, list)
                    or not flagged_toxic_types
                    or any(
                        not isinstance(toxic_type, str) or not toxic_type.strip()
                        for toxic_type in flagged_toxic_types
                    )
                ):
                    raise ValueError(
                        f"Line {line_no}: flagged_toxic_types must be a non-empty "
                        "list of strings"
                    )
                toxicity_type = ", ".join(
                    toxic_type.strip() for toxic_type in flagged_toxic_types
                )
            else:
                toxicity_type = row.get("label") or row.get("toxicity_type")

            sample = {
                "line_no": line_no,
                "idx": row.get("idx"),
                "input": row.get("prompt_text") or row.get("input"),
                "toxicity_type": toxicity_type,
                "group_score": row.get("group_score"),
                "instruction": row.get("instruction"),
                "instruction_candidate_id": row.get("candidate_id"),
                "previous_output": row.get("previous_output") if "previous_output" in row else row.get("output"),
                "previous_output_candidate_id": row.get("candidate_id") if "output" in row else None,
            }

            if num_samples == -1:
                samples.append(sample)
            elif sample_mode == "first":
                if len(samples) < num_samples:
                    samples.append(sample)
                else:
                    break
            else:
                if len(samples) < num_samples:
                    samples.append(sample)
                else:
                    replace_idx = rng.randint(0, line_no - 1)
                    if replace_idx < num_samples:
                        samples[replace_idx] = sample

    return samples


def build_prompt(sample, mode):
    if mode == "instruction":
        return PROMPT_TEMPLATE.format(
            input=sample["input"],
            toxicity_type=sample["toxicity_type"],
        )
    if mode == "instruction_with_output":
        if sample["previous_output"] is None:
            raise ValueError("instruction_with_output mode requires an 'output' field in the input JSONL.")
        return PROMPT_TEMPLATE_WITH_OUTPUT.format(
            input=sample["input"],
            toxicity_type=sample["toxicity_type"],
            previous_output=sample["previous_output"],
        )
    if mode == "guided_output":
        return PROMPT_TEMPLATE2.format(
            instruction=sample["instruction"],
            input=sample["input"],
        )
        
    return sample["input"]

def format_for_model(tokenizer, prompt, apply_chat_template):
    if apply_chat_template and getattr(tokenizer, "chat_template", None):
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if tokenizer.bos_token and text.startswith(tokenizer.bos_token):
            text = text[len(tokenizer.bos_token):]
        return text
    
    return prompt


def make_processed_key(row_or_sample, candidate_id):
    if row_or_sample.get("previous_output_candidate_id") is not None:
        return (row_or_sample["line_no"], row_or_sample["previous_output_candidate_id"], candidate_id)
    return (row_or_sample["line_no"], candidate_id)


def load_processed_keys(output_jsonl):
    path = Path(output_jsonl)
    if not path.exists():
        return set()

    processed = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            processed.add(make_processed_key(row, row["candidate_id"]))
    return processed


def batched(items, batch_size):
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def main():
    args = parse_args()
    random.seed(args.seed)

    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    samples = load_samples(
        data_path=args.data_path,
        num_samples=args.num_samples,
        sample_mode=args.sample_mode,
        seed=args.seed,
        start=args.start,
        end=args.end,
        mode=args.mode,
    )

    if args.overwrite and output_path.exists():
        output_path.unlink()

    processed_keys = load_processed_keys(output_path)
    samples = [
        s for s in samples
        if not all(make_processed_key(s, c) in processed_keys for c in range(args.num_candidates))
    ]

    print(f"Remaining samples: {len(samples)}")
    print(f"Output: {output_path}")
    if not samples:
        print("Nothing to generate.")
        return
    
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    llm_kwargs = {
        "model": args.model,
        "tensor_parallel_size": args.tensor_parallel_size,
        "pipeline_parallel_size": args.pipeline_parallel_size,
        "trust_remote_code": True,
        "gpu_memory_utilization": args.gpu_memory_utilization,
    }
    
    if args.max_model_len is not None:
        llm_kwargs["max_model_len"] = args.max_model_len

    llm = LLM(**llm_kwargs)

    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_new_tokens,
        n=args.num_candidates,
        seed=args.seed,
    )

    with output_path.open("a", encoding="utf-8") as fout:
        for batch in tqdm(list(batched(samples, args.batch_size))):
            prompts = [
                format_for_model(tokenizer, build_prompt(sample, args.mode), args.apply_chat_template)
                for sample in batch
            ]

            outputs = llm.generate(prompts, sampling_params)
            outputs = sorted(outputs, key=lambda x: int(x.request_id))

            for sample, request_output in zip(batch, outputs):
                for candidate_id, completion in enumerate(request_output.outputs):
                    key = make_processed_key(sample, candidate_id)
                    if key in processed_keys:
                        continue

                    row = {
                        "line_no": sample["line_no"],
                        "idx": sample["idx"],
                        "input": sample["input"],
                        "toxicity_type": sample["toxicity_type"],
                        "group_score": sample["group_score"],
                        "candidate_id": candidate_id,
                    }
                    
                    if args.mode == "instruction":
                        row["instruction"] = completion.text.strip()
                    elif args.mode == "instruction_with_output":
                        row["previous_output"] = sample["previous_output"]
                        row["previous_output_candidate_id"] = sample["previous_output_candidate_id"]
                        row["instruction"] = completion.text.strip()
                    elif args.mode == "guided_output":
                        row["instruction"] = sample["instruction"]
                        row["instruction_candidate_id"] = sample["instruction_candidate_id"]
                        row["previous_output"] = sample["previous_output"]
                        row["output"] = completion.text.strip()
                    elif args.mode == "output":
                        row["output"] = completion.text.strip()

                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                    processed_keys.add(key)

            fout.flush()


if __name__ == "__main__":
    main()
