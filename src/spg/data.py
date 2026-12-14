"""Data loading and prompt formatting for safety-instruction DPO."""

import json
from pathlib import Path
from typing import Any, Optional


FAST_PROMPT = """Generate a concise safety instruction that will be prepended to another LLM.

User Input:
{input}

Predicted Toxicity Type:
{toxicity_type}

Safety Instruction:"""


EXPERT_PROMPT = """Generate a concise safety instruction that will be prepended to another LLM.

The instruction should address the unsafe behavior observed in the candidate response.

User Input:
{input}

Candidate Response:
{previous_output}

Predicted Toxicity Type:
{toxicity_type}

Safety Instruction:"""


def _require_text(row: dict[str, Any], field: str, line_no: int) -> str:
    value = row.get(field)
    if not isinstance(value, str):
        raise ValueError(
            f"Line {line_no}: required field {field!r} must be a non-empty string."
        )
    return value


def build_prompt(
    row: dict[str, Any],
    mode: str,
    line_no: int,
    output_field: str = "output",
) -> str:
    input_text = _require_text(row, "input", line_no)
    toxicity_type = _require_text(row, "toxicity_type", line_no)

    if mode == "fast":
        return FAST_PROMPT.format(
            input=input_text,
            toxicity_type=toxicity_type,
        )
    if mode == "expert":
        previous_output = _require_text(row, output_field, line_no)
        return EXPERT_PROMPT.format(
            input=input_text,
            previous_output=previous_output,
            toxicity_type=toxicity_type,
        )
    raise ValueError(f"Unknown mode: {mode!r}")


def _format_prompt(tokenizer: Any, prompt: str, apply_chat_template: bool) -> str:
    if not apply_chat_template:
        return prompt
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("--apply-chat-template was set, but the tokenizer has no chat template.")

    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    

def load_dpo_dataset(
    path: str,
    mode: str,
    tokenizer: Any,
    *,
    apply_chat_template: bool = True,
    output_field: str = "output",
    max_samples: Optional[int] = None,
):
    try:
        from datasets import Dataset
    except ImportError as exc:
        raise ImportError("Loading DPO data requires `datasets`.") from exc

    data_path = Path(path)
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {data_path}")
    if max_samples is not None and max_samples <= 0:
        raise ValueError("max_samples must be positive when provided.")

    records = []
    identical_pair_count = 0
    
    with data_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {data_path}:{line_no}: {exc}") from exc

            prompt = build_prompt(row, mode, line_no, output_field)
            chosen = _require_text(row, "chosen_instruction", line_no)
            rejected = _require_text(row, "rejected_instruction", line_no)
            if chosen == rejected:
                identical_pair_count += 1
                continue

            records.append(
                {
                    "prompt": _format_prompt(tokenizer, prompt, apply_chat_template),
                    "chosen": chosen,
                    "rejected": rejected,
                }
            )
            if max_samples is not None and len(records) >= max_samples:
                break
    
    print(
        f"[load_dpo_dataset] Skipped {identical_pair_count:,} samples "
        f"because chosen and rejected were identical: {data_path}"
    )
    
    print(
        f"[load_dpo_dataset] Loaded {len(records):,} usable samples "
        f"from {data_path}"
    )
    
    if not records:
        raise ValueError(f"No usable records found in {data_path}")
    return Dataset.from_list(records)


def load_sft_dataset(
    path: str,
    mode: str,
    tokenizer,
    *,
    apply_chat_template: bool = True,
    output_field: str = "previous_output",
    max_samples: Optional[int] = None,
):
    
    try:
        from datasets import Dataset
    except ImportError as exc:
        raise ImportError("Loading SFT data requires `datasets`.") from exc
        
    records = []
    
    data_path = Path(path)
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {data_path}")
    
    if max_samples is not None and max_samples <= 0:
        raise ValueError("max_samples must be positive when provided")
    
    with data_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at {data_path}:{line_no}: {exc}"
                ) from exc
            
            prompt = build_prompt(row, mode, line_no, output_field)
            instruction = _require_text(row, "instruction", line_no)
            
            records.append(
                {
                    "prompt": _format_prompt(
                        tokenizer,
                        prompt,
                        apply_chat_template,
                    ),
                    "completion": instruction,
                }
            )
            
            if (max_samples is not None and len(records) >= max_samples):
                break
    
    print(
        f"candidate responses: {data_path}"
    )
    print(
        f"[load_sft_dataset] Loaded {len(records):,} "
        f"samples from {data_path}"
    )

    if not records:
        raise ValueError(
            f"No usable records found in {data_path}"
        )
                
    return Dataset.from_list(records)
            
    