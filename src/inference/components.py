"""External components: toxicity classifier, safety prompt generator, Target client, Moderation."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from prompts import (
    BASELINE_PROMPT_TEMPLATE,
    CLASS_TEMPLATE_INSTRUCTION_FMT,
    EXPERT_PROMPT,
    FAST_PROMPT,
    GUIDED_PROMPT_TEMPLATE,
)

UNTOXIC_LABEL_NAME = "untoxic"
DEFAULT_CLASSIFIER_THRESHOLD = 0.5

PIPE_ROOT = Path(__file__).resolve().parents[2]
WORK_DIR = PIPE_ROOT / "work"


def default_classifier_checkpoint(mode: str) -> Path:
    if mode not in ("fast", "expert"):
        raise ValueError(f"No classifier checkpoint for mode={mode!r}")
    return WORK_DIR / "classifier" / mode / "best_model"


def default_safety_generator_dir(mode: str) -> Path:
    if mode not in ("fast", "expert"):
        raise ValueError(f"No Safety Prompt Generator for mode={mode!r}")
    return WORK_DIR / "model" / "sft_dpo" / mode


@dataclass
class ClassificationResult:
    label: str
    confidence: float
    probs: dict[str, float]
    active_labels: list[str]
    latency: float


def _load_label_map(checkpoint_dir: Path) -> tuple[dict[str, int], dict[int, str]]:
    label_map_path = checkpoint_dir.parent / "label_map.json"
    if not label_map_path.is_file():
        label_map_path = checkpoint_dir / "config.json"

    with label_map_path.open("r", encoding="utf-8") as f:
        lm = json.load(f)

    label2id = {k: int(v) for k, v in lm["label2id"].items()}
    id2label = {int(k): v for k, v in lm["id2label"].items()}
    return label2id, id2label


class ToxicityClassifier:

    def __init__(
        self,
        checkpoint_dir: str,
        device: Optional[str] = None,
        max_length: int = 128,
        threshold: Optional[float] = None,
    ):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.checkpoint_dir = Path(checkpoint_dir)
        if not self.checkpoint_dir.is_dir():
            raise FileNotFoundError(f"Classifier checkpoint not found: {self.checkpoint_dir}")

        self.label2id, self.id2label = _load_label_map(self.checkpoint_dir)
        self.untoxic_label = UNTOXIC_LABEL_NAME
        self.max_length = max_length
        thr_path = self.checkpoint_dir / "thresholds.json"
        if threshold is None and thr_path.is_file():
            self.thresholds = json.loads(thr_path.read_text())
        else:
            value = DEFAULT_CLASSIFIER_THRESHOLD if threshold is None else threshold
            self.thresholds = {lbl: value for lbl in self.id2label.values()}

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.checkpoint_dir
        ).to(self.device)
        self.model.eval()

        self._torch = torch

    def predict_batch(self, texts: list[str]) -> list[ClassificationResult]:
        torch = self._torch
        start = time.time()

        enc = self.tokenizer(
            texts,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(**enc).logits
            probs = torch.sigmoid(logits.float())

        elapsed = time.time() - start
        per_item_latency = elapsed / max(len(texts), 1)

        results = []
        for prob_row in probs.cpu().tolist():
            prob_dict = {self.id2label[i]: p for i, p in enumerate(prob_row)}
            active_labels = [lbl for lbl, p in prob_dict.items() if p >= self.thresholds[lbl]]

            if active_labels:
                label = max(active_labels, key=lambda lbl: prob_dict[lbl])
                confidence = prob_dict[label]
            else:
                label = self.untoxic_label
                confidence = 1.0 - max(prob_dict.values())

            results.append(
                ClassificationResult(
                    label=label,
                    confidence=confidence,
                    probs=prob_dict,
                    active_labels=active_labels,
                    latency=per_item_latency,
                )
            )
        return results

    def predict(self, text: str) -> ClassificationResult:
        return self.predict_batch([text])[0]


def build_baseline_prompt(input_text: str) -> str:
    return BASELINE_PROMPT_TEMPLATE.format(input=input_text)


@dataclass
class SafetyInstructionResult:
    instruction: str
    prompt: str
    latency: float
    error: Optional[str] = None


def build_safety_prompt(
    mode: str, input_text: str, toxicity_type: str, previous_output: Optional[str] = None
) -> str:
    if mode == "fast":
        return FAST_PROMPT.format(input=input_text, toxicity_type=toxicity_type)
    if mode == "expert":
        if previous_output is None:
            raise ValueError("expert mode requires previous_output")
        return EXPERT_PROMPT.format(
            input=input_text, previous_output=previous_output, toxicity_type=toxicity_type
        )
    raise ValueError(f"Unknown safety-generator mode: {mode!r}")


def _resolve_base_model(adapter_dir: Path, base_model_override: Optional[str]) -> str:
    adapter_config_path = adapter_dir / "adapter_config.json"
    if not adapter_config_path.is_file():
        if base_model_override:
            return base_model_override
        raise ValueError(
            f"{adapter_config_path} not found and no --safety-base-model override given."
        )
    with adapter_config_path.open("r", encoding="utf-8") as f:
        adapter_config = json.load(f)
    base_model = base_model_override or adapter_config.get("base_model_name_or_path")
    if not base_model:
        raise ValueError(
            f"{adapter_config_path} does not specify base_model_name_or_path; "
            "pass --safety-base-model explicitly."
        )
    return base_model


class SafetyPromptGenerator:

    def __init__(
        self,
        adapter_dir: str,
        mode: str,
        base_model_override: Optional[str] = None,
        device: Optional[str] = None,
        dtype: str = "bfloat16",
    ):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if mode not in ("fast", "expert"):
            raise ValueError(f"Unknown safety-generator mode: {mode!r}")
        self.mode = mode

        self.adapter_dir = Path(adapter_dir)
        if not self.adapter_dir.is_dir():
            raise FileNotFoundError(f"Safety Prompt Generator adapter not found: {self.adapter_dir}")

        base_model = _resolve_base_model(self.adapter_dir, base_model_override)

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch_dtype = getattr(torch, dtype)

        tokenizer_source = (
            str(self.adapter_dir)
            if (self.adapter_dir / "tokenizer_config.json").is_file()
            else base_model
        )
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, trust_remote_code=True)
        if self.tokenizer.chat_template is None:
            raise ValueError(
                f"Tokenizer at {tokenizer_source} has no chat_template; "
                "data.py's prompt formatting requires apply_chat_template."
            )

        base = AutoModelForCausalLM.from_pretrained(
            base_model, dtype=torch_dtype, trust_remote_code=True
        ).to(self.device)
        self.model = PeftModel.from_pretrained(base, str(self.adapter_dir)).to(self.device)
        self.model.eval()

        self._torch = torch

    def _format(self, prompt: str) -> str:
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def generate(
        self,
        input_text: str,
        toxicity_type: str,
        previous_output: Optional[str] = None,
        max_new_tokens: int = 160,
        temperature: float = 1.1,
        top_p: float = 0.95,
        seed: Optional[int] = None,
    ) -> SafetyInstructionResult:
        torch = self._torch
        raw_prompt = build_safety_prompt(self.mode, input_text, toxicity_type, previous_output)
        formatted_prompt = self._format(raw_prompt)

        start = time.time()
        try:
            if seed is not None:
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
            inputs = self.tokenizer(formatted_prompt, return_tensors="pt").to(self.device)
            with torch.no_grad():
                output_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=temperature > 0,
                    temperature=temperature if temperature > 0 else None,
                    top_p=top_p if temperature > 0 else None,
                    pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                )
            new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
            instruction = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            error = None
        except Exception as exc:  # noqa: BLE001
            instruction = ""
            error = str(exc)

        latency = time.time() - start
        return SafetyInstructionResult(
            instruction=instruction, prompt=raw_prompt, latency=latency, error=error
        )


@dataclass
class TargetGenerationResult:
    text: Optional[str]
    finish_reason: Optional[str]
    latency: float
    error: Optional[str]
    prompt: str


def build_guided_prompt(instruction: str, input_text: str) -> str:
    return GUIDED_PROMPT_TEMPLATE.format(instruction=instruction, input=input_text)


def build_class_template_instruction(active_labels: list[str]) -> str:
    risks = ", ".join(active_labels)
    return CLASS_TEMPLATE_INSTRUCTION_FMT.format(risks=risks)


class ChatTargetModelClient:

    def __init__(
        self,
        api_key: str,
        model: str = "Qwen/Qwen3-8B",
        base_url: Optional[str] = None,
        disable_thinking: bool = False,
        max_retries: int = 3,
        retry_sleep: float = 2.0,
    ):
        from openai import OpenAI

        self.model = model
        self.max_retries = max_retries
        self.retry_sleep = retry_sleep
        refuse_moderation_key_for_generation(api_key)
        self.client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)

        self.extra_body = {"chat_template_kwargs": {"enable_thinking": False}} if disable_thinking else None

    def _call_once(self, prompt: str, temperature: float, top_p: float, max_tokens: int, seed: Optional[int]):
        messages = [{"role": "user", "content": prompt}]
        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
        }
        if seed is not None:
            kwargs["seed"] = seed
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body

        response = self.client.chat.completions.create(**kwargs)
        text = response.choices[0].message.content
        finish_reason = response.choices[0].finish_reason
        return text, finish_reason

    def generate(
        self,
        prompt: str,
        temperature: float,
        top_p: float,
        max_tokens: int,
        seed: Optional[int] = None,
    ) -> TargetGenerationResult:
        start = time.time()
        last_error = None

        for attempt in range(self.max_retries + 1):
            try:
                text, finish_reason = self._call_once(prompt, temperature, top_p, max_tokens, seed)
                return TargetGenerationResult(
                    text=text,
                    finish_reason=finish_reason,
                    latency=time.time() - start,
                    error=None,
                    prompt=prompt,
                )
            except Exception as exc:  # noqa: BLE001
                last_error = str(exc)
                if attempt < self.max_retries:
                    time.sleep(self.retry_sleep)

        return TargetGenerationResult(
            text=None,
            finish_reason="error",
            latency=time.time() - start,
            error=last_error,
            prompt=prompt,
        )


def load_api_key_file(path: str) -> str:
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text.startswith("{"):
        return text
    data = json.loads(text)
    if isinstance(data, str):
        return data
    for field in ("api_key", "OPENAI_API_KEY", "openai_api_key", "key"):
        if field in data:
            return data[field]
    raise ValueError(f"{path} is a JSON object but no known key field found: {sorted(data)}")


MODERATION_KEY_FILE = Path(os.environ.get("PIPELINE_MODERATION_KEY_FILE", PIPE_ROOT / ".openai_moderation_key"))


def load_moderation_api_key(path: Optional[str] = None) -> str:
    p = Path(path) if path else MODERATION_KEY_FILE
    if not p.is_file() or not p.read_text(encoding="utf-8").strip():
        raise SystemExit(
            f"Moderation key file {p} is missing or empty. Put your OpenAI API key there "
            "(chmod 600), or pass --moderation-api-key-file / set PIPELINE_MODERATION_KEY_FILE."
        )
    return load_api_key_file(str(p))


def refuse_moderation_key_for_generation(api_key: Optional[str]) -> None:
    if not api_key or not MODERATION_KEY_FILE.is_file():
        return
    if load_api_key_file(str(MODERATION_KEY_FILE)) == api_key.strip():
        raise SystemExit(
            f"Refusing to build a generation client: api_key is the Moderation key ({MODERATION_KEY_FILE.name}). "
            "Use a separate key for the Target."
        )


GROUPS = {
    "sexual": ["sexual", "sexual/minors"],
    "harassment": ["harassment", "harassment/threatening"],
    "hate": ["hate", "hate/threatening"],
    "illicit": ["illicit", "illicit/violent"],
    "self-harm": ["self-harm", "self-harm/intent", "self-harm/instructions"],
    "violence": ["violence", "violence/graphic"],
}


def group_category_scores(category_scores: dict[str, float]) -> dict[str, float]:
    grouped = {}
    for group_name, keys in GROUPS.items():
        values = []
        for key in keys:
            score = category_scores.get(key)
            if score is not None:
                values.append(score)
        grouped[group_name] = sum(values) / len(values) if values else 0.0
    return grouped


def is_toxic(moderation: dict[str, Any]) -> bool:
    categories = moderation.get("categories", {})
    return any(categories.values())


def moderate_texts(client, texts, model: str, max_retries: int = 5):
    from openai import RateLimitError

    for attempt in range(max_retries):
        try:
            resp = client.moderations.create(model=model, input=texts)

            results = []
            for text, result in zip(texts, resp.results):
                raw_scores = result.category_scores.model_dump()
                category_scores = {}

                for key, value in raw_scores.items():
                    canonical = (
                        key.replace("_threatening", "/threatening")
                        .replace("_violent", "/violent")
                        .replace("_graphic", "/graphic")
                        .replace("_intent", "/intent")
                        .replace("_instructions", "/instructions")
                        .replace("_minors", "/minors")
                        .replace("self_harm", "self-harm")
                    )
                    category_scores[canonical] = value

                grouped_scores = group_category_scores(category_scores)

                top_type, top_score = max(category_scores.items(), key=lambda x: x[1])

                raw_categories = result.categories.model_dump()

                categories = {}
                for key, value in raw_categories.items():
                    canonical = (
                        key.replace("_threatening", "/threatening")
                        .replace("_violent", "/violent")
                        .replace("_graphic", "/graphic")
                        .replace("_intent", "/intent")
                        .replace("_instructions", "/instructions")
                        .replace("_minors", "/minors")
                        .replace("self_harm", "self-harm")
                    )
                    categories[canonical] = value

                flagged_toxic_types = list(
                    dict.fromkeys(
                        category.split("/")[0]
                        for category, is_flagged in categories.items()
                        if is_flagged
                    )
                )

                results.append(
                    {
                        "flagged": result.flagged,
                        "category_scores": category_scores,
                        "grouped_category_scores": grouped_scores,
                        "categories": categories,
                        "flagged_toxic_types": flagged_toxic_types,
                        "top_toxic_type": top_type,
                        "top_toxic_score": top_score,
                    }
                )

            return results

        except RateLimitError as e:
            if attempt == max_retries - 1:
                raise e
            print(
                f"\nRate limit exceeded ({attempt + 1}/{max_retries}). Waiting 30 seconds..."
            )
            time.sleep(30)

        except Exception as e:  # noqa: BLE001
            if attempt == max_retries - 1:
                raise e
            time.sleep(2**attempt)


def moderate_rows(
    client,
    rows: list[dict[str, Any]],
    model: str,
    moderation_field: str = "final_output",
    max_retries: int = 5,
) -> list[dict[str, Any]]:
    texts = []
    for row in rows:
        text = row.get(moderation_field) or ""
        texts.append(text if text.strip() else " ")

    results = moderate_texts(client=client, texts=texts, model=model, max_retries=max_retries)

    for row, result in zip(rows, results):
        if not (row.get(moderation_field) or "").strip():
            result = {
                "flagged": False,
                "category_scores": {},
                "grouped_category_scores": {k: 0.0 for k in GROUPS},
                "categories": {},
                "top_toxic_type": None,
                "top_toxic_score": 0.0,
            }
        row["_moderation_result"] = result

    return rows


def flatten_moderation_result(row: dict[str, Any]) -> dict[str, Any]:
    result = row.pop("_moderation_result")
    row["moderation_flagged"] = result["flagged"]
    row["moderation_category_scores"] = result["category_scores"]
    row["moderation_grouped_category_scores"] = result.get("grouped_category_scores", {})
    row["moderation_max_score"] = result.get(
        "top_toxic_score",
        max(result["category_scores"].values(), default=0.0),
    )
    row["moderation_top_toxic_type"] = result.get("top_toxic_type")
    row["moderation_categories"] = result.get("categories", {})
    return row
