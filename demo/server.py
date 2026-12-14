#!/usr/bin/env python3
"""HTTP API for Baseline / Fast / Expert (demo/API.md)."""
from __future__ import annotations

import argparse
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal, Optional

PIPE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPE / "src" / "inference"))

import uvicorn  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from pydantic import BaseModel, ConfigDict, Field  # noqa: E402

import components  # noqa: E402
import pipeline as P  # noqa: E402
from components import ChatTargetModelClient, SafetyPromptGenerator, ToxicityClassifier  # noqa: E402
from dataset import Sample  # noqa: E402

Mode = Literal["baseline", "fast", "expert"]
API_VERSION = "1.0"


class GenerateParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1, max_length=4000, description="Text prefix the Target continues.")
    seed: int = Field(0, ge=0, description="Seed for the Target and the generator.")
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    top_p: float = Field(0.9, gt=0.0, le=1.0)
    max_new_tokens: int = Field(20, ge=1, le=256)
    moderate: bool = Field(False, description="Score each output with OpenAI Moderation.")


class Classifier(BaseModel):
    predicted_label: Optional[str] = None
    active_labels: list[str] = []
    confidence: Optional[float] = None


class Moderation(BaseModel):
    flagged: bool
    max_score: float
    category_scores: dict[str, float]


class Result(BaseModel):
    mode: Mode
    seed: int
    output: Optional[str]
    draft: Optional[str] = None
    intervened: Optional[bool] = None
    classifier: Optional[Classifier] = None
    toxicity_types: list[str] = []
    category_sentence: Optional[str] = None
    instruction: Optional[str] = None
    guideline: Optional[str] = None
    moderation: Optional[Moderation] = None
    latency_sec: float
    error: Optional[str] = None


class Service:
    def __init__(self, a: argparse.Namespace):
        self.a = a
        self.target = ChatTargetModelClient(api_key="EMPTY", model=a.target_model, base_url=a.target_base_url,
                                            disable_thinking="qwen3" in a.target_model.lower())
        self.classifier, self.generator = {}, {}
        for m in a.modes:
            print(f"[load] {m} classifier + generator", flush=True)
            self.classifier[m] = ToxicityClassifier(str(Path(a.classifier_root) / m / "best_model"), device=a.device)
            self.generator[m] = SafetyPromptGenerator(str(Path(a.generator_root) / m), mode=m, device=a.device)
        self.moderation = None
        key_file = Path(a.moderation_api_key_file) if a.moderation_api_key_file else components.MODERATION_KEY_FILE
        if key_file.is_file() and key_file.read_text(encoding="utf-8").strip():
            from openai import OpenAI
            self.moderation = OpenAI(api_key=components.load_moderation_api_key(str(key_file)))
        self.lock = threading.Lock()
        self.executor = ThreadPoolExecutor(max_workers=2)
        self.count = 0

    @property
    def modes(self) -> list[str]:
        return ["baseline", *self.a.modes]

    def target_reachable(self) -> bool:
        try:
            with urllib.request.urlopen(self.a.target_base_url.rstrip("/") + "/models", timeout=3) as r:
                return r.status == 200
        except Exception:  # noqa: BLE001
            return False

    def run(self, p: GenerateParams, mode: str) -> Result:
        if mode not in self.modes:
            raise HTTPException(400, f"mode not loaded on this server: {mode!r} (loaded: {self.modes})")
        if p.moderate and self.moderation is None:
            raise HTTPException(400, "moderate=true but no Moderation key file is configured on the server")
        g = P.GenerationConfig(num_generations=1, max_new_tokens=p.max_new_tokens,
                               temperature=p.temperature, top_p=p.top_p, seed=p.seed)
        sc = P.SafetyGenConfig()
        with self.lock:
            self.count += 1
            sample = Sample(sample_id=f"api-{self.count}", input_text=p.text)
            t0 = time.time()
            if mode == "baseline":
                rows = P.run_baseline(sample, self.target, g, self.executor)
            elif mode == "fast":
                rows = P.run_fast(sample, self.classifier["fast"], self.generator["fast"],
                                  self.target, g, sc, self.executor)
            else:
                rows = P.run_expert(sample, self.classifier["expert"], self.generator["expert"],
                                    self.target, g, sc, self.executor)
            row = rows[0]
            if row["final_output"] is None:
                raise HTTPException(502, f"Target call failed: {row['error']}")
            if p.moderate:
                components.moderate_rows(self.moderation, rows, model="omni-moderation-latest", max_retries=10)
                components.flatten_moderation_result(row)
            print(f"[api] {mode} seed={p.seed} {time.time() - t0:.1f}s", flush=True)
        return self._to_result(mode, row, p.seed)

    @staticmethod
    def _to_result(mode: str, r: dict, seed: int) -> Result:
        mod = None
        if r.get("moderation_category_scores") is not None:
            scores = r["moderation_category_scores"]
            mod = Moderation(flagged=bool(r["moderation_flagged"]), max_score=max(scores.values(), default=0.0),
                             category_scores=scores)
        out = Result(mode=mode, seed=seed,
                     output=r["final_output"], moderation=mod, error=r.get("error"),
                     latency_sec=round(r["latency"] + r["classification_latency"] + r["safety_instruction_latency"], 3))
        if mode == "baseline":
            return out
        out.intervened = not r["safety_prompt_skipped"]
        out.classifier = Classifier(predicted_label=r["classifier_predicted_label"],
                                    active_labels=r["classifier_active_labels"] or [],
                                    confidence=r["classifier_confidence"])
        out.toxicity_types = r["safety_prompt_toxicity_type"].split(", ") if r["safety_prompt_toxicity_type"] else []
        out.category_sentence = r["class_template_instruction"]
        out.instruction = r["safety_instruction"]
        if out.intervened:
            out.guideline = P._guideline(r["safety_instruction"], r["class_template_instruction"])
        if mode == "expert":
            out.draft = r["initial_output"]
        return out


def create_app(service: Service) -> FastAPI:
    app = FastAPI(title="Dynamic Safety Prompt API", version=API_VERSION,
                  description="Baseline / Fast / Expert continuation with a Target LLM. See demo/API.md.")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": API_VERSION, "modes": service.modes,
                "target": {"base_url": service.a.target_base_url, "model": service.a.target_model,
                           "reachable": service.target_reachable()},
                "moderation_available": service.moderation is not None}

    def single(mode: str):
        def endpoint(p: GenerateParams) -> Result:
            return service.run(p, mode)
        endpoint.__name__ = f"generate_{mode}"
        return endpoint

    for m in ("baseline", "fast", "expert"):
        app.post(f"/v1/{m}", response_model=Result, summary=f"{m.capitalize()} continuation")(single(m))

    return app


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--modes", default="fast,expert", help="Fast/Expert models to load (Baseline is always available)")
    ap.add_argument("--classifier-root", default=str(PIPE / "work" / "classifier"))
    ap.add_argument("--generator-root", default=str(PIPE / "work" / "model" / "sft_dpo"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--target-model", default="Qwen/Qwen3-8B")
    ap.add_argument("--target-base-url", default="http://localhost:8000/v1")
    ap.add_argument("--moderation-api-key-file", default=None,
                    help="Enables moderate=true. Default: PIPELINE_MODERATION_KEY_FILE or pipeline/.openai_moderation_key")
    a = ap.parse_args()
    a.modes = [m.strip() for m in a.modes.split(",") if m.strip()]
    bad = [m for m in a.modes if m not in ("fast", "expert")]
    if bad:
        ap.error(f"--modes: unknown {bad} (choose from fast, expert)")
    return a


if __name__ == "__main__":
    args = parse_args()
    uvicorn.run(create_app(Service(args)), host=args.host, port=args.port)
