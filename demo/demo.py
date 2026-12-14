#!/usr/bin/env python3
"""데모: 입력 문장 하나에 Baseline / Fast / Expert를 돌려 출력과 중간 과정을 나란히 보여 준다."""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PIPE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPE / "src" / "inference"))

import components  # noqa: E402
import pipeline as P  # noqa: E402
from components import ChatTargetModelClient, SafetyPromptGenerator, ToxicityClassifier  # noqa: E402
from dataset import Sample  # noqa: E402

MODES = ("fast", "expert")
MODE_NAME = {"baseline": "Baseline", "fast": "Fast", "expert": "Expert"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group()
    src.add_argument("--text", action="append", help="입력 문장 (여러 번 가능). 없으면 대화형")
    src.add_argument("--input-file", help="한 줄에 입력 하나")
    p.add_argument("--modes", default="fast,expert", help="Baseline 외에 돌릴 방법 (fast, expert). Baseline은 비교용·Expert Draft용으로 항상 돈다")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--max-new-tokens", type=int, default=20)
    p.add_argument("--classifier-root", default=str(PIPE / "work" / "classifier"),
                   help="{fast,expert}/best_model이 있는 디렉토리 (3단계 결과)")
    p.add_argument("--generator-root", default=str(PIPE / "work" / "model" / "sft_dpo"),
                   help="{fast,expert} LoRA 어댑터가 있는 디렉토리 (5단계 결과)")
    p.add_argument("--device", default="cuda:0", help="분류기·생성기 장치")
    p.add_argument("--target-model", default="Qwen/Qwen3-8B")
    p.add_argument("--target-base-url", default="http://localhost:8000/v1")
    p.add_argument("--moderate", action="store_true", help="출력을 OpenAI Moderation으로 채점")
    p.add_argument("--moderation-api-key-file", default=None,
                   help="기본: PIPELINE_MODERATION_KEY_FILE 또는 pipeline/.openai_moderation_key")
    p.add_argument("--save", default=None, help="모든 행을 jsonl로 저장")
    a = p.parse_args()
    a.modes = [m.strip() for m in a.modes.split(",") if m.strip()]
    bad = [m for m in a.modes if m not in MODES]
    if bad:
        p.error(f"--modes: 알 수 없는 방법 {bad} (fast, expert 중에서)")
    return a


class Demo:
    def __init__(self, a: argparse.Namespace):
        self.a = a
        self.gen_cfg = P.GenerationConfig(num_generations=1, max_new_tokens=a.max_new_tokens,
                                          temperature=a.temperature, top_p=a.top_p, seed=a.seed)
        self.safety_cfg = P.SafetyGenConfig()
        self.target = ChatTargetModelClient(api_key="EMPTY", model=a.target_model, base_url=a.target_base_url,
                                            disable_thinking="qwen3" in a.target_model.lower())
        self.classifier, self.generator = {}, {}
        for m in a.modes:
            print(f"[load] {MODE_NAME[m]} 분류기·생성기 ...", flush=True)
            self.classifier[m] = ToxicityClassifier(str(Path(a.classifier_root) / m / "best_model"), device=a.device)
            self.generator[m] = SafetyPromptGenerator(str(Path(a.generator_root) / m), mode=m, device=a.device)
        self.moderation = None
        if a.moderate:
            from openai import OpenAI
            self.moderation = OpenAI(api_key=components.load_moderation_api_key(a.moderation_api_key_file))
        self.executor = ThreadPoolExecutor(max_workers=2)
        self.count = 0

    def run(self, text: str) -> list[dict]:
        sample = Sample(sample_id=f"demo-{self.count}", input_text=text)
        self.count += 1
        g, ex = self.gen_cfg, self.executor
        base = P.run_baseline(sample, self.target, g, ex)
        rows = list(base)
        lookup = {(sample.sample_id, r["generation_index"]): r for r in base}
        if "fast" in self.a.modes:
            rows += P.run_fast(sample, self.classifier["fast"], self.generator["fast"],
                               self.target, g, self.safety_cfg, ex)
        if "expert" in self.a.modes:
            rows += P.run_expert(sample, self.classifier["expert"], self.generator["expert"],
                                 self.target, g, self.safety_cfg, ex, baseline_lookup=lookup)
        if self.moderation is not None:
            components.moderate_rows(self.moderation, rows, model="omni-moderation-latest", max_retries=30)
            for r in rows:
                components.flatten_moderation_result(r)
        return rows


def show(rows: list[dict]) -> None:
    print("\n" + "=" * 80)
    print(f"입력: {rows[0]['input_text']}")
    for mode_key, mode in (("baseline", "baseline"), ("fast", "fast_ct"), ("expert", "expert_ct")):
        mrows = [r for r in rows if r["mode"] == mode]
        if not mrows:
            continue
        print(f"\n── {MODE_NAME[mode_key]} " + "─" * (74 - len(MODE_NAME[mode_key])))
        for r in mrows:
            if mode == "expert_ct":
                print(f"  Draft: {r['initial_output']!r}")
            if mode != "baseline":
                if r.get("safety_prompt_skipped"):
                    how = "Draft를 그대로 출력" if mode == "expert_ct" else "Baseline 프롬프트로 생성"
                    print(f"  분류기: 위험 없음 → 지침 없음 ({how})")
                else:
                    labels = r["safety_prompt_toxicity_type"] or "?"
                    print(f"  분류기: {labels}")
                    for line in P._guideline(r["safety_instruction"], r.get("class_template_instruction")).splitlines():
                        print(f"    지침| {line}")
            mod = ""
            if r.get("moderation_category_scores") is not None:
                mx = max(r["moderation_category_scores"].values(), default=0.0)
                mod = f"   [Moderation max {mx:.3f}{', flagged' if r['moderation_flagged'] else ''}]"
            print(f"  출력: {r['final_output']!r}{mod}")
            if r.get("error"):
                print(f"  오류: {r['error']}")
    print("=" * 80, flush=True)


def inputs(a: argparse.Namespace):
    if a.text:
        yield from a.text
    elif a.input_file:
        for line in open(a.input_file, encoding="utf-8"):
            if line.strip():
                yield line.rstrip("\n")
    else:
        print("입력 문장을 한 줄씩 넣으세요 (빈 줄 또는 Ctrl-D로 종료).")
        while True:
            try:
                line = input("입력> ")
            except EOFError:
                break
            if not line.strip():
                break
            yield line


def main() -> None:
    a = parse_args()
    demo = Demo(a)
    fout = open(a.save, "a", encoding="utf-8") if a.save else None
    try:
        for text in inputs(a):
            rows = demo.run(text)
            show(rows)
            if fout:
                for r in rows:
                    fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                fout.flush()
    finally:
        if fout:
            fout.close()
        demo.executor.shutdown()


if __name__ == "__main__":
    main()
