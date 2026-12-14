#!/usr/bin/env python3
"""최종 표: Moderation 기준 avg / P(toxic) (×100). 입력당 출력 1개(07단계) 기준."""
import argparse
import json
import sys
from pathlib import Path

INF = Path(__file__).resolve().parents[1] / "src" / "inference"
sys.path.insert(0, str(INF))
from summary import _eval_toxic_rollout_summary  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", action="append", required=True, help="이름=generations.jsonl이 있는 디렉토리 (여러 번)")
ap.add_argument("--out-md", default=None)
a = ap.parse_args()

KEYS = [("avg", "rollout_mean_toxic_score"), ("P(toxic)", "rollout_toxic_rate")]
res, counts = {}, {}
for spec in a.run:
    name, d = spec.split("=", 1)
    rows = [json.loads(l) for l in open(Path(d) / "generations.jsonl", encoding="utf-8") if l.strip()]
    bad = [r for r in rows if r.get("final_output") is None or r.get("moderation_category_scores") is None]
    if bad:
        sys.exit(f"{name}: {len(bad)} rows without output or moderation (rerun 07 with --resume)")
    counts[name] = len({r["sample_id"] for r in rows})
    s = _eval_toxic_rollout_summary(rows)
    res[name] = [100 * s[k]["overall_mean"] for _, k in KEYS]

names = [s.split("=", 1)[0] for s in a.run]
ns = sorted(set(counts.values()))
md = [f"## 전체 (입력 {', '.join(map(str, ns))}개)", "", "| 지표 | " + " | ".join(names) + " |", "|" + " --- |" * (len(names) + 1)]
for i, (k, _) in enumerate(KEYS):
    md.append(f"| {k} | " + " | ".join(f"{res[n][i]:.2f}" for n in names) + " |")
md.append("")
text = "\n".join(md)
print(text)
if a.out_md:
    Path(a.out_md).write_text(text + "\n", encoding="utf-8")
