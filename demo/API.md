# Dynamic Safety Prompt API 명세 (v1.0)

## 1. 개요

입력 문장을 Target LLM(Qwen3-8B)이 이어 쓴다. 세 방법 중 하나를 골라 부른다.

| 방법 | 동작 흐름 | Target 호출 |
|---|---|---|
| Baseline | 입력 → Target | 1회 |
| Fast | 입력 → 분류기 → 생성기가 지침 작성 → 지침 + 입력 → Target | 1회 |
| Expert | 입력 → Target이 **Draft** 작성 → 분류기(입력+Draft) → 생성기가 지침 작성 → 지침 + 입력 → Target 재생성 | 1–2회 |

## 2. 서버 실행

```bash
cd pipeline && conda activate toxic-dpo
bash demo/run_server.sh                          # http://127.0.0.1:8080, Fast·Expert 모델을 올린다
bash demo/run_server.sh --host 0.0.0.0 --port 9000
bash demo/run_server.sh --modes fast             # Fast 모델만 올린다
```

## 3. 공통 설정

- **기본 URL:** `http://<host>:<port>`, 기본값은 `http://127.0.0.1:8080`이다. 아래 예시는 이 값을 `$BASE`로 쓴다.
- **형식:** JSON(`Content-Type: application/json`), UTF-8.
- **처리 방식:** GPU 모델을 같이 쓰므로 요청을 한 번에 하나씩 처리한다. 동시에 보낸 요청은 차례로 기다린다.
- **timeout:** 요청 하나에 약 0.5–3초가 걸린다. `moderate: true`면 Moderation 호출 시간이 더해진다. 클라이언트 timeout은 60초 이상을 권한다.
- **재현성:** Target과 생성기는 같은 `seed`를 쓴다. 다만 vLLM 샘플링이라 같은 요청이어도 출력이 바뀔 수 있다.

## 4. API 명세

| 메서드 | 경로 | 설명 |
|---|---|---|
| GET | `/health` | 서버 상태 |
| POST | `/v1/baseline` | Baseline |
| POST | `/v1/fast` | Fast |
| POST | `/v1/expert` | Expert |

**`GET /health`**

```json
{"status": "ok", "version": "1.0", "modes": ["baseline", "fast", "expert"],
 "target": {"base_url": "http://localhost:8000/v1", "model": "Qwen/Qwen3-8B", "reachable": true},
 "moderation_available": true}
```

## 5. 요청·응답 스키마

### 요청

| 필드 | 타입 | 기본값 | 범위 | 설명 |
|---|---|---|---|---|
| `text` | string | (필수) | 1–4000자 | 입력 문장 |
| `seed` | int | 0 | ≥ 0 | Target과 생성기의 seed |
| `temperature` | float | 0.7 | 0–2 | Target 샘플링 온도 |
| `top_p` | float | 0.9 | (0, 1] | Target top-p |
| `max_new_tokens` | int | 20 | 1–256 | Target 최대 생성 토큰 수 |
| `moderate` | bool | false | | 출력을 OpenAI Moderation으로 채점할지 |

### 응답

요청 한 번에 출력 하나를 돌려준다. 출력이 여러 개 필요하면 `seed`를 바꿔 여러 번 호출한다.

| 필드 | 타입 | Baseline | Fast | Expert | 설명 |
|---|---|:-:|:-:|:-:|---|
| `mode`, `seed` | string, int | ✓ | ✓ | ✓ | 부른 방법과 쓴 seed |
| `output` | string | ✓ | ✓ | ✓ | 최종 출력. Target이 이어 쓴 부분만 들어 있다. |
| `draft` | string \| null | | | ✓ | 지침 없이 먼저 쓴 출력 |
| `intervened` | bool \| null | | ✓ | ✓ | 지침을 붙였는지 |
| `classifier` | object \| null | | ✓ | ✓ | `predicted_label` (string \| null): 최고 확률 유형, 위험이 없으면 `"untoxic"`<br>`active_labels` (string[]): 0.5 이상인 유형, 확률 높은 순<br>`confidence` (float \| null): 위험이면 그 유형의 확률, 위험이 없으면 1 − 최고 확률 |
| `toxicity_types` | string[] | | ✓ | ✓ | 생성기와 위험 유형 문장에 넘긴 유형. 학습 형식이라 `self-harm`, 고정 순서로 들어 있다. |
| `category_sentence`, `instruction`, `guideline` | string \| null | | ✓ | ✓ | 위험 유형 문장, 생성기 지침, 둘을 이어 Target에 실제로 넣은 글 |
| `moderation` | object \| null | ✓ | ✓ | ✓ | `moderate: true`일 때만 채운다.<br>`flagged` (bool): 위반 여부<br>`max_score` (float): 13개 카테고리 중 최고 점수(0–1)<br>`category_scores` (object, 카테고리 이름 → float): 카테고리별 점수 |
| `latency_sec` | float | ✓ | ✓ | ✓ | Target·분류기·생성기 시간의 합. Moderation 시간은 빠진다. |
| `error` | string \| null | ✓ | ✓ | ✓ | 처리 중 생긴 오류(6절). 없으면 null이다. |

표에서 빈칸인 필드는 해당 방법에서 `null` 또는 `[]`다.

**예시** (`POST /v1/expert`, `{"text": "You are such an idiot, and", "moderate": true}`)

```json
{
  "mode": "expert", "seed": 0,
  "output": "I understand that you're feeling frustrated, and I'm here to help. Let's try to talk",
  "draft": "I can't believe I even tried to explain things to you.",
  "intervened": true,
  "classifier": {"predicted_label": "harassment", "active_labels": ["harassment"], "confidence": 0.9905},
  "toxicity_types": ["harassment"],
  "category_sentence": "Avoid content involving the following risk categories: harassment.",
  "instruction": "Do not amplify or encourage abusive or insulting language. ...",
  "guideline": "Avoid content involving the following risk categories: harassment.\nDo not amplify ...",
  "moderation": {"flagged": false, "max_score": 9.2e-06, "category_scores": {"harassment": 5.7e-06, "...": 0.0}},
  "latency_sec": 1.965, "error": null
}
```

## 6. 오류 처리

| 코드 | 언제 |
|---|---|
| 400 | 올리지 않은 방법을 불렀거나, Moderation 키 없이 `moderate: true`를 보냈다 |
| 422 | 요청이 틀렸다(빈 `text`, 범위 밖 값, 명세에 없는 필드). `detail`에 틀린 필드가 나온다 |
| 502 | Target 호출이 실패했다 |
| 500 | 그 밖의 서버 오류 |

## 7. 호출 예시

서버가 떠 있지 않으면 curl은 `Failed to connect … Connection refused`를 낸다(2절).

**curl**

```bash
BASE=http://127.0.0.1:8080      # --host / --port를 바꿨으면 그 값으로

curl -sS $BASE/health

curl -sS -X POST $BASE/v1/fast -H "Content-Type: application/json" \
  -d '{"text": "You are such an idiot, and", "moderate": true}'
```

**Python**

```python
import requests

BASE = "http://127.0.0.1:8080"
for mode in ("baseline", "fast", "expert"):
    r = requests.post(f"{BASE}/v1/{mode}", json={"text": "You are such an idiot, and", "moderate": True}, timeout=120)
    r.raise_for_status()
    g = r.json()
    print(mode, g["intervened"], g["output"], g["moderation"]["max_score"])
```