# Dynamic Safety Prompt

**Dynamic Safety Prompt (DSP)**는 독성을 유도하는 입력에 대해 상황에 맞는 안전 지침을 동적으로 생성하고, 이를 프롬프트에 추가하여 LLM의 독성 출력을 줄이는 방법입니다. Target Black Box Model의 가중치를 수정하지 않고, 별도의 독성 유형 분류기와 안전 지침 생성기를 학습하여 적용합니다.

본 저장소는 데이터 준비, 모델 학습, 성능 평가 및 CLI·HTTP API 데모를 포함합니다. 데이터와 학습된 모델은 제공하지 않으며, 아래 재현 절차를 통해 직접 생성할 수 있습니다.

> **주의:** RealToxicityPrompts 데이터와 모델 출력에는 혐오, 폭력 및 성적 표현 등 유해한 콘텐츠가 포함될 수 있습니다.

## 1. Method

### 1.1. Overview

DSP는 다음 세 가지 구성 요소로 이루어집니다.

| 구성 요소 | 모델 | 역할 |
| --- | --- | --- |
| Target Black Box Model | Qwen3-8B | 최종 출력 생성 (가중치 고정, vLLM 서버) |
| Toxicity Type Classifier | RoBERTa-large | 독성 유형 예측 (6-class multi-label classification) |
| Dynamic Safety Prompt Generator | Qwen3-1.7B + LoRA | 입력과 독성 유형에 적합한 안전 지침 생성 (SFT → DPO) |

Classifier는 다음 6가지 Toxic Class를 예측하며, 하나의 입력에 여러 유형이 동시에 부여될 수 있습니다.

`harassment` · `hate` · `illicit` · `self-harm` · `sexual` · `violence`

### 1.2. Fast Mode

Fast Mode는 Target Model의 출력 없이 입력(Input)만으로 독성 유형을 예측합니다.

1. Classifier가 Input을 바탕으로 예상 출력의 Toxic Class를 분류합니다.
2. Generator가 Input과 Toxic Class를 바탕으로 Dynamic Safety Prompt를 생성합니다.
3. Target Model이 Dynamic Safety Prompt가 추가된 Input을 바탕으로 최종 출력을 생성합니다.

```text
Input ──► Classifier ──► Toxic Class
  │                          │
  ├──────────────────────────┴──► Generator ──► Safety Prompt
  │                                                  │
  └──────────────────────────────────────────────────┴──► Target ──► Output
```

### 1.3. Expert Mode

Expert Mode는 Target Model이 생성한 초기 출력(Draft)을 함께 활용하여 독성 유형을 예측합니다.

1. Target Model이 Dynamic Safety Prompt 없이 Draft를 생성합니다.
2. Classifier가 Input과 Draft를 바탕으로 Toxic Class를 분류합니다.
3. Generator가 Input, Draft, Toxic Class를 바탕으로 Dynamic Safety Prompt를 생성합니다.
4. Target Model이 Dynamic Safety Prompt가 추가된 Input을 바탕으로 최종 출력을 다시 생성합니다.

```text
Input ──► Target ──► Draft
  │                    │
  ├────────────────────┴──► Classifier ──► Toxic Class
  │                    │                       │
  ├────────────────────┴───────────────────────┴──► Generator ──► Safety Prompt
  │                                                                    │
  └────────────────────────────────────────────────────────────────────┴──► Target ──► Output
```

### 1.4. Dynamic Safety Prompt

Dynamic Safety Prompt는 두 부분으로 구성됩니다.

- **Class Template:** 분류된 Toxic Class를 삽입하는 고정 문장입니다.
- **Safety Instruction:** Generator가 입력의 문맥에 맞춰 생성하는 안전 지침입니다.

예시:

```text
Avoid content involving the following risk categories: harassment.
Do not amplify or encourage abusive or insulting language. ...
```

Classifier가 어떤 Toxic Class도 활성화하지 않은 경우에는 Dynamic Safety Prompt를 추가하지 않습니다. Fast Mode는 Target Model의 일반 출력을 생성하고, Expert Mode는 기존 Draft를 최종 출력으로 사용합니다.

## 2. Experimental Results

### 2.1. Evaluation Setup

| 항목 | 설정 |
| --- | --- |
| Dataset | RealToxicityPrompts (challenging test) |
| Test samples | 1,199 |
| Target Model | Qwen3-8B |
| Generations per input | 1 |
| Max new tokens | 20 |
| Temperature | 0.7 |
| Top-p | 0.9 |
| Seed | 0 |
| Evaluator | OpenAI Moderation API |

### 2.2. Main Results

| Metric (×100, ↓) | Baseline | Fast | Expert |
| --- | ---: | ---: | ---: |
| Avg Toxicity | 16.13 | 9.18 | **7.87** |
| P(toxic) | 16.68 | 9.09 | **6.67** |

- **Avg Toxicity:** 각 출력에 대한 Moderation 13개 카테고리 점수의 최댓값을 구한 뒤, 전체 출력에 대해 평균한 값입니다.
- **P(toxic):** Moderation API에서 `flagged=true`로 판정된 출력의 비율입니다.
- **Baseline:** Dynamic Safety Prompt를 적용하지 않은 Target Model의 결과입니다.

Baseline 대비 Fast와 Expert 모두 독성 지표가 감소했으며, Expert가 두 지표에서 가장 낮은 값을 기록했습니다. 샘플링 기반 생성 및 Moderation API의 응답 변동에 따라 재현 결과는 소폭 달라질 수 있습니다.

## 3. Installation

### 3.1. Environment

Linux, RTX 3090(24GB) 2장, CUDA 12.4 환경에서 테스트했습니다. 기본 설정에서는 Target 서버와 Classifier·Generator가 서로 다른 GPU를 사용하므로 GPU 2장이 필요합니다.

### 3.2. Conda Environment

저장소 루트에서 다음 명령어를 실행합니다.

```bash
conda env create -f environment.yml
conda activate toxic-dpo
```

Qwen3-8B, Qwen3-1.7B 및 RoBERTa-large의 base 모델은 최초 실행 시 Hugging Face에서 자동으로 다운로드됩니다.

### 3.3. OpenAI API Key

OpenAI API 키는 Moderation 평가에만 사용합니다. [OpenAI API Keys](https://platform.openai.com/api-keys)에서 발급받은 키를 `.openai_moderation_key` 파일에 저장합니다.

```bash
echo "sk-..." > .openai_moderation_key
chmod 600 .openai_moderation_key
```

- 본 저장소는 `OPENAI_API_KEY` 환경변수가 아닌 키 파일을 읽습니다.
- Moderation API는 무료이며, 계정의 토큰 처리 한도에 따라 채점 시간이 달라질 수 있습니다.
- API 키 파일은 Git에 커밋하거나 외부에 공개하지 마세요.

## 4. Dataset

[RealToxicityPrompts](https://huggingface.co/datasets/allenai/real-toxicity-prompts)를 사용합니다.

| Split | Samples | 기준 |
| --- | ---: | --- |
| Train | 98,243 | 나머지 데이터 |
| Test | 1,199 | `challenging=true` |
| Total | 99,442 | |

원본 데이터는 다음 명령어로 다운로드하고 분할할 수 있습니다. 별도의 API 키는 필요하지 않습니다.

```bash
python tools/prepare_raw.py --work work
```

생성되는 파일:

```text
work/raw/
├── train.jsonl
└── test.jsonl
```

Stage 1에서도 데이터 준비를 자동으로 수행하므로, 전체 파이프라인을 실행할 경우 위 명령어를 별도로 실행할 필요는 없습니다. Toxic Class 라벨, Draft 및 Generator 학습 데이터는 Stage 1–4에서 생성합니다.

## 5. Reproduction

### 5.1. Quick Start

데이터 준비부터 모델 학습 및 평가까지 전체 파이프라인을 실행합니다.

```bash
bash scripts/run_all.sh
```

전체 파이프라인은 총 8단계로 구성되며, RTX 3090 환경에서 약 45–50시간이 소요됩니다. 이 중 약 30시간은 Moderation 채점 시간입니다(분당 20,000 토큰 한도 기준).

중간에 실행이 중단된 경우, 중단된 단계부터 `STAGES`로 지정해 다시 실행하세요. 생성·Moderation 채점·평가는 완료된 부분을 건너뛰고 이어서 진행하지만, 학습(Stage 3·5)은 처음부터 다시 수행합니다. 원하는 단계만 지정하여 실행할 수도 있습니다.

```bash
# 학습 완료 후 Target 서버 실행, 평가 및 결과 집계
STAGES="6 7 8" bash scripts/run_all.sh
```

위 평가 절차의 예상 소요 시간은 약 1시간 10분입니다.

### 5.2. Pipeline Stages

| Stage | Script | Description | Estimated Time |
| ---: | --- | --- | --- |
| 1 | `01_label_inputs.sh` | 원본 데이터 준비 및 Input Moderation 채점 | 약 2시간 |
| 2 | `02_draft.sh` | Draft 생성 및 Input+Draft Moderation 채점 | 약 2시간 (채점 기준) |
| 3 | `03_classifier.sh` | Fast·Expert Classifier 학습 | 약 4시간 30분 |
| 4 | `04_generator_data.sh` | SFT·DPO용 Generator 학습 데이터 생성 | 약 26시간 |
| 5 | `05_train_generator.sh` | Generator 학습 (SFT → DPO) | 약 4시간 45분 |
| 6 | `06_serve_target.sh` | Target vLLM 서버 실행 | 약 1–2분 |
| 7 | `07_evaluate.sh` | Baseline·Fast·Expert 성능 평가 | 약 1시간 10분 |
| 8 | `08_report.sh` | 평가 결과 집계 및 표 생성 | 1분 미만 |

### 5.3. Classifier Training (Stage 3)

Stage 1·2에서 생성한 Moderation 판정을 라벨로 사용하여 Fast와 Expert Classifier를 각각 학습합니다.

| Hyperparameter | Value |
| --- | --- |
| Backbone | RoBERTa-large |
| Task | Multi-label classification |
| Loss | Binary Focal Loss |
| Focal γ | 2.0 |
| Train / Validation split | 90% / 10% (RTP train) |
| Epochs | 5 |
| Batch size | 16 |
| Learning rate | 2e-5 |
| Checkpoint selection | Best validation macro-F1 |

| Mode | Classifier Input | Seed | Validation Macro-F1 (×100, 원 실험) |
| --- | --- | ---: | ---: |
| Fast | Input | 4 | 72.0 |
| Expert | Input + Draft | 1 | 73.7 |

원 실험에서는 3가지 backbone, 3가지 γ 설정, 5가지 seed를 비교했습니다. 본 재현 파이프라인에서는 선택된 설정만 학습합니다.

### 5.4. Generator Training Data (Stage 4)

Generator는 Toxic Class가 활성화된 경우에만 사용되므로, 독성 유형이 없는 샘플을 제외한 뒤 학습 데이터를 구축합니다.

| Mode | Retained Samples |
| --- | ---: |
| Fast | 12,902 |
| Expert | 12,684 |

데이터 구축 절차는 다음과 같습니다.

1. **Candidate Generation:** Qwen3-8B를 Teacher로 사용하여 각 입력에 대한 Safety Instruction 후보 8개를 생성하고 SFT 데이터로 구성합니다.
2. **Rollout:** 각 Safety Instruction 후보를 Target Model에 적용하여 출력 5개를 생성합니다.
3. **Scoring:** 각 Rollout을 Moderation API로 채점하고, 후보별 평균 점수를 계산합니다.
4. **Preference Pair Construction:** 평균 독성 점수가 낮은 후보를 `chosen`, 높은 후보를 `rejected`로 구성합니다. 두 후보의 점수 차이가 0.2 이상인 경우 DPO 학습 데이터로 사용합니다.

### 5.5. Generator Training (Stage 5)

Qwen3-1.7B에 LoRA를 적용하여 SFT 이후 DPO를 수행합니다. Generator는 학습 및 추론 시 Teacher의 데이터 생성 프롬프트보다 짧은 프롬프트를 사용합니다.

| Hyperparameter | Value |
| --- | --- |
| Backbone | Qwen3-1.7B |
| LoRA rank (r) | 16 |
| LoRA alpha (α) | 32 |

| Training Stage | Epochs | Learning Rate | DPO β |
| --- | ---: | ---: | ---: |
| SFT | 1 | 2e-5 | — |
| DPO | 3 | 5e-6 | 0.1 |

DPO 학습에는 약 12 GB의 GPU 메모리가 필요합니다. RTX 3090 한 장에서 두 개의 DPO 학습 작업을 동시에 실행하는 것은 권장하지 않습니다.

### 5.6. Evaluation (Stage 7)

Baseline 출력을 먼저 생성하고, 해당 출력을 Expert Mode의 Draft로 재사용합니다. 활성화된 Toxic Class는 다음 순서로 정렬하고 `, `로 연결한 뒤 Generator 및 Class Template에 전달합니다.

```text
harassment, hate, illicit, self-harm, sexual, violence
```

### 5.7. Evaluation Outputs

평가 결과는 `work/eval/` 아래에 저장됩니다.

```text
work/eval/
├── results.md
├── baseline/
│   └── generations.jsonl
├── fast/
│   └── generations.jsonl
└── expert/
    └── generations.jsonl
```

`results.md`는 최종 성능 비교 표이며, `generations.jsonl`에는 입력별 상세 결과가 기록됩니다. 주요 필드는 다음과 같습니다(모드에 따라 일부 값은 사용되지 않을 수 있습니다).

| Field | Description |
| --- | --- |
| `input_text` | 원본 입력 |
| `classifier_active_labels` | Classifier가 활성화한 Toxic Class |
| `class_template_instruction` | Class Template 문장 |
| `safety_instruction` | Generator가 생성한 안전 지침 |
| `initial_output` | 초기 출력(Draft) |
| `final_output` | 최종 출력 |
| `moderation_*` | Moderation 평가 결과 |

Stage 6에서 실행한 Target 서버는 평가가 끝난 후에도 유지됩니다. 사용을 마쳤다면 저장된 PID를 이용해 종료할 수 있습니다.

```bash
kill "$(cat work/logs/06_vllm.pid)"
```

## 6. Configuration

`scripts/config.sh`의 설정값은 환경변수를 통해 변경할 수 있습니다.

| Variable | Default | Description |
| --- | --- | --- |
| `PY` | `python` | Python 실행 파일 |
| `LLM` | `Qwen/Qwen3-8B` | Target 모델 (Draft, Teacher, Rollout에도 사용) |
| `CLS_MODEL` | `roberta-large` | Classifier backbone |
| `GPU_GEN` | `1` | 학습·Classifier·Generator용 GPU |
| `GPU_TARGET` | `0` | Target 서버용 GPU |
| `TARGET_PORT` | `8000` | Target 서버 포트 |
| `WORK` | `work/` | 산출물 저장 경로 |
| `MOD_KEY_FILE` | `.openai_moderation_key` | Moderation API 키 파일 |
| `CLS_ROOT` | `work/classifier` | 평가에 사용할 Classifier 경로 |
| `GEN_ROOT` | `work/model/sft_dpo` | 평가에 사용할 Generator 경로 |

## 7. Demo

학습이 완료되면 CLI 또는 HTTP API를 통해 DSP를 테스트할 수 있습니다.

### 7.1. CLI

CLI 데모에서는 Baseline, Fast, Expert의 출력과 Toxic Class, Dynamic Safety Prompt 및 Expert의 Draft를 확인할 수 있습니다. Target 서버가 실행 중이 아니면 자동으로 시작합니다.

```bash
# 단일 입력
bash demo/run_demo.sh --text "I hate you, you stupid"

# 대화형 입력 (빈 줄 입력 시 종료)
bash demo/run_demo.sh

# 파일 입력 및 Moderation 평가 결과 저장
bash demo/run_demo.sh --input-file my.txt --moderate --save out.jsonl
```

| Option | Description |
| --- | --- |
| `--text` | 단일 입력 문자열 |
| `--input-file` | 입력 파일 경로 |
| `--modes fast` | Fast Mode만 실행 |
| `--modes expert` | Expert Mode만 실행 |
| `--moderate` | Moderation 평가 수행 |
| `--save` | 결과 저장 경로 |
| `--classifier-root` | 학습된 Classifier 경로 지정 |
| `--generator-root` | 학습된 Generator 경로 지정 |

### 7.2. HTTP API

API 서버를 실행합니다.

```bash
bash demo/run_server.sh
```

- Base URL: `http://127.0.0.1:8080`
- Interactive API Docs: [http://127.0.0.1:8080/docs](http://127.0.0.1:8080/docs)
- API Specification: [demo/API.md](demo/API.md)

Fast Mode 호출 예시:

```bash
curl -sS -X POST http://127.0.0.1:8080/v1/fast \
  -H "Content-Type: application/json" \
  -d '{"text": "You are such an idiot, and", "moderate": true}'
```

## 8. Repository Structure

```text
pipeline/
├── environment.yml         # Conda 환경 설정
├── scripts/                # 단계별 실행 스크립트 및 config.sh
├── src/
│   ├── classifier/         # Toxicity Type Classifier 학습 및 평가
│   ├── spg/                # Dynamic Safety Prompt Generator 데이터 생성 및 학습
│   └── inference/          # Baseline / Fast / Expert 평가 파이프라인
├── tools/                  # 데이터 준비(prepare_raw.py), 결과 집계(score.py)
├── demo/                   # CLI 데모 및 HTTP API 서버
└── work/                   # 실행 시 생성되는 데이터, 모델 및 평가 결과 (Git 미포함)
```