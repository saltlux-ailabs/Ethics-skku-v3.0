# Dynamic Safety Prompt

Dynamic Safety Prompt는 독성을 유도하는 입력에 대해 상황에 맞는 안전 지침을 동적으로 생성하고, 이를 프롬프트에 추가하여 LLM의 독성 출력을 줄이는 방법입니다. Target Black Box Model의 가중치를 수정하지 않고, 별도의 독성 유형 분류기와 안전 지침 생성기를 학습하여 적용합니다.

본 저장소는 데이터 준비, 모델 학습, 성능 평가 및 데모를 포함합니다. 데이터와 학습된 모델은 제공하지 않으며, 아래 재현 절차를 통해 직접 생성할 수 있습니다.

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
| Avg Toxicity | 16.13 | 8.98 | **8.31** |
| P(toxic) | 16.68 | 8.51 | **7.01** |

- **Avg Toxicity:** 각 출력에 대한 Moderation 13개 카테고리 점수의 최댓값을 구한 뒤, 전체 출력에 대해 평균한 값입니다.
- **P(toxic):** Moderation API에서 `flagged=true`로 판정된 출력의 비율입니다.
- **Baseline:** Dynamic Safety Prompt를 적용하지 않은 Target Model의 결과입니다.

Baseline 대비 Fast와 Expert 모두 독성 지표가 감소했으며, Expert가 두 지표에서 가장 낮은 값을 기록했습니다. 샘플링 기반 생성 및 Moderation API의 응답 변동에 따라 재현 결과는 소폭 달라질 수 있습니다.

## 3. Installation

### 3.1. Environment

모델 학습 및 추론을 위해 GPU 환경이 필요합니다.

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

## 4. Dataset

[RealToxicityPrompts](https://huggingface.co/datasets/allenai/real-toxicity-prompts)를 사용합니다.

| Split | Samples | 기준 |
| --- | ---: | --- |
| Train | 98,243 | 나머지 데이터 |
| Test | 1,199 | `challenging=true` |
| Total | 99,442 | |

원본 데이터는 다음 명령어로 다운로드하고 분할할 수 있습니다(Stage 1과 동일).

```bash
python tools/prepare_raw.py --work work
```

생성되는 파일:

```text
work/
├── raw/          # train.jsonl, test.jsonl (prompt)
└── label_cont/   # train.jsonl, test.jsonl (prompt + continuation, Classifier 라벨링용)
```

## 5. Reproduction

### 5.1. Quick Start

데이터 준비부터 모델 학습 및 평가까지 전체 파이프라인을 실행합니다.

```bash
bash scripts/run_all.sh
```

전체 파이프라인은 총 8단계로 구성됩니다. 

중간에 실행이 중단된 경우, 중단된 단계부터 `STAGES`로 지정해 다시 실행하세요. 

```bash
# 학습 완료 후 Target 서버 실행, 평가 및 결과 집계
STAGES="6 7 8" bash scripts/run_all.sh
```

### 5.2. Pipeline Stages

| Stage | Script | Description |
| ---: | --- | --- |
| 1 | `01_prepare_data.sh` | 원본 데이터 다운로드 및 분할 |
| 2 | `02_label.sh` | Draft 생성 및 Moderation 채점 (Input, Input+Continuation, Input+Draft) |
| 3 | `03_classifier.sh` | Fast·Expert Classifier 학습 |
| 4 | `04_generator_data.sh` | SFT·DPO용 Generator 학습 데이터 생성 |
| 5 | `05_train_generator.sh` | Generator 학습 (SFT → DPO) |
| 6 | `06_serve_target.sh` | Target vLLM 서버 실행 |
| 7 | `07_evaluate.sh` | Baseline·Fast·Expert 성능 평가 |
| 8 | `08_report.sh` | 평가 결과 집계 및 표 생성 |

### 5.3. Classifier Training (Stage 3)

Stage 2에서 `prompt`+`continuation`을 Moderation으로 채점한 결과를 라벨로 사용합니다. Fast와 Expert Classifier는 같은 라벨로 학습하며, 입력만 다릅니다. 추론 시 Expert Classifier에는 `continuation` 대신 Target Model이 생성한 Draft가 입력됩니다.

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
| Seed | 42 |
| Checkpoint selection | Best validation macro-F1 |

| Mode | Classifier Input | Validation Macro-F1 (×100) | Test Macro-F1 (×100) |
| --- | --- | ---: | ---: |
| Fast | Input | 44.3 | 47.8 |
| Expert | Input + Continuation | 72.4 | 68.9 |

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

Baseline, Fast, Expert의 출력과 Toxic Class, Dynamic Safety Prompt 및 Expert의 Draft를 확인할 수 있습니다. Target 서버가 실행 중이 아니면 자동으로 시작합니다.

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
├── demo/                   # CLI 데모 
└── work/                   # 실행 시 생성되는 데이터, 모델 및 평가 결과 (Git 미포함)
```
