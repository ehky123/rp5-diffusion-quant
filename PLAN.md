# 실험 계획 — RP5 에서 양자화된 Diffusion 모델 구동

코드 사용법은 [README.md](README.md). 이 문서는 "무엇을, 어떤 순서로, 무엇을 남기며" 할지를 정리한다.
숫자 목표와 일정은 제안이므로 수업 일정에 맞춰 고치면 된다.

## 1. 목표와 성공 기준

| 구분 | 내용 | 판정 |
|---|---|---|
| 1차 목표 | RP5 단독으로 512px 이미지 1장을 수십 초 안에 생성 | `06_benchmark.py` 의 합계 시간(로드 제외) |
| 품질 | 양자화 후에도 FP32 와 같은 그림으로 보일 것 | 비교 그리드 + FP32 대비 PSNR, CLIP score 변화 |
| 메모리 | 8GB 안에서 스왑 없이 동작, 단계별 피크 파악 | 단계별 RSS 피크 |
| 이해 | 양자화가 품질·속도·메모리에 주는 영향을 수치로 설명 | 아래 실험 E2~E10 의 표와 그림 |

1차 목표를 못 맞춰도 "어디서 시간이 쓰이는지"를 층별로 보여 주면 과제의 취지는 충족된다.

## 2. 모델 선정

구조가 다른 세 가지를 쓴다. 한 모델만으로는 결과가 그 모델의 특성인지 일반적인 현상인지 구분할 수 없다.

| 역할 | 프리셋 | 고른 이유 | 막히면 |
|---|---|---|---|
| 주력 (양자화 실험) | `tiny-sd-lcm` | 소형 UNet + 4 step. step 수가 여럿이라 timestep 별 민감도까지 볼 수 있다 | 품질이 나쁘면 `lcm-dreamshaper` |
| 속도 후보 | `sdxs` | 1 step + TAESD. 1차 목표를 맞출 가능성이 가장 높다 | `sd-turbo` |
| 큰 UNet 기준선 | `sd15-lcm` 또는 `lcm-dreamshaper` | FP32 와 INT8 의 메모리·속도 차이가 가장 크게 드러난다 | PC RAM 이 부족하면 생략 |

먼저 PC 에서 세 모델의 FP32 이미지를 눈으로 확인하고 시작한다. 여기서 그림이 이상하면 양자화 이전의 문제다.

## 3. 일정 (4주 가정)

| 주 | 할 일 | 끝났다는 기준 |
|---|---|---|
| 1 | PC·파이 환경 구성, 세 모델 export, FP32 이미지 확인, 파이에서 FP32 베이스라인(E1) | `results/summary.csv` 에 모델별 fp32 행, 층별 프로파일 |
| 2 | calibration 수집, 민감도 분석(E3), 프리셋별 양자화(E2), PC 품질 평가, 파이 속도 측정 | 프리셋별 품질·속도·크기 표 초안 |
| 3 | 세부 실험(E4~E8), 메모리 실험(E9), 층별 분석(E10) | 그림 초안 전부 |
| 4 | 데모(`app.py`), 영상(선택, E12), 보고서 작성, 부족한 측정 보충 | 데모 동작, 보고서 |

## 4. 실험 목록

| ID | 답하려는 질문 | 실행 | 남는 것 |
|---|---|---|---|
| E1 | FP32 에서 어디가 병목인가 (UNet step / VAE / 로드, 어떤 층) | `06_benchmark.py --tag fp32 --profile`, VAE 와 `taesd_decoder` 각각 | 모델별 step 시간, RSS, `fp32.unet.layers.csv` |
| E2 | 프리셋(full / mixed / conservative)에 따라 품질과 속도가 어떻게 바뀌나 | `03_quantize.py --preset ...` → `07_evaluate.py`, `06_benchmark.py` | 품질·속도·크기 표, 비교 그리드 |
| E3 | 어떤 층이 양자화에 민감한가, 연산량의 몇 %까지 INT8 로 돌릴 수 있나 | `04_sensitivity.py --group-by kind --cumulative`, `--group-by block` | 민감도 순위, 누적 곡선 |
| E4 | 양자화 세부 설정의 영향 | `--act-type qint8/quint8`, `--no-per-channel`, `--calib-method`, `--calib-samples 16/64/128` | 설정별 SQNR·속도 |
| E5 | W4A8 은 품질을 얼마나 잃나, 어느 층을 8bit 로 남기면 회복되나 | `--weight-bits 4`, `--w4-keep8-kinds ...` | W8 대비 품질 차이, 이론적 크기 |
| E6 | 텍스트 인코더·디코더도 양자화할 가치가 있나 | `--component text_encoder --mode dynamic`, `--component taesd_decoder --preset full` | 크기 절감과 품질 변화 |
| E7 | 런타임 옵션의 영향 | `--threads 1/2/3/4`, `--no-arena`, `--low-mem`, `--opt-level` | 스레드 확장성, 메모리-속도 교환 |
| E8 | 해상도와 step 수의 영향 | `01_export_onnx.py --height 384 --width 384`, `--steps 1/2/4/8` | 시간·품질 곡선 |
| E9 | DRAM 이 얼마나 있어야 제 속도가 나오나, 양자화가 그 지점을 얼마나 낮추나 | `10_mem_sweep.py --limits ...` (FP32 와 INT8 각각) | 지연 시간 vs 메모리 예산 곡선 |
| E10 | INT8 이득이 층마다 왜 다른가 | `09_analyze_layers.py --fp32 ... --int8 ...` | kind 별 이득, 연산/메모리 항 분해, `layer_table.csv` |
| E11 (선택) | 다른 런타임과 비교 | stable-diffusion.cpp 등을 별도 설치해 같은 모델·설정으로 측정 | 런타임 비교 표 |
| E12 (선택) | 짧은 영상 | `08_make_video.py` | GIF |

E2 와 E3 은 한 쌍이다. E3 의 순위로 `--exclude-top-k` 를 정하고, 그 결과를 E2 의 표에 한 줄로 추가한다.

## 5. 개선 아이디어 (효과가 클 것으로 예상되는 순)

1. **TAESD 디코더로 교체** — step 수가 적을수록 VAE 디코딩의 비중이 커진다. 가장 먼저 해 볼 것.
2. **민감도 기반 mixed precision** — 민감하지만 연산량이 작은 그룹만 FP32 로 남긴다(E3).
3. **calibration 개선** — 샘플 수, percentile, 프롬프트 다양성. minmax 가 이상치에 끌려가면 percentile 을 시도.
4. **활성값 타입과 per-channel 설정 비교**(E4) — 파이에서 실제로 빠른 조합을 고른다.
5. **해상도 384px + 간단한 업스케일** — 512px 가 목표 시간을 넘길 때의 차선책.
6. **스레드·전원·발열 관리** — governor 를 performance 로, 쿨러 필수. 측정 편차를 줄이는 것 자체가 개선이다.
7. **로드 시간 단축** — ORT 가 최적화한 그래프를 저장해 재사용 (미구현, 데모 체감 속도용).
8. **다른 런타임** — XNNPACK 실행 프로바이더를 포함한 ORT 빌드, ncnn, stable-diffusion.cpp (E11).

## 6. 보고서에 들어갈 표와 그림

- 표 1. 모델별 FP32 베이스라인 (step 시간, 합계, 로드, 피크 RSS, 파일 크기) — E1
- 그림 1. UNet 1회 실행의 시간 분해 (연산 종류별, kind 별) — E1, E10
- 그림 2. 민감도 순위와 누적 양자화 곡선 — E3
- 표 2. 양자화 설정별 품질(PSNR, CLIP), 속도, 크기 — E2, E4, E5
- 그림 3. 설정별 이미지 비교 그리드 (`eval/.../grid.png`) — E2
- 표 3. 메모리: 단계별 피크와 메모리 예산별 지연 시간 — E7, E9
- 한계와 미해결 문제: 품질 지표의 표본 수, PC 와 파이의 수치 차이, W4 는 시뮬레이션이라는 점

## 7. 위험 요소

| 위험 | 대비 |
|---|---|
| 커뮤니티 모델(`tiny-sd-lcm`)의 품질이 낮음 | `lcm-dreamshaper` 로 교체. 1주차에 FP32 그림부터 확인 |
| PC RAM 부족으로 큰 UNet 을 변환·양자화하지 못함 | 소형 모델 두 개로 진행하고 큰 모델은 FP32 측정만 |
| INT8 속도 이득이 기대보다 작음 | 실패가 아니라 결과다. E10 으로 원인(Q/DQ 경계, FP32 로 남은 정규화)을 보여 준다 |
| 양자화 후 이미지가 무너짐 | `--preset conservative`, `--exclude-top-k`, percentile calibration 순으로 완화 |
| 발열·전원으로 측정이 흔들림 | 쿨러, 정격 전원, `--cooldown`, `throttled` 확인 |
| FID 표본 부족 | PSNR·CLIP·그리드를 주 지표로 쓰고 FID 는 참고로만 |

## 8. 기말 이후를 위해 남겨 둘 것

방향은 기말 이후에 정한다. 그때 판단 근거로 쓸 수 있도록 다음을 지금부터 남긴다.

- `results/` 전체와 `layer_table.csv`, `sensitivity.*.json`, `model.<tag>.json` (모델 세 개 모두)
- 측정 환경 기록: OS·onnxruntime 버전, 쿨러·전원, 스왑 위치 (`<tag>.json` 의 `system` 항목 + 메모)
- 예상과 달랐던 결과의 목록. 특히 다음 세 가지:
  1. INT8 이득이 층 종류나 해상도 단계에 따라 얼마나 다른가 (E10)
  2. "연산 항 + 메모리 이동 항" 모델이 실측을 얼마나 설명하는가 (E10 의 R²)
  3. 메모리 예산을 줄일 때 성능이 꺾이는 지점이 양자화 설정에 따라 어떻게 달라지는가 (E9)
