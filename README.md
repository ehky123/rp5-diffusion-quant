# rp5-diffusion-quant

Raspberry Pi 5(Cortex-A76 ×4, 8GB, GPU 가속 없음)에서 양자화한 text-to-image Diffusion 모델을 돌리기 위한 과제용 코드.
무거운 작업(ONNX 변환, calibration, 양자화, 품질 평가)은 PC 에서 하고, 파이에서는 `onnxruntime + numpy + tokenizers` 만으로 추론·측정한다.

실험 계획과 일정은 [PLAN.md](PLAN.md) 참고.

## 구성

| 파일 | 실행 위치 | 하는 일 |
|---|---|---|
| `01_export_onnx.py` | PC | diffusers 모델 → 고정 shape ONNX (text_encoder / unet / vae_decoder / taesd_decoder), LoRA 병합, `meta.json` |
| `02_collect_calib.py` | PC | FP32 파이프라인을 실제로 돌려 모든 step 의 UNet 입력을 저장 (calibration 데이터) |
| `03_quantize.py` | PC | PTQ: 정적 INT8(QDQ) / 동적 INT8 / mixed-precision 프리셋 / W4A8 시뮬레이션 |
| `04_sensitivity.py` | PC | 층 그룹별 민감도(SQNR) + 연산량 비중, 누적 양자화 곡선 |
| `05_generate.py` | RP5·PC | 이미지 생성 CLI |
| `11_export_controlnet.py` | PC | ControlNet 과 잔차 입력 UNet 을 ONNX 로 내보냄 (`05_generate.py --photo` 용) |
| `06_benchmark.py` | RP5 | step 시간, 단계별 RSS 피크, 온도/스로틀링, `--profile` 로 층별 시간 |
| `07_evaluate.py` | PC | FP32 대비 PSNR, CLIP score, FID, 비교 그리드 이미지 |
| `08_make_video.py` | RP5·PC | latent 보간 GIF (영상 도전 과제) |
| `09_analyze_layers.py` | PC·RP5 | 층별 실측 시간 × MACs·가중치·활성값 크기 → kind 별 INT8 이득, 연산/메모리 항 분해 |
| `10_mem_sweep.py` | RP5 | cgroup 메모리 제한별 벤치마크 |
| `app.py` | RP5 | Gradio 데모 |
| `rp5diff/` | – | NumPy 샘플러(LCM/Euler), ORT 파이프라인, 그래프·양자화 유틸, 메모리/온도 측정 |
| `tests/` | PC | 샘플러·파이프라인이 diffusers 와 같은 결과를 내는지 확인 |

## 설치

```bash
# PC
pip install -r requirements-pc.txt
# Raspberry Pi 5 (64-bit OS)
python -m venv ~/venv && source ~/venv/bin/activate
pip install -r requirements-pi.txt
```

## 실행 순서 (예: tiny-sd-lcm)

```bash
python 01_export_onnx.py --list                      # 프리셋 목록

# ---------- PC ----------
python 01_export_onnx.py --preset tiny-sd-lcm --out models/tiny-sd-lcm
python 05_generate.py   --model-dir models/tiny-sd-lcm --prompt "a corgi on the beach"   # FP32 확인
python 02_collect_calib.py --model-dir models/tiny-sd-lcm
python 04_sensitivity.py   --model-dir models/tiny-sd-lcm --cumulative
python 03_quantize.py --model-dir models/tiny-sd-lcm                       # → unet/model.int8-mixed.onnx
python 03_quantize.py --model-dir models/tiny-sd-lcm --preset full         # → 비교용 int8-full
python 03_quantize.py --model-dir models/tiny-sd-lcm --weight-bits 4       # → w4a8-mixed (시뮬레이션)
python 03_quantize.py --model-dir models/tiny-sd-lcm --component text_encoder --mode dynamic
python 07_evaluate.py --model-dir models/tiny-sd-lcm --seeds 2 --clip --out eval/tiny-sd-lcm \
    --variants fp32=unet/model.onnx int8-mixed=unet/model.int8-mixed.onnx int8-full=unet/model.int8-full.onnx \
               int8-taesd=unet/model.int8-mixed.onnx@taesd_decoder

# ---------- 파이로 복사 (중간 산출물 제외) ----------
rsync -av --exclude calib --exclude '*.pre.onnx*' --exclude 'calib_cache*' models/tiny-sd-lcm pi@<IP>:~/rp5/models/

# ---------- RP5 ----------
python 06_benchmark.py --model-dir models/tiny-sd-lcm --threads 4 --tag fp32 --profile
python 06_benchmark.py --model-dir models/tiny-sd-lcm --threads 4 --tag int8-mixed-taesd --profile \
    --unet unet/model.int8-mixed.onnx --vae-decoder taesd_decoder
python 09_analyze_layers.py --model models/tiny-sd-lcm/unet/model.onnx \
    --fp32 results/fp32.unet.layers.csv --int8 results/int8-mixed-taesd.unet.layers.csv
python app.py --model-dir models/tiny-sd-lcm --unet unet/model.int8-mixed.onnx --vae-decoder taesd_decoder --threads 4
```

## 모델 프리셋

| 프리셋 | Hugging Face 저장소 | 기본 추론 | 용도 |
|---|---|---|---|
| `sd15` | stable-diffusion-v1-5/stable-diffusion-v1-5 | Euler 20 step, CFG 7.5 | 느린 FP32 기준선 |
| `tiny-sd`, `small-sd` | segmind/tiny-sd, segmind/small-sd | Euler 20 step, CFG 7.5 | 소형 UNet 기준선 |
| `bk-sdm-tiny` | nota-ai/bk-sdm-tiny | Euler 20 step, CFG 7.5 | 소형 UNet 기준선 |
| `sd15-lcm` | SD1.5 + latent-consistency/lcm-lora-sdv1-5 (병합) | LCM 4 step | few-step, 큰 UNet |
| `lcm-dreamshaper` | SimianLuo/LCM_Dreamshaper_v7 | LCM 4 step, guidance 8 (w-embedding) | few-step 정식 증류 |
| `tiny-sd-lcm` | akameswa/lcm-tiny-sd | LCM 4 step | 소형 + few-step (개인 업로드 모델, 품질 확인 필요) |
| `sd-turbo` | stabilityai/sd-turbo | Euler 1 step | 1-step, 텍스트 인코더가 큼 |
| `sdxs`, `sdxs-0.9` | IDKiro/sdxs-512-dreamshaper, IDKiro/sdxs-512-0.9 | Euler 1 step | 1-step 소형 |

프리셋에 없는 모델은 `--repo <id 또는 로컬 경로> [--lora ...] --sampler ... --steps ... --guidance ...` 로 지정한다.
SD1.x / SD2.x 계열(UNet, 텍스트 인코더 1개)만 지원한다. 각 모델의 라이선스는 모델 카드에서 확인할 것.

## 양자화 옵션

층은 이름으로 분류된다(`rp5diff/graph_utils.py`).

| kind | 뜻 | mixed | conservative |
|---|---|---|---|
| `attn_matmul` | 가중치 없는 MatMul (Q·Kᵀ, softmax·V) | FP32 | FP32 |
| `time_emb` | timestep 임베딩 경로 | FP32 | FP32 |
| `io_conv` | conv_in / conv_out | FP32 | FP32 |
| `attn_self`, `attn_cross`, `attn_ff` | attention 의 linear 층 | INT8 | FP32 |
| `attn_proj`, `res_conv`, `resample` | proj conv, ResNet conv, down/upsampler | INT8 | INT8 |

- `--preset full` 은 전부 양자화한다. attention 곱까지 8bit 가 되면 ORT 가 Softmax 도 정수로 융합하므로 품질이 크게 떨어질 수 있다. "왜 mixed 가 필요한가"를 보여 주는 비교 대상으로 쓴다.
- `--sensitivity <json> --exclude-top-k K` 로 민감도 상위 그룹을 추가로 FP32 에 남긴다.
- `--weight-bits 4` 는 **시뮬레이션**이다. 가중치를 채널별 4bit 격자(MSE clipping)로 맞춘 뒤 INT8 로 실행한다. 품질 영향은 볼 수 있지만 파일 크기와 속도는 INT8 과 같다(이론적 크기는 json 에 기록). MatMul/Gemm 가중치는 ORT 가 텐서 단위 8bit 로 다시 양자화하므로 약간의 추가 오차가 있다.
- 결과마다 `model.<tag>.json` 에 설정, 크기, 양자화된 연산량 비중, FP32 대비 SQNR 이 남는다.

## 측정 규약 (나중에 다시 재지 않으려면)

- 액티브 쿨러와 정격 전원(5V 5A)을 쓰고, `06_benchmark.py` 가 출력하는 온도·`throttled` 값을 확인한다. `throttled` 가 `0x0` 이 아니면 그 측정은 버린다.
- 항상 `--threads 4 --warmup 1 --runs 3` 이상, 같은 프롬프트·seed. 설정마다 `--tag` 를 다르게 준다.
- 다른 프로세스(브라우저, 데스크톱)를 끄고 측정한다. 가능하면 SSH 로 접속해 헤드리스로.
- `results/` 폴더 전체(`*.json`, `summary.csv`, `*.layers.csv`)를 보관한다.

## 설치 확인 (1~2분)

```bash
bash tests/smoke_test.sh        # 무작위 가중치 초소형 모델로 export→양자화→벤치마크→평가까지 실행
```

## 검증 상태

작성 환경에서는 Hugging Face 에 접속할 수 없어 **무작위 가중치의 초소형 SD 구조 모델**로만 시험했다 (torch 2.14, diffusers 0.43, transformers 5.23, onnxruntime 1.32, x86).

확인한 것
- NumPy 샘플러(LCM / Euler / Euler-a)가 diffusers 스케줄러와 수치적으로 일치 (`tests/test_schedulers.py`)
- ONNX 파이프라인의 최종 이미지가 diffusers 파이프라인과 일치: CFG, 1-step turbo, LCM w-embedding 포함 (`tests/test_pipeline_parity.py`)
- export(dynamo·legacy 두 exporter), LoRA 병합, calibration 수집, 정적/동적/mixed/W4 양자화, 민감도 분석, 벤치마크·프로파일, 층별 분석, 평가(PSNR·그리드), GIF 생성, 타일 디코딩이 끝까지 실행됨

확인하지 못한 것
- **실제 모델 가중치로의 실행과 이미지 품질**, 프리셋의 저장소가 그대로 로드되는지
- **Raspberry Pi(ARM) 에서의 실행과 속도**. 초소형 모델에서는 INT8 이 오히려 느리게 나오는데(연산이 너무 작아 Q/DQ 오버헤드가 지배), 실제 크기 모델에서의 이득은 파이에서 재 봐야 안다.
- 2GB 를 넘는 모델(SD1.5 FP32 UNet)의 외부 데이터 경로, `07_evaluate.py --clip/--fid`, `app.py`, `10_mem_sweep.py`

## 알아둘 점

- **PC 메모리**: SD1.5 급 UNet 을 export·양자화할 때 모델 크기의 2~3배 RAM 이 필요하다(16GB 이상 권장). 소형 모델부터 시작할 것.
- **x86 과 ARM 의 차이**: 파이프라인은 `session.qdqisint8allowed=1` 을 켜서 양쪽에서 같은 정수 커널 그래프가 되게 한다. VNNI 가 없는 x86 CPU 는 정수 곱에서 포화가 생길 수 있어 PC 의 품질 평가가 파이보다 약간 나쁘게 나올 수 있다. 최종 그림 몇 장은 파이에서 직접 생성해 확인할 것.
- **활성값 타입**: 기본은 ORT 권장대로 `qint8`. 파이에서 `--act-type quint8` 버전과 속도를 비교해 볼 것.
- **CFG 를 쓰는 모델**(sd15, tiny-sd 등)은 step 마다 UNet 을 두 번 호출한다(배치 1 고정).
- **타일 디코딩**(`--vae-latent-size`)은 피크 메모리를 줄이지만 타일마다 정규화 통계가 달라 이미지가 전체 디코딩과 달라진다.
- **exporter**: torch 2.9 이상은 dynamo, 그 미만은 legacy(TorchScript)를 자동 선택한다. 실패하면 다른 쪽으로 재시도한다.
- calibration 캐시(`calib_cache.*.json`)는 최신 onnxruntime 에서만 쓰인다. 없으면 매번 calibration 을 다시 한다.

## 파이에서 명령으로 그림 만들기 (sdxs, 2 GB)

화면 출력은 영어로만 나온다.

```
bash bundle/pi_draw.sh "A ironman mark42 standing alone"            # 글 → 그림
bash bundle/pi_draw.sh "a red fox in a snowy forest" ghibli         # 둘째 인자는 style
python bundle/pi_upload.py                                          # 휴대폰에서 사진 받기 (같은 Wi-Fi, 출력된 주소로 접속)
bash bundle/pi_photo.sh photos/phone_XXXX.jpg "a man sitting at a desk" ghibli   # 사진 → 그림
```

사진 → 그림은 ControlNet(스케치) 방식이다. 사진에서 윤곽선만 뽑아 쓰므로 구도는 유지되고, 내용과 색·스타일은 프롬프트가 정한다.
프롬프트에 사진의 내용을 써야 한다. 일반 img2img 는 1-step 모델에서 동작하지 않았다.
