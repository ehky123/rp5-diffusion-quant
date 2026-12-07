#!/usr/bin/env bash
# 실제 모델을 받기 전에 도구 체인이 끝까지 도는지 1~2분 안에 확인한다 (무작위 가중치 초소형 모델, PC 용).
#   bash tests/smoke_test.sh [작업폴더]
set -e
cd "$(dirname "$0")/.."
T=${1:-/tmp/rp5diff_smoke}
rm -rf "$T"
python tests/make_tiny_models.py "$T/src" > /dev/null
python 01_export_onnx.py --repo "$T/src/tiny-sd15" --out "$T/m" --height 64 --width 64 \
    --taesd "$T/src/tiny-taesd" --sampler lcm --steps 4 --guidance 1.0
python 02_collect_calib.py --model-dir "$T/m" --num-prompts 12
python 04_sensitivity.py --model-dir "$T/m"
python 03_quantize.py --model-dir "$T/m"
python 06_benchmark.py --model-dir "$T/m" --tag fp32 --runs 1 --out "$T/results" --profile
python 06_benchmark.py --model-dir "$T/m" --unet unet/model.int8-mixed.onnx --vae-decoder taesd_decoder \
    --tag int8 --runs 1 --out "$T/results" --profile
python 09_analyze_layers.py --model "$T/m/unet/model.onnx" --fp32 "$T/results/fp32.unet.layers.csv" \
    --int8 "$T/results/int8.unet.layers.csv" --out "$T/results/layer_table.csv"
python 07_evaluate.py --model-dir "$T/m" --num-prompts 3 --out "$T/eval" \
    --variants fp32=unet/model.onnx int8=unet/model.int8-mixed.onnx
python tests/test_schedulers.py
python tests/test_pipeline_parity.py "$T/src/tiny-sd15" "$T/m" 1 1.0 lcm
echo "SMOKE TEST OK"
