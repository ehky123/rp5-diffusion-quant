#!/usr/bin/env bash
# [RP5] sdxs 의 속도·메모리 측정을 순서대로 실행한다.
#   bash bundle/pi_measure_sdxs.sh            # 1) 속도  2) 메모리 옵션
#   bash bundle/pi_measure_sdxs.sh sweep      # 3) 메모리 제한 실험 (sudo 와 메모리 cgroup 필요, 10_mem_sweep.py 참고)
# 결과: results/<tag>.json, results/summary.csv, results/<tag>.unet.layers.csv, results/<tag>.png
# 측정 전: 액티브 쿨러, 정격 전원(5V 5A), 다른 프로그램 종료. 출력의 throttled 가 0x0 이 아니면 그 측정은 버린다.
set -e
cd "$(dirname "$0")/.."
M=models/sdxs
INT8=unet/model.int8-mixed-xup2sc.onnx
COMMON="--model-dir $M --threads 4 --warmup 1 --runs 3 --cooldown 5"

if [ "${1:-}" != "sweep" ]; then
  echo "########## 1) 속도: FP32 대 INT8 (층별 프로파일 포함) ##########"
  python 06_benchmark.py $COMMON --tag sdxs-fp32 --profile --save-image
  python 06_benchmark.py $COMMON --tag sdxs-int8-mixed-xup2sc --profile --save-image --unet $INT8
  python 06_benchmark.py $COMMON --tag sdxs-int8-mixed-xup2sc-u8 --profile --unet unet/model.int8-mixed-xup2sc-u8.onnx
  python 06_benchmark.py $COMMON --tag sdxs-int8-full-xup2sc --profile --save-image --unet unet/model.int8-full-xup2sc.onnx
  python 06_benchmark.py $COMMON --tag sdxs-int8-mixed-xup2sc-te8 --save-image --unet $INT8 \
      --text-encoder text_encoder/model.dyn-int8.onnx
  # shortcut conv 를 입력 조각별로 쪼갠 그래프(tools/split_shortcut.py). FP32 로 남긴 shortcut 이 없다
  python 06_benchmark.py $COMMON --tag sdxs-int8-mixed-split --profile --save-image --unet unet/model.int8-mixed-split.onnx
  python 06_benchmark.py $COMMON --tag sdxs-int8-full-split --profile --save-image --unet unet/model.int8-full-split.onnx

  echo "########## 2) 메모리: 세션 해제(--low-mem), arena 끄기(--no-arena) ##########"
  python 06_benchmark.py $COMMON --tag sdxs-fp32-lowmem --low-mem
  python 06_benchmark.py $COMMON --tag sdxs-fp32-noarena --no-arena
  python 06_benchmark.py $COMMON --tag sdxs-int8-lowmem --low-mem --unet $INT8
  python 06_benchmark.py $COMMON --tag sdxs-int8-noarena --no-arena --unet $INT8
  python 06_benchmark.py $COMMON --tag sdxs-int8-te8-lowmem-noarena --low-mem --no-arena --unet $INT8 \
      --text-encoder text_encoder/model.dyn-int8.onnx

  echo "########## 요약 ##########"
  python - <<'EOF'
import csv
rows = list(csv.DictReader(open("results/summary.csv", encoding="utf-8")))
print(f"{'tag':<34}{'step s':>8}{'text s':>8}{'vae s':>7}{'total s':>9}{'load s':>8}{'peak MB':>9}{'thr':>6}")
for r in rows:
    print(f"{r['tag']:<34}{r['step_median_s']:>8}{r['text_s']:>8}{r['vae_s']:>7}{r['total_s']:>9}{r['load_s']:>8}"
          f"{r['peak_rss_mb']:>9}{r['throttled']:>6}")
EOF
  echo "층별 분석(선택, pip install onnx scipy 필요):"
  echo "  python 09_analyze_layers.py --model $M/unet/model.onnx --fp32 results/sdxs-fp32.unet.layers.csv \\"
  echo "      --int8 results/sdxs-int8-mixed-xup2sc.unet.layers.csv --out results/sdxs_layer_table.csv"
else
  echo "########## 3) 메모리 제한 실험: 얼마나 줄여야 느려지거나 죽는가 ##########"
  LIMITS="800M 1G 1500M 2G 3G 4G"
  python 10_mem_sweep.py --limits $LIMITS -- --model-dir $M --threads 4 --warmup 1 --runs 3 --tag sdxs-fp32
  python 10_mem_sweep.py --limits $LIMITS -- --model-dir $M --threads 4 --warmup 1 --runs 3 --tag sdxs-int8 --unet $INT8
  python 10_mem_sweep.py --limits $LIMITS -- --model-dir $M --threads 4 --warmup 1 --runs 3 --tag sdxs-int8-te8-lowmem \
      --unet $INT8 --text-encoder text_encoder/model.dyn-int8.onnx --low-mem
fi
