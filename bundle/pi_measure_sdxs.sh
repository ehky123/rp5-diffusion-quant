#!/usr/bin/env bash
# [RP5] runs the sdxs speed and memory measurements in order.
#   bash bundle/pi_measure_sdxs.sh            # 1) speed  2) memory options
#   bash bundle/pi_measure_sdxs.sh sweep      # 3) memory-limit experiment (needs sudo and the memory cgroup; see 10_mem_sweep.py)
# Results: results/<tag>.json, results/summary.csv, results/<tag>.unet.layers.csv, results/<tag>.png
# Before measuring: active cooler, the rated power supply (5V 5A), other programs closed. Discard any measurement whose throttled value is not 0x0.
set -e
cd "$(dirname "$0")/.."
M=models/sdxs
INT8=unet/model.int8-mixed-xup2sc.onnx
COMMON="--model-dir $M --threads 4 --warmup 1 --runs 3 --cooldown 5"

if [ "${1:-}" != "sweep" ]; then
  echo "########## 1) speed: FP32 vs INT8 (with per-layer profiles) ##########"
  python 06_benchmark.py $COMMON --tag sdxs-fp32 --profile --save-image
  python 06_benchmark.py $COMMON --tag sdxs-int8-mixed-xup2sc --profile --save-image --unet $INT8
  python 06_benchmark.py $COMMON --tag sdxs-int8-mixed-xup2sc-u8 --profile --unet unet/model.int8-mixed-xup2sc-u8.onnx
  python 06_benchmark.py $COMMON --tag sdxs-int8-full-xup2sc --profile --save-image --unet unet/model.int8-full-xup2sc.onnx
  python 06_benchmark.py $COMMON --tag sdxs-int8-mixed-xup2sc-te8 --save-image --unet $INT8 \
      --text-encoder text_encoder/model.dyn-int8.onnx
  # graph with the shortcut convs split per input part (tools/split_shortcut.py). No shortcut is left in FP32
  python 06_benchmark.py $COMMON --tag sdxs-int8-mixed-split --profile --save-image --unet unet/model.int8-mixed-split.onnx
  python 06_benchmark.py $COMMON --tag sdxs-int8-full-split --profile --save-image --unet unet/model.int8-full-split.onnx

  echo "########## 2) memory: releasing sessions (--low-mem), arena off (--no-arena) ##########"
  python 06_benchmark.py $COMMON --tag sdxs-fp32-lowmem --low-mem
  python 06_benchmark.py $COMMON --tag sdxs-fp32-noarena --no-arena
  python 06_benchmark.py $COMMON --tag sdxs-int8-lowmem --low-mem --unet $INT8
  python 06_benchmark.py $COMMON --tag sdxs-int8-noarena --no-arena --unet $INT8
  python 06_benchmark.py $COMMON --tag sdxs-int8-te8-lowmem-noarena --low-mem --no-arena --unet $INT8 \
      --text-encoder text_encoder/model.dyn-int8.onnx

  echo "########## summary ##########"
  python - <<'EOF'
import csv
rows = list(csv.DictReader(open("results/summary.csv", encoding="utf-8")))
print(f"{'tag':<34}{'step s':>8}{'text s':>8}{'vae s':>7}{'total s':>9}{'load s':>8}{'peak MB':>9}{'thr':>6}")
for r in rows:
    print(f"{r['tag']:<34}{r['step_median_s']:>8}{r['text_s']:>8}{r['vae_s']:>7}{r['total_s']:>9}{r['load_s']:>8}"
          f"{r['peak_rss_mb']:>9}{r['throttled']:>6}")
EOF
  echo "per-layer analysis (optional, needs pip install onnx scipy):"
  echo "  python 09_analyze_layers.py --model $M/unet/model.onnx --fp32 results/sdxs-fp32.unet.layers.csv \\"
  echo "      --int8 results/sdxs-int8-mixed-xup2sc.unet.layers.csv --out results/sdxs_layer_table.csv"
else
  echo "########## 3) memory-limit experiment: how far can the memory shrink before it slows down or dies ##########"
  LIMITS="800M 1G 1500M 2G 3G 4G"
  python 10_mem_sweep.py --limits $LIMITS -- --model-dir $M --threads 4 --warmup 1 --runs 3 --tag sdxs-fp32
  python 10_mem_sweep.py --limits $LIMITS -- --model-dir $M --threads 4 --warmup 1 --runs 3 --tag sdxs-int8 --unet $INT8
  python 10_mem_sweep.py --limits $LIMITS -- --model-dir $M --threads 4 --warmup 1 --runs 3 --tag sdxs-int8-te8-lowmem \
      --unet $INT8 --text-encoder text_encoder/model.dyn-int8.onnx --low-mem
fi
