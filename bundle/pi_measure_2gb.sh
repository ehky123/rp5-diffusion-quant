#!/usr/bin/env bash
# [RP5, 2GB] sdxs benchmarks. Unlike pi_measure_sdxs.sh: waits until the chip cools to COOL_C before each config
# (avoids throttling), moves on when one fails (e.g. out of memory), skips the FP32 configs that do not fit in 2 GB
# (FP32 runs last, --low-mem only), and writes to results2.
#   bash bundle/pi_measure_2gb.sh 2>&1 | tee measure2_log.txt
#   COOL_C=55 bash bundle/pi_measure_2gb.sh        # start temperature (default 60)
# First: reboot (clears the throttling flag), cooler or fan, 5V 5A supply, other programs closed.
cd "$(dirname "$0")/.."
M=models/sdxs
OUT=${OUT:-results2}
COOL_C=${COOL_C:-60}          # start a configuration at or below this temperature (°C)
COOL_MAX_S=${COOL_MAX_S:-600} # if it has not cooled down after this long (s), go on anyway
INT8=unet/model.int8-mixed-xup2sc.onnx
TE8=text_encoder/model.dyn-int8.onnx
COMMON="--model-dir $M --threads 4 --warmup 1 --runs 3 --cooldown 20 --out $OUT"

temp() { vcgencmd measure_temp 2>/dev/null | sed -E 's/[^0-9.]//g'; }

wait_cool() {
  command -v vcgencmd >/dev/null 2>&1 || return 0
  local t0=$SECONDS t
  while :; do
    t=$(temp)
    if awk -v t="$t" -v c="$COOL_C" 'BEGIN{exit !(t<=c)}'; then echo "[cool] ${t}C, start"; break; fi
    if [ $((SECONDS - t0)) -ge "$COOL_MAX_S" ]; then echo "[cool] ${t}C: waited ${COOL_MAX_S}s, start anyway"; break; fi
    echo "[cool] ${t}C > ${COOL_C}C, waiting"
    sleep 15
  done
}

run() {
  wait_cool
  echo "##### $*"
  python 06_benchmark.py $COMMON "$@" || echo "[FAILED] exit $? : $*"
}

mkdir -p "$OUT"
if command -v vcgencmd >/dev/null 2>&1; then
  THR=$(vcgencmd get_throttled | sed 's/.*=//')
  echo "start: temp $(temp)C, throttled=$THR"
  [ "$THR" != "0x0" ] && echo "[WARNING] throttled is not 0x0. Reboot first (sudo reboot), or every result will carry this flag."
fi

# 1) the config that fits 2 GB first: INT8 UNet + INT8 text encoder
run --tag sdxs-int8-mixed-xup2sc-te8 --save-image --unet $INT8 --text-encoder $TE8
# 2) UNet variants (with per-layer profiles)
run --tag sdxs-int8-mixed-xup2sc --profile --save-image --unet $INT8
run --tag sdxs-int8-mixed-split --profile --save-image --unet unet/model.int8-mixed-split.onnx
run --tag sdxs-int8-full-xup2sc --profile --save-image --unet unet/model.int8-full-xup2sc.onnx
run --tag sdxs-int8-full-split --profile --save-image --unet unet/model.int8-full-split.onnx
run --tag sdxs-int8-mixed-xup2sc-u8 --profile --unet unet/model.int8-mixed-xup2sc-u8.onnx
# 3) memory options
run --tag sdxs-int8-lowmem --low-mem --unet $INT8
run --tag sdxs-int8-noarena --no-arena --unet $INT8
run --tag sdxs-int8-te8-lowmem-noarena --low-mem --no-arena --unet $INT8 --text-encoder $TE8
# 4) FP32 reference, --low-mem (one model at a time); may still run out of memory on 2 GB
run --tag sdxs-fp32-lowmem --low-mem --save-image

echo "########## summary ($OUT/summary.csv) ##########"
OUT="$OUT" python - <<'EOF'
import csv, os
path = os.path.join(os.environ["OUT"], "summary.csv")
if not os.path.exists(path):
    raise SystemExit("no summary.csv (every configuration failed)")
rows = list(csv.DictReader(open(path, encoding="utf-8")))
print(f"{'tag':<34}{'step s':>8}{'text s':>8}{'vae s':>7}{'total s':>9}{'peak MB':>9}{'max C':>7}{'thr':>9}")
for r in rows:
    print(f"{r['tag']:<34}{r['step_median_s']:>8}{r['text_s']:>8}{r['vae_s']:>7}{r['total_s']:>9}"
          f"{r['peak_rss_mb']:>9}{r['temp_max_c']:>7}{r['throttled']:>9}")
EOF
