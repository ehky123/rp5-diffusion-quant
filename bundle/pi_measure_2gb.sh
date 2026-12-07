#!/usr/bin/env bash
# [RP5, 2 GB RAM] sdxs measurements. Differences from pi_measure_sdxs.sh:
#   - before each configuration, waits until the chip temperature drops to COOL_C or below (to avoid thermal throttling)
#   - if one configuration dies (out of memory etc.), it moves on to the next one
#   - sdxs-fp32 and sdxs-fp32-noarena, which run out of memory on 2 GB, are left out. FP32 is tried last, with --low-mem only
#   - the result folder is results2 (kept apart from results, which was measured while throttled)
#
#   bash bundle/pi_measure_2gb.sh 2>&1 | tee measure2_log.txt
#   COOL_C=55 bash bundle/pi_measure_2gb.sh        # to change the start temperature (default 60)
#
# Before starting: reboot (clears the throttling history), a cooler or a fan, the rated power supply (5V 5A), other programs closed.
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

# 1) first the combination that fits this device: UNet INT8 + text encoder INT8
run --tag sdxs-int8-mixed-xup2sc-te8 --save-image --unet $INT8 --text-encoder $TE8
# 2) UNet variants compared (with per-layer profiles)
run --tag sdxs-int8-mixed-xup2sc --profile --save-image --unet $INT8
run --tag sdxs-int8-mixed-split --profile --save-image --unet unet/model.int8-mixed-split.onnx
run --tag sdxs-int8-full-xup2sc --profile --save-image --unet unet/model.int8-full-xup2sc.onnx
run --tag sdxs-int8-full-split --profile --save-image --unet unet/model.int8-full-split.onnx
run --tag sdxs-int8-mixed-xup2sc-u8 --profile --unet unet/model.int8-mixed-xup2sc-u8.onnx
# 3) memory options
run --tag sdxs-int8-lowmem --low-mem --unet $INT8
run --tag sdxs-int8-noarena --no-arena --unet $INT8
run --tag sdxs-int8-te8-lowmem-noarena --low-mem --no-arena --unet $INT8 --text-encoder $TE8
# 4) FP32 reference: tried with --low-mem, which loads one model at a time. It can die on 2 GB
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
