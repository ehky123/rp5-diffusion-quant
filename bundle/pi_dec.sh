#!/usr/bin/env bash
# [RP5] Decoder precision on the Pi: FP32 vs FP16 vs INT8 TAESD decoder, everything else as the adopted setup
# (INT8 + FP32 UNet, INT8 text encoder, --low-mem --no-arena). Waits for the chip to cool before each run.
#   bash bundle/pi_dec.sh 2>&1 | tee dec_log.txt
# Output: results_dec/ (summary.csv, json, images, per-layer profiles). Reboot first so throttled starts at 0x0.
cd "$(dirname "$0")/.."
OUT=${OUT:-results_dec}
COOL_C=${COOL_C:-60}
COMMON="--model-dir models/sdxs --threads 4 --warmup 1 --runs 3 --cooldown 20 --low-mem --no-arena
  --unet unet/model.int8-mixed-xup2sc.onnx --text-encoder text_encoder/model.dyn-int8.onnx --save-image --profile --out $OUT"

temp() { vcgencmd measure_temp 2>/dev/null | sed -E 's/[^0-9.]//g'; }
wait_cool() {
  command -v vcgencmd >/dev/null 2>&1 || return 0
  local t0=$SECONDS t
  while t=$(temp); ! awk -v t="$t" -v c="$COOL_C" 'BEGIN{exit !(t<=c)}'; do
    [ $((SECONDS - t0)) -ge 600 ] && { echo "[cool] ${t}C after 600s, start anyway"; return; }
    echo "[cool] ${t}C > ${COOL_C}C, waiting"; sleep 15
  done
  echo "[cool] ${t}C, start"
}
run() { wait_cool; echo "##### $*"; python 06_benchmark.py $COMMON "$@" || echo "[FAILED] exit $? : $*"; }

mkdir -p "$OUT"
command -v vcgencmd >/dev/null 2>&1 && echo "start: temp $(temp)C, $(vcgencmd get_throttled), arm $(vcgencmd measure_clock arm)"
run --tag dec-fp32
run --tag dec-fp16 --vae-decoder vae_decoder/model.fp16.onnx
run --tag dec-int8 --vae-decoder vae_decoder/model.int8-full.onnx
command -v vcgencmd >/dev/null 2>&1 && echo "end: temp $(temp)C, $(vcgencmd get_throttled)"

echo "########## summary ($OUT/summary.csv) ##########"
OUT="$OUT" python - <<'EOF'
import csv, os
path = os.path.join(os.environ["OUT"], "summary.csv")
if not os.path.exists(path):
    raise SystemExit("no summary.csv (every run failed)")
print(f"{'tag':<12}{'unet s':>8}{'text s':>8}{'vae s':>8}{'total s':>9}{'peak MB':>9}{'max C':>7}{'thr':>9}")
for r in csv.DictReader(open(path, encoding="utf-8")):
    print(f"{r['tag']:<12}{r['step_median_s']:>8}{r['text_s']:>8}{r['vae_s']:>8}{r['total_s']:>9}"
          f"{r['peak_rss_mb']:>9}{r['temp_max_c']:>7}{r['throttled']:>9}")
EOF
echo "send to the server:  scp -r $OUT ktk@monday.yonsei.ac.kr:"
