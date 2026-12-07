#!/usr/bin/env bash
# [RP5, 2 GB RAM] pictures for the presentation: makes several INT8 pictures from different prompts.
#   - the UNet uses the main setting (int8-mixed-xup2sc); the text encoder and the decoder are FP32.
#     --low-mem --no-arena loads one model at a time to keep memory low.
#   - the prompts are those of prompts/eval.txt. The numbers (0-23) and seeds match the picture numbers of the
#     server evaluation, so the pictures can be set next to the server's FP32 pictures (eval/sdxs_split/fp32/NNNN_S.png).
#   - before each picture, waits until the chip temperature drops to COOL_C or below. If one picture fails, it moves on.
#
#   bash bundle/pi_gallery.sh 2>&1 | tee gallery_log.txt
#   IDX="0 2 3 4" bash bundle/pi_gallery.sh     # to pick other prompts (default: 8 of them)
#   SEED=1 bash bundle/pi_gallery.sh            # other pictures for the same prompts
cd "$(dirname "$0")/.."
M=models/sdxs
OUT=${OUT:-gallery}
IDX=${IDX:-"1 5 6 7 8 9 12 14"}
SEED=${SEED:-0}
UNET=${UNET:-unet/model.int8-mixed-xup2sc.onnx}
COOL_C=${COOL_C:-65}          # start the next picture at or below this temperature (°C)
COOL_MAX_S=${COOL_MAX_S:-300} # if it has not cooled down after this long (s), go on anyway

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

# list of prompts without comments (#) and blank lines. Number 0 is the first prompt
mapfile -t PROMPTS < <(grep -v '^[[:space:]]*#' prompts/eval.txt | grep -v '^[[:space:]]*$')
mkdir -p "$OUT"
ok=0; fail=0
for i in $IDX; do
  p="${PROMPTS[$i]}"
  if [ -z "$p" ]; then echo "[skip] no prompt number $i"; continue; fi
  f=$(printf "%s/%04d_%d.png" "$OUT" "$i" "$SEED")
  wait_cool
  echo "##### [$i] $p"
  if python 05_generate.py --model-dir $M --unet "$UNET" --threads 4 --low-mem --no-arena \
       --prompt "$p" --seed "$SEED" --out "$f"; then
    ok=$((ok + 1))
  else
    echo "[FAILED] exit $? : prompt $i"
    fail=$((fail + 1))
  fi
done

echo "########## done: $ok ok, $fail failed -> $OUT/ ##########"
ls -l "$OUT"
if command -v vcgencmd >/dev/null 2>&1; then
  echo "end: temp $(temp)C, throttled=$(vcgencmd get_throttled | sed 's/.*=//')"
fi
