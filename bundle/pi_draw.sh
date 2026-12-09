#!/usr/bin/env bash
# [RP5, 2GB] Text -> image with the INT8 UNet. All messages are in English.
#
#   bash bundle/pi_draw.sh "A ironman mark42 standing alone"
#   bash bundle/pi_draw.sh "a red fox in a snowy forest" ghibli        # 2nd argument: style
#   SEED=3 bash bundle/pi_draw.sh "a red fox in a snowy forest"        # another image of the same prompt
#
# Styles: none ghibli anime manga cartoon 3d watercolor oil sketch pixel photo cyberpunk
set -o pipefail
cd "$(dirname "$0")/.."
if [ -z "$1" ]; then
  echo 'usage: bash bundle/pi_draw.sh "your prompt in English" [style]'
  echo 'styles: none ghibli anime manga cartoon 3d watercolor oil sketch pixel photo cyberpunk'
  exit 1
fi
PROMPT="$1"
STYLE="${2:-none}"
SEED="${SEED:-0}"
OUT="${OUT:-out/draw_$(date +%m%d_%H%M%S).png}"
mkdir -p "$(dirname "$OUT")"
command -v vcgencmd >/dev/null 2>&1 && echo "chip temperature: $(vcgencmd measure_temp | sed 's/temp=//')"
python 05_generate.py --model-dir models/sdxs --unet unet/model.int8-mixed-xup2sc.onnx \
  --threads 4 --low-mem --no-arena --prompt "$PROMPT" --style "$STYLE" --seed "$SEED" --out "$OUT" 2>&1 | tee "${OUT%.png}.log" || { echo "[FAILED] see ${OUT%.png}.log"; exit 1; }
echo
echo "Saved: $OUT"
echo "Log  : ${OUT%.png}.log  (time and memory)"
echo "View : xdg-open $OUT"
