#!/usr/bin/env bash
# [RP5, 2GB] Text -> image with the INT8 UNet and the INT8 decoder.
#   bash bundle/pi_draw.sh "a red fox in a snowy forest" ghibli     # 2nd argument: style (default none)
#   SEED=3 bash bundle/pi_draw.sh "a red fox in a snowy forest"     # another image of the same prompt
#   DEC=vae_decoder/model.onnx bash bundle/pi_draw.sh "..."         # FP32 decoder (about 1.7 s slower)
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
DEC="${DEC:-vae_decoder/model.int8-full.onnx}"
OUT="${OUT:-out/draw_$(date +%m%d_%H%M%S).png}"
mkdir -p "$(dirname "$OUT")"
command -v vcgencmd >/dev/null 2>&1 && echo "chip temperature: $(vcgencmd measure_temp | sed 's/temp=//')"
python 05_generate.py --model-dir models/sdxs --unet unet/model.int8-mixed-xup2sc.onnx --vae-decoder "$DEC" \
  --threads 4 --low-mem --no-arena --prompt "$PROMPT" --style "$STYLE" --seed "$SEED" --out "$OUT" 2>&1 | tee "${OUT%.png}.log" || { echo "[FAILED] see ${OUT%.png}.log"; exit 1; }
echo
echo "Saved: $OUT"
echo "Log  : ${OUT%.png}.log  (time and memory)"
echo "View : xdg-open $OUT"
