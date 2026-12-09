#!/usr/bin/env bash
# [RP5, 2GB] Photo -> image. The photo gives the outlines, the prompt gives the content and the style.
# INT8 ControlNet + INT8 UNet. All messages are in English.
#
#   bash bundle/pi_photo.sh photos/me.jpg "a man sitting at a desk"            # style: ghibli (default)
#   bash bundle/pi_photo.sh photos/me.jpg "a man sitting at a desk" watercolor
#   SEED=2 SCALE=0.6 bash bundle/pi_photo.sh photos/me.jpg "a man sitting at a desk"
#
# - Describe what is in the photo. The colours come from the prompt, not from the photo.
# - SCALE (0.3 to 1.0, default 0.8): how strongly the outlines are followed.
# - DENSITY (default 0.03): lower it (0.02) when a busy photo gives a messy result.
# Styles: none ghibli anime manga cartoon 3d watercolor oil sketch pixel photo cyberpunk
set -o pipefail
cd "$(dirname "$0")/.."
if [ -z "$2" ]; then
  echo 'usage: bash bundle/pi_photo.sh <photo file> "what is in the photo, in English" [style]'
  echo 'styles: none ghibli anime manga cartoon 3d watercolor oil sketch pixel photo cyberpunk (default: ghibli)'
  exit 1
fi
PHOTO="$1"
PROMPT="$2"
STYLE="${3:-ghibli}"
SEED="${SEED:-0}"
SCALE="${SCALE:-0.8}"
DENSITY="${DENSITY:-0.03}"
OUT="${OUT:-out/photo_$(date +%m%d_%H%M%S).png}"
if [ ! -f "$PHOTO" ]; then echo "no such photo: $PHOTO"; ls photos 2>/dev/null; exit 1; fi
mkdir -p "$(dirname "$OUT")"
command -v vcgencmd >/dev/null 2>&1 && echo "chip temperature: $(vcgencmd measure_temp | sed 's/temp=//')"
python 05_generate.py --model-dir models/sdxs \
  --controlnet controlnet/model.int8-mixed.onnx --unet-ctrl unet_ctrl/model.int8-mixed-xup2sc.onnx \
  --threads 4 --low-mem --no-arena --photo "$PHOTO" --prompt "$PROMPT" --style "$STYLE" \
  --seed "$SEED" --control-scale "$SCALE" --edge-density "$DENSITY" --out "$OUT" 2>&1 | tee "${OUT%.png}.log" || { echo "[FAILED] see ${OUT%.png}.log"; exit 1; }
echo
echo "Saved: $OUT   (photo and outlines: ${OUT%.png}.input.png)"
echo "Log  : ${OUT%.png}.log  (time and memory)"
echo "View : xdg-open $OUT"
