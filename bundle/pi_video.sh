#!/usr/bin/env bash
# [RP5, 2GB] Short video -> styled animation, frame by frame (INT8 ControlNet + INT8 UNet). English messages only.
#
#   bash bundle/pi_video.sh photos/video_1202_150000 "a man walking in a hallway"            # style: anime (default)
#   bash bundle/pi_video.sh photos/video_1202_150000 "a man walking in a hallway" watercolor
#   FPS=2 SEED=1 bash bundle/pi_video.sh photos/video_1202_150000 "a man walking in a hallway"
#   LOWMEM=1 bash bundle/pi_video.sh ...      # if it is killed (out of memory): load one model at a time, slower
#
# - The input is the folder of frames that the phone page (python bundle/pi_upload.py) saves,
#   or a video file (then ffmpeg is needed: sudo apt install ffmpeg).
# - Not real time: every frame takes about as long as one photo. 12 frames (3 s at 4 per second) take a few minutes.
# - Results: out/video_<time>/styled.gif, side_by_side.gif, run.json, log.txt
#   Look at them on the phone: http://<pi address>:8000/results (while pi_upload.py is running)
# Styles: none ghibli anime manga cartoon 3d watercolor oil sketch pixel photo cyberpunk
set -o pipefail
cd "$(dirname "$0")/.."
if [ -z "$2" ]; then
  echo 'usage: bash bundle/pi_video.sh <frames folder or video file> "what is in the video, in English" [style]'
  echo 'styles: none ghibli anime manga cartoon 3d watercolor oil sketch pixel photo cyberpunk (default: anime)'
  exit 1
fi
SRC="$1"
PROMPT="$2"
STYLE="${3:-anime}"
SEED="${SEED:-0}"
SCALE="${SCALE:-0.8}"
DENSITY="${DENSITY:-0.03}"
FPS="${FPS:-4}"
OUT="${OUT:-out/video_$(date +%m%d_%H%M%S)}"
if [ ! -e "$SRC" ]; then echo "no such folder or file: $SRC"; ls -d photos/video_* 2>/dev/null; exit 1; fi
mkdir -p "$OUT"
command -v vcgencmd >/dev/null 2>&1 && echo "chip temperature: $(vcgencmd measure_temp | sed 's/temp=//')"
python 12_video_style.py --model-dir models/sdxs \
  --controlnet controlnet/model.int8-mixed.onnx --unet-ctrl unet_ctrl/model.int8-mixed-xup2sc.onnx \
  --threads 4 --no-arena ${LOWMEM:+--low-mem} --input "$SRC" --prompt "$PROMPT" --style "$STYLE" --seed "$SEED" \
  --control-scale "$SCALE" --edge-density "$DENSITY" --fps "$FPS" --out "$OUT" 2>&1 | tee "$OUT/log.txt" \
  || { echo "[FAILED] see $OUT/log.txt"; exit 1; }
echo
echo "Saved: $OUT/side_by_side.gif  (and styled.gif, run.json, log.txt)"
echo "View : chromium-browser $OUT/side_by_side.gif   (or the phone: /results page of pi_upload.py)"
