#!/usr/bin/env bash
# [RP5, 메모리 2GB] 발표용 그림: 서로 다른 프롬프트로 INT8 그림을 여러 장 만든다.
#   - UNet 은 주 설정(int8-mixed-xup2sc), 텍스트 인코더와 디코더는 FP32 다.
#     --low-mem --no-arena 로 모델을 하나씩만 올려 메모리를 낮춘다.
#   - 프롬프트는 prompts/eval.txt 의 것을 그대로 쓴다. 번호(0~23)와 seed 가 서버 평가의 그림 번호와 같아서
#     서버의 FP32 그림(eval/sdxs_split/fp32/NNNN_S.png)과 나란히 놓을 수 있다.
#   - 그림마다 칩 온도가 COOL_C 이하로 내려올 때까지 기다린다. 한 장이 실패해도 다음으로 넘어간다.
#
#   bash bundle/pi_gallery.sh 2>&1 | tee gallery_log.txt
#   IDX="0 2 3 4" bash bundle/pi_gallery.sh     # 다른 프롬프트를 고를 때 (기본 8개)
#   SEED=1 bash bundle/pi_gallery.sh            # 같은 프롬프트의 다른 그림
cd "$(dirname "$0")/.."
M=models/sdxs
OUT=${OUT:-gallery}
IDX=${IDX:-"1 5 6 7 8 9 12 14"}
SEED=${SEED:-0}
UNET=${UNET:-unet/model.int8-mixed-xup2sc.onnx}
COOL_C=${COOL_C:-65}          # 이 온도(°C) 이하에서 다음 그림을 시작한다
COOL_MAX_S=${COOL_MAX_S:-300} # 이만큼 기다려도 안 식으면 그냥 진행한다(초)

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

# 주석(#)과 빈 줄을 뺀 프롬프트 목록. 0번이 첫 프롬프트다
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
