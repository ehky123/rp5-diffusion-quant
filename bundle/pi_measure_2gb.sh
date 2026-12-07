#!/usr/bin/env bash
# [RP5, 메모리 2GB] sdxs 측정. pi_measure_sdxs.sh 와 다른 점:
#   - 설정마다 칩 온도가 COOL_C 이하로 내려올 때까지 기다린 뒤 시작한다 (발열로 인한 스로틀링 방지)
#   - 한 설정이 죽어도(메모리 부족 등) 다음 설정으로 넘어간다
#   - 2GB 에서 메모리 부족으로 죽는 sdxs-fp32, sdxs-fp32-noarena 는 뺐다. FP32 는 --low-mem 으로만 마지막에 시도한다
#   - 결과 폴더가 results2 다 (스로틀링이 걸린 채 잰 results 와 섞이지 않게)
#
#   bash bundle/pi_measure_2gb.sh 2>&1 | tee measure2_log.txt
#   COOL_C=55 bash bundle/pi_measure_2gb.sh        # 시작 온도 기준을 바꿀 때 (기본 60)
#
# 시작 전: 재부팅(스로틀링 이력 지우기), 쿨러나 선풍기, 정격 전원(5V 5A), 다른 프로그램 종료.
cd "$(dirname "$0")/.."
M=models/sdxs
OUT=${OUT:-results2}
COOL_C=${COOL_C:-60}          # 이 온도(°C) 이하에서 설정을 시작한다
COOL_MAX_S=${COOL_MAX_S:-600} # 이만큼 기다려도 안 식으면 그냥 진행한다(초)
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

# 1) 이 기기에 맞는 조합부터: UNet INT8 + 텍스트 인코더 INT8
run --tag sdxs-int8-mixed-xup2sc-te8 --save-image --unet $INT8 --text-encoder $TE8
# 2) UNet 변형 비교 (층별 프로파일 포함)
run --tag sdxs-int8-mixed-xup2sc --profile --save-image --unet $INT8
run --tag sdxs-int8-mixed-split --profile --save-image --unet unet/model.int8-mixed-split.onnx
run --tag sdxs-int8-full-xup2sc --profile --save-image --unet unet/model.int8-full-xup2sc.onnx
run --tag sdxs-int8-full-split --profile --save-image --unet unet/model.int8-full-split.onnx
run --tag sdxs-int8-mixed-xup2sc-u8 --profile --unet unet/model.int8-mixed-xup2sc-u8.onnx
# 3) 메모리 옵션
run --tag sdxs-int8-lowmem --low-mem --unet $INT8
run --tag sdxs-int8-noarena --no-arena --unet $INT8
run --tag sdxs-int8-te8-lowmem-noarena --low-mem --no-arena --unet $INT8 --text-encoder $TE8
# 4) FP32 기준: 모델을 하나씩만 올리는 --low-mem 으로 시도한다. 2GB 에서는 죽을 수 있다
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
