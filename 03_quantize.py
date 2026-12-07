#!/usr/bin/env python3
"""03_quantize.py — [PC] ONNX Post-Training Quantization

지원하는 것
  --mode static   : calibration 기반 INT8 (QDQ 포맷). 파이에서 QLinearConv/QLinearMatMul 정수 커널로 실행됨
  --mode dynamic  : 가중치만 INT8, 활성값 범위는 실행 시 계산 (텍스트 인코더에 무난)
  --preset        : full(전부) | mixed(attention 곱·timestep 임베딩·입출력 conv 는 FP32) | conservative
  --sensitivity   : 04_sensitivity.py 결과에서 가장 민감한 그룹 K 개를 추가로 FP32 로 남김
  --weight-bits 4 : W4A8 "시뮬레이션" — 가중치를 4bit 격자로 맞춘 뒤 INT8 로 실행
                    (품질 영향 측정용. 파일 크기는 INT8 과 같고, 이론적 크기는 json 에 기록)

예)
    python 03_quantize.py --model-dir models/tiny-sd-lcm                       # UNet, static, mixed
    python 03_quantize.py --model-dir models/tiny-sd-lcm --preset full --tag int8-full
    python 03_quantize.py --model-dir models/tiny-sd-lcm --sensitivity models/tiny-sd-lcm/unet/sensitivity.kind.json --exclude-top-k 2
    python 03_quantize.py --model-dir models/tiny-sd-lcm --weight-bits 4 --tag w4a8-mixed
    python 03_quantize.py --model-dir models/tiny-sd-lcm --component text_encoder --mode dynamic
    python 03_quantize.py --model-dir models/tiny-sd-lcm --component taesd_decoder --preset full

출력: <component>/model.<tag>.onnx  +  model.<tag>.json (설정·크기·SQNR 기록 → 보고서 표에 사용)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--component", default="unet", choices=["unet", "text_encoder", "vae_decoder", "taesd_decoder", "controlnet", "unet_ctrl"])
    p.add_argument("--input", help="입력 ONNX (model-dir 기준 상대경로). 기본: meta.json 의 해당 컴포넌트")
    p.add_argument("--mode", default="static", choices=["static", "dynamic"])
    p.add_argument("--preset", default="mixed", choices=["full", "mixed", "conservative"])
    p.add_argument("--op-types", nargs="+", default=["Conv", "MatMul", "Gemm"], help="양자화할 연산 종류")
    p.add_argument("--exclude-kinds", nargs="*", default=[], help="추가로 FP32 로 남길 kind (예: attn_self attn_ff)")
    p.add_argument("--exclude-regex", nargs="*", default=[], help="노드 이름 정규식으로 제외 (예: 'up_blocks\\.3')")
    p.add_argument("--sensitivity", help="04_sensitivity.py 가 만든 json")
    p.add_argument("--exclude-top-k", type=int, default=0, help="민감도 상위 K 개 그룹을 FP32 로 유지")
    p.add_argument("--exclude-sqnr-below", type=float, help="단독 양자화 SQNR 이 이 값(dB) 미만인 그룹을 FP32 로 유지")
    p.add_argument("--calib-dir", help="기본: <model-dir>/calib")
    p.add_argument("--calib-samples", type=int, default=64, help="0 = 전부")
    p.add_argument("--eval-samples", type=int, default=8, help="SQNR 측정용 (calibration 에서 제외)")
    p.add_argument("--calib-method", default="minmax", choices=["minmax", "percentile", "entropy"],
                   help="percentile/entropy 는 큰 UNet 에서 메모리를 많이 쓴다 (샘플 수를 줄일 것)")
    p.add_argument("--percentile", type=float, default=99.999)
    p.add_argument("--act-type", default="qint8", choices=["qint8", "quint8"],
                   help="활성값 타입. ORT 는 ARM 에 qint8 을 권장. 파이에서 quint8 과 속도 비교해 볼 것")
    p.add_argument("--weight-type", default="qint8", choices=["qint8", "quint8"])
    p.add_argument("--no-per-channel", action="store_true", help="Conv 가중치 per-channel 양자화 끄기")
    p.add_argument("--reduce-range", action="store_true", help="7bit 가중치 (VNNI 없는 x86 의 포화 문제 회피용)")
    p.add_argument("--weight-bits", type=int, default=8, choices=[8, 4])
    p.add_argument("--w4-clip", default="mse", choices=["mse", "minmax"])
    p.add_argument("--w4-keep8-kinds", nargs="*", default=[], help="W4 에서 8bit 로 남길 kind")
    p.add_argument("--no-preprocess", action="store_true")
    p.add_argument("--tag", help="출력 이름 model.<tag>.onnx (기본: 설정에서 자동 생성)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    import onnx

    from rp5diff.graph_utils import estimate_macs, onnx_total_size, quantizable_nodes
    from rp5diff.quant_utils import (calib_files, compare, dynamic_quantize, effective_size_mb, fake_quant_weights,
                                     preprocess, run_on_files, select_exclusions, split_calib, static_quantize)

    model_dir = Path(args.model_dir)
    meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
    comp = args.component
    if comp not in meta["components"] and not args.input:
        raise SystemExit(f"meta.json 에 '{comp}' 가 없습니다. (export 시 포함했는지 확인)")
    src = model_dir / (args.input or meta["components"][comp])
    op_types = tuple(args.op_types)

    print(f"[1/4] 전처리: {src}")
    pre = src if args.no_preprocess else preprocess(src)

    exclude, quantized, summary = select_exclusions(
        pre, args.preset, op_types, args.exclude_kinds, args.exclude_regex, args.sensitivity,
        args.exclude_top_k, args.exclude_sqnr_below)
    macs = estimate_macs(pre)
    total_macs = sum(macs.values()) or 1.0
    q_macs = sum(macs.get(n, 0.0) for n in quantized) / total_macs
    print(f"[2/4] 양자화 대상 {len(quantized)}/{summary['n_quantizable']} 노드 "
          f"(Conv/MatMul/Gemm 연산량의 {100 * q_macs:.1f}%), FP32 유지: {summary['excluded_by_kind'] or '없음'}")

    if args.tag:
        tag = args.tag
    elif args.mode == "dynamic":
        tag = "dyn-int8"
    else:
        tag = ("w4a8-" if args.weight_bits == 4 else "int8-") + args.preset
        if args.exclude_top_k:
            tag += f"-top{args.exclude_top_k}"
        if args.act_type == "quint8":
            tag += "-u8"
    dst = src.with_name(f"model.{tag}.onnx")

    files = calib_files(args.calib_dir or model_dir / "calib", comp)
    calib, ev = split_calib(files, args.calib_samples, args.eval_samples)
    t0 = time.time()
    w4_stats, w4_nodes = None, set()
    if args.mode == "dynamic":
        print(f"[3/4] 동적 양자화 → {dst.name}")
        dynamic_quantize(pre, dst, exclude=exclude, op_types=op_types, weight_type=args.weight_type)
    else:
        work = pre
        if args.weight_bits == 4:
            kinds = {n.name: k for n, _, k in quantizable_nodes(onnx.load(str(pre), load_external_data=False))}
            w4_nodes = {n for n in quantized if kinds.get(n) not in set(args.w4_keep8_kinds)}
            work = src.with_name("model.pre.w4.onnx")
            w4_stats = fake_quant_weights(pre, work, w4_nodes, bits=4, clip=args.w4_clip)
            print(f"      W4 fake-quant: {w4_stats['tensors']} 텐서, {w4_stats['params_m']}M 파라미터, "
                  f"가중치 SQNR {w4_stats['weight_sqnr_db']} dB")
        print(f"[3/4] 정적 양자화 (calibration {len(calib)} 샘플, {args.calib_method}) → {dst.name}")
        static_quantize(work, dst, calib, exclude=exclude, op_types=op_types, act_type=args.act_type,
                        weight_type=args.weight_type, per_channel=not args.no_per_channel,
                        reduce_range=args.reduce_range, calib_method=args.calib_method,
                        percentile=args.percentile, cache_key="w4" if args.weight_bits == 4 else "")
        if work is not pre:
            for f in (work, work.with_name(work.name + ".data")):
                if f.exists():
                    f.unlink()
    elapsed = time.time() - t0

    print(f"[4/4] 검증: 미사용 샘플 {len(ev)} 개로 FP32 출력과 비교")
    cmp = compare(run_on_files(pre, ev), run_on_files(dst, ev))
    sizes = effective_size_mb(pre, set(quantized), w4_nodes)
    record = {
        "tag": tag, "component": comp, "source": str(src), "output": str(dst), "mode": args.mode,
        "preset": args.preset, "op_types": list(op_types), "act_type": args.act_type,
        "weight_type": args.weight_type, "per_channel": not args.no_per_channel, "reduce_range": args.reduce_range,
        "weight_bits": args.weight_bits, "w4": w4_stats, "calib_method": args.calib_method,
        "calib_samples": len(calib), "eval_samples": len(ev), "selection": summary,
        "quantized_macs_fraction": round(q_macs, 4),
        "size": {"fp32_file_mb": round(onnx_total_size(src) / 1e6, 2),
                 "quant_file_mb": round(onnx_total_size(dst) / 1e6, 2),
                 "theoretical_weight_mb": sizes["effective_mb"]},
        "vs_fp32": cmp, "quantize_sec": round(elapsed, 1), "excluded_nodes": exclude,
    }
    dst.with_suffix(".json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    s = record["size"]
    print(f"\n  {comp}: {s['fp32_file_mb']} MB → {s['quant_file_mb']} MB"
          + (f" (W4 이론값 {s['theoretical_weight_mb']} MB)" if args.weight_bits == 4 else "")
          + f" | SQNR {cmp['sqnr_db']:.2f} dB, 상대오차 {cmp['rel_l2']:.4f}, cos {cmp['cosine']:.5f} | {elapsed:.0f}s")
    rel = dst.relative_to(model_dir)
    flag = {"unet": "--unet", "text_encoder": "--text-encoder", "controlnet": "--controlnet",
            "unet_ctrl": "--unet-ctrl"}.get(comp, "--vae-decoder")
    print(f"  사용: python 05_generate.py --model-dir {model_dir} {flag} {rel} --prompt \"...\"")
    if cmp["sqnr_db"] < 10:
        print("  [주의] SQNR 이 10 dB 미만입니다. 이미지가 크게 망가질 가능성이 높습니다 "
              "(--preset mixed/conservative 또는 --sensitivity 사용을 권장).")


if __name__ == "__main__":
    main()
