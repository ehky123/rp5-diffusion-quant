#!/usr/bin/env python3
"""03_quantize.py — [PC] ONNX Post-Training Quantization

What it supports
  --mode static   : calibration-based INT8 (QDQ format). Runs on the Pi with the QLinearConv/QLinearMatMul integer kernels
  --mode dynamic  : INT8 weights only; activation ranges are computed at run time (a reasonable choice for the text encoder)
  --preset        : full (everything) | mixed (attention products, timestep embedding and input/output convs stay FP32) | conservative
  --sensitivity   : also keeps in FP32 the K most sensitive groups from the 04_sensitivity.py result
  --weight-bits 4 : W4A8 "simulation": the weights are snapped to a 4-bit grid, then run as INT8
                    (to measure the quality impact; the file size stays that of INT8 and the theoretical size goes into the json)

Examples:
    python 03_quantize.py --model-dir models/tiny-sd-lcm                       # UNet, static, mixed
    python 03_quantize.py --model-dir models/tiny-sd-lcm --preset full --tag int8-full
    python 03_quantize.py --model-dir models/tiny-sd-lcm --sensitivity models/tiny-sd-lcm/unet/sensitivity.kind.json --exclude-top-k 2
    python 03_quantize.py --model-dir models/tiny-sd-lcm --weight-bits 4 --tag w4a8-mixed
    python 03_quantize.py --model-dir models/tiny-sd-lcm --component text_encoder --mode dynamic
    python 03_quantize.py --model-dir models/tiny-sd-lcm --component taesd_decoder --preset full

Output: <component>/model.<tag>.onnx  +  model.<tag>.json (settings, size and SQNR → used for the report tables)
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
    p.add_argument("--input", help="input ONNX (path relative to model-dir). Default: the component's file in meta.json")
    p.add_argument("--mode", default="static", choices=["static", "dynamic"])
    p.add_argument("--preset", default="mixed", choices=["full", "mixed", "conservative"])
    p.add_argument("--op-types", nargs="+", default=["Conv", "MatMul", "Gemm"], help="op types to quantize")
    p.add_argument("--exclude-kinds", nargs="*", default=[], help="extra kinds to keep in FP32 (e.g. attn_self attn_ff)")
    p.add_argument("--exclude-regex", nargs="*", default=[], help="exclude nodes whose names match these regexes (e.g. 'up_blocks\\.3')")
    p.add_argument("--sensitivity", help="json written by 04_sensitivity.py")
    p.add_argument("--exclude-top-k", type=int, default=0, help="keep the K most sensitive groups in FP32")
    p.add_argument("--exclude-sqnr-below", type=float, help="keep in FP32 the groups whose SQNR, quantized alone, is below this value (dB)")
    p.add_argument("--calib-dir", help="default: <model-dir>/calib")
    p.add_argument("--calib-samples", type=int, default=64, help="0 = all")
    p.add_argument("--eval-samples", type=int, default=8, help="samples for measuring SQNR (left out of calibration)")
    p.add_argument("--calib-method", default="minmax", choices=["minmax", "percentile", "entropy"],
                   help="percentile/entropy use a lot of memory on a large UNet (use fewer samples)")
    p.add_argument("--percentile", type=float, default=99.999)
    p.add_argument("--act-type", default="qint8", choices=["qint8", "quint8"],
                   help="activation type. ORT recommends qint8 on ARM; compare the speed with quint8 on the Pi")
    p.add_argument("--weight-type", default="qint8", choices=["qint8", "quint8"])
    p.add_argument("--no-per-channel", action="store_true", help="turn off per-channel quantization of Conv weights")
    p.add_argument("--reduce-range", action="store_true", help="7-bit weights (avoids the saturation problem on x86 without VNNI)")
    p.add_argument("--weight-bits", type=int, default=8, choices=[8, 4])
    p.add_argument("--w4-clip", default="mse", choices=["mse", "minmax"])
    p.add_argument("--w4-keep8-kinds", nargs="*", default=[], help="kinds to keep at 8 bits with W4")
    p.add_argument("--no-preprocess", action="store_true")
    p.add_argument("--tag", help="output name model.<tag>.onnx (default: generated from the settings)")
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
        raise SystemExit(f"'{comp}' is not in meta.json. (Check that it was included in the export.)")
    src = model_dir / (args.input or meta["components"][comp])
    op_types = tuple(args.op_types)

    print(f"[1/4] preprocessing: {src}")
    pre = src if args.no_preprocess else preprocess(src)

    exclude, quantized, summary = select_exclusions(
        pre, args.preset, op_types, args.exclude_kinds, args.exclude_regex, args.sensitivity,
        args.exclude_top_k, args.exclude_sqnr_below)
    macs = estimate_macs(pre)
    total_macs = sum(macs.values()) or 1.0
    q_macs = sum(macs.get(n, 0.0) for n in quantized) / total_macs
    print(f"[2/4] quantizing {len(quantized)}/{summary['n_quantizable']} nodes "
          f"({100 * q_macs:.1f}% of the Conv/MatMul/Gemm compute), kept in FP32: {summary['excluded_by_kind'] or 'none'}")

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
        print(f"[3/4] dynamic quantization -> {dst.name}")
        dynamic_quantize(pre, dst, exclude=exclude, op_types=op_types, weight_type=args.weight_type)
    else:
        work = pre
        if args.weight_bits == 4:
            kinds = {n.name: k for n, _, k in quantizable_nodes(onnx.load(str(pre), load_external_data=False))}
            w4_nodes = {n for n in quantized if kinds.get(n) not in set(args.w4_keep8_kinds)}
            work = src.with_name("model.pre.w4.onnx")
            w4_stats = fake_quant_weights(pre, work, w4_nodes, bits=4, clip=args.w4_clip)
            print(f"      W4 fake-quant: {w4_stats['tensors']} tensors, {w4_stats['params_m']}M parameters, "
                  f"weight SQNR {w4_stats['weight_sqnr_db']} dB")
        print(f"[3/4] static quantization (calibration {len(calib)} samples, {args.calib_method}) -> {dst.name}")
        static_quantize(work, dst, calib, exclude=exclude, op_types=op_types, act_type=args.act_type,
                        weight_type=args.weight_type, per_channel=not args.no_per_channel,
                        reduce_range=args.reduce_range, calib_method=args.calib_method,
                        percentile=args.percentile, cache_key="w4" if args.weight_bits == 4 else "")
        if work is not pre:
            for f in (work, work.with_name(work.name + ".data")):
                if f.exists():
                    f.unlink()
    elapsed = time.time() - t0

    print(f"[4/4] check: comparing with the FP32 output on {len(ev)} held-out samples")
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
          + (f" (W4 theoretical {s['theoretical_weight_mb']} MB)" if args.weight_bits == 4 else "")
          + f" | SQNR {cmp['sqnr_db']:.2f} dB, relative error {cmp['rel_l2']:.4f}, cos {cmp['cosine']:.5f} | {elapsed:.0f}s")
    rel = dst.relative_to(model_dir)
    flag = {"unet": "--unet", "text_encoder": "--text-encoder", "controlnet": "--controlnet",
            "unet_ctrl": "--unet-ctrl"}.get(comp, "--vae-decoder")
    print(f"  usage: python 05_generate.py --model-dir {model_dir} {flag} {rel} --prompt \"...\"")
    if cmp["sqnr_db"] < 10:
        print("  [warning] SQNR is below 10 dB. The images are likely to be badly damaged "
              "(--preset mixed/conservative or --sensitivity is recommended).")


if __name__ == "__main__":
    main()
