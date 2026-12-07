#!/usr/bin/env python3
"""04_sensitivity.py — [PC] quantization sensitivity per layer group (the evidence for mixed precision)

Method: quantize one group at a time to INT8, keep the rest in FP32, and measure how far the UNet
output moves from FP32 (SQNR) on samples not used for calibration. The calibration ranges are cached,
so calibration is not repeated for every group.

    python 04_sensitivity.py --model-dir models/tiny-sd-lcm                    # per kind (about 10 groups)
    python 04_sensitivity.py --model-dir models/tiny-sd-lcm --group-by block
    python 04_sensitivity.py --model-dir models/tiny-sd-lcm --group-by block_kind --cumulative

Output: <component>/sensitivity.<group-by>.json  (used by 03_quantize.py --sensitivity)
  - groups     : most sensitive first. Compute share (macs_share) and SQNR of each group
  - cumulative : (--cumulative) SQNR curve when the groups are quantized one after another, least sensitive first
                 → the figure "how much of the compute can run in INT8 before the quality breaks down"
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--component", default="unet", choices=["unet", "text_encoder", "vae_decoder", "taesd_decoder"])
    p.add_argument("--input")
    p.add_argument("--group-by", default="kind", choices=["kind", "block", "block_kind"])
    p.add_argument("--op-types", nargs="+", default=["Conv", "MatMul", "Gemm"])
    p.add_argument("--calib-dir")
    p.add_argument("--calib-samples", type=int, default=32)
    p.add_argument("--eval-samples", type=int, default=8)
    p.add_argument("--calib-method", default="minmax", choices=["minmax", "percentile", "entropy"])
    p.add_argument("--act-type", default="qint8", choices=["qint8", "quint8"])
    p.add_argument("--weight-type", default="qint8", choices=["qint8", "quint8"])
    p.add_argument("--no-per-channel", action="store_true")
    p.add_argument("--cumulative", action="store_true", help="also compute the cumulative quantization curve (twice the time)")
    p.add_argument("--threads", type=int)
    args = p.parse_args()

    import onnx

    from rp5diff.graph_utils import estimate_macs, group_nodes
    from rp5diff.quant_utils import calib_files, compare, preprocess, run_on_files, split_calib, static_quantize

    model_dir = Path(args.model_dir)
    meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
    src = model_dir / (args.input or meta["components"][args.component])
    pre = preprocess(src)
    model = onnx.load(str(pre), load_external_data=False)
    op_of = {n.name: n.op_type for n in model.graph.node}
    groups = {k: [n for n in v if op_of[n] in args.op_types] for k, v in group_nodes(model, args.group_by).items()}
    groups = {k: v for k, v in groups.items() if v}
    macs = estimate_macs(pre)
    total = sum(macs.get(n, 0.0) for v in groups.values() for n in v) or 1.0

    files = calib_files(args.calib_dir or model_dir / "calib", args.component)
    calib, ev = split_calib(files, args.calib_samples, args.eval_samples)
    ref = run_on_files(pre, ev, args.threads)
    tmp = src.with_name("model._sens_tmp.onnx")

    def measure(nodes: list[str]) -> dict:
        static_quantize(pre, tmp, calib, only=nodes, op_types=tuple(args.op_types), act_type=args.act_type,
                        weight_type=args.weight_type, per_channel=not args.no_per_channel,
                        calib_method=args.calib_method)
        out = compare(ref, run_on_files(tmp, ev, args.threads))
        for f in (tmp, tmp.with_name(tmp.name + ".data")):
            if f.exists():
                f.unlink()
        return out

    t0 = time.time()
    print(f"{len(groups)} groups ({args.group_by}), calibration {len(calib)} / check {len(ev)} samples")
    all_nodes = [n for v in groups.values() for n in v]
    full = measure(all_nodes)  # this call creates the calibration cache
    print(f"  [all quantized] SQNR {full['sqnr_db']:.2f} dB  ({time.time() - t0:.0f}s)")
    rows = []
    for i, (name, nodes) in enumerate(groups.items()):
        r = measure(nodes)
        share = sum(macs.get(n, 0.0) for n in nodes) / total
        rows.append({"name": name, "n_nodes": len(nodes), "macs_share": round(share, 4), **r, "nodes": nodes})
        print(f"  [{i + 1}/{len(groups)}] {name:<34} SQNR {r['sqnr_db']:7.2f} dB  MACs {100 * share:5.1f}%"
              f"  ({time.time() - t0:.0f}s)", flush=True)
    rows.sort(key=lambda r: r["sqnr_db"])  # most sensitive (= lowest SQNR) first

    cumulative = []
    if args.cumulative:
        acc: list[str] = []
        for g in reversed(rows):  # least sensitive group first
            acc = acc + g["nodes"]
            r = measure(acc)
            share = sum(macs.get(n, 0.0) for n in acc) / total
            cumulative.append({"added": g["name"], "quantized_macs_share": round(share, 4), **r})
            print(f"  [cumulative] +{g['name']:<32} MACs {100 * share:5.1f}% → SQNR {r['sqnr_db']:7.2f} dB", flush=True)

    out = src.with_name(f"sensitivity.{args.group_by}.json")
    out.write_text(json.dumps({
        "component": args.component, "group_by": args.group_by, "source": str(pre),
        "act_type": args.act_type, "calib_samples": len(calib), "eval_samples": len(ev),
        "all_quantized": full, "groups": rows, "cumulative": cumulative}, indent=2, ensure_ascii=False),
        encoding="utf-8")

    print(f"\nSensitivity ranking (the higher, the better a candidate for keeping in FP32) — {time.time() - t0:.0f}s")
    print(f"{'group':<36}{'nodes':>5}{'MACs%':>9}{'SQNR(dB)':>10}{'rel.err':>10}")
    for r in rows:
        print(f"{r['name']:<36}{r['n_nodes']:>5}{100 * r['macs_share']:>9.1f}{r['sqnr_db']:>10.2f}{r['rel_l2']:>10.4f}")
    print(f"\nsaved: {out}")
    print(f"next: python 03_quantize.py --model-dir {model_dir} --sensitivity {out} --exclude-top-k 2")
    print("Reading: a group with a low SQNR and a small compute share costs almost no speed when kept in FP32 → exclude it first.")


if __name__ == "__main__":
    main()
