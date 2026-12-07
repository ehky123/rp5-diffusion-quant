#!/usr/bin/env python3
"""09_analyze_layers.py — [PC/RP5] measured per-layer times × static features (MACs, weight and activation sizes)

Matches the <tag>.unet.layers.csv written by 06_benchmark.py --profile with the ONNX graph by module name.
  1) time taken by Conv/MatMul/Gemm in one UNet run vs the rest (normalizations, activation functions, Q/DQ boundaries)
  2) FP32 → INT8 speed-up per kind (to be set next to the sensitivity ranking when choosing the mixed precision)
  3) fits the simple model  time ≈ a·MACs + b·(weight + output bytes)  to estimate the shares of the "compute term / memory-movement term"

    python 09_analyze_layers.py --model models/tiny-sd-lcm/unet/model.onnx \
        --fp32 results/fp32.unet.layers.csv --int8 results/int8-mixed.unet.layers.csv --out results/layer_table.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rp5diff.graph_utils import layer_features, scope_of  # noqa: E402
from rp5diff.profiling import read_layers_csv  # noqa: E402

# runtime ops where the multiply-accumulates actually happen (FP32 / integer kernels / dynamic quantization)
MAC_OPS = {"Conv", "FusedConv", "MatMul", "FusedMatMul", "Gemm", "FusedGemm", "QLinearConv", "QLinearMatMul",
           "QGemm", "ConvInteger", "MatMulInteger", "MatMulIntegerToFloat", "DynamicQuantizeMatMul"}
INT_OPS = {"QLinearConv", "QLinearMatMul", "QGemm", "ConvInteger", "MatMulInteger", "MatMulIntegerToFloat",
           "DynamicQuantizeMatMul"}


def tensor_scope_map(model_path: str) -> dict[str, str]:
    import onnx

    m = onnx.load(model_path, load_external_data=False)
    return {o: scope_of(n) for n in m.graph.node for o in n.output}


def resolve_scope(row: dict, feats: dict, tmap: dict) -> str | None:
    """Runtime node → module path. Also handles names that ORT changed, e.g. to '<output tensor>_nchwc' in a layout transform."""
    if row["scope"] in feats:
        return row["scope"]
    name = row["node"]
    for _ in range(3):
        if name in tmap and tmap[name] in feats:
            return tmap[name]
        if "_" not in name:
            break
        name = name.rsplit("_", 1)[0]
    return None


def aggregate(csv_path: str, feats: dict, tmap: dict):
    rows = read_layers_csv(csv_path)
    mod = defaultdict(float)  # scope → time in MAC ops (ms)
    is_int = defaultdict(bool)
    other = defaultdict(float)  # op → ms (not a MAC op, or no module found)
    total = 0.0
    for r in rows:
        total += r["ms_per_call"]
        sc = resolve_scope(r, feats, tmap) if r["op"] in MAC_OPS else None
        if sc is None:
            other[r["op"]] += r["ms_per_call"]
        else:
            mod[sc] += r["ms_per_call"]
            is_int[sc] = is_int[sc] or r["op"] in INT_OPS
    return dict(mod), dict(is_int), dict(other), total


def fit(table: list[dict], key: str) -> dict | None:
    pts = [(r["macs"], r["weight_bytes"] + r["out_bytes"], r[key]) for r in table if r.get(key) and r["macs"] > 0]
    if len(pts) < 8:
        return None
    X = np.array([[p[0], p[1]] for p in pts], dtype=np.float64)
    y = np.array([p[2] for p in pts], dtype=np.float64)
    scale = X.max(axis=0)
    scale[scale == 0] = 1.0
    Xs = X / scale
    try:
        from scipy.optimize import nnls

        coef, _ = nnls(Xs, y)
    except ImportError:
        coef = np.clip(np.linalg.lstsq(Xs, y, rcond=None)[0], 0, None)
    coef = coef / scale  # ms per MAC, ms per byte
    pred = X @ coef
    ss_res, ss_tot = float(((y - pred) ** 2).sum()), float(((y - y.mean()) ** 2).sum()) or 1e-30
    mem = float((X[:, 1] * coef[1]).sum())
    return {
        "n": len(pts), "r2": 1 - ss_res / ss_tot,
        "gmacs_per_s": (1e-6 / coef[0]) if coef[0] > 0 else float("inf"),
        "gbytes_per_s": (1e-6 / coef[1]) if coef[1] > 0 else float("inf"),
        "mem_term_share": mem / max(float(pred.sum()), 1e-30),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="FP32 ONNX with normalized node names (e.g. <model-dir>/unet/model.onnx)")
    p.add_argument("--fp32", required=True, help="layers.csv of the FP32 run")
    p.add_argument("--int8", help="layers.csv of the quantized run (optional)")
    p.add_argument("--out", default="layer_table.csv")
    args = p.parse_args()

    feats = layer_features(args.model)
    tmap = tensor_scope_map(args.model)
    f_mod, _, f_other, f_total = aggregate(args.fp32, feats, tmap)
    q_mod, q_int, q_other, q_total = aggregate(args.int8, feats, tmap) if args.int8 else ({}, {}, {}, 0.0)

    table = []
    for sc, f in feats.items():
        row = {"scope": sc, "block": f["block"], "kind": f["kind"], "ops": "+".join(sorted(set(f["ops"]))),
               "macs": f["macs"], "weight_bytes": f["weight_bytes"], "out_bytes": f["out_bytes"],
               "fp32_ms": f_mod.get(sc, 0.0), "int8_ms": q_mod.get(sc, 0.0) if args.int8 else "",
               "int_kernel": int(q_int.get(sc, False)) if args.int8 else ""}
        row["speedup"] = (row["fp32_ms"] / row["int8_ms"]) if args.int8 and row["int8_ms"] else ""
        table.append(row)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

    matched = sum(f_mod.values())
    print(f"FP32: kernel time of one UNet run {f_total:.1f} ms — Conv/MatMul/Gemm {100 * matched / max(f_total, 1e-9):.1f}%,"
          f" other {100 * (f_total - matched) / max(f_total, 1e-9):.1f}%")
    if args.int8:
        qm = sum(q_mod.values())
        print(f"INT8: kernel time of one UNet run {q_total:.1f} ms — Conv/MatMul/Gemm {100 * qm / max(q_total, 1e-9):.1f}%,"
              f" other {100 * (q_total - qm) / max(q_total, 1e-9):.1f}%  → overall {f_total / max(q_total, 1e-9):.2f}x")
    for label, other, total in (("FP32", f_other, f_total), ("INT8", q_other, q_total)):
        if other and total:
            top = sorted(other.items(), key=lambda kv: -kv[1])[:6]
            print(f"  {label} top 'other' ops: " + ", ".join(f"{k} {100 * v / total:.1f}%" for k, v in top))

    total_macs = sum(r["macs"] for r in table) or 1.0
    kinds = defaultdict(lambda: [0.0, 0.0, 0.0, 0])
    for r in table:
        k = kinds[r["kind"]]
        k[0] += r["macs"]
        k[1] += r["fp32_ms"]
        k[2] += r["int8_ms"] or 0.0
        k[3] += 1
    print(f"\n{'kind':<14}{'count':>5}{'MACs%':>9}{'FP32 ms':>10}{'time%':>8}" + (f"{'INT8 ms':>10}{'gain':>7}" if args.int8 else ""))
    for name, (macs, t32, t8, n) in sorted(kinds.items(), key=lambda kv: -kv[1][1]):
        line = f"{name:<14}{n:>5}{100 * macs / total_macs:>9.1f}{t32:>10.2f}{100 * t32 / max(f_total, 1e-9):>8.1f}"
        if args.int8:
            line += f"{t8:>10.2f}" + (f"{t32 / t8:>6.2f}x" if t8 else f"{'-':>7}")
        print(line)

    print("\nSimple model: time ≈ a·MACs + b·(weight + output bytes)   (a rough fit that ignores layer types and kernel differences)")
    for label, key in (("FP32", "fp32_ms"),) + ((("INT8", "int8_ms"),) if args.int8 else ()):
        r = fit(table, key)
        if r is None:
            print(f"  {label}: not enough samples to fit")
            continue
        print(f"  {label}: effective compute throughput ≈ {r['gmacs_per_s']:.2f} GMAC/s, effective memory movement ≈ {r['gbytes_per_s']:.2f} GB/s,"
              f" memory-term share {100 * r['mem_term_share']:.0f}%, R²={r['r2']:.2f} (n={r['n']})")
    print("  A low R² means this model does not explain the data (fit each kind separately or add per-kernel features).")
    print(f"\nper-layer table saved: {args.out}")


if __name__ == "__main__":
    main()
