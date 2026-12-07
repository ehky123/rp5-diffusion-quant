#!/usr/bin/env python3
"""09_analyze_layers.py — [PC/RP5] 층별 실측 시간 × 정적 특성(MACs·가중치·활성값 크기) 분석

06_benchmark.py --profile 이 만든 <tag>.unet.layers.csv 를 ONNX 그래프와 모듈 이름으로 맞춰 본다.
  1) 한 번의 UNet 실행에서 Conv/MatMul/Gemm 이 차지하는 시간 vs 그 외(정규화·활성함수·Q/DQ 경계)
  2) kind 별 FP32 → INT8 속도 이득 (민감도 순위와 나란히 놓고 mixed-precision 을 정하는 근거)
  3) 단순 모델  시간 ≈ a·MACs + b·(가중치+출력 바이트)  를 맞춰 "연산 항 / 메모리 이동 항" 비중 추정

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

# 곱셈-누산이 실제로 일어나는 런타임 연산 (FP32 / 정수 커널 / 동적 양자화)
MAC_OPS = {"Conv", "FusedConv", "MatMul", "FusedMatMul", "Gemm", "FusedGemm", "QLinearConv", "QLinearMatMul",
           "QGemm", "ConvInteger", "MatMulInteger", "MatMulIntegerToFloat", "DynamicQuantizeMatMul"}
INT_OPS = {"QLinearConv", "QLinearMatMul", "QGemm", "ConvInteger", "MatMulInteger", "MatMulIntegerToFloat",
           "DynamicQuantizeMatMul"}


def tensor_scope_map(model_path: str) -> dict[str, str]:
    import onnx

    m = onnx.load(model_path, load_external_data=False)
    return {o: scope_of(n) for n in m.graph.node for o in n.output}


def resolve_scope(row: dict, feats: dict, tmap: dict) -> str | None:
    """런타임 노드 → 모듈 경로. ORT 가 레이아웃 변환 등으로 이름을 '<출력텐서>_nchwc' 처럼 바꾼 경우도 처리."""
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
    mod = defaultdict(float)  # scope → MAC 연산 시간(ms)
    is_int = defaultdict(bool)
    other = defaultdict(float)  # op → ms (MAC 연산이 아니거나 모듈을 못 찾은 것)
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
    p.add_argument("--model", required=True, help="이름이 정규화된 FP32 ONNX (예: <model-dir>/unet/model.onnx)")
    p.add_argument("--fp32", required=True, help="FP32 실행의 layers.csv")
    p.add_argument("--int8", help="양자화 실행의 layers.csv (선택)")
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
    print(f"FP32: UNet 1회 커널 시간 {f_total:.1f} ms — Conv/MatMul/Gemm {100 * matched / max(f_total, 1e-9):.1f}%,"
          f" 그 외 {100 * (f_total - matched) / max(f_total, 1e-9):.1f}%")
    if args.int8:
        qm = sum(q_mod.values())
        print(f"INT8: UNet 1회 커널 시간 {q_total:.1f} ms — Conv/MatMul/Gemm {100 * qm / max(q_total, 1e-9):.1f}%,"
              f" 그 외 {100 * (q_total - qm) / max(q_total, 1e-9):.1f}%  → 전체 {f_total / max(q_total, 1e-9):.2f}x")
    for label, other, total in (("FP32", f_other, f_total), ("INT8", q_other, q_total)):
        if other and total:
            top = sorted(other.items(), key=lambda kv: -kv[1])[:6]
            print(f"  {label} '그 외' 상위: " + ", ".join(f"{k} {100 * v / total:.1f}%" for k, v in top))

    total_macs = sum(r["macs"] for r in table) or 1.0
    kinds = defaultdict(lambda: [0.0, 0.0, 0.0, 0])
    for r in table:
        k = kinds[r["kind"]]
        k[0] += r["macs"]
        k[1] += r["fp32_ms"]
        k[2] += r["int8_ms"] or 0.0
        k[3] += 1
    print(f"\n{'kind':<14}{'모듈':>5}{'연산량%':>9}{'FP32 ms':>10}{'시간%':>8}" + (f"{'INT8 ms':>10}{'이득':>7}" if args.int8 else ""))
    for name, (macs, t32, t8, n) in sorted(kinds.items(), key=lambda kv: -kv[1][1]):
        line = f"{name:<14}{n:>5}{100 * macs / total_macs:>9.1f}{t32:>10.2f}{100 * t32 / max(f_total, 1e-9):>8.1f}"
        if args.int8:
            line += f"{t8:>10.2f}" + (f"{t32 / t8:>6.2f}x" if t8 else f"{'-':>7}")
        print(line)

    print("\n단순 모델: 시간 ≈ a·MACs + b·(가중치+출력 바이트)   (층 종류·커널 차이를 무시한 거친 근사)")
    for label, key in (("FP32", "fp32_ms"),) + ((("INT8", "int8_ms"),) if args.int8 else ()):
        r = fit(table, key)
        if r is None:
            print(f"  {label}: 표본이 부족해 맞추지 못함")
            continue
        print(f"  {label}: 유효 연산 처리량 ≈ {r['gmacs_per_s']:.2f} GMAC/s, 유효 메모리 이동 ≈ {r['gbytes_per_s']:.2f} GB/s,"
              f" 메모리 항 비중 {100 * r['mem_term_share']:.0f}%, R²={r['r2']:.2f} (n={r['n']})")
    print("  R² 가 낮으면 이 모델로는 설명이 안 된다는 뜻이다 (kind 별로 따로 맞추거나 커널별 특성을 추가할 것).")
    print(f"\n층별 표 저장: {args.out}")


if __name__ == "__main__":
    main()
