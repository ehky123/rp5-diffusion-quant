"""ONNX Runtime profile (JSON) → time totals per node / op type."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path


def runtime_scope(node_name: str) -> str:
    """Node name in the runtime graph → module path. Removes prefixes such as 'fused ' that ORT adds."""
    name = node_name
    for prefix in ("fused ", "Fused "):
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name.split("/", 1)[0]


def _to_int(v) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


def load_profile(path: str | Path) -> list[dict]:
    """Per node: {node, scope, op, calls, total_us, ms_per_call, param_bytes, out_bytes} (slowest first)."""
    with open(path, encoding="utf-8") as f:
        events = json.load(f)
    rows: dict[str, dict] = {}
    for e in events:
        name = e.get("name", "")
        if e.get("cat") != "Node" or not name.endswith("_kernel_time"):
            continue
        node = name[: -len("_kernel_time")]
        a = e.get("args", {})
        r = rows.get(node)
        if r is None:
            r = rows[node] = {"node": node, "scope": runtime_scope(node), "op": a.get("op_name", "?"), "calls": 0,
                              "total_us": 0, "param_bytes": 0, "out_bytes": 0}
        r["calls"] += 1
        r["total_us"] += _to_int(e.get("dur"))
        r["param_bytes"] = _to_int(a.get("parameter_size"))
        r["out_bytes"] = _to_int(a.get("output_size"))
    out = list(rows.values())
    for r in out:
        r["ms_per_call"] = r["total_us"] / max(r["calls"], 1) / 1000.0
    return sorted(out, key=lambda r: -r["total_us"])


def write_layers_csv(rows: list[dict], path: str | Path) -> None:
    cols = ["node", "scope", "op", "calls", "ms_per_call", "total_us", "param_bytes", "out_bytes"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(r[k], 4) if k == "ms_per_call" else r[k]) for k in cols})


def read_layers_csv(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["calls"], r["total_us"] = int(r["calls"]), int(r["total_us"])
        r["ms_per_call"] = float(r["ms_per_call"])
        r["param_bytes"], r["out_bytes"] = int(r["param_bytes"]), int(r["out_bytes"])
    return rows


def by_op(rows: list[dict]) -> list[tuple[str, float, int]]:
    """[(op, total ms per run, number of nodes)], slowest first."""
    agg: dict[str, list] = defaultdict(lambda: [0.0, 0])
    for r in rows:
        agg[r["op"]][0] += r["ms_per_call"]
        agg[r["op"]][1] += 1
    return sorted(((k, v[0], v[1]) for k, v in agg.items()), key=lambda x: -x[1])


def print_summary(rows: list[dict], top: int = 12) -> None:
    total = sum(r["ms_per_call"] for r in rows) or 1e-9
    print(f"  total kernel time per run: {total:.1f} ms, {len(rows)} nodes")
    print("  [per op type]")
    for op, ms, n in by_op(rows)[:top]:
        print(f"    {op:<28}{ms:>10.2f} ms {100 * ms / total:>6.1f}%  ({n} nodes)")
    print("  [slowest nodes]")
    for r in rows[:top]:
        print(f"    {r['ms_per_call']:>9.2f} ms {100 * r['ms_per_call'] / total:>5.1f}%  {r['op']:<16} {r['node'][:70]}")
