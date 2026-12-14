#!/usr/bin/env python3
"""[PC] Convert an ONNX model to FP16 weights and activations; inputs and outputs stay FP32.

    python tools/to_fp16.py models/sdxs/vae_decoder/model.onnx      # -> model.fp16.onnx next to it

Uses onnxruntime.transformers.float16 (Resize scales stay FP32). Whether a runtime computes in FP16
or casts back to FP32 per op depends on its kernels; time it on the target.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import onnx
from onnxruntime.transformers.float16 import convert_float_to_float16


def topo_sort(graph: onnx.GraphProto) -> None:
    """The converter appends its input Casts at the end; put every node after its producers."""
    ready = {i.name for i in graph.input} | {t.name for t in graph.initializer} | {""}
    todo, done = list(graph.node), []
    while todo:
        rest = []
        for n in todo:
            if all(x in ready for x in n.input):
                done.append(n)
                ready.update(n.output)
            else:
                rest.append(n)
        if len(rest) == len(todo):
            raise SystemExit("graph has a cycle or a missing input")
        todo = rest
    del graph.node[:]
    graph.node.extend(done)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--out", help="default: <model>.fp16.onnx")
    args = p.parse_args()
    src = Path(args.model)
    out = Path(args.out) if args.out else src.with_name(src.stem + ".fp16.onnx")
    m16 = convert_float_to_float16(onnx.load(str(src)), keep_io_types=True)
    topo_sort(m16.graph)
    onnx.checker.check_model(m16)
    onnx.save(m16, str(out))
    info = {"source": str(src), "mode": "fp16", "keep_io_types": True,
            "size_mb": round(out.stat().st_size / 1e6, 2), "source_size_mb": round(src.stat().st_size / 1e6, 2)}
    out.with_suffix(".json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"saved {out} ({info['source_size_mb']} -> {info['size_mb']} MB)")


if __name__ == "__main__":
    main()
