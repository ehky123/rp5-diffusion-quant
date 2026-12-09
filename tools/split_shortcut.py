#!/usr/bin/env python3
"""tools/split_shortcut.py — [PC] Split each 1x1 shortcut Conv fed by a skip Concat into one Conv per input part.

    Conv(Concat(X1, X2); W, b)  ->  Conv(X1; W[:, :C1], b) + Conv(X2; W[:, C1:])

Same FP32 result and MACs, but each part gets its own INT8 scale: with one per-tensor scale the small-range
shallow part is crushed (sdxs up_blocks.2: ±50 vs ±4; the Q-Diffusion shortcut problem). The Concat stays (norm1 uses it).
New nodes: <module path>/Conv (X1, original name), <module path>/Conv_1 (X2), <module path>/Add.

    python tools/split_shortcut.py --model-dir models/sdxs                     # -> unet/model.split.onnx
    python 03_quantize.py --model-dir models/sdxs --input unet/model.split.onnx --preset full --tag int8-full-split
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def split_shortcuts(model, pattern: re.Pattern) -> list[dict]:
    """Split the matching Convs in place; return one record per changed node."""
    import onnx
    from onnx import helper, numpy_helper

    g = model.graph
    prod = {o: n for n in g.node for o in n.output}
    init = {i.name: i for i in g.initializer}
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in list(g.value_info) + list(g.input) + list(g.output)}
    done, new_nodes = [], []
    for node in g.node:
        new_nodes.append(node)
        if node.op_type != "Conv" or not pattern.search(node.name):
            continue
        cat = prod.get(node.input[0])
        w = init.get(node.input[1])
        if cat is None or cat.op_type != "Concat" or w is None or len(cat.input) != 2:
            continue
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        axis = next((helper.get_attribute_value(a) for a in cat.attribute if a.name == "axis"), None)
        x1, x2 = cat.input
        c1 = (shapes.get(x1) or [0, 0])[1]
        W = numpy_helper.to_array(w)
        if (axis != 1 or x1 == x2 or attrs.get("group", 1) != 1 or list(W.shape[2:]) != [1, 1]
                or not 0 < c1 < W.shape[1]):
            continue
        scope = node.name.split("/", 1)[0]
        wa, wb = w.name + "__a", w.name + "__b"
        g.initializer.append(numpy_helper.from_array(np.ascontiguousarray(W[:, :c1]), wa))
        g.initializer.append(numpy_helper.from_array(np.ascontiguousarray(W[:, c1:]), wb))
        out = node.output[0]
        ya, yb = out + "__a", out + "__b"
        node.input[0], node.input[1] = x1, wa          # the original node = the X1 part (keeps the bias)
        node.output[0] = ya
        conv_b = helper.make_node("Conv", [x2, wb], [yb], name=f"{scope}/Conv_1", **attrs)
        add = helper.make_node("Add", [ya, yb], [out], name=f"{scope}/Add")
        new_nodes += [conv_b, add]
        done.append({"node": node.name, "x1": x1, "x2": x2, "c1": int(c1), "c2": int(W.shape[1] - c1),
                     "out_channels": int(W.shape[0]), "old_weight": w.name})
    if done:
        old = {d["old_weight"] for d in done}
        used = {i for n in new_nodes for i in n.input}
        keep = [i for i in g.initializer if not (i.name in old and i.name not in used)]
        del g.initializer[:]
        g.initializer.extend(keep)
        del g.node[:]
        g.node.extend(new_nodes)
        onnx.checker.check_model(model) if model.ByteSize() < 2**31 - 1 else None
    return done


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--input", help="input ONNX, relative to model-dir (default: unet in meta.json)")
    p.add_argument("--output", help="output ONNX, relative to model-dir (default: model.split.onnx next to input)")
    p.add_argument("--regex", default=r"conv_shortcut/Conv$", help="node-name regex of the Convs to split")
    p.add_argument("--check-samples", type=int, default=4, help="calib samples for the FP32 equivalence check (0 = skip)")
    args = p.parse_args()

    import onnx

    from rp5diff.graph_utils import save_onnx
    from rp5diff.quant_utils import calib_files, compare, run_on_files

    model_dir = Path(args.model_dir)
    meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
    src = model_dir / (args.input or meta["components"]["unet"])
    dst = model_dir / args.output if args.output else src.with_name("model.split.onnx")
    model = onnx.load(str(src))
    done = split_shortcuts(model, re.compile(args.regex))
    if not done:
        raise SystemExit("No nodes to split (check the regex and whether the input is a Concat).")
    for d in done:
        print(f"  {d['node']:<46} {d['c1']:>5} + {d['c2']:<5} → {d['out_channels']}   ({d['x1']} | {d['x2']})")
    save_onnx(model, dst)
    dst.with_suffix(".json").write_text(json.dumps(
        {"source": str(src), "output": str(dst), "regex": args.regex, "split": done}, indent=2), encoding="utf-8")
    print(f"saved: {dst}  ({len(done)} nodes split)")
    if args.check_samples:
        files = calib_files(model_dir / "calib", "unet")[: args.check_samples]
        cmp = compare(run_on_files(src, files), run_on_files(dst, files))
        print(f"FP32 equivalence ({len(files)} samples): SQNR {cmp['sqnr_db']:.1f} dB, relative error {cmp['rel_l2']:.2e}")


if __name__ == "__main__":
    main()
