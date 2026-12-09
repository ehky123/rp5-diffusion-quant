"""ONNX graph utilities (onnx only, no torch).

Right after export every node is renamed ``<module path>/<OpType>``
(e.g. ``down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q/MatMul``), so layer rules work the same for the
legacy and dynamo exporters, and Netron / ORT profiles show each node's block. ``scope_of(name)`` is the part before
the first ``/``, so it survives suffixes ORT preprocessing appends (e.g. ``/MatMulAddFusion``).
"""
from __future__ import annotations

import ast
import os
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import onnx

QUANT_OP_TYPES = ("Conv", "MatMul", "Gemm")
_EXTERNAL_THRESHOLD = int(1.8 * 1024**3)  # a little below the 2 GB protobuf limit


def onnx_total_size(path: str | Path) -> int:
    """Size of the .onnx file plus its ``.data`` file, if any."""
    path = Path(path)
    size = path.stat().st_size
    data = path.with_name(path.name + ".data")
    if data.exists():
        size += data.stat().st_size
    return size


def uses_external_data(path: str | Path) -> bool:
    path = Path(path)
    return path.with_name(path.name + ".data").exists()


def save_onnx(model: onnx.ModelProto, dst: str | Path) -> bool:
    """Save as one file, or with all weights in ``<name>.data`` above _EXTERNAL_THRESHOLD. Returns True if external."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    data_name = dst.name + ".data"
    data_path = dst.with_name(data_name)
    for p in (dst, data_path):
        if p.exists():
            p.unlink()  # onnx appends to an existing external data file
    raw_bytes = sum(len(t.raw_data) for t in model.graph.initializer)
    external = raw_bytes > _EXTERNAL_THRESHOLD
    if external:
        onnx.save(
            model,
            str(dst),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=data_name,
            size_threshold=1024,
            convert_attribute=False,
        )
    else:
        onnx.save(model, str(dst))
    return external


def consolidate_onnx(path: str | Path) -> bool:
    """Merge an external-data model under the threshold into one file (easier to copy to the Pi). True if merged."""
    path = Path(path)
    if not uses_external_data(path) or onnx_total_size(path) > _EXTERNAL_THRESHOLD:
        return False
    model = onnx.load(str(path))  # also loads the external data
    tmp = path.with_name(path.name + ".tmp")
    onnx.save(model, str(tmp))
    path.with_name(path.name + ".data").unlink()
    os.replace(tmp, path)
    return True


def _scope_from_metadata(node: onnx.NodeProto) -> str | None:
    """dynamo exporter: module path from the name_scopes metadata."""
    for p in node.metadata_props:
        if p.key == "pkg.torch.onnx.name_scopes":
            try:
                scopes = ast.literal_eval(p.value)
            except (ValueError, SyntaxError):
                return None
            mods = [s for s in scopes[:-1] if s]  # the last element is the fx node name
            return mods[-1] if mods else ""
    return None


def _scope_from_legacy_name(name: str) -> str | None:
    """legacy exporter: '/m/down_blocks.0/resnets.0/conv1/Conv' -> 'm.down_blocks.0.resnets.0.conv1'."""
    if not name.startswith("/"):
        return None
    parts = [p for p in name.split("/") if p]
    return ".".join(parts[:-1]) if len(parts) >= 2 else ""


def normalize_node_names(model: onnx.ModelProto, wrapper_attr: str = "m") -> int:
    """Rename every node to '<module path>/<OpType>[_k]'; returns how many had a module path."""
    used: Counter = Counter()
    found = 0
    prefix = wrapper_attr + "."
    for node in model.graph.node:
        scope = _scope_from_metadata(node)
        if scope is None:
            scope = _scope_from_legacy_name(node.name)
        if scope is None:
            scope = "_"
        else:
            if scope == wrapper_attr:
                scope = ""
            elif scope.startswith(prefix):
                scope = scope[len(prefix):]
            scope = scope or "_"
            found += 1
        base = f"{scope}/{node.op_type}"
        k = used[base]
        used[base] += 1
        node.name = base if k == 0 else f"{base}_{k}"
    return found


def scope_of(node_or_name) -> str:
    name = node_or_name if isinstance(node_or_name, str) else node_or_name.name
    return name.split("/", 1)[0]


_BLOCK_RE = re.compile(r"((?:down_blocks|up_blocks)\.\d+|mid_block)")


def const_tensor_names(graph: onnx.GraphProto) -> set[str]:
    names = {i.name for i in graph.initializer}
    names.update(o for n in graph.node if n.op_type == "Constant" for o in n.output)
    return names


def classify_node(node: onnx.NodeProto, consts: set[str]) -> tuple[str, str]:
    """(block, kind) of a Conv/MatMul/Gemm node; other ops give ("-", "-").

    kind: attn_matmul (weightless MatMul, Q K^T and softmax V; most 8-bit sensitive), time_emb (timestep embedding
    path), io_conv (conv_in/conv_out/post_quant_conv), attn_self / attn_cross (to_q/k/v/out), attn_ff (feed-forward),
    attn_proj (proj_in/out), res_conv (ResNet convs), resample (down/upsamplers), other (e.g. text encoder linears).
    """
    if node.op_type not in QUANT_OP_TYPES:
        return ("-", "-")
    scope = scope_of(node)
    m = _BLOCK_RE.search(scope)
    block = m.group(1) if m else (scope.split(".")[0] if scope not in ("", "_") else "top")
    s = "." + scope + "."
    if node.op_type == "MatMul" and not any(i in consts for i in node.input):
        return (block, "attn_matmul")
    if "time_embedding" in s or ".time_emb_proj." in s or ".cond_proj." in s or ".add_embedding." in s:
        return (block, "time_emb")
    if re.search(r"\.(conv_in|conv_out|post_quant_conv|quant_conv)\.", s) and "resnets" not in s:
        return (block, "io_conv")
    if ".attn1." in s:
        return (block, "attn_self")
    if ".attn2." in s:
        return (block, "attn_cross")
    if ".ff." in s:
        return (block, "attn_ff")
    if ".attentions." in s and (".proj_in." in s or ".proj_out." in s):
        return (block, "attn_proj")
    if ".attentions." in s and re.search(r"\.(to_q|to_k|to_v|to_out)\.", s):
        return (block, "attn_self")  # VAE mid-block attention
    if ".resnets." in s:
        return (block, "res_conv")
    if ".downsamplers." in s or ".upsamplers." in s:
        return (block, "resample")
    return (block, "other")


# kinds kept in FP32 by each preset
PRESET_EXCLUDE_KINDS = {
    "full": set(),
    "mixed": {"attn_matmul", "time_emb", "io_conv"},
    "conservative": {"attn_matmul", "time_emb", "io_conv", "attn_self", "attn_cross", "attn_ff"},
}


def quantizable_nodes(model: onnx.ModelProto) -> list[tuple[onnx.NodeProto, str, str]]:
    consts = const_tensor_names(model.graph)
    out = []
    for n in model.graph.node:
        if n.op_type in QUANT_OP_TYPES:
            block, kind = classify_node(n, consts)
            out.append((n, block, kind))
    return out


def group_nodes(model: onnx.ModelProto, group_by: str = "kind") -> dict[str, list[str]]:
    """Node names grouped for sensitivity analysis; group_by: kind | block | block_kind."""
    groups: dict[str, list[str]] = defaultdict(list)
    for n, block, kind in quantizable_nodes(model):
        key = {"kind": kind, "block": block, "block_kind": f"{block}:{kind}"}[group_by]
        groups[key].append(n.name)
    return dict(groups)


def _shape_table(model: onnx.ModelProto) -> dict[str, list[int]]:
    shapes: dict[str, list[int]] = {}
    for vi in list(model.graph.value_info) + list(model.graph.input) + list(model.graph.output):
        dims = [d.dim_value if d.HasField("dim_value") else 0 for d in vi.type.tensor_type.shape.dim]
        shapes[vi.name] = dims
    for init in model.graph.initializer:
        shapes[init.name] = list(init.dims)
    return shapes


def estimate_macs(model_path: str | Path) -> dict[str, float]:
    """MACs per Conv/MatMul/Gemm node (0 when a shape is unknown)."""
    model_path = Path(model_path)
    model = onnx.load(str(model_path), load_external_data=False)
    if len(model.graph.value_info) < len(model.graph.node) // 4:
        # little shape info: run onnx shape inference on disk
        with tempfile.TemporaryDirectory(dir=str(model_path.parent)) as td:
            tmp = Path(td) / "shape.onnx"
            try:
                onnx.shape_inference.infer_shapes_path(str(model_path), str(tmp))
                model = onnx.load(str(tmp), load_external_data=False)
            except Exception as e:  # noqa: BLE001
                print(f"[warn] shape inference failed -> some MACs may come out as 0: {e}")
    shapes = _shape_table(model)
    macs: dict[str, float] = {}
    for n in model.graph.node:
        if n.op_type not in QUANT_OP_TYPES:
            continue
        v = 0.0
        try:
            if n.op_type == "Conv":
                w = shapes[n.input[1]]
                out = shapes.get(n.output[0], [])
                if len(out) >= 3 and all(d > 0 for d in out):
                    v = float(np.prod(out)) * float(np.prod(w[1:]))
            elif n.op_type == "Gemm":
                w = shapes[n.input[1]]
                out = shapes.get(n.output[0], [])
                batch = out[0] if out and out[0] > 0 else 1
                v = float(batch) * float(np.prod(w))
            else:  # MatMul
                a, b = shapes.get(n.input[0], []), shapes.get(n.input[1], [])
                out = shapes.get(n.output[0], [])
                k = (b[-2] if len(b) >= 2 else (b[0] if b else 0)) or (a[-1] if a else 0)
                if out and all(d > 0 for d in out) and k > 0:
                    v = float(np.prod(out)) * float(k)
        except (KeyError, IndexError):
            v = 0.0
        macs[n.name] = v
    return macs


def layer_features(model_path: str | Path) -> dict[str, dict]:
    """Static per-scope features: MACs, FP32 weight bytes, output bytes, kind, block, ops.

    09_analyze_layers.py joins them by scope with 06_benchmark.py --profile times to fit time ~ compute + memory.
    """
    model_path = Path(model_path)
    macs = estimate_macs(model_path)
    model = onnx.load(str(model_path), load_external_data=False)
    shapes = _shape_table(model)
    consts = const_tensor_names(model.graph)
    inits = {i.name: i for i in model.graph.initializer}
    feats: dict[str, dict] = {}
    for n in model.graph.node:
        if n.op_type not in QUANT_OP_TYPES:
            continue
        block, kind = classify_node(n, consts)
        f = feats.setdefault(scope_of(n), {"macs": 0.0, "weight_bytes": 0, "out_bytes": 0, "kind": kind,
                                           "block": block, "ops": []})
        f["macs"] += macs.get(n.name, 0.0)
        f["ops"].append(n.op_type)
        if kind == "attn_matmul":
            f["kind"] = kind
        for i in n.input[:2]:
            if i in inits and len(inits[i].dims) >= 2:
                f["weight_bytes"] += int(np.prod(inits[i].dims)) * 4
        out = shapes.get(n.output[0], [])
        if out and all(d > 0 for d in out):
            f["out_bytes"] += int(np.prod(out)) * 4
    return feats
