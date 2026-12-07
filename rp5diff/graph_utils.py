"""ONNX 그래프 유틸리티 (onnx 만 필요, torch 불필요).

핵심 아이디어
- export 직후 모든 노드 이름을 ``<모듈 경로>/<OpType>`` 형태로 통일한다.
  예) ``down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q/MatMul``
  → legacy(TorchScript)/dynamo 어느 exporter 를 쓰든 같은 규칙으로 층을 고를 수 있고,
    Netron 이나 ORT 프로파일에서도 어떤 블록인지 바로 보인다.
- ``scope_of(name)`` = 첫 번째 ``/`` 앞부분. ORT 전처리가 붙이는 ``.../MatMulAddFusion`` 같은
  접미사가 붙어도 모듈 경로는 유지된다.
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
_EXTERNAL_THRESHOLD = int(1.8 * 1024**3)  # protobuf 2GB 한계보다 약간 작게

# --------------------------------------------------------------------------------------
# 저장 / 크기
# --------------------------------------------------------------------------------------


def onnx_total_size(path: str | Path) -> int:
    """model.onnx + (있다면) 외부 데이터 파일 크기 합."""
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
    """가중치가 크면 ``<name>.data`` 외부 파일 하나로, 작으면 단일 파일로 저장. 외부 데이터 사용 여부를 반환."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    data_name = dst.name + ".data"
    data_path = dst.with_name(data_name)
    for p in (dst, data_path):
        if p.exists():
            p.unlink()  # onnx 는 기존 외부 데이터 파일 뒤에 이어 쓰므로 반드시 삭제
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
    """외부 데이터로 저장됐지만 2GB 미만인 모델을 단일 파일로 합친다(파이로 옮기기 편하게)."""
    path = Path(path)
    if not uses_external_data(path) or onnx_total_size(path) > _EXTERNAL_THRESHOLD:
        return False
    model = onnx.load(str(path))  # 외부 데이터까지 메모리로 로드
    tmp = path.with_name(path.name + ".tmp")
    onnx.save(model, str(tmp))
    path.with_name(path.name + ".data").unlink()
    os.replace(tmp, path)
    return True


# --------------------------------------------------------------------------------------
# 노드 이름 정규화
# --------------------------------------------------------------------------------------


def _scope_from_metadata(node: onnx.NodeProto) -> str | None:
    """dynamo exporter: metadata 의 name_scopes 에서 모듈 경로를 꺼낸다."""
    for p in node.metadata_props:
        if p.key == "pkg.torch.onnx.name_scopes":
            try:
                scopes = ast.literal_eval(p.value)
            except (ValueError, SyntaxError):
                return None
            mods = [s for s in scopes[:-1] if s]  # 마지막 원소는 fx 노드 이름
            return mods[-1] if mods else ""
    return None


def _scope_from_legacy_name(name: str) -> str | None:
    """legacy exporter: '/m/down_blocks.0/resnets.0/conv1/Conv' → 'm.down_blocks.0.resnets.0.conv1'."""
    if not name.startswith("/"):
        return None
    parts = [p for p in name.split("/") if p]
    return ".".join(parts[:-1]) if len(parts) >= 2 else ""


def normalize_node_names(model: onnx.ModelProto, wrapper_attr: str = "m") -> int:
    """모든 노드 이름을 '<모듈 경로>/<OpType>[_k]' 로 바꾼다. 모듈 경로를 찾은 노드 수를 반환."""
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


# --------------------------------------------------------------------------------------
# 층 분류 (mixed-precision 프리셋의 근거)
# --------------------------------------------------------------------------------------

_BLOCK_RE = re.compile(r"((?:down_blocks|up_blocks)\.\d+|mid_block)")


def const_tensor_names(graph: onnx.GraphProto) -> set[str]:
    names = {i.name for i in graph.initializer}
    names.update(o for n in graph.node if n.op_type == "Constant" for o in n.output)
    return names


def classify_node(node: onnx.NodeProto, consts: set[str]) -> tuple[str, str]:
    """(block, kind) 를 반환. 양자화 대상(Conv/MatMul/Gemm)이 아닌 노드는 kind='-'.

    kind:
      attn_matmul   : 가중치가 없는 MatMul (Q·Kᵀ, softmax(A)·V) — 활성×활성 곱. 8bit 에 가장 취약
      time_emb      : timestep 임베딩 경로 (time_embedding, time_emb_proj, cond_proj)
      io_conv       : 입출력 conv (conv_in / conv_out / post_quant_conv)
      attn_self     : self-attention 의 to_q/to_k/to_v/to_out
      attn_cross    : cross-attention 의 to_q/to_k/to_v/to_out
      attn_ff       : transformer block 의 feed-forward
      attn_proj     : Transformer2DModel 의 proj_in / proj_out
      res_conv      : ResNet block 의 conv1/conv2/shortcut
      resample      : down/upsampler conv
      other         : 그 외 (텍스트 인코더의 linear 등)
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


# 프리셋: "FP32 로 남길 kind" 집합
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
    """민감도 분석용 그룹핑. group_by: kind | block | block_kind"""
    groups: dict[str, list[str]] = defaultdict(list)
    for n, block, kind in quantizable_nodes(model):
        key = {"kind": kind, "block": block, "block_kind": f"{block}:{kind}"}[group_by]
        groups[key].append(n.name)
    return dict(groups)


# --------------------------------------------------------------------------------------
# MACs 추정 (어느 층이 연산량을 얼마나 차지하는지 → 무엇을 양자화해야 이득인지)
# --------------------------------------------------------------------------------------


def _shape_table(model: onnx.ModelProto) -> dict[str, list[int]]:
    shapes: dict[str, list[int]] = {}
    for vi in list(model.graph.value_info) + list(model.graph.input) + list(model.graph.output):
        dims = [d.dim_value if d.HasField("dim_value") else 0 for d in vi.type.tensor_type.shape.dim]
        shapes[vi.name] = dims
    for init in model.graph.initializer:
        shapes[init.name] = list(init.dims)
    return shapes


def estimate_macs(model_path: str | Path) -> dict[str, float]:
    """Conv/MatMul/Gemm 노드별 곱셈-누산 횟수(MACs) 추정. shape 를 모르면 0."""
    model_path = Path(model_path)
    model = onnx.load(str(model_path), load_external_data=False)
    if len(model.graph.value_info) < len(model.graph.node) // 4:
        # shape 정보가 부족하면 onnx shape inference 를 디스크 기반으로 수행
        with tempfile.TemporaryDirectory(dir=str(model_path.parent)) as td:
            tmp = Path(td) / "shape.onnx"
            try:
                onnx.shape_inference.infer_shapes_path(str(model_path), str(tmp))
                model = onnx.load(str(tmp), load_external_data=False)
            except Exception as e:  # noqa: BLE001
                print(f"[warn] shape inference 실패 → MACs 일부가 0 으로 나올 수 있음: {e}")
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
    """모듈(scope) 단위 정적 특성: MACs, 가중치 바이트(FP32 기준), 출력 활성값 바이트, kind/block.

    06_benchmark.py --profile 의 층별 실측 시간과 scope 이름으로 조인해서
    "시간 ≈ 연산 항 + 메모리 이동 항" 모델을 맞추는 데 쓴다(09_analyze_layers.py).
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
