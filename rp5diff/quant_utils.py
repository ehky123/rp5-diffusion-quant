"""양자화 공용 함수 (PC 전용: onnx + onnxruntime.quantization 필요).

03_quantize.py / 04_sensitivity.py 가 함께 쓴다.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import logging
import re
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_dynamic, quantize_static)

from .graph_utils import (PRESET_EXCLUDE_KINDS, QUANT_OP_TYPES, consolidate_onnx, onnx_total_size,
                          quantizable_nodes, save_onnx, uses_external_data)

QTYPES = {"qint8": QuantType.QInt8, "quint8": QuantType.QUInt8}
CALIB_METHODS = {"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile,
                 "entropy": CalibrationMethod.Entropy}
# 컴포넌트 → calibration 하위 폴더 (taesd 는 vae_decoder 와 같은 입력을 쓴다)
CALIB_SUBDIR = {"unet": "unet", "text_encoder": "text_encoder", "vae_decoder": "vae_decoder",
                "taesd_decoder": "vae_decoder", "controlnet": "controlnet", "unet_ctrl": "unet_ctrl"}
_DTYPE_BYTES = {onnx.TensorProto.FLOAT: 4, onnx.TensorProto.DOUBLE: 8, onnx.TensorProto.FLOAT16: 2,
                onnx.TensorProto.INT64: 8, onnx.TensorProto.INT32: 4, onnx.TensorProto.INT8: 1,
                onnx.TensorProto.UINT8: 1, onnx.TensorProto.BOOL: 1}


# --------------------------------------------------------------------------------------
# calibration 데이터
# --------------------------------------------------------------------------------------
class NpzReader(CalibrationDataReader):
    """02_collect_calib.py 가 저장한 npz 들을 ORT calibrator 에 공급."""

    def __init__(self, files, input_names):
        self.files = list(files)
        self.names = list(input_names)
        self.i = 0

    def get_next(self):
        if self.i >= len(self.files):
            return None
        with np.load(self.files[self.i]) as z:
            feed = {k: z[k] for k in self.names}
        self.i += 1
        return feed

    def rewind(self):
        self.i = 0

    def __len__(self):
        return len(self.files)


def graph_input_names(path: str | Path) -> list[str]:
    m = onnx.load(str(path), load_external_data=False)
    inits = {i.name for i in m.graph.initializer}
    return [i.name for i in m.graph.input if i.name not in inits]


def calib_files(calib_dir: str | Path, component: str) -> list[Path]:
    d = Path(calib_dir) / CALIB_SUBDIR[component]
    files = sorted(d.glob("*.npz"))
    if not files:
        raise SystemExit(f"calibration 데이터가 없습니다: {d}\n먼저 02_collect_calib.py 를 실행하세요.")
    return files


def split_calib(files: list[Path], n_calib: int, n_eval: int, seed: int = 0) -> tuple[list[Path], list[Path]]:
    """(calibration 용, 검증용) 으로 겹치지 않게 나눈다. 순서를 섞어 모든 timestep 이 고루 들어가게 한다."""
    perm = np.random.default_rng(seed).permutation(len(files))
    n_eval = max(1, min(n_eval, len(files) // 4)) if len(files) >= 4 else 1
    ev = [files[i] for i in sorted(perm[:n_eval])]
    rest = perm[n_eval:] if len(files) > n_eval else perm
    if n_calib and n_calib < len(rest):
        rest = rest[:n_calib]
    return [files[i] for i in sorted(rest)], ev


# --------------------------------------------------------------------------------------
# 전처리 / 실행 / 비교
# --------------------------------------------------------------------------------------
def preprocess(src: str | Path, force: bool = False) -> Path:
    """ORT 권장 전처리(shape 추론 + 기본 그래프 최적화). 결과를 model.pre.onnx 로 캐시한다."""
    from onnxruntime.quantization.shape_inference import quant_pre_process

    src = Path(src)
    dst = src.with_name(src.stem + ".pre.onnx")
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime and not force:
        return dst
    external = uses_external_data(src)
    params = inspect.signature(quant_pre_process).parameters
    base = dict(save_as_external_data=external, all_tensors_to_one_file=True,
                external_data_location=dst.name + ".data")
    for extra in ({}, {"skip_symbolic_shape": True}, {"skip_symbolic_shape": True, "skip_optimization": True}):
        for stale in (dst, dst.with_name(dst.name + ".data")):
            if stale.exists():
                stale.unlink()
        kw = {k: v for k, v in {**base, **extra}.items() if k in params}
        try:
            quant_pre_process(str(src), str(dst), **kw)
            return dst
        except Exception as e:  # noqa: BLE001
            print(f"[warn] 전처리 실패({extra or '기본 설정'}): {type(e).__name__}: {str(e)[:160]}")
    print("[warn] 전처리를 건너뛰고 원본 모델을 그대로 양자화합니다.")
    return src


def eval_session(path: str | Path, threads: int | None = None) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.add_session_config_entry("session.qdqisint8allowed", "1")
    if threads:
        so.intra_op_num_threads = int(threads)
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def run_on_files(path: str | Path, files: list[Path], threads: int | None = None) -> list[np.ndarray]:
    sess = eval_session(path, threads)
    names = [i.name for i in sess.get_inputs()]
    outs = []
    for f in files:
        with np.load(f) as z:
            res = sess.run(None, {k: z[k] for k in names})
            # 출력이 여러 개인 모델(controlnet)은 모든 출력을 이어 붙여 비교한다
            outs.append(res[0] if len(res) == 1 else np.concatenate([r.ravel() for r in res]))
    del sess
    return outs


def compare(ref: list[np.ndarray], out: list[np.ndarray]) -> dict:
    """FP32 출력 대비 오차. SQNR(dB) 이 클수록 좋다 (대략 6dB ≈ 1bit)."""
    a = np.concatenate([r.ravel() for r in ref]).astype(np.float64)
    b = np.concatenate([o.ravel() for o in out]).astype(np.float64)
    noise, sig = float(((a - b) ** 2).sum()), float((a**2).sum())
    return {
        "sqnr_db": float(10 * np.log10(sig / max(noise, 1e-30))),
        "rel_l2": float(np.sqrt(noise / max(sig, 1e-30))),
        "cosine": float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30)),
    }


# --------------------------------------------------------------------------------------
# 어떤 층을 FP32 로 남길지
# --------------------------------------------------------------------------------------
def select_exclusions(model_path, preset: str, op_types=QUANT_OP_TYPES, extra_kinds=(), regexes=(),
                      sensitivity: str | None = None, top_k: int = 0, sqnr_below: float | None = None):
    """(FP32 로 남길 노드 이름 목록, 요약 dict)."""
    m = onnx.load(str(model_path), load_external_data=False)
    q = [(n, b, k) for n, b, k in quantizable_nodes(m) if n.op_type in op_types]
    kinds = set(PRESET_EXCLUDE_KINDS[preset]) | set(extra_kinds)
    excl = {n.name for n, _, k in q if k in kinds}
    for rx in regexes:
        pat = re.compile(rx)
        excl |= {n.name for n, _, _ in q if pat.search(n.name)}
    picked = []
    if sensitivity:
        groups = json.loads(Path(sensitivity).read_text(encoding="utf-8"))["groups"]  # 민감한 순으로 정렬돼 있음
        chosen = list(groups[:top_k]) if top_k else []
        if sqnr_below is not None:
            chosen += [g for g in groups if g["sqnr_db"] < sqnr_below and g not in chosen]
        valid = {n.name for n, _, _ in q}
        for g in chosen:
            excl |= set(g["nodes"]) & valid
            picked.append(g["name"])
    summary = {
        "n_quantizable": len(q),
        "n_excluded": len(excl),
        "excluded_by_kind": dict(Counter(k for n, _, k in q if n.name in excl)),
        "quantized_by_kind": dict(Counter(k for n, _, k in q if n.name not in excl)),
        "sensitivity_groups_excluded": picked,
    }
    quantized = [n.name for n, _, _ in q if n.name not in excl]
    return sorted(excl), quantized, summary


# --------------------------------------------------------------------------------------
# 정적 / 동적 양자화
# --------------------------------------------------------------------------------------
def static_quantize(src, dst, files, *, exclude=None, only=None, op_types=QUANT_OP_TYPES, act_type="qint8",
                    weight_type="qint8", per_channel=True, reduce_range=False, calib_method="minmax",
                    percentile=99.999, cache_key="", extra_options=None) -> Path:
    """QDQ 포맷 정적 양자화. calibration 범위는 JSON 으로 캐시해 반복 실행(민감도 분석)을 빠르게 한다."""
    src, dst = Path(src), Path(dst)
    for stale in (dst, dst.with_name(dst.name + ".data")):
        if stale.exists():
            stale.unlink()
    extra = dict(extra_options or {})
    if calib_method == "percentile":
        extra.setdefault("CalibPercentile", percentile)
    kw = dict(
        quant_format=QuantFormat.QDQ,
        op_types_to_quantize=list(op_types),
        per_channel=per_channel,
        reduce_range=reduce_range,
        activation_type=QTYPES[act_type],
        weight_type=QTYPES[weight_type],
        nodes_to_quantize=list(only or []),
        nodes_to_exclude=list(exclude or []),
        use_external_data_format=uses_external_data(src),
        calibrate_method=CALIB_METHODS[calib_method],
        extra_options=extra,
    )
    if "calibration_cache_path" in inspect.signature(quantize_static).parameters:
        st = src.stat()
        sig = json.dumps([src.name, st.st_size, int(st.st_mtime), list(op_types), calib_method, percentile,
                          [f.name for f in files], cache_key])
        kw["calibration_cache_path"] = str(src.with_name(f"calib_cache.{hashlib.md5(sig.encode()).hexdigest()[:10]}.json"))
    reader = NpzReader(files, graph_input_names(src))
    prev = logging.root.level
    logging.root.setLevel(logging.ERROR)
    try:
        quantize_static(str(src), str(dst), reader, **kw)
    finally:
        logging.root.setLevel(prev)
    consolidate_onnx(dst)
    return dst


def dynamic_quantize(src, dst, *, exclude=None, op_types=QUANT_OP_TYPES, weight_type="qint8") -> Path:
    """동적 양자화: 가중치만 미리 INT8, 활성값 범위는 실행 시 계산 (calibration 불필요, 정적보다 느림)."""
    src, dst = Path(src), Path(dst)
    for stale in (dst, dst.with_name(dst.name + ".data")):
        if stale.exists():
            stale.unlink()
    prev = logging.root.level
    logging.root.setLevel(logging.ERROR)
    try:
        quantize_dynamic(str(src), str(dst), op_types_to_quantize=list(op_types), per_channel=False,
                         weight_type=QTYPES[weight_type], nodes_to_exclude=list(exclude or []),
                         use_external_data_format=uses_external_data(src),
                         extra_options={"MatMulConstBOnly": True})
    finally:
        logging.root.setLevel(prev)
    consolidate_onnx(dst)
    return dst


# --------------------------------------------------------------------------------------
# W4 시뮬레이션: 가중치를 4bit 격자로 fake-quant 한 FP32 모델을 만든 뒤 INT8 QDQ 를 적용
# --------------------------------------------------------------------------------------
def weight_tensor_of(node: onnx.NodeProto, inits: dict) -> tuple[str, int] | None:
    """(가중치 initializer 이름, 출력 채널 축)."""
    if node.op_type == "Conv":
        return (node.input[1], 0) if node.input[1] in inits else None
    if node.op_type == "Gemm":
        if node.input[1] not in inits:
            return None
        trans_b = next((a.i for a in node.attribute if a.name == "transB"), 0)
        return (node.input[1], 0 if trans_b else 1)
    if node.op_type == "MatMul":
        if node.input[1] in inits:
            return (node.input[1], -1)  # B = [in, out]
        if node.input[0] in inits:
            return (node.input[0], 0)
    return None


def _fake_quant(w: np.ndarray, bits: int, axis: int, clip: str):
    """채널별 대칭 균일 양자화 → 역양자화. clip='mse' 면 채널마다 MSE 가 최소인 clipping 비율을 탐색."""
    qmax = 2 ** (bits - 1) - 1
    wm = np.moveaxis(w, axis, 0)
    shp = wm.shape
    flat = wm.reshape(shp[0], -1).astype(np.float32)
    absmax = np.abs(flat).max(axis=1, keepdims=True)
    absmax[absmax == 0] = 1.0
    ratios = np.linspace(1.0, 0.4, 13) if clip == "mse" else [1.0]
    best, best_err = None, None
    for r in ratios:
        scale = absmax * (r / qmax)
        q = np.clip(np.rint(flat / scale), -qmax, qmax) * scale
        err = ((flat - q) ** 2).sum(axis=1, keepdims=True, dtype=np.float64)
        if best is None:
            best, best_err = q, err
        else:
            better = err < best_err
            best = np.where(better, q, best)
            best_err = np.where(better, err, best_err)
    out = np.moveaxis(best.reshape(shp), 0, axis).astype(np.float32)
    return out, float(best_err.sum()), float((flat.astype(np.float64) ** 2).sum())


def fake_quant_weights(src, dst, node_names, bits: int = 4, clip: str = "mse") -> dict:
    model = onnx.load(str(src))
    inits = {i.name: i for i in model.graph.initializer}
    names, done = set(node_names), set()
    n_params, err, sig = 0, 0.0, 0.0
    for node in model.graph.node:
        if node.name not in names:
            continue
        wt = weight_tensor_of(node, inits)
        if wt is None or wt[0] in done:
            continue
        t = inits[wt[0]]
        if t.data_type != onnx.TensorProto.FLOAT or len(t.dims) < 2:
            continue
        w = numpy_helper.to_array(t)
        q, e, s = _fake_quant(w, bits, wt[1] % w.ndim, clip)
        t.CopyFrom(numpy_helper.from_array(q, wt[0]))
        done.add(wt[0])
        n_params += w.size
        err += e
        sig += s
    save_onnx(model, dst)
    return {"tensors": len(done), "params_m": round(n_params / 1e6, 3),
            "weight_sqnr_db": round(float(10 * np.log10(sig / max(err, 1e-30))), 2)}


def effective_size_mb(model_path, quantized: set[str], w4: set[str] = frozenset()) -> dict:
    """이론적 가중치 크기(MB): 양자화 층은 8bit(또는 4bit), 나머지는 원래 dtype 그대로라고 가정."""
    m = onnx.load(str(model_path), load_external_data=False)
    inits = {i.name: i for i in m.graph.initializer}
    total = sum(int(np.prod(t.dims)) * _DTYPE_BYTES.get(t.data_type, 4) for t in m.graph.initializer)
    eff, seen = float(total), set()
    for node in m.graph.node:
        if node.name not in quantized:
            continue
        wt = weight_tensor_of(node, inits)
        if wt is None or wt[0] in seen:
            continue
        seen.add(wt[0])
        n = int(np.prod(inits[wt[0]].dims))
        eff += n * ((4 if node.name in w4 else 8) / 8.0) - n * 4
    return {"fp32_mb": round(total / 1e6, 2), "effective_mb": round(eff / 1e6, 2),
            "file_mb": round(onnx_total_size(model_path) / 1e6, 2)}
