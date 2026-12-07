#!/usr/bin/env python3
"""11_export_controlnet.py — [PC] exports the ControlNet, and a UNet that takes the ControlNet residuals as inputs, to ONNX.

Used for photo → outlines (sketch) → picture in the style of the prompt (05_generate.py --photo).
A 1-step model (SDXS) cannot denoise from an intermediate timestep, so plain img2img does not work;
the structure is passed in through the ControlNet instead.

    python 11_export_controlnet.py --model-dir models/sdxs --controlnet IDKiro/sdxs-512-dreamshaper-sketch

Output
    <model-dir>/controlnet/model.onnx
        sample[1,4,h,w], timestep[1] int64, encoder_hidden_states[1,77,D], control[1,3,8h,8w] (in [0, 1], white lines on black)
        → down_res_0 .. down_res_{N-1}, mid_res   (not multiplied by the conditioning scale; the pipeline does that)
    <model-dir>/unet_ctrl/model.onnx
        sample, timestep, encoder_hidden_states, down_res_0 .. down_res_{N-1}, mid_res → out_sample
        (same weights and node names as unet/model.onnx; only the residual inputs are added)
    controlnet and unet_ctrl are added to the components in meta.json.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

_spec = importlib.util.spec_from_file_location("exp", Path(__file__).resolve().parent / "01_export_onnx.py")
exp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp)


def export_multi(name, module, args, input_names, output_names, dst: Path, exporter: str, opset: int) -> dict:
    """Multi-output version of export_component: export → normalize node names → save → check all outputs with ORT."""
    import onnx
    import onnxruntime as ort
    import torch

    from rp5diff.graph_utils import normalize_node_names, onnx_total_size, save_onnx

    module.eval()
    t0 = time.time()
    with torch.no_grad():
        ref = module(*args)
    ref = [r.numpy() for r in (ref if isinstance(ref, (tuple, list)) else (ref,))]
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(dst.parent)) as td:
        raw = Path(td) / "raw.onnx"
        exp.torch_export(module, args, input_names, output_names, raw, exporter, opset)
        model = onnx.load(str(raw))
        scoped = normalize_node_names(model, wrapper_attr="m")
        external = save_onnx(model, dst)
        n_nodes = len(model.graph.node)
        del model
    sess = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
    got_in = [i.name for i in sess.get_inputs()]
    got_out = [o.name for o in sess.get_outputs()]
    if got_in != list(input_names) or got_out != list(output_names):
        raise SystemExit(f"{name}: unexpected input/output names. inputs {got_in}, outputs {got_out}")
    out = sess.run(None, {n: a.numpy() for n, a in zip(input_names, args)})
    del sess
    diff = max(float(np.abs(o - r).max()) for o, r in zip(out, ref))
    info = {
        "file": str(dst), "exporter": exporter, "nodes": n_nodes, "scoped_nodes": scoped,
        "size_mb": round(onnx_total_size(dst) / 1e6, 1), "external_data": external,
        "params_m": round(sum(p.numel() for p in module.parameters()) / 1e6, 2),
        "export_sec": round(time.time() - t0, 1), "verify_max_abs_diff": diff,
        "verify_ref_abs_max": max(float(np.abs(r).max()) for r in ref),
        "inputs": list(input_names), "outputs": list(output_names),
    }
    print(f"  {name:<12} {info['size_mb']:>8.1f} MB  params={info['params_m']:>7.2f}M  nodes={n_nodes:>5}  "
          f"exporter={exporter}  max|ORT-torch|={diff:.2e} (reference max {info['verify_ref_abs_max']:.2f})")
    return info


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", required=True, help="output directory of 01_export_onnx.py (must contain meta.json)")
    p.add_argument("--controlnet", default="IDKiro/sdxs-512-dreamshaper-sketch")
    p.add_argument("--default-scale", type=float, default=0.8, help="default conditioning scale written to meta.json")
    p.add_argument("--exporter", default="auto", choices=["auto", "dynamo", "legacy"])
    p.add_argument("--opset", type=int, default=0)
    args = p.parse_args()

    import torch
    from diffusers import ControlNetModel, UNet2DConditionModel

    model_dir = Path(args.model_dir)
    meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
    repo = meta["source"]["repo"]
    torch.manual_seed(0)
    exporter = exp.pick_exporter(args.exporter)
    print(f"[1/3] loading: UNet {repo}, ControlNet {args.controlnet}")
    unet = UNet2DConditionModel.from_pretrained(repo, subfolder="unet", torch_dtype=torch.float32).eval()
    cn = ControlNetModel.from_pretrained(args.controlnet, torch_dtype=torch.float32).eval()

    class ControlNetWrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, sample, timestep, encoder_hidden_states, control):
            down, mid = self.m(sample, timestep, encoder_hidden_states, controlnet_cond=control,
                               conditioning_scale=1.0, return_dict=False)
            return (*down, mid)

    class UNetCtrlWrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, sample, timestep, encoder_hidden_states, *res):
            return self.m(sample, timestep, encoder_hidden_states, down_block_additional_residuals=tuple(res[:-1]),
                          mid_block_additional_residual=res[-1], return_dict=False)[0]

    f = int(meta["vae_scale_factor"])
    h, w = int(meta["height"]) // f, int(meta["width"]) // f
    sample = torch.randn(1, int(meta["latent_channels"]), h, w)
    t = torch.tensor([999], dtype=torch.int64)
    ehs = torch.randn(1, int(meta["text"]["max_length"]), int(meta["text"]["hidden_size"]))
    control = torch.rand(1, 3, h * f, w * f)
    cnw = ControlNetWrapper(cn)
    with torch.no_grad():
        res = cnw(sample, t, ehs, control)
    res_names = [f"down_res_{i}" for i in range(len(res) - 1)] + ["mid_res"]
    print("      residuals:", ", ".join(f"{n}{list(r.shape)}" for n, r in zip(res_names, res)))

    print(f"[2/3] ONNX export (exporter={exporter})")
    report = {}
    report["controlnet"] = export_multi(
        "controlnet", cnw, (sample, t, ehs, control), ["sample", "timestep", "encoder_hidden_states", "control"],
        res_names, model_dir / "controlnet" / "model.onnx", exporter, args.opset)
    report["unet_ctrl"] = export_multi(
        "unet_ctrl", UNetCtrlWrapper(unet), (sample, t, ehs, *res),
        ["sample", "timestep", "encoder_hidden_states", *res_names], ["out_sample"],
        model_dir / "unet_ctrl" / "model.onnx", exporter, args.opset)

    meta["components"]["controlnet"] = "controlnet/model.onnx"
    meta["components"]["unet_ctrl"] = "unet_ctrl/model.onnx"
    meta["controlnet"] = {"repo": args.controlnet, "default_scale": args.default_scale, "residuals": res_names,
                          "control": "RGB 0~1, white lines on black (rp5diff.imageprep.edge_map)"}
    meta.setdefault("export", {}).setdefault("report", {}).update(report)
    (model_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[3/3] done -> {model_dir / 'controlnet'}, {model_dir / 'unet_ctrl'} (meta.json updated)")


if __name__ == "__main__":
    main()
