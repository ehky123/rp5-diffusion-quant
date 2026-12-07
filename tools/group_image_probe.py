#!/usr/bin/env python3
"""tools/group_image_probe.py — [PC] shows what happens to the "image" when only one node group is quantized to INT8.

04_sensitivity.py measures only the SQNR of the UNet output. With a 1-step model (sdxs), a similar SQNR can mean either
a clean picture or one covered in noise, so this tool makes real images for each group and compares them.

    python tools/group_image_probe.py --model-dir models/sdxs --out eval/sdxs_probe \
        --groups res_all='resnets' res_conv1='resnets.*\\.conv1/' res_conv2='resnets.*\\.conv2/'

  --groups name=regex ... : only the Conv/MatMul/Gemm nodes whose names (<module path>/<OpType>) match the regex go to INT8.
Output: <out>/<name>/NNNN_S.png, <out>/metrics.json (in a format that tools/compare_sheet.py can make sheets from)
Metrics: eps SQNR (UNet output), x0 SQNR (final latent of the 1-step Euler), PSNR against the FP32 image,
         hf_ratio = high-frequency energy of the image (mean |Laplacian|) divided by that of the FP32 image. Above 1 means more noise.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def read_prompts(path: str) -> list[str]:
    lines = [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines()]
    return [ln for ln in lines if ln and not ln.startswith("#")]


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse == 0 else float(10 * np.log10(255.0**2 / mse))


def hf_energy(img: np.ndarray) -> float:
    g = img.astype(np.float64).mean(axis=2)
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float(np.abs(lap).mean())


def sqnr(ref: list[np.ndarray], out: list[np.ndarray]) -> float:
    a = np.concatenate([r.ravel() for r in ref]).astype(np.float64)
    b = np.concatenate([o.ravel() for o in out]).astype(np.float64)
    return float(10 * np.log10((a**2).sum() / max(((a - b) ** 2).sum(), 1e-30)))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--groups", nargs="+", required=True, help="name=regex ...")
    p.add_argument("--prompts", default=str(Path(__file__).resolve().parent.parent / "prompts" / "eval.txt"))
    p.add_argument("--num-prompts", type=int, default=4)
    p.add_argument("--calib-samples", type=int, default=64)
    p.add_argument("--eval-samples", type=int, default=8)
    p.add_argument("--act-type", default="qint8", choices=["qint8", "quint8"])
    p.add_argument("--out", required=True)
    args = p.parse_args()

    import onnx
    from PIL import Image

    from rp5diff.graph_utils import estimate_macs, quantizable_nodes
    from rp5diff.pipeline import OnnxTxt2Img
    from rp5diff.quant_utils import calib_files, preprocess, run_on_files, split_calib, static_quantize
    from rp5diff.schedulers import make_sampler

    model_dir, out_dir = Path(args.model_dir), Path(args.out)
    meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
    src = model_dir / meta["components"]["unet"]
    pre = preprocess(src)
    names = [n.name for n, _, _ in quantizable_nodes(onnx.load(str(pre), load_external_data=False))]
    macs = estimate_macs(pre)
    total = sum(macs.values()) or 1.0
    prompts = read_prompts(args.prompts)[: args.num_prompts]
    calib, ev = split_calib(calib_files(model_dir / "calib", "unet"), args.calib_samples, args.eval_samples)

    d = meta["defaults"]
    one_step_euler = d["sampler"] == "euler" and int(d["steps"]) == 1
    sigma = 0.0
    if one_step_euler:
        smp = make_sampler("euler", meta["scheduler"])
        smp.set_timesteps(1)
        sigma = float(smp.init_noise_sigma)
    ref = run_on_files(pre, ev)
    x = [np.load(f)["sample"] * np.sqrt(sigma**2 + 1) for f in ev]
    x0_ref = [a - sigma * e for a, e in zip(x, ref)]

    def generate(name: str, unet: str | None) -> list[np.ndarray]:
        dst = out_dir / name
        dst.mkdir(parents=True, exist_ok=True)
        pipe = OnnxTxt2Img(model_dir, unet=unet)
        imgs = []
        for i, prompt in enumerate(prompts):
            res = pipe(prompt, seed=0)
            res.pil().save(dst / f"{i:04d}_0.png")
            imgs.append(res.image)
        pipe.release()
        return imgs

    fp = generate("fp32", None)
    hf_fp = [hf_energy(im) for im in fp]
    metrics: dict[str, dict] = {"fp32": {"images": len(prompts)}}
    variants: dict[str, dict] = {"fp32": {"unet": str(src), "nodes": 0}}
    tmp = src.with_name("model._probe_tmp.onnx")
    print(f"{'group':<18}{'nodes':>5}{'MACs%':>9}{'eps SQNR':>10}{'x0 SQNR':>9}{'PSNR':>8}{'hf_ratio':>10}")
    for spec in args.groups:
        name, _, rx = spec.partition("=")
        pat = re.compile(rx)
        nodes = [n for n in names if pat.search(n)]
        if not nodes:
            print(f"{name:<18} (no matching nodes: {rx})")
            continue
        static_quantize(pre, tmp, calib, only=nodes, act_type=args.act_type)
        out = run_on_files(tmp, ev)
        imgs = generate(name, str(tmp))
        for f in (tmp, tmp.with_name(tmp.name + ".data")):
            if f.exists():
                f.unlink()
        m = {
            "images": len(prompts), "n_nodes": len(nodes),
            "macs_share": round(sum(macs.get(n, 0.0) for n in nodes) / total, 4),
            "eps_sqnr_db": sqnr(ref, out),
            "psnr_vs_ref_mean": float(np.mean([psnr(a, b) for a, b in zip(fp, imgs)])),
            "psnr_vs_ref_min": float(np.min([psnr(a, b) for a, b in zip(fp, imgs)])),
            "hf_ratio": float(np.mean([hf_energy(b) / h for b, h in zip(imgs, hf_fp)])),
        }
        if one_step_euler:
            m["x0_sqnr_db"] = sqnr(x0_ref, [a - sigma * e for a, e in zip(x, out)])
        metrics[name] = m
        variants[name] = {"regex": rx, "nodes": len(nodes)}
        print(f"{name:<18}{len(nodes):>5}{100 * m['macs_share']:>9.1f}{m['eps_sqnr_db']:>10.2f}"
              f"{m.get('x0_sqnr_db', float('nan')):>9.2f}{m['psnr_vs_ref_mean']:>8.1f}{m['hf_ratio']:>10.2f}", flush=True)
    (out_dir / "metrics.json").write_text(json.dumps(
        {"reference": "fp32", "prompts": len(prompts), "seeds": 1, "variants": variants, "metrics": metrics,
         "calib_samples": len(calib), "eval_samples": len(ev), "act_type": args.act_type},
        indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved: {out_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
