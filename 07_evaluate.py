#!/usr/bin/env python3
"""07_evaluate.py — [PC] quality before vs after quantization (generated with the same prompts and seeds)

    python 07_evaluate.py --model-dir models/tiny-sd-lcm --prompts prompts/eval.txt --seeds 2 \
        --variants fp32=unet/model.onnx int8-mixed=unet/model.int8-mixed.onnx int8-full=unet/model.int8-full.onnx \
                   int8-taesd=unet/model.int8-mixed.onnx@taesd_decoder \
        --clip --out eval/tiny-sd-lcm

  variant format: name=UNet_path[@VAE_decoder_path][#text_encoder_path]   (the first one is the reference)
    e.g. te-int8=unet/model.onnx#text_encoder/model.dyn-int8.onnx
  Metrics
    PSNR      : pixel difference from the reference variant's image (same seed → same noise, so a 1:1 comparison holds)
    --clip    : CLIP score (prompt-image agreement). Needs transformers + torch; the model is downloaded automatically
    --fid     : FID (against the reference variant's images or --real-dir). Needs torchmetrics[image].
                With fewer than a few hundred images the value is unstable; use it for reference only.
  It also saves grid.png with the variants side by side (a figure for the report).

  Note: the PSNR/grid path and --clip have been run; --fid follows the standard API but has not been run yet.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rp5diff.pipeline import OnnxTxt2Img  # noqa: E402


def read_prompts(path: str) -> list[str]:
    lines = [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines()]
    return [ln for ln in lines if ln and not ln.startswith("#")]


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse == 0 else float(10 * np.log10(255.0**2 / mse))


def clip_scores(paths: list[Path], prompts: list[str], model_id: str, batch: int = 16) -> list[float]:
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    model = CLIPModel.from_pretrained(model_id).eval()
    proc = CLIPProcessor.from_pretrained(model_id)
    scores: list[float] = []
    for i in range(0, len(paths), batch):
        imgs = [Image.open(p).convert("RGB") for p in paths[i : i + batch]]
        inputs = proc(text=prompts[i : i + batch], images=imgs, return_tensors="pt", padding=True,
                      truncation=True, max_length=77)
        with torch.no_grad():
            out = model(**inputs)
        ie = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
        te = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
        scores += (100.0 * (ie * te).sum(-1)).clamp(min=0).tolist()
    return scores


def fid_score(paths_ref: list[Path], paths_test: list[Path], batch: int = 32) -> float:
    import torch
    from PIL import Image
    from torchmetrics.image.fid import FrechetInceptionDistance

    fid = FrechetInceptionDistance(feature=2048)

    def feed(paths, real):
        for i in range(0, len(paths), batch):
            arr = np.stack([np.asarray(Image.open(p).convert("RGB").resize((299, 299))) for p in paths[i : i + batch]])
            fid.update(torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous(), real=real)

    feed(paths_ref, True)
    feed(paths_test, False)
    return float(fid.compute())


def make_grid(out_dir: Path, names: list[str], rows: int, thumb: int = 256) -> Path:
    from PIL import Image, ImageDraw

    keys = sorted(p.name for p in (out_dir / names[0]).glob("*_0.png"))[:rows]
    pad, head = 4, 18
    grid = Image.new("RGB", (len(names) * (thumb + pad) + pad, len(keys) * (thumb + pad) + pad + head), "white")
    draw = ImageDraw.Draw(grid)
    for c, name in enumerate(names):
        draw.text((pad + c * (thumb + pad) + 2, 3), name[:36], fill="black")
        for r, key in enumerate(keys):
            f = out_dir / name / key
            if f.exists():
                grid.paste(Image.open(f).convert("RGB").resize((thumb, thumb)),
                           (pad + c * (thumb + pad), head + pad + r * (thumb + pad)))
    dst = out_dir / "grid.png"
    grid.save(dst)
    return dst


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--variants", nargs="+", required=True,
                   help="name=UNet_path[@VAE_path][#text_encoder_path] ... (the first one is the reference)")
    p.add_argument("--prompts", default=str(Path(__file__).resolve().parent / "prompts" / "eval.txt"))
    p.add_argument("--num-prompts", type=int, default=0)
    p.add_argument("--seeds", type=int, default=1, help="number of seeds per prompt")
    p.add_argument("--steps", type=int)
    p.add_argument("--guidance", type=float)
    p.add_argument("--sampler", choices=["lcm", "euler", "euler_a"])
    p.add_argument("--text-encoder", help="text encoder to use when a variant does not give one after #")
    p.add_argument("--vae-decoder", help="decoder to use when a variant does not give one after @")
    p.add_argument("--threads", type=int)
    p.add_argument("--out", default="eval")
    p.add_argument("--clip", action="store_true")
    p.add_argument("--clip-model", default="openai/clip-vit-base-patch16")
    p.add_argument("--fid", action="store_true")
    p.add_argument("--real-dir", help="folder of real images for the FID reference (default: the images of the reference variant)")
    p.add_argument("--grid-rows", type=int, default=6)
    args = p.parse_args()

    from PIL import Image

    prompts = read_prompts(args.prompts)
    if args.num_prompts:
        prompts = prompts[: args.num_prompts]
    out_dir = Path(args.out)
    variants = []
    for spec in args.variants:
        name, _, rest = spec.partition("=")
        rest, _, te = rest.partition("#")
        unet, _, vae = rest.partition("@")
        if not name or not unet:
            raise SystemExit(f"bad variant format: {spec}  (name=UNet_path[@VAE_path][#text_encoder_path])")
        variants.append((name, unet, vae or args.vae_decoder, te or args.text_encoder))
    names = [v[0] for v in variants]
    jobs = [(i, s) for i in range(len(prompts)) for s in range(args.seeds)]

    # 1) generation (existing images are skipped → an interrupted run can be resumed)
    for name, unet, vae, te in variants:
        d = out_dir / name
        d.mkdir(parents=True, exist_ok=True)
        todo = [(i, s) for i, s in jobs if not (d / f"{i:04d}_{s}.png").exists()]
        if not todo:
            print(f"[{name}] all {len(jobs)} images already exist")
            continue
        pipe = OnnxTxt2Img(args.model_dir, unet=unet, vae_decoder=vae, text_encoder=te, threads=args.threads)
        for k, (i, s) in enumerate(todo):
            res = pipe(prompts[i], steps=args.steps, guidance_scale=args.guidance, sampler=args.sampler, seed=s)
            res.pil().save(d / f"{i:04d}_{s}.png")
            if (k + 1) % 10 == 0 or k + 1 == len(todo):
                print(f"[{name}] {k + 1}/{len(todo)}  (last image {res.timings['total_wo_load']:.1f}s)", flush=True)
        pipe.release()

    # 2) metrics
    paths = {n: [out_dir / n / f"{i:04d}_{s}.png" for i, s in jobs] for n in names}
    job_prompts = [prompts[i] for i, _ in jobs]
    ref = names[0]
    ref_imgs = [np.asarray(Image.open(f).convert("RGB")) for f in paths[ref]]
    metrics: dict[str, dict] = {}
    for n in names:
        m: dict = {"images": len(jobs)}
        if n != ref:
            vals = [psnr(a, np.asarray(Image.open(f).convert("RGB"))) for a, f in zip(ref_imgs, paths[n])]
            m["psnr_vs_ref_mean"] = float(np.mean(vals))
            m["psnr_vs_ref_min"] = float(np.min(vals))
        if args.clip:
            sc = clip_scores(paths[n], job_prompts, args.clip_model)
            m["clip_score"] = float(np.mean(sc))
        if args.fid:
            base = sorted(Path(args.real_dir).glob("*")) if args.real_dir else paths[ref]
            if args.real_dir or n != ref:
                m["fid"] = fid_score(base, paths[n])
        metrics[n] = m
    grid = make_grid(out_dir, names, args.grid_rows)
    (out_dir / "metrics.json").write_text(json.dumps(
        {"reference": ref, "prompts": len(prompts), "seeds": args.seeds, "variants": {v[0]: {"unet": v[1], "vae_decoder": v[2], "text_encoder": v[3]} for v in variants},
         "metrics": metrics},
        indent=2, ensure_ascii=False), encoding="utf-8")

    cols = ["psnr_vs_ref_mean", "psnr_vs_ref_min"] + (["clip_score"] if args.clip else []) + (["fid"] if args.fid else [])
    print(f"\nreference: {ref}  ({len(jobs)} images)")
    print(f"{'variant':<28}" + "".join(f"{c:>18}" for c in cols))
    for n in names:
        print(f"{n:<28}" + "".join(f"{metrics[n][c]:>18.3f}" if c in metrics[n] else f"{'-':>18}" for c in cols))
    if args.fid and len(jobs) < 500:
        print("[note] FID is strongly biased with few samples (< a few hundred images). Use it only to compare rankings.")
    print(f"saved: {out_dir / 'metrics.json'}, {grid}")


if __name__ == "__main__":
    main()
