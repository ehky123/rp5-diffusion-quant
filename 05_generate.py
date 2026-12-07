#!/usr/bin/env python3
"""05_generate.py - [RP5 / PC] generate images with ONNX Runtime (no torch needed)

Text to image:
    python 05_generate.py --model-dir models/sdxs --prompt "a corgi on the beach"
    python 05_generate.py --model-dir models/sdxs --unet unet/model.int8-mixed-xup2sc.onnx \
        --prompt "a red fox in a snowy forest" --style ghibli --threads 4 --low-mem --no-arena --out fox.png

Photo to image (the photo gives the outlines, the prompt gives the content and the style):
    python 05_generate.py --model-dir models/sdxs --photo photos/me.jpg \
        --prompt "a man sitting at a desk" --style ghibli --out me_ghibli.png

Messages are printed in English only (the Raspberry Pi console cannot show Korean).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rp5diff.pipeline import OnnxTxt2Img  # noqa: E402
from rp5diff.sysmon import peak_rss_mb  # noqa: E402

# Prompt templates. {p} is replaced by what the user typed (the same approach as the style templates of the SDXS demo)
STYLES = {
    "none": "{p}",
    "ghibli": "anime artwork {p} . studio ghibli style, anime style, key visual, vibrant, highly detailed",
    "anime": "anime artwork {p} . anime style, key visual, vibrant, studio anime, highly detailed",
    "manga": "manga style {p} . vibrant, high-energy, detailed, iconic, Japanese comic style",
    "watercolor": "watercolor painting {p} . soft washes, delicate brush strokes, paper texture, pastel colors",
    "oil": "oil painting {p} . thick brush strokes, rich colors, canvas texture, impressionist",
    "pixel": "pixel-art {p} . low-res, blocky, pixel art style, 8-bit graphics",
    "cartoon": "3d animation movie still {p} . pixar style, disney style, cute, colorful, soft lighting, highly detailed",
    "sketch": "pencil sketch {p} . black and white, hand drawn, detailed line art, on paper",
    "3d": "professional 3d model {p} . octane render, highly detailed, volumetric, dramatic lighting",
    "photo": "cinematic photo {p} . 35mm photograph, film, bokeh, professional, 4k, highly detailed",
    "cyberpunk": "neonpunk style {p} . cyberpunk, vaporwave, neon, vibrant, magenta highlights, dark purple shadows",
}


def apply_style(prompt: str, style: str) -> str:
    return STYLES[style].replace("{p}", prompt.strip())


def add_pipeline_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model-dir", required=True, help="output folder of 01_export_onnx.py")
    p.add_argument("--unet", help="UNet ONNX (default: meta.json), e.g. unet/model.int8-mixed-xup2sc.onnx")
    p.add_argument("--text-encoder", help="text encoder ONNX")
    p.add_argument("--vae-decoder", help="VAE decoder ONNX, or 'taesd_decoder'")
    p.add_argument("--controlnet", help="ControlNet ONNX for --photo (default: meta.json)")
    p.add_argument("--unet-ctrl", help="UNet with ControlNet inputs for --photo (default: meta.json)")
    p.add_argument("--threads", type=int, default=None, help="intra-op threads (4 on the RP5)")
    p.add_argument("--low-mem", action="store_true", help="load one model at a time (lower peak memory)")
    p.add_argument("--no-arena", action="store_true", help="disable the ORT CPU memory arena (lower RSS)")
    p.add_argument("--opt-level", default="all", choices=["disable", "basic", "extended", "all"])
    p.add_argument("--provider", default="CPUExecutionProvider")


def build_pipeline(args: argparse.Namespace, **extra) -> OnnxTxt2Img:
    return OnnxTxt2Img(
        args.model_dir, unet=args.unet, text_encoder=args.text_encoder, vae_decoder=args.vae_decoder,
        controlnet=getattr(args, "controlnet", None), unet_ctrl=getattr(args, "unet_ctrl", None),
        threads=args.threads, low_mem=args.low_mem, opt_level=args.opt_level, provider=args.provider,
        arena=not args.no_arena, **extra,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_pipeline_args(p)
    p.add_argument("--prompt", required=True)
    p.add_argument("--negative-prompt", default="")
    p.add_argument("--steps", type=int)
    p.add_argument("--guidance", type=float)
    p.add_argument("--sampler", choices=["lcm", "euler", "euler_a"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-images", type=int, default=1, help="make several images with seed, seed+1, ...")
    p.add_argument("--out", default="out.png")
    p.add_argument("--style", default="none", choices=sorted(STYLES), help="prompt template (see STYLES)")
    p.add_argument("--photo", help="input photo: its outlines guide the image (needs controlnet + unet_ctrl)")
    p.add_argument("--control-scale", type=float, help="how strongly the outlines are followed (default 0.8)")
    p.add_argument("--edge-density", type=float, default=0.03, help="max share of outline pixels (busy photos)")
    p.add_argument("--edge-thick", type=int, default=3, help="outline width in pixels")
    p.add_argument("--edge-blur", type=float, default=2.0, help="blur before outline detection (larger = fewer lines)")
    p.add_argument("--no-save-edges", action="store_true", help="do not save the outline image next to the result")
    args = p.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    prompt = apply_style(args.prompt, args.style)
    print(f"prompt: {prompt}")

    control = None
    if args.photo:
        import numpy as np
        from PIL import Image

        from rp5diff.imageprep import edge_map, load_square

        meta = json.loads((Path(args.model_dir) / "meta.json").read_text(encoding="utf-8"))
        if int(meta["height"]) != int(meta["width"]):
            raise SystemExit("--photo needs a square model (e.g. 512x512)")
        photo = load_square(args.photo, int(meta["height"]))
        control = edge_map(photo, blur=args.edge_blur, thick=args.edge_thick, density=args.edge_density)
        print(f"photo: {args.photo} -> {photo.size[0]}x{photo.size[1]}, outline pixels {100 * (control > 0).mean():.1f} %")
        if not args.no_save_edges:
            side = Image.new("RGB", (photo.size[0] * 2, photo.size[1]))
            side.paste(photo, (0, 0))
            side.paste(Image.fromarray(np.stack([control] * 3, axis=-1)), (photo.size[0], 0))
            edges_path = out.with_name(out.stem + ".input.png")
            side.save(edges_path)
            print(f"saved the photo and its outlines: {edges_path}")

    pipe = build_pipeline(args)
    for k in range(args.num_images):
        seed = args.seed + k
        res = pipe(prompt, args.negative_prompt, steps=args.steps, guidance_scale=args.guidance, seed=seed,
                   sampler=args.sampler, control=control, control_scale=args.control_scale,
                   callback=lambda i, n, dt: print(f"  step {i + 1}/{n}: {dt:.2f}s", flush=True))
        path = out if args.num_images == 1 else out.with_name(f"{out.stem}_{seed}{out.suffix}")
        res.pil().save(path)
        t = res.timings
        cn = f" (controlnet {t['controlnet_total']:.2f}s)" if control is not None else ""
        print(f"[seed {seed}] text {t['text_encode']:.2f}s | unet {t['unet_total']:.2f}s{cn} "
              f"({len(t['unet_steps'])} step) | vae {t['vae_decode']:.2f}s | total {t['total_wo_load']:.2f}s "
              f"(+model load {sum(t['load'].values()):.2f}s) | peak RSS {peak_rss_mb():.0f} MB -> {path}")
    used = ("unet_ctrl", "controlnet", "vae_decoder") if control is not None else ("unet", "vae_decoder")
    print(json.dumps({k: str(pipe.paths[k]) for k in used}, ensure_ascii=False))


if __name__ == "__main__":
    main()
