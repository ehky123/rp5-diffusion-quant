#!/usr/bin/env python3
"""08_make_video.py — [RP5 / PC] makes a short video (GIF) by latent interpolation  (stretch goal)

A real text-to-video model (AnimateLCM etc.) multiplies the UNet work by the number of frames and is very slow on the RP5.
So this first tries "video from an image model alone": spherical interpolation (slerp) between two noises (seeds),
optionally with linear interpolation between the embeddings of two prompts, and one image generated per frame.
The noise injected at each step is the same in every frame, to reduce flicker.

    python 08_make_video.py --model-dir models/sdxs --vae-decoder taesd_decoder \
        --prompt "a red fox in a snowy forest" --prompt2 "a white wolf in a snowy forest" \
        --frames 16 --fps 8 --out fox.gif
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

_spec = importlib.util.spec_from_file_location("gen", Path(__file__).resolve().parent / "05_generate.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)


def slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    af, bf = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    cos = float(np.clip(af @ bf / (np.linalg.norm(af) * np.linalg.norm(bf)), -1.0, 1.0))
    om = np.arccos(cos)
    if om < 1e-4:
        return ((1 - t) * a + t * b).astype(np.float32)
    return ((np.sin((1 - t) * om) * a + np.sin(t * om) * b) / np.sin(om)).astype(np.float32)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    gen.add_pipeline_args(p)
    p.add_argument("--prompt", required=True)
    p.add_argument("--prompt2", help="prompt of the last frame (if not given, only the noise is interpolated)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seed2", type=int, help="seed of the last frame (default: seed+1)")
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--fps", type=int, default=8)
    p.add_argument("--steps", type=int)
    p.add_argument("--guidance", type=float)
    p.add_argument("--sampler", choices=["lcm", "euler", "euler_a"])
    p.add_argument("--loop", action="store_true", help="append the frames in reverse so that the GIF plays back and forth")
    p.add_argument("--out", default="out.gif")
    args = p.parse_args()

    pipe = gen.build_pipeline(args)
    shape = pipe.latent_shape()
    seed2 = args.seed + 1 if args.seed2 is None else args.seed2
    z0 = np.random.default_rng([args.seed, 0]).standard_normal(shape, dtype=np.float32)
    z1 = np.random.default_rng([seed2, 0]).standard_normal(shape, dtype=np.float32)
    e0 = pipe.encode_prompt(args.prompt)
    e1 = pipe.encode_prompt(args.prompt2) if args.prompt2 else e0

    frames, t0 = [], time.time()
    for k in range(args.frames):
        a = k / max(args.frames - 1, 1)
        res = pipe(args.prompt, steps=args.steps, guidance_scale=args.guidance, sampler=args.sampler,
                   seed=args.seed, latents=slerp(z0, z1, a), prompt_embeds=((1 - a) * e0 + a * e1).astype(np.float32))
        frames.append(res.pil())
        print(f"  frame {k + 1}/{args.frames}: {res.timings['total_wo_load']:.2f}s", flush=True)
    if args.loop:
        frames += frames[-2:0:-1]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 / args.fps), loop=0)
    print(f"done: {len(frames)} frames, {time.time() - t0:.1f}s -> {out}")


if __name__ == "__main__":
    main()
