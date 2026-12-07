#!/usr/bin/env python3
"""02_collect_calib.py — [PC] FP32 ONNX 파이프라인을 실제로 돌려 calibration 입력을 수집

정적 양자화(PTQ)는 "실제 추론에서 각 층에 들어오는 값의 범위"가 필요하다. Diffusion UNet 은
timestep 마다 활성값 분포가 달라지므로, 실제 사용할 sampler/step 수 그대로 돌리면서
모든 step 의 UNet 입력을 저장한다. (텍스트 인코더·VAE 디코더 입력도 함께 저장)

    python 02_collect_calib.py --model-dir models/tiny-sd-lcm --prompts prompts/calib.txt

출력: <model-dir>/calib/{unet,text_encoder,vae_decoder}/NNNNN.npz
주의: 반드시 평가용(prompts/eval.txt)과 다른 프롬프트를 쓸 것.

ControlNet 용 (--control): 프롬프트마다 FP32 로 그림을 한 장 만들고, 그 그림의 윤곽선을 조건 이미지로 써서
controlnet 과 unet_ctrl 의 입력을 저장한다. 프롬프트 틀(style)과 conditioning scale 을 번갈아 쓴다.

    python 02_collect_calib.py --model-dir models/sdxs --control
    출력: <model-dir>/calib_ctrl/{controlnet,unet_ctrl}/NNNNN.npz
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rp5diff.pipeline import tokenize  # noqa: E402

_spec = importlib.util.spec_from_file_location("gen", Path(__file__).resolve().parent / "05_generate.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)


def read_prompts(path: str) -> list[str]:
    lines = [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines()]
    return [ln for ln in lines if ln and not ln.startswith("#")]


def collect_control(args) -> None:
    from PIL import Image

    from rp5diff.imageprep import edge_map

    prompts = read_prompts(args.prompts)
    if args.num_prompts:
        prompts = prompts[: args.num_prompts]
    out = Path(args.out or Path(args.model_dir) / "calib_ctrl")
    dirs = {k: out / k for k in ("controlnet", "unet_ctrl")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*.npz"):
            f.unlink()
    pipe = gen.build_pipeline(args)
    counter = {"controlnet": 0, "unet_ctrl": 0}

    def saver(key):
        def hook(feed: dict) -> None:
            np.savez(dirs[key] / f"{counter[key]:05d}.npz", **feed)
            counter[key] += 1
        return hook

    t0 = time.time()
    for i, prompt in enumerate(prompts):
        pipe.on_unet_input = pipe.on_controlnet_input = None
        base = pipe(prompt, steps=args.steps, guidance_scale=args.guidance, sampler=args.sampler, seed=args.seed + i)
        edges = edge_map(Image.fromarray(base.image))
        style = args.control_styles[i % len(args.control_styles)]
        scale = args.control_scales[i % len(args.control_scales)]
        pipe.on_unet_input, pipe.on_controlnet_input = saver("unet_ctrl"), saver("controlnet")
        pipe(gen.apply_style(prompt, style), steps=args.steps, guidance_scale=args.guidance, sampler=args.sampler,
             seed=args.seed + 5000 + i, control=edges, control_scale=scale, decode=False)
        print(f"[{i + 1}/{len(prompts)}] 윤곽선 {100 * (edges > 0).mean():.1f} %  style={style} scale={scale}  "
              f"({time.time() - t0:.0f}s)  {prompt[:50]}", flush=True)
    print(f"완료: controlnet 입력 {counter['controlnet']} 개, unet_ctrl 입력 {counter['unet_ctrl']} 개 → {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    gen.add_pipeline_args(p)
    p.add_argument("--prompts", default=str(Path(__file__).resolve().parent / "prompts" / "calib.txt"))
    p.add_argument("--num-prompts", type=int, default=0, help="앞에서부터 N 개만 사용 (0=전부)")
    p.add_argument("--steps", type=int)
    p.add_argument("--guidance", type=float)
    p.add_argument("--sampler", choices=["lcm", "euler", "euler_a"])
    p.add_argument("--seed", type=int, default=1000, help="프롬프트 i 는 seed+i 사용")
    p.add_argument("--out", help="기본: <model-dir>/calib (--control 이면 <model-dir>/calib_ctrl)")
    p.add_argument("--control", action="store_true", help="ControlNet 경로(controlnet, unet_ctrl)의 입력을 수집")
    p.add_argument("--control-scales", type=float, nargs="+", default=[0.6, 0.8, 1.0])
    p.add_argument("--control-styles", nargs="+", default=["none", "ghibli", "anime", "watercolor"])
    args = p.parse_args()
    if args.control:
        collect_control(args)
        return

    prompts = read_prompts(args.prompts)
    if args.num_prompts:
        prompts = prompts[: args.num_prompts]
    out = Path(args.out or Path(args.model_dir) / "calib")
    dirs = {k: out / k for k in ("unet", "text_encoder", "vae_decoder")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*.npz"):
            f.unlink()

    pipe = gen.build_pipeline(args)
    counter = {"unet": 0}

    def hook(feed: dict) -> None:
        np.savez(dirs["unet"] / f"{counter['unet']:05d}.npz", **feed)
        counter["unet"] += 1

    pipe.on_unet_input = hook
    te_in = pipe.session("text_encoder").get_inputs()[0]
    vae_in = pipe.session("vae_decoder").get_inputs()[0]
    t0 = time.time()
    for i, prompt in enumerate(prompts):
        res = pipe(prompt, steps=args.steps, guidance_scale=args.guidance, sampler=args.sampler,
                   seed=args.seed + i, decode=False)
        ids = tokenize(pipe.tokenizer, prompt)
        np.savez(dirs["text_encoder"] / f"{i:05d}.npz", **{te_in.name: ids})
        lat = res.latents
        th, tw = vae_in.shape[2], vae_in.shape[3]
        if isinstance(th, int) and isinstance(tw, int) and (th < lat.shape[2] or tw < lat.shape[3]):
            lat = lat[:, :, :th, :tw]  # 타일 디코더용: 좌상단 타일 하나만 저장
        np.savez(dirs["vae_decoder"] / f"{i:05d}.npz", **{vae_in.name: lat.astype(np.float32)})
        print(f"[{i + 1}/{len(prompts)}] unet 샘플 누적 {counter['unet']}  ({time.time() - t0:.0f}s)  {prompt[:60]}",
              flush=True)
    cfg = res.timings["config"]
    print(f"완료: UNet 입력 {counter['unet']} 개, 프롬프트 {len(prompts)} 개 → {out}")
    print(f"설정: sampler={cfg['sampler']} steps={cfg['steps']} guidance={cfg['guidance_scale']}")


if __name__ == "__main__":
    main()
