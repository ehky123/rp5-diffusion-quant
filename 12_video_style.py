#!/usr/bin/env python3
"""12_video_style.py - [RP5 / PC] convert a short video into a style, frame by frame (no torch needed).

Each frame goes through the photo-to-image path (outlines -> ControlNet + UNet), then the frames are put back
together as animated GIFs. Not real time: each frame takes as long as one photo.

    python 12_video_style.py --model-dir models/sdxs --input photos/video_1202_150000 \
        --prompt "a man walking in a hallway" --style anime --out out/video_1202_150000

--input is a folder of frames (frame_000.jpg ..., made by the phone page of bundle/pi_upload.py) or a video file
(needs ffmpeg). To keep frames consistent, every frame uses the same seed (same starting noise) and the same
prompt, and the prompt is encoded only once. Models are loaded once and kept (use --low-mem on a tight Pi).

Outputs in --out: frame_000.png ... (styled), styled.gif, side_by_side.gif (input | outlines | styled), run.json
(timings, peak memory, temperatures). Messages are in English only.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rp5diff.imageprep import edge_map, load_square  # noqa: E402
from rp5diff.sysmon import cpu_temp_c, peak_rss_mb, system_info  # noqa: E402

_spec = importlib.util.spec_from_file_location("gen", Path(__file__).resolve().parent / "05_generate.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)

FRAME_EXT = {".jpg", ".jpeg", ".png"}


def frames_from_video(video: Path, fps: float, max_seconds: float, work: Path) -> list[Path]:
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found. Install it (sudo apt install ffmpeg), or send the video from the phone page "
                         "of bundle/pi_upload.py, which sends frames instead of the file.")
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-i", str(video), "-t", str(max_seconds),
           "-vf", f"fps={fps},scale=640:640:force_original_aspect_ratio=decrease", str(work / "frame_%03d.jpg")]
    print("extracting frames:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    return sorted(work.glob("frame_*.jpg"))


def save_gif(frames: list[Image.Image], path: Path, fps: float) -> None:
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(round(1000 / fps)), loop=0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    gen.add_pipeline_args(p)
    p.add_argument("--input", required=True, help="folder of frames, or a video file (needs ffmpeg)")
    p.add_argument("--prompt", required=True, help="what is in the video, in English")
    p.add_argument("--style", default="anime", choices=sorted(gen.STYLES))
    p.add_argument("--seed", type=int, default=0, help="same seed for every frame (keeps frames consistent)")
    p.add_argument("--control-scale", type=float, help="how strongly the outlines are followed (default 0.8)")
    p.add_argument("--edge-density", type=float, default=0.03)
    p.add_argument("--edge-thick", type=int, default=3)
    p.add_argument("--edge-blur", type=float, default=2.0)
    p.add_argument("--fps", type=float, default=4.0, help="frames per second of the output (and of extraction from a file)")
    p.add_argument("--max-seconds", type=float, default=3.0, help="only for a video file: use the first N seconds")
    p.add_argument("--max-frames", type=int, default=24)
    p.add_argument("--gif-size", type=int, default=384, help="side of each picture in the GIFs")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    src = Path(args.input)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((Path(args.model_dir) / "meta.json").read_text(encoding="utf-8"))
    size = int(meta["height"])

    tmp = None
    if src.is_dir():
        files = sorted(f for f in src.iterdir() if f.suffix.lower() in FRAME_EXT)
    elif src.is_file():
        tmp = tempfile.TemporaryDirectory(dir=str(out))
        files = frames_from_video(src, args.fps, args.max_seconds, Path(tmp.name))
    else:
        raise SystemExit(f"no such folder or file: {src}")
    if not files:
        raise SystemExit(f"no frames found in {src}")
    if len(files) > args.max_frames:
        print(f"using the first {args.max_frames} of {len(files)} frames (--max-frames)")
        files = files[: args.max_frames]

    prompt = gen.apply_style(args.prompt, args.style)
    print(f"prompt: {prompt}")
    print(f"frames: {len(files)} from {src}, output {args.fps:g} per second")

    pipe = gen.build_pipeline(args)
    t0 = time.perf_counter()
    emb = pipe.encode_prompt(prompt)
    pipe.release("text_encoder")
    t_text = time.perf_counter() - t0

    styled, sides, per_frame = [], [], []
    temps = [cpu_temp_c()]
    g = args.gif_size
    for k, f in enumerate(files):
        img = load_square(f, size)
        edges = edge_map(img, blur=args.edge_blur, thick=args.edge_thick, density=args.edge_density)
        t1 = time.perf_counter()
        res = pipe(prompt, seed=args.seed, control=edges, control_scale=args.control_scale, prompt_embeds=emb)
        dt = time.perf_counter() - t1
        t = res.timings
        out_img = res.pil()
        out_img.save(out / f"frame_{k:03d}.png")
        styled.append(out_img.resize((g, g), Image.LANCZOS))
        side = Image.new("RGB", (g * 3, g))
        side.paste(img.resize((g, g), Image.LANCZOS), (0, 0))
        side.paste(Image.fromarray(np.stack([edges] * 3, axis=-1)).resize((g, g), Image.NEAREST), (g, 0))
        side.paste(styled[-1], (2 * g, 0))
        sides.append(side)
        temp = cpu_temp_c()
        temps.append(temp)
        per_frame.append({"frame": f.name, "wall_s": round(dt, 3), "unet_s": round(t["unet_total"], 3),
                          "controlnet_s": round(t["controlnet_total"], 3), "vae_s": round(t.get("vae_decode", 0.0), 3),
                          "load_s": round(sum(t["load"].values()), 3), "temp_c": temp})
        print(f"[frame {k + 1}/{len(files)}] {dt:.2f}s (controlnet {t['controlnet_total']:.2f}s, unet+controlnet "
              f"{t['unet_total']:.2f}s, vae {t.get('vae_decode', 0.0):.2f}s, load {sum(t['load'].values()):.2f}s)"
              f" | peak RSS {peak_rss_mb():.0f} MB" + (f" | {temp:.1f} C" if temp is not None else ""), flush=True)

    save_gif(styled, out / "styled.gif", args.fps)
    save_gif(sides, out / "side_by_side.gif", args.fps)
    walls = [r["wall_s"] for r in per_frame]
    steady = walls[1:] if len(walls) > 1 else walls
    summary = {
        "input": str(src), "frames": len(files), "prompt": prompt, "style": args.style, "seed": args.seed,
        "fps_out": args.fps, "control_scale": args.control_scale, "edge_density": args.edge_density,
        "models": {k: str(v) for k, v in pipe.paths.items() if k in ("controlnet", "unet_ctrl", "vae_decoder", "text_encoder")},
        "low_mem": args.low_mem, "arena": not args.no_arena, "threads": args.threads,
        "text_encode_s": round(t_text, 3), "frame_wall_s_median_after_first": round(float(np.median(steady)), 3),
        "frame_wall_s_first": walls[0], "total_s": round(time.perf_counter() - t0, 2),
        "peak_rss_mb": round(peak_rss_mb(), 1), "temp_c_start": temps[0], "temp_c_max": max((x for x in temps if x is not None), default=None),
        "per_frame": per_frame, "system": system_info(),
    }
    (out / "run.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if tmp is not None:
        tmp.cleanup()
    print()
    print(f"done: {len(files)} frames in {summary['total_s']:.1f}s, median {summary['frame_wall_s_median_after_first']:.2f}s "
          f"per frame after the first, peak RSS {summary['peak_rss_mb']:.0f} MB")
    print(f"saved: {out}/styled.gif, {out}/side_by_side.gif, {out}/run.json")


if __name__ == "__main__":
    main()
