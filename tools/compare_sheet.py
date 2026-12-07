#!/usr/bin/env python3
"""tools/compare_sheet.py — [PC] turns a 07_evaluate.py result folder into a one-page comparison sheet.

Columns = variants (the first one is the reference), rows = prompts. Each cell shows the PSNR against the reference.
Use it to see the images larger than in the grid.png of 07_evaluate.py (384 px by default).

    python tools/compare_sheet.py --eval-dir eval/sdxs                       # several sheets, 6 prompts each
    python tools/compare_sheet.py --eval-dir eval/sdxs --worst int8-mixed    # the 6 images with the lowest PSNR for that variant

Output: <eval-dir>/sheet_p1.png, sheet_p2.png, ...  or  <eval-dir>/sheet_worst_<variant>.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def read_prompts(path: str) -> list[str]:
    lines = [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines()]
    return [ln for ln in lines if ln and not ln.startswith("#")]


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 99.0 if mse == 0 else float(10 * np.log10(255.0**2 / mse))


def font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # older pillow
        return ImageFont.load_default()


def make_sheet(eval_dir: Path, names: list[str], jobs: list[tuple[int, int]], prompts: list[str], thumb: int,
               dst: Path, col_notes: dict[str, str]) -> None:
    pad, head, rowh = 6, 46, 24
    f_head, f_row, f_cell = font(17), font(15), font(14)
    W = len(names) * (thumb + pad) + pad
    H = head + len(jobs) * (thumb + rowh + pad) + pad
    sheet = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(sheet)
    for c, name in enumerate(names):
        x = pad + c * (thumb + pad)
        draw.text((x + 2, 4), name, fill="black", font=f_head)
        draw.text((x + 2, 25), col_notes.get(name, ""), fill="black", font=f_cell)
    for r, (i, s) in enumerate(jobs):
        y = head + r * (thumb + rowh + pad)
        draw.text((pad + 2, y + 3), f"[{i:02d}, seed {s}] {prompts[i]}", fill="black", font=f_row)
        ref = np.asarray(Image.open(eval_dir / names[0] / f"{i:04d}_{s}.png").convert("RGB"))
        for c, name in enumerate(names):
            f = eval_dir / name / f"{i:04d}_{s}.png"
            if not f.exists():
                continue
            im = Image.open(f).convert("RGB")
            x = pad + c * (thumb + pad)
            sheet.paste(im.resize((thumb, thumb), Image.LANCZOS) if im.size != (thumb, thumb) else im, (x, y + rowh))
            if c:
                label = f"PSNR {psnr(ref, np.asarray(im)):.1f} dB"
                box = draw.textbbox((x + 6, y + rowh + 5), label, font=f_cell)
                draw.rectangle((box[0] - 4, box[1] - 3, box[2] + 4, box[3] + 3), fill="white")
                draw.text((x + 6, y + rowh + 5), label, fill="black", font=f_cell)
    sheet.save(dst)
    print(f"saved: {dst}  {sheet.size}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-dir", required=True, help="the --out folder of 07_evaluate.py")
    p.add_argument("--prompts", default=str(Path(__file__).resolve().parent.parent / "prompts" / "eval.txt"))
    p.add_argument("--variants", nargs="+", help="column order (default: the order in metrics.json). The first one is the reference")
    p.add_argument("--seed", type=int, default=0, help="seed to use for the paged sheets")
    p.add_argument("--rows", type=int, default=6, help="rows per sheet")
    p.add_argument("--thumb", type=int, default=384)
    p.add_argument("--worst", help="a sheet of only the (prompt, seed) pairs with the lowest PSNR for this variant")
    args = p.parse_args()

    eval_dir = Path(args.eval_dir)
    meta = json.loads((eval_dir / "metrics.json").read_text(encoding="utf-8"))
    names = args.variants or list(meta["variants"])
    prompts = read_prompts(args.prompts)[: meta["prompts"]]
    notes = {}
    for n in names:
        m = meta["metrics"].get(n, {})
        parts = []
        if "psnr_vs_ref_mean" in m:
            parts.append(f"PSNR {m['psnr_vs_ref_mean']:.1f} dB")
        if "clip_score" in m:
            parts.append(f"CLIP {m['clip_score']:.2f}")
        notes[n] = ("reference | " if n == names[0] else "mean ") + " | ".join(parts)

    if args.worst:
        ref = names[0]
        scored = []
        for i in range(len(prompts)):
            for s in range(meta["seeds"]):
                a = np.asarray(Image.open(eval_dir / ref / f"{i:04d}_{s}.png").convert("RGB"))
                b = np.asarray(Image.open(eval_dir / args.worst / f"{i:04d}_{s}.png").convert("RGB"))
                scored.append((psnr(a, b), i, s))
        jobs = [(i, s) for _, i, s in sorted(scored)[: args.rows]]
        make_sheet(eval_dir, names, jobs, prompts, args.thumb, eval_dir / f"sheet_worst_{args.worst}.png", notes)
        return
    for page, start in enumerate(range(0, len(prompts), args.rows), 1):
        jobs = [(i, args.seed) for i in range(start, min(start + args.rows, len(prompts)))]
        make_sheet(eval_dir, names, jobs, prompts, args.thumb, eval_dir / f"sheet_p{page}.png", notes)


if __name__ == "__main__":
    main()
