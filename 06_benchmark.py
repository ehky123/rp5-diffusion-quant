#!/usr/bin/env python3
"""06_benchmark.py — [RP5] measures latency, memory and temperature

After a warmup, generates N times with the same prompt/seed and records:
  - UNet time per step, text encoding / VAE decoding time, total (medians)
  - load time and RSS increase per component, RSS peak per stage (text/UNet/VAE)
  - SoC temperature, clock, throttling flags (to filter out runs slowed down by heat)
  - --profile : per-layer times from the ORT profiler → <tag>.<component>.layers.csv (input of 09_analyze_layers.py)

    python 06_benchmark.py --model-dir models/tiny-sd-lcm --threads 4 --tag fp32 --profile
    python 06_benchmark.py --model-dir models/tiny-sd-lcm --threads 4 --tag int8-mixed \
        --unet unet/model.int8-mixed.onnx --vae-decoder taesd_decoder --profile

Output: results/<tag>.json, results/summary.csv (rows accumulate, one per line → report tables)
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rp5diff.sysmon import (RssSampler, cpu_freq_mhz, cpu_temp_c, peak_rss_mb, rss_mb, system_info,  # noqa: E402
                            throttled)

_spec = importlib.util.spec_from_file_location("gen", Path(__file__).resolve().parent / "05_generate.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)

def onnx_total_size(path) -> int:
    """Size of model.onnx + external data (.data). (Computed here so that the Pi does not need the onnx package.)"""
    path = Path(path)
    data = path.with_name(path.name + ".data")
    return path.stat().st_size + (data.stat().st_size if data.exists() else 0)


CSV_COLS = ["tag", "unet", "vae_decoder", "text_encoder", "sampler", "steps", "threads", "runs", "step_median_s",
            "unet_total_s", "text_s", "vae_s", "total_s", "load_s", "rss_loaded_mb", "peak_rss_mb", "peak_unet_mb",
            "peak_vae_mb", "unet_file_mb", "temp_start_c", "temp_max_c", "throttled"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    gen.add_pipeline_args(p)
    p.add_argument("--prompt", default="a photo of an astronaut riding a horse on mars")
    p.add_argument("--steps", type=int)
    p.add_argument("--guidance", type=float)
    p.add_argument("--sampler", choices=["lcm", "euler", "euler_a"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--runs", type=int, default=3, help="number of measured runs")
    p.add_argument("--warmup", type=int, default=1, help="number of warmup runs, not measured")
    p.add_argument("--cooldown", type=float, default=0.0, help="wait between runs (s), to keep heat from building up")
    p.add_argument("--tag", required=True, help="name of this configuration (e.g. fp32, int8-mixed-taesd)")
    p.add_argument("--out", default="results")
    p.add_argument("--profile", action="store_true", help="after measuring, run once more and save per-layer times")
    p.add_argument("--save-image", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    info = system_info()
    pipe = gen.build_pipeline(args)

    load = {}
    if not args.low_mem:  # low-mem mode loads and releases the sessions during generation, so do not preload them here
        for name in ("text_encoder", "unet", "vae_decoder"):
            before = rss_mb()
            pipe.session(name)
            load[name] = {"sec": round(pipe.load_times[name], 3), "rss_delta_mb": round(rss_mb() - before, 1)}
    rss_loaded = rss_mb()
    temp_start = cpu_temp_c()

    runs, res = [], None
    sampler = RssSampler(interval=0.02, record=True)
    with sampler:
        for r in range(args.warmup + args.runs):
            res = pipe(args.prompt, steps=args.steps, guidance_scale=args.guidance, sampler=args.sampler,
                       seed=args.seed)
            t, m = res.timings, res.timings["marks"]
            run = {
                "warmup": r < args.warmup,
                "text_encode": t["text_encode"], "unet_steps": t["unet_steps"], "unet_total": t["unet_total"],
                "vae_decode": t.get("vae_decode", 0.0), "total_wo_load": t["total_wo_load"], "total": t["total"],
                "load": t["load"],
                "peak_rss_mb": {"text": sampler.peak_between(m["start"], m["text_end"]),
                                "unet": sampler.peak_between(m["text_end"], m["unet_end"]),
                                "vae": sampler.peak_between(m["unet_end"], m["end"])},
                "temp_c": cpu_temp_c(), "freq_mhz": cpu_freq_mhz(),
            }
            runs.append(run)
            kind = "warmup" if run["warmup"] else f"run {r - args.warmup + 1}"
            temp = f" {run['temp_c']:.0f}°C" if run["temp_c"] is not None else ""
            print(f"  [{kind}] step {statistics.median(t['unet_steps']):.3f}s × {len(t['unet_steps'])} | "
                  f"text {t['text_encode']:.3f}s | vae {run['vae_decode']:.3f}s | total {t['total_wo_load']:.3f}s |"
                  f" RSS {run['peak_rss_mb']['unet']:.0f}/{run['peak_rss_mb']['vae']:.0f} MB{temp}", flush=True)
            if args.cooldown:
                time.sleep(args.cooldown)
    cfg = res.timings["config"]
    if args.save_image:
        res.pil().save(out_dir / f"{args.tag}.png")

    meas = [r for r in runs if not r["warmup"]] or runs
    med = statistics.median
    steps_all = [s for r in meas for s in r["unet_steps"]]
    temps = [r["temp_c"] for r in runs if r["temp_c"] is not None]
    lazy_load = {k: round(v, 3) for k, v in runs[0]["load"].items()}  # with low-mem: load times of the first run
    summary = {
        "step_median_s": med(steps_all), "step_min_s": min(steps_all), "step_max_s": max(steps_all),
        "unet_total_s": med(r["unet_total"] for r in meas), "text_s": med(r["text_encode"] for r in meas),
        "vae_s": med(r["vae_decode"] for r in meas), "total_s": med(r["total_wo_load"] for r in meas),
        "load_s": sum(v["sec"] for v in load.values()) if load else sum(lazy_load.values()),
        "rss_loaded_mb": rss_loaded, "peak_rss_mb": peak_rss_mb(),
        "peak_text_mb": max(r["peak_rss_mb"]["text"] for r in meas),
        "peak_unet_mb": max(r["peak_rss_mb"]["unet"] for r in meas),
        "peak_vae_mb": max(r["peak_rss_mb"]["vae"] for r in meas),
        "temp_start_c": temp_start, "temp_max_c": max(temps) if temps else None, "throttled": throttled(),
    }
    files = {k: {"path": str(v), "mb": round(onnx_total_size(v) / 1e6, 2)} for k, v in pipe.paths.items()}
    record = {"tag": args.tag, "system": info, "config": {**cfg, "threads": args.threads, "low_mem": args.low_mem,
                                                           "arena": not args.no_arena, "opt_level": args.opt_level,
                                                           "prompt": args.prompt},
              "files": files, "load": load or lazy_load, "summary": summary, "runs": runs}
    (out_dir / f"{args.tag}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")

    row = {"tag": args.tag, "unet": Path(files["unet"]["path"]).name,
           "vae_decoder": "/".join(Path(files["vae_decoder"]["path"]).parts[-2:]),
           "text_encoder": Path(files["text_encoder"]["path"]).name, "sampler": cfg["sampler"],
           "steps": cfg["steps"], "threads": args.threads or "", "runs": len(meas),
           "unet_file_mb": files["unet"]["mb"]}
    for k in ("step_median_s", "unet_total_s", "text_s", "vae_s", "total_s", "load_s"):
        row[k] = round(summary[k], 3)
    for k in ("rss_loaded_mb", "peak_rss_mb", "peak_unet_mb", "peak_vae_mb"):
        row[k] = round(summary[k], 1)
    row.update({"temp_start_c": summary["temp_start_c"], "temp_max_c": summary["temp_max_c"],
                "throttled": summary["throttled"]})
    csv_path = out_dir / "summary.csv"
    new = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS)
        if new:
            w.writeheader()
        w.writerow(row)

    print(f"\n[{args.tag}] step {summary['step_median_s']:.3f}s (min {summary['step_min_s']:.3f} / max "
          f"{summary['step_max_s']:.3f}) | UNet {summary['unet_total_s']:.2f}s + text {summary['text_s']:.2f}s + "
          f"VAE {summary['vae_s']:.2f}s = {summary['total_s']:.2f}s | load {summary['load_s']:.1f}s")
    print(f"  RSS: after load {summary['rss_loaded_mb']:.0f} MB, peak {summary['peak_rss_mb']:.0f} MB "
          f"(UNet stage {summary['peak_unet_mb']:.0f}, VAE stage {summary['peak_vae_mb']:.0f})"
          + (f" | temp {temp_start:.0f}→{summary['temp_max_c']:.0f}°C" if temps else "")
          + (f" | throttled={summary['throttled']}" if summary["throttled"] else ""))
    if summary["throttled"] not in (None, "0x0"):
        print("  [warning] throttling/under-voltage has occurred. Check the cooler and the power supply, then measure again.")
    if steps_all and max(steps_all) > 1.3 * min(steps_all) and len(steps_all) > 2:
        print("  [note] step times vary a lot (>30%). Heat or other processes may be the cause.")
    print(f"  saved: {out_dir / (args.tag + '.json')}, {csv_path}")

    pipe.release()
    if args.profile:
        from rp5diff.profiling import load_profile, print_summary, write_layers_csv

        prof_dir = out_dir / f"profile_{args.tag}"
        pp = gen.build_pipeline(args, profile_dir=prof_dir)
        pp(args.prompt, steps=args.steps, guidance_scale=args.guidance, sampler=args.sampler, seed=args.seed)
        pp.release()
        for name, f in pp.profile_files.items():
            rows = load_profile(f)
            dst = out_dir / f"{args.tag}.{name}.layers.csv"
            write_layers_csv(rows, dst)
            if name == "unet":
                print(f"\n[profile: unet] → {dst}")
                print_summary(rows)


if __name__ == "__main__":
    main()
