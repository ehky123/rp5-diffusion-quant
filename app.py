#!/usr/bin/env python3
"""app.py — [RP5] browser demo (Gradio).  Note: not run yet (gradio was not available where this was written).

    pip install gradio
    python app.py --model-dir models/tiny-sd-lcm --unet unet/model.int8-mixed.onnx --vae-decoder taesd_decoder --threads 4
    → then open http://<Pi IP>:7860 from another device on the same network
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rp5diff.sysmon import cpu_temp_c, rss_mb  # noqa: E402

_spec = importlib.util.spec_from_file_location("gen", Path(__file__).resolve().parent / "05_generate.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    gen.add_pipeline_args(p)
    p.add_argument("--port", type=int, default=7860)
    args = p.parse_args()

    import gradio as gr

    pipe = gen.build_pipeline(args)
    d = pipe.meta["defaults"]

    def generate(prompt: str, steps: float, seed: float):
        res = pipe(prompt, steps=int(steps), seed=int(seed))
        t = res.timings
        temp = cpu_temp_c()
        info = (f"UNet {t['unet_total']:.1f}s ({len(t['unet_steps'])} step, {t['unet_total'] / len(t['unet_steps']):.2f}s per step)"
                f" + text {t['text_encode']:.2f}s + VAE {t['vae_decode']:.2f}s = {t['total_wo_load']:.1f}s"
                f" | RSS {rss_mb():.0f} MB" + (f" | {temp:.0f}°C" if temp is not None else "")
                + f"\nUNet: {pipe.paths['unet'].name}, decoder: {pipe.paths['vae_decoder'].parent.name}")
        return res.pil(), info

    demo = gr.Interface(
        fn=generate,
        inputs=[gr.Textbox(label="Prompt", value="a photo of a corgi on the beach"),
                gr.Slider(1, 8, value=int(d["steps"]), step=1, label="Steps"),
                gr.Number(value=0, precision=0, label="Seed")],
        outputs=[gr.Image(label="Result"), gr.Textbox(label="Measurements", lines=2)],
        title="RP5 Quantized Diffusion",
        description=f"{pipe.meta['source']['repo']} · {pipe.meta['width']}x{pipe.meta['height']} · ONNX Runtime CPU",
    )
    demo.launch(server_name="0.0.0.0", server_port=args.port)


if __name__ == "__main__":
    main()
