"""Checks that the ONNX pipeline (rp5diff) and the diffusers (torch) pipeline give the same image.

    python tests/test_pipeline_parity.py <diffusers_dir> <exported_onnx_dir> [steps] [guidance] [sampler]

Feeds the same initial noise to both and prints the maximum pixel difference of the final images.
(lcm injects random noise at every step, so an exact comparison is possible only with 1 step)
"""
import inspect
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from diffusers import DiffusionPipeline, EulerDiscreteScheduler, LCMScheduler  # noqa: E402

from rp5diff.pipeline import OnnxTxt2Img  # noqa: E402


def main():
    src, onnx_dir = sys.argv[1], sys.argv[2]
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    guidance = float(sys.argv[4]) if len(sys.argv) > 4 else 5.0
    sampler = sys.argv[5] if len(sys.argv) > 5 else "euler"
    prompt, negative = "a photo of the cat", ""

    mine = OnnxTxt2Img(onnx_dir)
    shape = mine.latent_shape()
    noise = np.random.default_rng(123).standard_normal(shape, dtype=np.float32)
    res = mine(prompt, negative, steps=steps, guidance_scale=guidance, sampler=sampler, latents=noise)
    img_mine = res.image.astype(np.float32) / 255.0

    pipe = DiffusionPipeline.from_pretrained(src, torch_dtype=torch.float32, safety_checker=None)
    if sampler == "lcm":
        pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
    else:
        pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing",
                                                            steps_offset=0)
    pipe.set_progress_bar_config(disable=True)
    kwargs = dict(num_inference_steps=steps, guidance_scale=guidance, latents=torch.from_numpy(noise),
                  output_type="np", height=mine.meta["height"], width=mine.meta["width"])
    if "negative_prompt" in inspect.signature(pipe.__call__).parameters:  # not in the LCM-only pipeline
        kwargs["negative_prompt"] = negative
    out = pipe(prompt, **kwargs)
    img_ref = out.images[0]
    diff = float(np.abs(img_mine - img_ref).max())
    print(f"{os.path.basename(src):12s} sampler={sampler} steps={steps} guidance={guidance}: "
          f"max pixel diff = {diff:.4f} (0-1 scale, includes the 0.002 uint8 rounding error)")
    assert diff < 0.02, "the ONNX pipeline and diffusers give different results"


if __name__ == "__main__":
    main()
