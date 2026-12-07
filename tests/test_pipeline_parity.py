"""ONNX 파이프라인(rp5diff) 과 diffusers(torch) 파이프라인이 같은 이미지를 내는지 확인.

    python tests/test_pipeline_parity.py <diffusers_dir> <exported_onnx_dir> [steps] [guidance] [sampler]

같은 초기 노이즈를 양쪽에 넣고 최종 이미지의 최대 픽셀 차이를 출력한다.
(lcm 은 step 마다 난수 노이즈를 주입하므로 1 step 일 때만 정확히 비교 가능)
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
    if "negative_prompt" in inspect.signature(pipe.__call__).parameters:  # LCM 전용 파이프라인에는 없음
        kwargs["negative_prompt"] = negative
    out = pipe(prompt, **kwargs)
    img_ref = out.images[0]
    diff = float(np.abs(img_mine - img_ref).max())
    print(f"{os.path.basename(src):12s} sampler={sampler} steps={steps} guidance={guidance}: "
          f"max pixel diff = {diff:.4f} (0~1 스케일, uint8 양자화 오차 0.002 포함)")
    assert diff < 0.02, "ONNX 파이프라인과 diffusers 결과가 다릅니다"


if __name__ == "__main__":
    main()
