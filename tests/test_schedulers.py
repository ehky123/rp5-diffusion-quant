"""Checks that the NumPy samplers match the diffusers schedulers numerically (run on the PC; needs torch/diffusers)."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from diffusers import EulerAncestralDiscreteScheduler, EulerDiscreteScheduler, LCMScheduler  # noqa: E402

from rp5diff.schedulers import guidance_scale_embedding, make_sampler  # noqa: E402

CFG = dict(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", num_train_timesteps=1000)


def fake_model(x, t):
    # deterministic fake UNet output
    return np.tanh(x * 0.7 + 0.001 * t).astype(np.float32)


def run_pair(name, ref, steps, pred="epsilon"):
    cfg = dict(CFG, prediction_type=pred)
    smp = make_sampler(name, cfg)
    ts = smp.set_timesteps(steps)
    ref.set_timesteps(steps)
    assert np.array_equal(ts, np.round(ref.timesteps.numpy()).astype(np.int64)), (name, ts, ref.timesteps)
    rng = np.random.default_rng(0)
    x0 = rng.standard_normal((1, 4, 8, 8)).astype(np.float32)
    noises = [rng.standard_normal((1, 4, 8, 8)).astype(np.float32) for _ in range(steps)]
    x = x0 * smp.init_noise_sigma
    xr = torch.from_numpy(x0) * ref.init_noise_sigma
    assert abs(float(ref.init_noise_sigma) - smp.init_noise_sigma) < 1e-4
    for i, t in enumerate(ts):
        xin = smp.scale_model_input(x, i)
        xin_r = ref.scale_model_input(xr, ref.timesteps[i])
        assert np.allclose(xin, xin_r.numpy(), atol=1e-4), (name, i)
        out = fake_model(xin, int(t))
        x, _ = smp.step(out, i, x, noises[i] if smp.needs_noise(i) else None)
        # monkeypatch randn_tensor to inject the same noise on the diffusers side
        import diffusers.schedulers.scheduling_euler_ancestral_discrete as ea
        import diffusers.schedulers.scheduling_lcm as lc

        fn = lambda *a, **k: torch.from_numpy(noises[i])  # noqa: E731
        ea.randn_tensor, lc.randn_tensor = fn, fn
        xr = ref.step(torch.from_numpy(out), ref.timesteps[i], xr, return_dict=False)[0]
        err = float(np.abs(x - xr.numpy()).max())
        assert err < 2e-3, (name, steps, i, err)
    return float(np.abs(x - xr.numpy()).max())


def main():
    for pred in ("epsilon", "v_prediction"):
        for steps in (1, 2, 4, 8):
            e = run_pair("lcm", LCMScheduler(**CFG, prediction_type=pred), steps, pred)
            print(f"lcm      pred={pred:12s} steps={steps}: max|diff|={e:.2e}")
        for steps in (1, 2, 4, 20):
            e = run_pair("euler", EulerDiscreteScheduler(**CFG, prediction_type=pred, timestep_spacing="trailing"), steps, pred)
            print(f"euler    pred={pred:12s} steps={steps}: max|diff|={e:.2e}")
            e = run_pair("euler_a", EulerAncestralDiscreteScheduler(**CFG, prediction_type=pred, timestep_spacing="trailing"), steps, pred)
            print(f"euler_a  pred={pred:12s} steps={steps}: max|diff|={e:.2e}")

    # w-embedding: compare with diffusers' LatentConsistencyModelPipeline
    from diffusers import LatentConsistencyModelPipeline

    ref = LatentConsistencyModelPipeline.get_guidance_scale_embedding(None, torch.tensor([7.5]), embedding_dim=256)
    mine = guidance_scale_embedding(7.5, 256)
    print("w-embedding max|diff|:", float(np.abs(ref.numpy() - mine).max()))
    # a 1-ulp difference in exp() is amplified by w*1000, so differences around 1e-3 are expected
    assert np.allclose(ref.numpy(), mine, atol=1e-3)
    print("OK")


if __name__ == "__main__":
    main()
