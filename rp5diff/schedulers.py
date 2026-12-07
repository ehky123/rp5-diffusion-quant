"""NumPy implementations of the few-step samplers (to run on the Raspberry Pi without torch).

- LCMSampler   : LCM / LCM-LoRA family (4-8 steps)
- EulerSampler : SD-Turbo / SDXS (1-4 steps, trailing spacing) and the plain SD baselines (20 steps + CFG)

The formulas are the same as in diffusers' LCMScheduler / EulerDiscreteScheduler /
EulerAncestralDiscreteScheduler; tests/test_schedulers.py checks that the numbers match.
"""
from __future__ import annotations

import numpy as np


def make_alphas_cumprod(cfg: dict) -> np.ndarray:
    n = int(cfg.get("num_train_timesteps", 1000))
    b0 = float(cfg.get("beta_start", 0.00085))
    b1 = float(cfg.get("beta_end", 0.012))
    kind = cfg.get("beta_schedule", "scaled_linear")
    # computed in float32, as in diffusers
    if kind == "scaled_linear":
        betas = np.linspace(b0**0.5, b1**0.5, n, dtype=np.float32) ** 2
    elif kind == "linear":
        betas = np.linspace(b0, b1, n, dtype=np.float32)
    else:
        raise ValueError(f"unsupported beta_schedule: {kind}")
    return np.cumprod(1.0 - betas, axis=0).astype(np.float64)


class LCMSampler:
    """Multi-step sampler for Latent Consistency Models."""

    name = "lcm"
    init_noise_sigma = 1.0

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.alphas_cumprod = make_alphas_cumprod(cfg)
        self.num_train_timesteps = int(cfg.get("num_train_timesteps", 1000))
        self.original_inference_steps = int(cfg.get("original_inference_steps", 50))
        self.timestep_scaling = float(cfg.get("timestep_scaling", 10.0))
        self.prediction_type = cfg.get("prediction_type", "epsilon")
        self.timesteps = np.array([], dtype=np.int64)

    def set_timesteps(self, steps: int) -> np.ndarray:
        orig = self.original_inference_steps
        if steps > orig:
            raise ValueError(f"steps ({steps}) must not exceed original_inference_steps ({orig}).")
        k = self.num_train_timesteps // orig
        origin = (np.arange(1, orig + 1) * k - 1)[::-1]  # 999, 979, ..., 19
        idx = np.floor(np.linspace(0, len(origin), num=steps, endpoint=False)).astype(np.int64)
        self.timesteps = origin[idx].astype(np.int64)
        return self.timesteps

    def scale_model_input(self, x: np.ndarray, i: int) -> np.ndarray:
        return x

    def needs_noise(self, i: int) -> bool:
        return i != len(self.timesteps) - 1

    def step(self, model_out: np.ndarray, i: int, x: np.ndarray, noise: np.ndarray | None = None):
        t = int(self.timesteps[i])
        last = i == len(self.timesteps) - 1
        t_prev = t if last else int(self.timesteps[i + 1])
        a_t = self.alphas_cumprod[t]
        a_prev = self.alphas_cumprod[t_prev]
        b_t, b_prev = 1.0 - a_t, 1.0 - a_prev

        sigma_data = 0.5
        ts = t * self.timestep_scaling
        c_skip = sigma_data**2 / (ts**2 + sigma_data**2)
        c_out = ts / (ts**2 + sigma_data**2) ** 0.5

        if self.prediction_type == "epsilon":
            x0 = (x - np.sqrt(b_t) * model_out) / np.sqrt(a_t)
        elif self.prediction_type == "v_prediction":
            x0 = np.sqrt(a_t) * x - np.sqrt(b_t) * model_out
        elif self.prediction_type == "sample":
            x0 = model_out
        else:
            raise ValueError(self.prediction_type)

        denoised = c_out * x0 + c_skip * x
        if last:
            prev = denoised
        else:
            if noise is None:
                raise ValueError("noise is required except at the last step.")
            prev = np.sqrt(a_prev) * denoised + np.sqrt(b_prev) * noise
        return prev.astype(np.float32), denoised.astype(np.float32)


class EulerSampler:
    """Euler / Euler-ancestral (timestep_spacing='trailing').

    - With 1 step it returns the x0 prediction as is, which matches the 1-step inference of SD-Turbo / SDXS.
    - With ancestral=True, noise is injected again at every step (recommended for Turbo with 2-4 steps).
    """

    def __init__(self, cfg: dict, ancestral: bool = False):
        self.cfg = cfg
        self.ancestral = ancestral
        self.name = "euler_a" if ancestral else "euler"
        self.alphas_cumprod = make_alphas_cumprod(cfg)
        self.num_train_timesteps = int(cfg.get("num_train_timesteps", 1000))
        self.prediction_type = cfg.get("prediction_type", "epsilon")
        self.timesteps = np.array([], dtype=np.int64)
        self.sigmas = np.array([], dtype=np.float64)
        self.init_noise_sigma = 1.0

    def set_timesteps(self, steps: int) -> np.ndarray:
        n = self.num_train_timesteps
        ts = np.round(np.arange(n, 0, -n / steps)).astype(np.float64) - 1.0
        all_sigmas = np.sqrt((1.0 - self.alphas_cumprod) / self.alphas_cumprod)
        sig = np.interp(ts, np.arange(n), all_sigmas)
        self.sigmas = np.concatenate([sig, [0.0]])
        self.timesteps = ts.astype(np.int64)
        self.init_noise_sigma = float(self.sigmas.max())  # for trailing spacing
        return self.timesteps

    def scale_model_input(self, x: np.ndarray, i: int) -> np.ndarray:
        s = self.sigmas[i]
        return (x / np.sqrt(s * s + 1.0)).astype(np.float32)

    def needs_noise(self, i: int) -> bool:
        return self.ancestral and self.sigmas[i + 1] > 0

    def step(self, model_out: np.ndarray, i: int, x: np.ndarray, noise: np.ndarray | None = None):
        s, s_next = self.sigmas[i], self.sigmas[i + 1]
        if self.prediction_type == "epsilon":
            x0 = x - s * model_out
        elif self.prediction_type == "v_prediction":
            x0 = model_out * (-s / np.sqrt(s * s + 1.0)) + x / (s * s + 1.0)
        elif self.prediction_type == "sample":
            x0 = model_out
        else:
            raise ValueError(self.prediction_type)
        d = (x - x0) / s
        if self.ancestral:
            s_up = np.sqrt(s_next**2 * (s**2 - s_next**2) / s**2)
            s_down = np.sqrt(s_next**2 - s_up**2)
            prev = x + d * (s_down - s)
            if s_up > 0:
                if noise is None:
                    raise ValueError("euler_a needs noise at the intermediate steps.")
                prev = prev + noise * s_up
        else:
            prev = x + d * (s_next - s)
        return prev.astype(np.float32), x0.astype(np.float32)


def make_sampler(name: str, cfg: dict):
    name = name.lower()
    if name == "lcm":
        return LCMSampler(cfg)
    if name == "euler":
        return EulerSampler(cfg, ancestral=False)
    if name in ("euler_a", "euler-a", "euler_ancestral"):
        return EulerSampler(cfg, ancestral=True)
    raise ValueError(f"unsupported sampler: {name} (lcm | euler | euler_a)")


def guidance_scale_embedding(w: float, dim: int) -> np.ndarray:
    """w-embedding of the official LCM distilled models (UNets with time_cond_proj_dim). w = guidance_scale - 1.

    Computed in float32 on purpose to give the same values as diffusers (sin/cos of large angles are sensitive to precision).
    """
    w = np.array([w], dtype=np.float32) * np.float32(1000.0)
    half = dim // 2
    k = np.float32(np.log(np.float32(10000.0)) / np.float32(half - 1))
    freq = np.exp(np.arange(half, dtype=np.float32) * -k).astype(np.float32)
    emb = (w[:, None] * freq[None, :]).astype(np.float32)
    emb = np.concatenate([np.sin(emb), np.cos(emb)], axis=1)
    if dim % 2 == 1:
        emb = np.pad(emb, ((0, 0), (0, 1)))
    return emb.astype(np.float32)
