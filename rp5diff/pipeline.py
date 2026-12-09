"""Text-to-image pipeline on ONNX Runtime (numpy, onnxruntime, tokenizers; pillow to save images; no torch).

Model dir (from 01_export_onnx.py): meta.json, tokenizer/tokenizer.json, text_encoder/, unet/, vae_decoder/
and optional taesd_decoder/, each holding model.onnx (quantized UNets: unet/model.<tag>.onnx).

ONNX I/O contract:
    text_encoder : input_ids[1,77] int64 -> last_hidden_state[1,77,D]
    unet         : sample[1,4,h,w], timestep[1] int64, encoder_hidden_states[1,77,D] (, timestep_cond[1,C])
                   -> out_sample[1,4,h,w]
    vae_decoder  : latent_sample[1,4,h,w] (raw UNet latent; scaling is inside the graph) -> sample[1,3,8h,8w] in [-1, 1]
    controlnet   : (optional, 11_export_controlnet.py) sample, timestep, encoder_hidden_states,
                   control[1,3,8h,8w] in [0, 1] -> down_res_0 .. down_res_{N-1}, mid_res
    unet_ctrl    : (optional) unet inputs + down_res_*, mid_res -> out_sample
"""
from __future__ import annotations

import gc
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import onnxruntime as ort

from .schedulers import guidance_scale_embedding, make_sampler

_OPT_LEVELS = {
    "disable": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
    "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
    "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
    "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
}
_NP_TYPES = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(double)": np.float64,
    "tensor(int64)": np.int64,
    "tensor(int32)": np.int32,
}


def make_session(
    path: str | Path,
    threads: int | None = None,
    opt_level: str = "all",
    provider: str = "CPUExecutionProvider",
    arena: bool = True,
    profile_prefix: str | Path | None = None,
) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.graph_optimization_level = _OPT_LEVELS[opt_level]
    if threads:
        so.intra_op_num_threads = int(threads)  # RP5: 4 physical cores
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.enable_cpu_mem_arena = arena  # False lowers RSS but can be slightly slower
    so.log_severity_level = 3
    # Fuse int8-activation QDQ into integer kernels (QLinearConv etc.). On by default on ARM, off on x86;
    # setting it keeps the PC and Pi graphs identical.
    so.add_session_config_entry("session.qdqisint8allowed", "1")
    if profile_prefix is not None:
        so.enable_profiling = True
        so.profile_file_prefix = str(profile_prefix)
    providers = [provider] if provider == "CPUExecutionProvider" else [provider, "CPUExecutionProvider"]
    return ort.InferenceSession(str(path), sess_options=so, providers=providers)


def load_meta(model_dir: str | Path) -> dict:
    return json.loads((Path(model_dir) / "meta.json").read_text(encoding="utf-8"))


def load_tokenizer(model_dir: str | Path, meta: dict):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(Path(model_dir) / "tokenizer" / "tokenizer.json"))
    t = meta["text"]
    tok.enable_truncation(max_length=int(t["max_length"]))
    tok.enable_padding(length=int(t["max_length"]), pad_id=int(t["pad_token_id"]), pad_token=t["pad_token"])
    return tok


def tokenize(tok, prompt: str) -> np.ndarray:
    return np.asarray([tok.encode(prompt).ids], dtype=np.int64)


def _tile_starts(total: int, tile: int, overlap: int) -> list[int]:
    if total <= tile:
        return [0]
    stride = max(tile - overlap, 1)
    starts = list(range(0, total - tile, stride))
    starts.append(total - tile)
    return starts


def _ramp(n: int, overlap: int) -> np.ndarray:
    w = np.ones(n, dtype=np.float32)
    if overlap > 0:
        r = (np.arange(overlap, dtype=np.float32) + 0.5) / overlap
        w[:overlap] = r
        w[-overlap:] = r[::-1]
    return w


@dataclass
class GenOutput:
    image: np.ndarray | None  # (H, W, 3) uint8
    latents: np.ndarray  # (1, 4, h, w) float32, decoder input
    timings: dict = field(default_factory=dict)

    def pil(self):
        from PIL import Image

        return Image.fromarray(self.image)


class OnnxTxt2Img:
    """Text-to-image with ONNX text_encoder / unet / vae_decoder (+ optional controlnet / unet_ctrl).

    Model args: a path relative to model_dir, an absolute path, or a meta.json components key (e.g. "taesd_decoder").
    threads: intra-op threads (None = ORT default).
    low_mem: release each session after its stage (lower peak memory, more load time on repeated runs).
    """

    def __init__(
        self,
        model_dir: str | Path,
        unet: str | None = None,
        text_encoder: str | None = None,
        vae_decoder: str | None = None,
        *,
        controlnet: str | None = None,
        unet_ctrl: str | None = None,
        threads: int | None = None,
        low_mem: bool = False,
        opt_level: str = "all",
        provider: str = "CPUExecutionProvider",
        arena: bool = True,
        profile_dir: str | Path | None = None,
        tile_overlap: int = 4,
    ):
        self.model_dir = Path(model_dir)
        self.meta = load_meta(self.model_dir)
        self.paths = {
            "text_encoder": self._resolve(text_encoder, "text_encoder"),
            "unet": self._resolve(unet, "unet"),
            "vae_decoder": self._resolve(vae_decoder, "vae_decoder"),
        }
        # ControlNet: an explicit path must exist; the meta.json (FP32) defaults are used only if present
        # (only INT8 files are copied to the Pi, and txt2img must work without them).
        for key, value in (("controlnet", controlnet), ("unet_ctrl", unet_ctrl)):
            if value:
                self.paths[key] = self._resolve(value, key)
            elif key in self.meta["components"] and (self.model_dir / self.meta["components"][key]).exists():
                self.paths[key] = self.model_dir / self.meta["components"][key]
        self.threads = threads
        self.low_mem = low_mem
        self.opt_level = opt_level
        self.provider = provider
        self.arena = arena
        self.profile_dir = Path(profile_dir) if profile_dir else None
        self.tile_overlap = tile_overlap
        self.tokenizer = load_tokenizer(self.model_dir, self.meta)
        self._sessions: dict[str, ort.InferenceSession] = {}
        self.load_times: dict[str, float] = {}
        self._load_events: list[tuple[str, float]] = []  # (name, seconds) per session creation
        self.profile_files: dict[str, str] = {}
        self.on_unet_input: Callable[[dict], None] | None = None  # hook for collecting calibration data
        self.on_controlnet_input: Callable[[dict], None] | None = None

    def _resolve(self, value: str | None, key: str) -> Path:
        comps = self.meta["components"]
        value = value or comps[key]
        value = comps.get(value, value)  # also accept keys such as "taesd_decoder"
        for cand in (self.model_dir / value, Path(value)):
            if cand.exists():
                return cand
        raise FileNotFoundError(f"{key}: cannot find '{value}' (looked in {self.model_dir})")

    def session(self, name: str) -> ort.InferenceSession:
        if name not in self._sessions:
            if name not in self.paths:
                raise FileNotFoundError(f"{name}: no model file in {self.model_dir}. Pass its path "
                                        f"(--controlnet / --unet-ctrl) or export it with 11_export_controlnet.py.")
            t0 = time.perf_counter()
            prefix = None
            if self.profile_dir is not None:
                self.profile_dir.mkdir(parents=True, exist_ok=True)
                prefix = self.profile_dir / f"ort_{name}"
            self._sessions[name] = make_session(
                self.paths[name], self.threads, self.opt_level, self.provider, self.arena, prefix
            )
            self.load_times[name] = time.perf_counter() - t0
            self._load_events.append((name, self.load_times[name]))
        return self._sessions[name]

    def release(self, name: str | None = None) -> None:
        for n in [name] if name else list(self._sessions):
            sess = self._sessions.pop(n, None)
            if sess is None:
                continue
            if self.profile_dir is not None:
                self.profile_files[n] = sess.end_profiling()
            del sess
        gc.collect()

    def encode_prompt(self, prompt: str) -> np.ndarray:
        sess = self.session("text_encoder")
        inp = sess.get_inputs()[0]
        ids = tokenize(self.tokenizer, prompt).astype(_NP_TYPES.get(inp.type, np.int64))
        return sess.run(None, {inp.name: ids})[0].astype(np.float32)

    def latent_shape(self, name: str | None = "unet") -> tuple[int, int, int, int]:
        """(1, C, h, w) of the latent; name=None reads meta.json instead of opening a session."""
        f = int(self.meta["vae_scale_factor"])
        if name is None:
            return (1, int(self.meta["latent_channels"]), int(self.meta["height"]) // f, int(self.meta["width"]) // f)
        shp = self.session(name).get_inputs()[0].shape
        c = shp[1] if isinstance(shp[1], int) else int(self.meta["latent_channels"])
        h = shp[2] if isinstance(shp[2], int) else int(self.meta["height"]) // f
        w = shp[3] if isinstance(shp[3], int) else int(self.meta["width"]) // f
        return (1, c, h, w)

    def unet_forward(self, x: np.ndarray, t: int, emb: np.ndarray, w_emb: np.ndarray | None = None,
                     extra: dict | None = None, name: str = "unet") -> np.ndarray:
        """One UNet call. extra: ControlNet residuals (down_res_*, mid_res); name: "unet" or "unet_ctrl"."""
        sess = self.session(name)
        feed = {}
        for inp in sess.get_inputs():
            if inp.name == "sample":
                feed[inp.name] = np.ascontiguousarray(x, dtype=np.float32)
            elif inp.name == "timestep":
                dt = _NP_TYPES.get(inp.type, np.int64)
                feed[inp.name] = np.array([t], dtype=dt) if len(inp.shape) == 1 else np.array(t, dtype=dt)
            elif inp.name == "encoder_hidden_states":
                feed[inp.name] = emb
            elif inp.name == "timestep_cond":
                if w_emb is None:
                    raise ValueError("this UNet needs the timestep_cond (w-embedding) input")
                feed[inp.name] = w_emb
            elif extra is not None and inp.name in extra:
                feed[inp.name] = np.ascontiguousarray(extra[inp.name], dtype=np.float32)
            else:
                raise ValueError(f"unknown UNet input: {inp.name}")
        if self.on_unet_input is not None:
            self.on_unet_input(feed)
        return sess.run(None, feed)[0]

    @staticmethod
    def prepare_control(control: np.ndarray) -> np.ndarray:
        """(H, W) or (H, W, 3) uint8 -> (1, 3, H, W) float32 in [0, 1]; a 4-D input is only cast to float32."""
        c = np.asarray(control)
        if c.ndim == 4:
            return np.ascontiguousarray(c, dtype=np.float32)
        if c.ndim == 2:
            c = np.stack([c] * 3, axis=-1)
        return np.ascontiguousarray(c.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0

    def controlnet_forward(self, x: np.ndarray, t: int, emb: np.ndarray, control: np.ndarray, scale: float = 1.0) -> dict:
        """ControlNet residuals as {output name: array * scale}."""
        sess = self.session("controlnet")
        feed = {}
        for inp in sess.get_inputs():
            if inp.name == "sample":
                feed[inp.name] = np.ascontiguousarray(x, dtype=np.float32)
            elif inp.name == "timestep":
                dt = _NP_TYPES.get(inp.type, np.int64)
                feed[inp.name] = np.array([t], dtype=dt) if len(inp.shape) == 1 else np.array(t, dtype=dt)
            elif inp.name == "encoder_hidden_states":
                feed[inp.name] = emb
            elif inp.name == "control":
                want = tuple(inp.shape[2:])
                if all(isinstance(v, int) for v in want) and tuple(control.shape[2:]) != want:
                    raise ValueError(f"control image is {control.shape[2:]}, the ControlNet needs {want}")
                feed[inp.name] = control
            else:
                raise ValueError(f"unknown ControlNet input: {inp.name}")
        if self.on_controlnet_input is not None:
            self.on_controlnet_input(feed)
        outs = sess.run(None, feed)
        return {o.name: (v * np.float32(scale)).astype(np.float32) for o, v in zip(sess.get_outputs(), outs)}

    def decode(self, latents: np.ndarray) -> np.ndarray:
        """Latent -> (H, W, 3) uint8; decodes in tiles if the decoder input is smaller than the latent."""
        sess = self.session("vae_decoder")
        inp = sess.get_inputs()[0]
        th, tw = inp.shape[2], inp.shape[3]
        _, _, h, w = latents.shape
        lat = np.ascontiguousarray(latents, dtype=np.float32)
        if isinstance(th, int) and isinstance(tw, int) and (th < h or tw < w):
            img = self._decode_tiled(sess, inp.name, lat, th, tw)
        else:
            img = sess.run(None, {inp.name: lat})[0][0]
        img = np.clip(img * 0.5 + 0.5, 0.0, 1.0)
        return (img.transpose(1, 2, 0) * 255.0 + 0.5).astype(np.uint8)

    def _decode_tiled(self, sess, in_name: str, lat: np.ndarray, th: int, tw: int) -> np.ndarray:
        _, _, h, w = lat.shape
        ov = min(self.tile_overlap, th // 2, tw // 2)
        out = wsum = None
        for y in _tile_starts(h, th, ov):
            for x in _tile_starts(w, tw, ov):
                tile = sess.run(None, {in_name: np.ascontiguousarray(lat[:, :, y : y + th, x : x + tw])})[0][0]
                f = tile.shape[1] // th
                if out is None:
                    out = np.zeros((tile.shape[0], h * f, w * f), dtype=np.float32)
                    wsum = np.zeros((1, h * f, w * f), dtype=np.float32)
                    weight = np.outer(_ramp(th * f, ov * f), _ramp(tw * f, ov * f))[None]
                out[:, y * f : (y + th) * f, x * f : (x + tw) * f] += tile * weight
                wsum[:, y * f : (y + th) * f, x * f : (x + tw) * f] += weight
        return out / wsum

    def __call__(
        self,
        prompt: str,
        negative_prompt: str = "",
        steps: int | None = None,
        guidance_scale: float | None = None,
        seed: int = 0,
        sampler: str | None = None,
        latents: np.ndarray | None = None,
        prompt_embeds: np.ndarray | None = None,
        callback: Callable[[int, int, float], None] | None = None,
        decode: bool = True,
        control: np.ndarray | None = None,
        control_scale: float | None = None,
    ) -> GenOutput:
        """Generate one image.

        latents: initial noise (standard normal, UNet latent shape); drawn from seed if None. A seed always gives
            the same initial and per-step noise (FP32 vs INT8 comparisons and video interpolation rely on it).
        prompt_embeds: text encoder output to use directly (e.g. prompt interpolation).
        control: ControlNet image, white lines on black, (H, W) uint8 or (1, 3, H, W) float in [0, 1];
            switches generation to controlnet + unet_ctrl.
        control_scale: ControlNet residual scale (default: meta.json controlnet.default_scale, else 0.8).
        """
        d = self.meta["defaults"]
        steps = int(steps or d["steps"])
        guidance = float(d["guidance_scale"] if guidance_scale is None else guidance_scale)
        sampler_name = sampler or d["sampler"]
        cond_dim = self.meta["unet"].get("time_cond_proj_dim")
        use_cfg = guidance > 1.0 and not cond_dim
        unet_name = "unet"
        if control is not None:
            if use_cfg:
                raise ValueError("control image with classifier-free guidance is not supported (use guidance 0)")
            unet_name = "unet_ctrl"
            control = self.prepare_control(control)
            if control_scale is None:
                control_scale = float(self.meta.get("controlnet", {}).get("default_scale", 0.8))
        timings: dict = {}
        ev0 = len(self._load_events)
        t_all = time.perf_counter()
        marks = {"start": t_all}

        # 1) text encoding
        uncond = None
        if prompt_embeds is None or use_cfg:
            self.session("text_encoder")
            t0 = time.perf_counter()
            cond = self.encode_prompt(prompt) if prompt_embeds is None else prompt_embeds
            if use_cfg:
                uncond = self.encode_prompt(negative_prompt)
            timings["text_encode"] = time.perf_counter() - t0
            if self.low_mem:
                self.release("text_encoder")
        else:
            cond = prompt_embeds
            timings["text_encode"] = 0.0
        cond = np.ascontiguousarray(cond, dtype=np.float32)
        marks["text_end"] = time.perf_counter()

        # 2) denoising loop; low_mem + control loads ControlNet and UNet in turn, never both at once
        swap = control is not None and self.low_mem
        self.session("controlnet" if control is not None else unet_name)
        if control is not None and not swap:
            self.session(unet_name)
        smp = make_sampler(sampler_name, self.meta["scheduler"])
        ts = smp.set_timesteps(steps)
        shape = self.latent_shape(None if swap else unet_name)
        rng_init = np.random.default_rng([int(seed), 0])
        rng_step = np.random.default_rng([int(seed), 1])
        if latents is None:
            latents = rng_init.standard_normal(shape, dtype=np.float32)
        elif tuple(latents.shape) != shape:
            raise ValueError(f"latents shape {latents.shape} != UNet latent shape {shape}")
        if control is not None and tuple(control.shape[2:]) != (shape[2] * int(self.meta["vae_scale_factor"]),
                                                                shape[3] * int(self.meta["vae_scale_factor"])):
            raise ValueError(f"control image is {control.shape[2:]}, expected "
                             f"{shape[2] * int(self.meta['vae_scale_factor'])}x{shape[3] * int(self.meta['vae_scale_factor'])}")
        x = (latents * smp.init_noise_sigma).astype(np.float32)
        w_emb = guidance_scale_embedding(guidance - 1.0, int(cond_dim)) if cond_dim else None

        step_times = []
        cn_times = []
        for i, t in enumerate(ts):
            t0 = time.perf_counter()
            xin = smp.scale_model_input(x, i)
            extra = None
            if control is not None:
                extra = self.controlnet_forward(xin, int(t), cond, control, control_scale)
                cn_times.append(time.perf_counter() - t0)
                if swap:  # swap time is reported as load time, not step time
                    t_swap = time.perf_counter()
                    self.release("controlnet")
                    self.session(unet_name)
                    t0 += time.perf_counter() - t_swap
            out = self.unet_forward(xin, int(t), cond, w_emb, extra, unet_name)
            if swap and i != len(ts) - 1:
                self.release(unet_name)
            if use_cfg:
                out_u = self.unet_forward(xin, int(t), uncond, w_emb)
                out = out_u + guidance * (out - out_u)
            noise = rng_step.standard_normal(shape, dtype=np.float32) if smp.needs_noise(i) else None
            x, _ = smp.step(out, i, x, noise)
            step_times.append(time.perf_counter() - t0)
            if callback is not None:
                callback(i, steps, step_times[-1])
        timings["unet_steps"] = step_times
        timings["unet_total"] = float(sum(step_times))
        timings["unet_evals_per_step"] = 2 if use_cfg else 1
        timings["controlnet_total"] = float(sum(cn_times))  # already included in unet_total
        if self.low_mem:
            self.release(unet_name)
            if control is not None:
                self.release("controlnet")
        marks["unet_end"] = time.perf_counter()

        # 3) VAE decoding
        image = None
        if decode:
            self.session("vae_decoder")
            t0 = time.perf_counter()
            image = self.decode(x)
            timings["vae_decode"] = time.perf_counter() - t0
            if self.low_mem:
                self.release("vae_decoder")

        # load times of sessions created during this call only
        timings["load"] = {}
        for k, v in self._load_events[ev0:]:
            timings["load"][k] = timings["load"].get(k, 0.0) + v
        marks["end"] = time.perf_counter()
        timings["marks"] = marks  # absolute perf_counter times, for per-stage memory peaks
        timings["total"] = marks["end"] - t_all
        timings["total_wo_load"] = timings["text_encode"] + timings["unet_total"] + timings.get("vae_decode", 0.0)
        timings["config"] = {"steps": steps, "guidance_scale": guidance, "sampler": sampler_name, "seed": int(seed),
                             "control_scale": control_scale if control is not None else None}
        return GenOutput(image=image, latents=x, timings=timings)
