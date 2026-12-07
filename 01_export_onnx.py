#!/usr/bin/env python3
"""01_export_onnx.py — [PC 에서 실행] diffusers 모델 → 고정 shape ONNX

text_encoder / unet / vae_decoder (/ taesd_decoder) 를 각각 ONNX 로 내보내고,
파이(RP5)에서 torch 없이 돌릴 수 있도록 tokenizer.json 과 meta.json 을 함께 저장한다.

예)
    python 01_export_onnx.py --list
    python 01_export_onnx.py --preset tiny-sd-lcm --out models/tiny-sd-lcm
    python 01_export_onnx.py --preset sd15-lcm   --out models/sd15-lcm --height 512 --width 512
    python 01_export_onnx.py --repo Lykon/dreamshaper-8 --lora latent-consistency/lcm-lora-sdv1-5 \
        --sampler lcm --steps 4 --guidance 1.0 --out models/ds8-lcm
"""
from __future__ import annotations

import argparse
import inspect
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

# 후보 모델 프리셋 ---------------------------------------------------------------------
# sampler/steps/guidance 는 "그 모델이 의도한 기본 추론 설정"이며 생성 시 덮어쓸 수 있다.
PRESETS: dict[str, dict] = {
    # --- FP32 베이스라인(병목 파악용): 일반 SD, CFG 때문에 step 당 UNet 2회 ---
    "sd15": dict(repo="stable-diffusion-v1-5/stable-diffusion-v1-5", sampler="euler", steps=20, guidance=7.5,
                 note="SD 1.5 원본 (UNet 860M). RP5 에서는 '느린 기준선' 용도"),
    "tiny-sd": dict(repo="segmind/tiny-sd", sampler="euler", steps=20, guidance=7.5,
                    note="BK-SDM 방식 블록 제거 증류 (Segmind). SD1.5 계열 소형 UNet"),
    "small-sd": dict(repo="segmind/small-sd", sampler="euler", steps=20, guidance=7.5,
                     note="tiny-sd 보다 블록을 덜 제거한 버전"),
    "bk-sdm-tiny": dict(repo="nota-ai/bk-sdm-tiny", sampler="euler", steps=20, guidance=7.5,
                        note="BK-SDM-Tiny 원본 (Nota AI)"),
    # --- few-step (4~8 step, CFG 없음 → step 당 UNet 1회) ---
    "sd15-lcm": dict(repo="stable-diffusion-v1-5/stable-diffusion-v1-5", lora="latent-consistency/lcm-lora-sdv1-5",
                     sampler="lcm", steps=4, guidance=1.0, note="SD1.5 + LCM-LoRA 를 가중치에 병합"),
    "lcm-dreamshaper": dict(repo="SimianLuo/LCM_Dreamshaper_v7", sampler="lcm", steps=4, guidance=8.0,
                            note="LCM 정식 증류 모델 (guidance 가 w-embedding 으로 들어감)"),
    "tiny-sd-lcm": dict(repo="akameswa/lcm-tiny-sd", sampler="lcm", steps=4, guidance=1.0,
                        note="tiny-sd + 전용 LCM-LoRA 병합본 (개인 업로드 커뮤니티 모델 — 품질은 직접 확인 필요)"),
    # --- 1-step ---
    "sd-turbo": dict(repo="stabilityai/sd-turbo", sampler="euler", steps=1, guidance=0.0,
                     note="SD2.1 기반 ADD 증류. 1~4 step. 텍스트 인코더가 OpenCLIP ViT-H 라 더 큼"),
    "sdxs": dict(repo="IDKiro/sdxs-512-dreamshaper", sampler="euler", steps=1, guidance=0.0,
                 note="SDXS-512-DreamShaper: 소형 UNet + TAESD, 1-step (SD1.5 계열)"),
    "sdxs-0.9": dict(repo="IDKiro/sdxs-512-0.9", sampler="euler", steps=1, guidance=0.0,
                     note="SDXS-512-0.9: SD2.1-base 계열, 1-step"),
}
DEFAULT_TAESD = "madebyollin/taesd"  # SD1.x / SD2.x latent 공용 초소형 디코더


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true", help="프리셋 목록 출력 후 종료")
    p.add_argument("--preset", choices=sorted(PRESETS), help="후보 모델 프리셋")
    p.add_argument("--repo", help="HF repo id 또는 로컬 diffusers 디렉터리 (프리셋 대신/덮어쓰기)")
    p.add_argument("--out", help="출력 디렉터리 (기본: models/<preset>)")
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--lora", help="UNet 에 병합할 LoRA repo/경로 (예: latent-consistency/lcm-lora-sdv1-5)")
    p.add_argument("--lora-weight-name", help="LoRA 파일명이 여러 개일 때 지정")
    p.add_argument("--lora-scale", type=float, default=1.0)
    p.add_argument("--taesd", default=DEFAULT_TAESD,
                   help=f"추가로 내보낼 Tiny AutoEncoder repo (기본 {DEFAULT_TAESD}, 'none' 이면 생략)")
    p.add_argument("--vae-latent-size", type=int, default=0,
                   help="VAE 디코더를 이 latent 크기(정사각)로 내보냄 → 파이프라인이 자동으로 타일 디코딩. 0=UNet 과 동일")
    p.add_argument("--components", nargs="+", default=["text_encoder", "unet", "vae_decoder", "taesd_decoder"],
                   choices=["text_encoder", "unet", "vae_decoder", "taesd_decoder"])
    p.add_argument("--sampler", choices=["lcm", "euler", "euler_a"], help="meta.json 기본 sampler 덮어쓰기")
    p.add_argument("--steps", type=int, help="meta.json 기본 step 수 덮어쓰기")
    p.add_argument("--guidance", type=float, help="meta.json 기본 guidance scale 덮어쓰기")
    p.add_argument("--exporter", choices=["auto", "dynamo", "legacy"], default="auto",
                   help="torch.onnx exporter. auto: torch>=2.9 는 dynamo, 그 외 legacy(TorchScript)")
    p.add_argument("--opset", type=int, default=0, help="0=exporter 기본 (dynamo 18 / legacy 17)")
    p.add_argument("--no-verify", action="store_true", help="ORT 로 torch 출력과 비교하는 검증 생략")
    return p.parse_args()


def print_presets() -> None:
    print(f"{'preset':<16} {'repo':<46} {'sampler':<7} {'steps':>5} {'cfg':>4}  note")
    for k, v in PRESETS.items():
        repo = v["repo"] + (f" + {v['lora']}" if v.get("lora") else "")
        print(f"{k:<16} {repo:<46} {v['sampler']:<7} {v['steps']:>5} {v['guidance']:>4}  {v.get('note', '')}")


# --------------------------------------------------------------------------------------
# export 래퍼 (속성 이름 'm' 은 노드 이름 정규화에서 제거된다)
# --------------------------------------------------------------------------------------
def build_wrappers():
    import torch

    class TextEncoderWrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids):
            return self.m(input_ids=input_ids, return_dict=False)[0]

    class UNetWrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, sample, timestep, encoder_hidden_states):
            return self.m(sample, timestep, encoder_hidden_states, return_dict=False)[0]

    class UNetCondWrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, sample, timestep, encoder_hidden_states, timestep_cond):
            return self.m(sample, timestep, encoder_hidden_states, timestep_cond=timestep_cond, return_dict=False)[0]

    class VaeDecoderWrapper(torch.nn.Module):
        """UNet latent 를 그대로 받아 [-1,1] 이미지를 낸다 (scaling/shift 를 그래프에 포함)."""

        def __init__(self, m):
            super().__init__()
            self.m = m
            self.scaling = float(getattr(m.config, "scaling_factor", 1.0) or 1.0)
            self.shift = float(getattr(m.config, "shift_factor", 0.0) or 0.0)

        def forward(self, latent_sample):
            z = latent_sample / self.scaling + self.shift
            return self.m.decode(z, return_dict=False)[0]

    return TextEncoderWrapper, UNetWrapper, UNetCondWrapper, VaeDecoderWrapper


def pick_exporter(choice: str) -> str:
    import torch

    has_dynamo = "dynamo" in inspect.signature(torch.onnx.export).parameters
    if choice == "dynamo" and not has_dynamo:
        raise SystemExit("이 torch 버전에는 dynamo exporter 가 없습니다. --exporter legacy 를 쓰세요.")
    if choice != "auto":
        return choice
    major, minor = (int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
    return "dynamo" if has_dynamo and (major, minor) >= (2, 9) else "legacy"


def torch_export(module, args, input_names, output_names, raw_path: Path, exporter: str, opset: int) -> None:
    import torch

    params = inspect.signature(torch.onnx.export).parameters
    common = dict(input_names=input_names, output_names=output_names)
    with torch.no_grad():
        if exporter == "dynamo":
            kw = dict(opset_version=opset or 18, dynamo=True)
            if "external_data" in params:
                kw["external_data"] = True
            if "optimize" in params:
                kw["optimize"] = True
            torch.onnx.export(module, args, str(raw_path), **common, **kw)
        else:
            kw = dict(opset_version=opset or 17, do_constant_folding=True)
            if "dynamo" in params:
                kw["dynamo"] = False
            torch.onnx.export(module, args, str(raw_path), **common, **kw)


def export_component(name, module, args, input_names, output_names, dst: Path, exporter: str, opset: int,
                     verify: bool) -> dict:
    """ONNX export → 노드 이름 정규화 → 저장 → (선택) ORT 로 수치 검증."""
    import onnx
    import torch

    from rp5diff.graph_utils import normalize_node_names, onnx_total_size, save_onnx

    module.eval()
    t0 = time.time()
    with torch.no_grad():
        ref = module(*args).numpy()
    dst.parent.mkdir(parents=True, exist_ok=True)
    order = [exporter] + [e for e in ("dynamo", "legacy") if e != exporter]
    used = None
    with tempfile.TemporaryDirectory(dir=str(dst.parent)) as td:
        raw = Path(td) / "raw.onnx"
        last_err = None
        for exp in order:
            try:
                torch_export(module, args, input_names, output_names, raw, exp, opset)
                used = exp
                break
            except Exception as e:  # noqa: BLE001
                last_err = e
                print(f"  [warn] {name}: {exp} exporter 실패 → 다른 exporter 시도 ({type(e).__name__}: {str(e)[:200]})")
                for f in Path(td).iterdir():
                    f.unlink()
        if used is None:
            raise RuntimeError(f"{name} export 실패") from last_err
        model = onnx.load(str(raw))  # 외부 데이터 포함 로드
        scoped = normalize_node_names(model, wrapper_attr="m")
        external = save_onnx(model, dst)
        n_nodes = len(model.graph.node)
        del model
    info = {
        "file": str(dst),
        "exporter": used,
        "nodes": n_nodes,
        "scoped_nodes": scoped,
        "size_mb": round(onnx_total_size(dst) / 1e6, 1),
        "external_data": external,
        "params_m": round(sum(p.numel() for p in module.parameters()) / 1e6, 2),
        "export_sec": round(time.time() - t0, 1),
    }
    if verify:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
        feed = {i.name: a.numpy() for i, a in zip(sess.get_inputs(), args)}
        out = sess.run(None, feed)[0]
        del sess
        info["verify_max_abs_diff"] = float(np.abs(out - ref).max())
        info["verify_ref_abs_max"] = float(np.abs(ref).max())
    print(f"  {name:<14} {info['size_mb']:>9.1f} MB  params={info['params_m']:>7.2f}M  nodes={n_nodes:>5} "
          f"exporter={used}  " + (f"max|ORT-torch|={info['verify_max_abs_diff']:.2e}" if verify else ""))
    return info


def save_tokenizer(tokenizer, out_dir: Path, repo: str) -> None:
    """tokenizers 라이브러리만으로 읽을 수 있는 tokenizer.json 을 보장한다."""
    tdir = out_dir / "tokenizer"
    tokenizer.save_pretrained(str(tdir))
    if (tdir / "tokenizer.json").exists():
        return
    # 구버전 transformers 의 slow CLIPTokenizer → fast 로 변환
    from transformers import CLIPTokenizerFast

    try:
        fast = CLIPTokenizerFast.from_pretrained(str(tdir))
    except Exception:  # noqa: BLE001
        fast = CLIPTokenizerFast.from_pretrained(repo, subfolder="tokenizer")
    fast.save_pretrained(str(tdir))
    if not (tdir / "tokenizer.json").exists():
        raise RuntimeError("tokenizer.json 을 만들지 못했습니다. transformers 를 업데이트해 보세요.")


def check_tokenizer(tokenizer, out_dir: Path, meta: dict) -> None:
    from rp5diff.pipeline import load_tokenizer, tokenize

    tok = load_tokenizer(out_dir, meta)
    samples = [
        "a photo of an astronaut riding a horse on mars",
        "Self-portrait oil painting, a beautiful cyborg with golden hair, 8k",
        "",
        "a very long prompt " * 30,
    ]
    L = meta["text"]["max_length"]
    bad = 0
    for s in samples:
        ref = np.asarray(tokenizer(s, padding="max_length", max_length=L, truncation=True)["input_ids"])
        mine = tokenize(tok, s)[0]
        if ref.shape != mine.shape or not np.array_equal(ref, mine):
            bad += 1
    if bad:
        print(f"  [warn] tokenizers 경로와 transformers 토크나이저 결과가 {bad}/{len(samples)} 개 프롬프트에서 다릅니다. "
              "pad_token 설정이나 transformers 버전을 확인하세요.")
    else:
        print("  tokenizer      OK (tokenizers 단독 결과 == transformers 결과)")


def default_sampling(pipe, args, preset: dict) -> dict:
    sch = pipe.scheduler
    cls = type(sch).__name__
    spacing = getattr(sch.config, "timestep_spacing", "leading")
    cond_dim = getattr(pipe.unet.config, "time_cond_proj_dim", None)
    lora = (args.lora or preset.get("lora") or "").lower()
    if preset:
        d = dict(sampler=preset["sampler"], steps=preset["steps"], guidance_scale=preset["guidance"])
    elif cond_dim:
        d = dict(sampler="lcm", steps=4, guidance_scale=8.0)
    elif "lcm" in lora or cls == "LCMScheduler":
        d = dict(sampler="lcm", steps=4, guidance_scale=1.0)
    elif spacing == "trailing":
        d = dict(sampler="euler", steps=1, guidance_scale=0.0)  # turbo 류로 추정
    else:
        d = dict(sampler="euler", steps=20, guidance_scale=7.5)
    if args.sampler:
        d["sampler"] = args.sampler
    if args.steps:
        d["steps"] = args.steps
    if args.guidance is not None:
        d["guidance_scale"] = args.guidance
    return d


def main() -> None:
    args = parse_args()
    if args.list:
        print_presets()
        return
    preset = PRESETS.get(args.preset, {}) if args.preset else {}
    repo = args.repo or preset.get("repo")
    if not repo:
        raise SystemExit("--preset 또는 --repo 가 필요합니다. (--list 로 프리셋 확인)")
    lora = args.lora or preset.get("lora")
    out_dir = Path(args.out or f"models/{args.preset or Path(repo).name}")
    if args.height % 8 or args.width % 8:
        raise SystemExit("height/width 는 8 의 배수여야 합니다.")

    import diffusers
    import torch
    from diffusers import AutoencoderTiny, DiffusionPipeline

    torch.manual_seed(0)
    exporter = pick_exporter(args.exporter)
    print(f"[1/4] 파이프라인 로드: {repo}" + (f"  (+LoRA {lora})" if lora else ""))
    pipe = DiffusionPipeline.from_pretrained(repo, torch_dtype=torch.float32, safety_checker=None)
    for attr in ("unet", "text_encoder", "tokenizer", "vae", "scheduler"):
        if getattr(pipe, attr, None) is None:
            raise SystemExit(f"이 파이프라인에는 '{attr}' 가 없습니다. SD1.x/2.x 계열(UNet) 모델만 지원합니다.")
    if getattr(pipe, "text_encoder_2", None) is not None:
        raise SystemExit("SDXL 계열(텍스트 인코더 2개)은 이 스크립트 범위 밖입니다.")
    if lora:
        kw = {"weight_name": args.lora_weight_name} if args.lora_weight_name else {}
        pipe.load_lora_weights(lora, **kw)
        pipe.fuse_lora(lora_scale=args.lora_scale)
        pipe.unload_lora_weights()
        print(f"      LoRA 병합 완료 (scale={args.lora_scale})")

    unet, text_encoder, vae, tokenizer = pipe.unet.eval(), pipe.text_encoder.eval(), pipe.vae.eval(), pipe.tokenizer
    TextW, UNetW, UNetCondW, VaeW = build_wrappers()

    with torch.no_grad():
        probe = VaeW(vae)(torch.zeros(1, unet.config.in_channels, 8, 8))
    vae_scale = probe.shape[-1] // 8
    h, w = args.height // vae_scale, args.width // vae_scale
    hidden = int(text_encoder.config.hidden_size)
    max_len = int(getattr(tokenizer, "model_max_length", 77))
    max_len = 77 if max_len > 1024 else max_len
    cond_dim = getattr(unet.config, "time_cond_proj_dim", None)
    lat_ch = int(unet.config.in_channels)
    if lat_ch != 4:
        raise SystemExit(f"UNet in_channels={lat_ch}: inpainting/특수 모델은 지원하지 않습니다.")

    sc = pipe.scheduler.config
    meta = {
        "format": "rp5diff-1",
        "source": {"preset": args.preset, "repo": repo, "lora": lora, "lora_scale": args.lora_scale if lora else None,
                   "pipeline_class": type(pipe).__name__, "scheduler_class": type(pipe.scheduler).__name__},
        "height": args.height,
        "width": args.width,
        "latent_channels": lat_ch,
        "vae_scale_factor": vae_scale,
        "text": {"max_length": max_len, "hidden_size": hidden,
                 "pad_token_id": int(tokenizer.pad_token_id), "pad_token": tokenizer.pad_token},
        "unet": {"time_cond_proj_dim": int(cond_dim) if cond_dim else None,
                 "params_m": round(sum(p.numel() for p in unet.parameters()) / 1e6, 2)},
        "scheduler": {
            "num_train_timesteps": int(sc.num_train_timesteps),
            "beta_start": float(sc.beta_start),
            "beta_end": float(sc.beta_end),
            "beta_schedule": sc.beta_schedule,
            "prediction_type": getattr(sc, "prediction_type", "epsilon"),
            "original_inference_steps": int(getattr(sc, "original_inference_steps", 50) or 50),
            "timestep_scaling": float(getattr(sc, "timestep_scaling", 10.0) or 10.0),
        },
        "defaults": default_sampling(pipe, args, preset),
        "components": {},
        "export": {"torch": torch.__version__, "diffusers": diffusers.__version__, "exporter": exporter,
                   "time": time.strftime("%Y-%m-%d %H:%M:%S")},
    }
    if meta["scheduler"]["beta_schedule"] not in ("scaled_linear", "linear"):
        raise SystemExit(f"beta_schedule={meta['scheduler']['beta_schedule']} 는 지원하지 않습니다.")

    out_dir.mkdir(parents=True, exist_ok=True)
    prev_meta = {}
    if (out_dir / "meta.json").exists():  # 일부 컴포넌트만 다시 내보낼 때 기존 정보 유지
        prev_meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
        meta["components"] = dict(prev_meta.get("components", {}))

    print(f"[2/4] 토크나이저 저장 → {out_dir / 'tokenizer'}")
    save_tokenizer(tokenizer, out_dir, repo)
    check_tokenizer(tokenizer, out_dir, meta)

    print(f"[3/4] ONNX export (exporter={exporter}, {args.width}x{args.height}px → latent {w}x{h})")
    verify = not args.no_verify
    report = {}
    if "text_encoder" in args.components:
        ids = torch.as_tensor(tokenizer("a photo of a cat", padding="max_length", max_length=max_len,
                                        truncation=True)["input_ids"], dtype=torch.int64)[None]
        dst = out_dir / "text_encoder" / "model.onnx"
        report["text_encoder"] = export_component("text_encoder", TextW(text_encoder), (ids,), ["input_ids"],
                                                  ["last_hidden_state"], dst, exporter, args.opset, verify)
        meta["components"]["text_encoder"] = "text_encoder/model.onnx"

    if "unet" in args.components:
        sample = torch.randn(1, lat_ch, h, w)
        t = torch.tensor([999], dtype=torch.int64)
        ehs = torch.randn(1, max_len, hidden)
        dst = out_dir / "unet" / "model.onnx"
        if cond_dim:
            wemb = torch.randn(1, int(cond_dim))
            report["unet"] = export_component(
                "unet", UNetCondW(unet), (sample, t, ehs, wemb),
                ["sample", "timestep", "encoder_hidden_states", "timestep_cond"], ["out_sample"],
                dst, exporter, args.opset, verify)
        else:
            report["unet"] = export_component(
                "unet", UNetW(unet), (sample, t, ehs), ["sample", "timestep", "encoder_hidden_states"],
                ["out_sample"], dst, exporter, args.opset, verify)
        meta["components"]["unet"] = "unet/model.onnx"

    vh, vw = (args.vae_latent_size, args.vae_latent_size) if args.vae_latent_size else (h, w)
    if "vae_decoder" in args.components:
        lat = torch.randn(1, lat_ch, vh, vw)
        dst = out_dir / "vae_decoder" / "model.onnx"
        report["vae_decoder"] = export_component("vae_decoder", VaeW(vae), (lat,), ["latent_sample"], ["sample"],
                                                 dst, exporter, args.opset, verify)
        report["vae_decoder"]["class"] = type(vae).__name__
        meta["components"]["vae_decoder"] = "vae_decoder/model.onnx"

    if "taesd_decoder" in args.components and args.taesd.lower() != "none":
        if isinstance(vae, AutoencoderTiny):
            print("  taesd_decoder  (파이프라인의 VAE 가 이미 Tiny AutoEncoder 이므로 생략)")
        else:
            taesd = AutoencoderTiny.from_pretrained(args.taesd, torch_dtype=torch.float32).eval()
            lat = torch.randn(1, lat_ch, vh, vw)
            dst = out_dir / "taesd_decoder" / "model.onnx"
            report["taesd_decoder"] = export_component("taesd_decoder", VaeW(taesd), (lat,), ["latent_sample"],
                                                       ["sample"], dst, exporter, args.opset, verify)
            meta["components"]["taesd_decoder"] = "taesd_decoder/model.onnx"

    for key in ("text_encoder", "unet", "vae_decoder"):
        if key not in meta["components"]:
            raise SystemExit(f"'{key}' 가 한 번도 export 되지 않았습니다. --components 에 포함하세요.")
    meta["export"]["report"] = {**prev_meta.get("export", {}).get("report", {}), **report}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[4/4] 완료 → {out_dir}")
    print(f"      기본 추론 설정: {meta['defaults']}")
    if verify:
        for k, r in report.items():
            rel = r["verify_max_abs_diff"] / max(r["verify_ref_abs_max"], 1e-12)
            if rel > 1e-2:
                print(f"  [warn] {k}: ORT 와 torch 출력 차이가 큽니다 (상대오차 {rel:.1e}). export 를 확인하세요.")
    print("      다음 단계: python 05_generate.py --model-dir", out_dir, '--prompt "a photo of a cat"')


if __name__ == "__main__":
    main()
