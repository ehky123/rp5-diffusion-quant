# rp5-diffusion-quant

Course project code for running a quantized text-to-image diffusion model on a Raspberry Pi 5 CPU (Cortex-A76 × 4, no GPU acceleration).
The heavy work (ONNX export, calibration, quantization, quality evaluation) runs on a PC. The Pi runs inference and measurements with only `onnxruntime`, `numpy` and `tokenizers`.

The experiment plan is in [PLAN.md](PLAN.md).

## Results

Measured on a Raspberry Pi 5 with **2 GB of RAM** (aarch64, onnxruntime 1.32, 4 threads), with SDXS-512 (one step, 512 × 512, TAESD decoder).
Speed and memory numbers come from the Pi only; numbers measured on x86 are not used as results.

- **FP32 does not fit.** The process is killed (out of memory): the FP32 weights alone are 1.76 GB, more than the 1.7 GB available.
- **INT8 runs in 4.75 s per image with 707 MB peak memory** (UNet 2.27 s, decoder 2.40 s, text encoder 0.07 s).
  - Setting: INT8 UNet (`int8-mixed-xup2sc`), dynamic-INT8 text encoder, FP32 TAESD decoder, `--low-mem --no-arena`.
  - Median of 3 runs after one warm-up run. Provisional: the chip went above 80 °C during the runs.
  - The INT8 text encoder changes the image layout compared with FP32; its quality has not been evaluated yet.

Image quality, measured on an x86 server (CPU execution provider, 24 prompts × 2 seeds = 48 images, higher is better):

| SDXS-512 UNet | CLIP score |
|---|---|
| FP32 | 34.00 |
| INT8, all layers | 29.56 (mosaic-like noise) |
| INT8, all layers, skip-connection conv split | 33.60 |
| INT8 mixed, skip-connection conv split | 33.94 |
| INT4 weights (simulated by fake-quantizing the weights), INT8 activations, mixed, two skip-connection convs in FP32 | 32.06 (smeared texture) |
| INT8 mixed, two skip-connection convs kept in FP32 (`int8-mixed-xup2sc`, used for the Pi timing) | 33.97 |

- Why the plain INT8 UNet breaks: in the UNet up blocks, a 1×1 shortcut conv takes the concatenation of a deep feature and a skip feature whose value ranges differ widely (about ±50 against ±4 in `up_blocks.2`), and one 8-bit scale has to cover both. [`tools/split_shortcut.py`](tools/split_shortcut.py) splits that conv into two convs, one per input part. This is the same computation in FP32, and after quantization each part gets its own scale.
- "Mixed" keeps the timestep-embedding path, `conv_in` / `conv_out` and the weight-free attention MatMuls in FP32 (see [Quantization options](#quantization-options)).
- These scores come from the server. Pi and server INT8 images have the same layout but differ in detail, so the scores are a proxy for the Pi.

Photo to image (INT8 ControlNet): ControlNet 747 MB → 215 MB, UNet with ControlNet inputs 1,265 MB → 352 MB.

Video to image, frame by frame on the Pi (`12_video_style.py`: INT8 ControlNet + INT8 UNet kept loaded, `--no-arena`, 12 frames per run, three runs):
- **About 7 s per frame** (medians 6.98, 7.12 and 7.20 s after the first frame), **peak memory 1.06–1.08 GB**.
- The first frame takes 13.3–13.6 s, of which 7.1–7.4 s is model loading. Per frame: ControlNet 1.0–1.4 s, UNet with ControlNet 3.5–4.3 s, decoder 2.4–3.2 s.
- Provisional: the chip reached 87–88 °C and frame times grew from about 6.0 s to 7.3 s as it heated up.
- Not real time: 30 frames per second would need over 200 times the speed. Each frame is drawn separately, so details change from frame to frame, and busy outlines (for example several riders seen from horseback) turn into odd ribbon-like shapes. Scenes with simple outlines, such as mountain ridges, work best.

## Repository layout

| Path | Runs on | What it does |
|---|---|---|
| `01_export_onnx.py` | PC | diffusers model → fixed-shape ONNX (text_encoder / unet / vae_decoder / taesd_decoder), LoRA merging, `meta.json` |
| `02_collect_calib.py` | PC | Runs the FP32 pipeline and saves the UNet inputs of every step (calibration data) |
| `03_quantize.py` | PC | PTQ: static INT8 (QDQ) / dynamic INT8 / mixed-precision presets / W4A8 simulation |
| `04_sensitivity.py` | PC | Sensitivity (SQNR) and share of compute per layer group, cumulative quantization curve |
| `05_generate.py` | Pi, PC | Image generation CLI |
| `06_benchmark.py` | Pi | Step time, peak RSS per stage, temperature and throttling, per-layer time with `--profile` |
| `07_evaluate.py` | PC | PSNR against FP32, CLIP score, FID, comparison grid image |
| `08_make_video.py` | Pi, PC | Latent-interpolation GIF (optional video task) |
| `09_analyze_layers.py` | PC, Pi | Measured per-layer time × MACs, weight and activation sizes → INT8 gain per layer kind, compute / memory term breakdown |
| `10_mem_sweep.py` | Pi | Benchmark under different cgroup memory limits |
| `11_export_controlnet.py` | PC | Exports the ControlNet and the UNet with residual inputs to ONNX (for `05_generate.py --photo`) |
| `12_video_style.py` | Pi, PC | Converts a short video into a style frame by frame (outlines → ControlNet + UNet, same seed for every frame) and writes animated GIFs and a `run.json` with timings |
| `app.py` | Pi | Gradio demo |
| `rp5diff/` | – | NumPy samplers (LCM / Euler), ONNX Runtime pipeline, graph and quantization utilities, memory and temperature monitoring |
| `bundle/` | Pi | Scripts for the 2 GB Pi: text → image (`pi_draw.sh`), photo → image (`pi_photo.sh`), video → animation (`pi_video.sh`), photo and video upload from a phone with a results page (`pi_upload.py`), measurement runs (`pi_measure_*.sh`), images for the evaluation prompts (`pi_gallery.sh`), and the lists of files to copy to the Pi |
| `tools/` | PC | `split_shortcut.py` (skip-connection conv split), `group_image_probe.py` (quantize one node group and render images), `compare_sheet.py` (one-page comparison sheet from `07_evaluate.py` output) |
| `tests/` | PC | Checks that the samplers and the pipeline match diffusers |
| `prompts/` | – | Calibration and evaluation prompts |

## Setup

```bash
# PC
pip install -r requirements-pc.txt
# Raspberry Pi 5 (64-bit OS)
python -m venv ~/venv && source ~/venv/bin/activate
pip install -r requirements-pi.txt
```

## Workflow (example: tiny-sd-lcm)

```bash
python 01_export_onnx.py --list                      # list the presets

# ---------- PC ----------
python 01_export_onnx.py --preset tiny-sd-lcm --out models/tiny-sd-lcm
python 05_generate.py   --model-dir models/tiny-sd-lcm --prompt "a corgi on the beach"   # FP32 check
python 02_collect_calib.py --model-dir models/tiny-sd-lcm
python 04_sensitivity.py   --model-dir models/tiny-sd-lcm --cumulative
python 03_quantize.py --model-dir models/tiny-sd-lcm                       # → unet/model.int8-mixed.onnx
python 03_quantize.py --model-dir models/tiny-sd-lcm --preset full         # → int8-full, for comparison
python 03_quantize.py --model-dir models/tiny-sd-lcm --weight-bits 4       # → w4a8-mixed (simulation)
python 03_quantize.py --model-dir models/tiny-sd-lcm --component text_encoder --mode dynamic
python 07_evaluate.py --model-dir models/tiny-sd-lcm --seeds 2 --clip --out eval/tiny-sd-lcm \
    --variants fp32=unet/model.onnx int8-mixed=unet/model.int8-mixed.onnx int8-full=unet/model.int8-full.onnx \
               int8-taesd=unet/model.int8-mixed.onnx@taesd_decoder

# ---------- copy to the Pi (without intermediate files) ----------
rsync -av --exclude calib --exclude '*.pre.onnx*' --exclude 'calib_cache*' models/tiny-sd-lcm pi@<IP>:~/rp5/models/

# ---------- RP5 ----------
python 06_benchmark.py --model-dir models/tiny-sd-lcm --threads 4 --tag fp32 --profile
python 06_benchmark.py --model-dir models/tiny-sd-lcm --threads 4 --tag int8-mixed-taesd --profile \
    --unet unet/model.int8-mixed.onnx --vae-decoder taesd_decoder
python 09_analyze_layers.py --model models/tiny-sd-lcm/unet/model.onnx \
    --fp32 results/fp32.unet.layers.csv --int8 results/int8-mixed-taesd.unet.layers.csv
python app.py --model-dir models/tiny-sd-lcm --unet unet/model.int8-mixed.onnx --vae-decoder taesd_decoder --threads 4
```

For SDXS-512 the steps are the same with `--preset sdxs` and `--model-dir models/sdxs`. To apply the skip-connection split before quantizing:

```bash
python tools/split_shortcut.py --model-dir models/sdxs                     # → unet/model.split.onnx
python 03_quantize.py --model-dir models/sdxs --input unet/model.split.onnx --preset mixed --tag int8-mixed-split
```

## Model presets

| Preset | Hugging Face repository | Default inference | Role |
|---|---|---|---|
| `sd15` | stable-diffusion-v1-5/stable-diffusion-v1-5 | Euler 20 steps, CFG 7.5 | Slow FP32 baseline |
| `tiny-sd`, `small-sd` | segmind/tiny-sd, segmind/small-sd | Euler 20 steps, CFG 7.5 | Small-UNet baseline |
| `bk-sdm-tiny` | nota-ai/bk-sdm-tiny | Euler 20 steps, CFG 7.5 | Small-UNet baseline |
| `sd15-lcm` | SD1.5 + latent-consistency/lcm-lora-sdv1-5 (merged) | LCM 4 steps | Few-step, large UNet |
| `lcm-dreamshaper` | SimianLuo/LCM_Dreamshaper_v7 | LCM 4 steps, guidance 8 (w-embedding) | Few-step, properly distilled |
| `tiny-sd-lcm` | akameswa/lcm-tiny-sd | LCM 4 steps | Small and few-step (community upload, check the quality) |
| `sd-turbo` | stabilityai/sd-turbo | Euler 1 step | One step, large text encoder |
| `sdxs`, `sdxs-0.9` | IDKiro/sdxs-512-dreamshaper, IDKiro/sdxs-512-0.9 | Euler 1 step | One step, small |

For a model that is not a preset, use `--repo <id or local path> [--lora ...] --sampler ... --steps ... --guidance ...`.
Only the SD1.x / SD2.x family (UNet, one text encoder) is supported. Check each model's license on its model card.

## Quantization options

Layers are classified by name (`rp5diff/graph_utils.py`).

| kind | Meaning | mixed | conservative |
|---|---|---|---|
| `attn_matmul` | MatMul without weights (Q·Kᵀ, softmax·V) | FP32 | FP32 |
| `time_emb` | Timestep-embedding path | FP32 | FP32 |
| `io_conv` | conv_in / conv_out | FP32 | FP32 |
| `attn_self`, `attn_cross`, `attn_ff` | Linear layers in attention | INT8 | FP32 |
| `attn_proj`, `res_conv`, `resample` | Projection conv, ResNet conv, down/upsampler | INT8 | INT8 |

- `--preset full` quantizes everything. When the attention products are 8-bit as well, ONNX Runtime also fuses Softmax into integer ops, and quality can drop sharply. Use it as the comparison that shows why mixed precision is needed.
- `--sensitivity <json> --exclude-top-k K` additionally keeps the K most sensitive groups in FP32.
- `--weight-bits 4` is a **simulation**. Weights are snapped to a per-channel 4-bit grid (MSE clipping) and then run as INT8. It shows the quality impact, but the file size and speed are the same as INT8 (the theoretical size is recorded in the json). ONNX Runtime re-quantizes MatMul / Gemm weights per tensor to 8 bits, which adds a small extra error.
- Each result writes `model.<tag>.json` with the settings, size, quantized share of compute and SQNR against FP32.

## Measurement rules

- Use an active cooler and the rated power supply (5 V 5 A), and check the temperature and `throttled` values printed by `06_benchmark.py`. Discard a run if `throttled` is not `0x0`.
- Always use `--threads 4 --warmup 1 --runs 3` or more, the same prompt and seed, and a different `--tag` for each setting.
- Close other programs (browser, desktop). If possible, log in over SSH and run headless.
- Keep the whole `results/` folder (`*.json`, `summary.csv`, `*.layers.csv`).

## Quick check (1–2 minutes)

```bash
bash tests/smoke_test.sh        # export → quantize → benchmark → evaluate on a tiny random-weight model
```

## What has been tested

- With tiny random-weight models of the SD structure (x86; torch 2.14, diffusers 0.43, transformers 5.23, onnxruntime 1.32):
  - The NumPy samplers (LCM / Euler / Euler-a) match the diffusers schedulers numerically (`tests/test_schedulers.py`).
  - The final image of the ONNX pipeline matches the diffusers pipeline, including CFG, one-step turbo and the LCM w-embedding (`tests/test_pipeline_parity.py`).
  - Export (dynamo and legacy exporters), LoRA merging, calibration, static / dynamic / mixed / W4 quantization, sensitivity analysis, benchmark and profiling, per-layer analysis, evaluation (PSNR, grid), GIF generation and tiled decoding run end to end.
- With real weights: SDXS-512, SD-Turbo and tiny-sd-lcm were exported to ONNX. The quantization study, the CLIP evaluation and the Pi runs above use SDXS-512.
- Photo and video upload page: both paths (frames taken in the browser, or the video file itself) were checked in a headless browser. On the Pi, three phone videos (iPhone `.mov`) went through the file path, with frames extracted by ffmpeg.
- Not tested yet: `app.py`, `10_mem_sweep.py`, FID, models over 2 GB (the external-data path for the SD1.5 FP32 UNet), and frame extraction in the iPhone browser (it failed and the page sent the file instead; the cause has not been looked into).

## Notes

- **PC memory**: exporting and quantizing an SD1.5-class UNet needs 2–3 times the model size in RAM (16 GB or more recommended). Start with a small model.
- **x86 vs ARM**: the pipeline sets `session.qdqisint8allowed=1` so that both build the same integer-kernel graph. On x86 CPUs without VNNI, integer multiplications can saturate, so quality measured on the PC can be slightly worse than on the Pi. Generate a few final images on the Pi itself to check.
- **Activation type**: the default is `qint8`, as ONNX Runtime recommends. Compare its speed with a `--act-type quint8` version on the Pi.
- **Models with CFG** (sd15, tiny-sd, …) call the UNet twice per step (batch size fixed to 1).
- **Tiled decoding** (`--vae-latent-size`) lowers peak memory, but each tile has its own normalization statistics, so the image differs from a full decode.
- **Exporter**: torch 2.9 or later uses the dynamo exporter, older versions the legacy (TorchScript) exporter. If one fails, the other is tried.
- The calibration cache (`calib_cache.*.json`) is used only by recent onnxruntime versions. Without it, calibration runs again every time.

## Demo on the Pi (SDXS-512, 2 GB)

All screen output is in English.

```bash
bash bundle/pi_draw.sh "A ironman mark42 standing alone"            # text → image
bash bundle/pi_draw.sh "a red fox in a snowy forest" ghibli         # 2nd argument: style
python bundle/pi_upload.py                                          # receive a photo from a phone (same Wi-Fi, open the printed address)
bash bundle/pi_photo.sh photos/phone_XXXX.jpg "a man sitting at a desk" ghibli   # photo → image
bash bundle/pi_video.sh photos/video_XXXX.mov "snowy mountains seen from a cable car" watercolor   # video → animated GIF
```

Photo to image uses a ControlNet (sketch). Only the outlines of the photo are used, so the layout is kept, while the content, color and style come from the prompt.
Describe what is in the photo in the prompt. Plain img2img did not work with the one-step model.

Video to image uses the same path for every frame of the first 3 seconds (4 frames per second). The upload page sends frames taken by the phone browser, or the video file itself when the browser cannot read it; a file needs ffmpeg on the Pi (`sudo apt install ffmpeg`). Results are in `out/video_<time>/` (`styled.gif`, `side_by_side.gif`, `run.json`, `log.txt`) and on the page `http://<pi address>:8000/results`. If the run is killed for lack of memory, use `LOWMEM=1 bash bundle/pi_video.sh ...` (slower).

Styles (the last argument): none, ghibli, anime, manga, cartoon, 3d, watercolor, oil, sketch, pixel, photo, cyberpunk.
