# rp5-diffusion-quant

Quantized text-to-image diffusion (SDXS-512, one step, 512 × 512) on a Raspberry Pi 5 CPU with 2 GB of RAM.
A PC does ONNX export, calibration, quantization and evaluation; the Pi runs inference with only `onnxruntime`, `numpy`, `tokenizers` and `pillow`.
Experiment plan: [PLAN.md](PLAN.md).

## Results

Speed and memory are measured on the Pi only (aarch64, onnxruntime 1.32, 4 threads, 2.4 GHz).

- **FP32 does not fit**: killed for lack of memory (weights 1.76 GB, about 1.7 GB free).
- **2.88 s per image, 713 MB peak**: INT8 + FP32 UNet `int8-mixed-xup2sc` 2.23 s, INT8 decoder 0.59 s, dynamic-INT8 text encoder 0.07 s (`--low-mem --no-arena`, median of 3 runs, no throttling, up to 76 °C).
- **Decoder precision**, same UNet and text encoder ([`bundle/pi_dec.sh`](bundle/pi_dec.sh)). FP16 does run as FP16 on the Pi (ONNX Runtime FP16 convolutions) but saves only 12 %; INT8 makes the decoder 3.9× faster at the same CLIP score (48 server images, FP32 text encoder):

  | Decoder | Decoder time | Per image | CLIP |
  |---|---|---|---|
  | FP32 | 2.29 s | 4.60 s | 33.97 |
  | FP16 ([`tools/to_fp16.py`](tools/to_fp16.py)) | 2.01 s | 4.41 s | 33.97 |
  | **INT8 (default)** | **0.59 s** | **2.88 s** | 34.01 |

- **Video, frame by frame: about 7 s per frame, 1.06–1.08 GB peak** (measured with the FP32 decoder; INT8 ControlNet + INT8 UNet kept loaded; three 12-frame runs, medians 6.98–7.20 s; the first frame adds about 7 s of model loading; provisional, up to 88 °C).

Layer-wise precision of the UNet, quality on an x86 server (CPU provider, CLIP score over 24 prompts × 2 seeds, higher is better):

![FP32, INT8 everywhere, INT4 + INT8 + FP32 and the adopted INT8 + FP32](docs/images/precision.jpg)

| UNet precision | INT8 / INT4 share of compute | Size | CLIP |
|---|---|---|---|
| FP32 | 0 % | 1,265 MB | 34.00 |
| INT8, all layers | 100 % | 318 MB | 29.56 (mosaic noise) |
| INT4 weights + INT8 activations + FP32 (simulated) | 96.1 % | 198 MB (theoretical) | 32.06 (smeared) |
| **INT8 + FP32 (adopted)** | 96.1 % | 352 MB | **33.97** |

- INT8 everywhere breaks because a 1×1 shortcut conv in `up_blocks.2` takes a concatenation of features with very different ranges (about ±50 vs ±4) under one 8-bit scale. Keeping those two convs in FP32 (or splitting them, [`tools/split_shortcut.py`](tools/split_shortcut.py): CLIP 33.60 at 100 % INT8) fixes it.
- FP32 is also kept for the timestep embedding, `conv_in` / `conv_out` and the weight-free attention MatMuls: 39 of 139 layers, 3.9 % of compute.
- Pi and server INT8 images share the layout but differ in detail, so server scores are a proxy for the Pi.

## Demos on the Pi

Scripts in `bundle/` print English only and use the INT8 decoder (`DEC=vae_decoder/model.onnx` for FP32).

```bash
bash bundle/pi_draw.sh "a girl having red curly hair"                       # text → image
python bundle/pi_upload.py                                                  # phone upload page (same Wi-Fi) + results page
bash bundle/pi_photo.sh photos/phone_XXXX.jpg "a christmas tree" photo     # photo → image
bash bundle/pi_video.sh photos/video_XXXX.mov "snowy mountains seen from a cable car" watercolor   # video → GIF
```

Styles (last argument): none, ghibli, anime, manga, cartoon, 3d, watercolor, oil, sketch, pixel, photo, cyberpunk.

**Text to image** (on the Pi, seed 0):

![Four images generated on the Pi](docs/images/text_to_image_pi.jpg)

**Photo to image**: the phone sends a photo to the Pi's upload page; the Pi extracts outlines and an INT8 ControlNet (SDXS sketch) redraws them. The layout comes from the photo, colour and style from the prompt, so the prompt must describe the photo. Plain img2img does not work with the one-step model. ControlNet 747 → 215 MB, UNet with ControlNet inputs 1,265 → 352 MB.

![Phone upload page, outlines and result](docs/images/photo_to_image_pi.jpg)

Same photo, one style word each (server preview):

![Input photo and six styles](docs/images/styles.jpg)

**Video to image**: the first 3 s at 4 frames per second, every frame with the same seed, written as GIFs plus `run.json` (timings, memory, temperature). The upload page sends frames taken in the phone browser, or the file itself (then the Pi needs `ffmpeg`). Not real time (about 200× too slow for 30 fps); details flicker between frames, and busy outlines (e.g. several people) turn into odd shapes. `LOWMEM=1` lowers memory if a run is killed.

<img src="docs/images/phone_video_upload.jpg" alt="Upload page on the phone after sending a video" height="320"> <img src="docs/images/video_to_image_pi.gif" alt="Banff clip, its outlines and the watercolor result, frame by frame" height="320">

## Repository layout

| Path | Runs on | What it does |
|---|---|---|
| `01_export_onnx.py` | PC | diffusers → fixed-shape ONNX (text encoder, UNet, VAE / TAESD decoder), LoRA merge, `meta.json` |
| `02_collect_calib.py` | PC | Saves the real UNet (or ControlNet) inputs of every step as calibration data |
| `03_quantize.py` | PC | Static / dynamic INT8, mixed-precision presets, W4A8 simulation |
| `04_sensitivity.py` | PC | Per-group sensitivity (SQNR) and share of compute |
| `05_generate.py` | Pi, PC | Text → image, `--photo` for photo → image, `--style` |
| `06_benchmark.py` | Pi | Timing, peak memory per stage, temperature, throttling, per-layer profile |
| `07_evaluate.py` | PC | PSNR vs FP32, CLIP score, comparison grid |
| `08_make_video.py` | Pi, PC | Latent-interpolation GIF |
| `09_analyze_layers.py` | PC, Pi | Per-layer time × MACs → INT8 gain per layer kind |
| `10_mem_sweep.py` | Pi | Benchmark under cgroup memory limits |
| `11_export_controlnet.py` | PC | ControlNet and the UNet with residual inputs → ONNX |
| `12_video_style.py` | Pi, PC | Video → style, frame by frame |
| `app.py` | Pi | Gradio demo |
| `rp5diff/` | – | NumPy samplers, ONNX Runtime pipeline, graph / quantization utilities, outline extraction, system monitor |
| `bundle/` | Pi | Wrappers for the 2 GB Pi, upload page, measurement runs, file lists to copy |
| `tools/`, `tests/`, `prompts/` | PC | Shortcut split, FP16 conversion and analysis helpers; parity tests vs diffusers; prompts |

## Setup

```bash
pip install -r requirements-pc.txt                                      # PC
python -m venv ~/venv && source ~/venv/bin/activate                     # Pi (64-bit OS)
pip install -r requirements-pi.txt
```

## Workflow (SDXS-512)

```bash
# PC
python 01_export_onnx.py --preset sdxs --out models/sdxs                 # --list shows the presets
python 02_collect_calib.py --model-dir models/sdxs
python 03_quantize.py --model-dir models/sdxs --exclude-regex '^up_blocks\.2\.resnets\.\d+\.conv_shortcut' --tag int8-mixed-xup2sc
python 03_quantize.py --model-dir models/sdxs --component text_encoder --mode dynamic
python 03_quantize.py --model-dir models/sdxs --component vae_decoder --preset full --tag int8-full
python 07_evaluate.py --model-dir models/sdxs --seeds 2 --clip --out eval/sdxs \
    --variants fp32=unet/model.onnx int8=unet/model.int8-mixed-xup2sc.onnx
# photo / video mode
python 11_export_controlnet.py --model-dir models/sdxs
python 02_collect_calib.py --model-dir models/sdxs --control
python 03_quantize.py --model-dir models/sdxs --component unet_ctrl --calib-dir models/sdxs/calib_ctrl \
    --exclude-regex '^up_blocks\.2\.resnets\.\d+\.conv_shortcut' --tag int8-mixed-xup2sc
python 03_quantize.py --model-dir models/sdxs --component controlnet --calib-dir models/sdxs/calib_ctrl

# copy code + models to the Pi: bundle/sdxs_files.txt lists what is needed
# Pi
python 06_benchmark.py --model-dir models/sdxs --threads 4 --low-mem --no-arena \
    --unet unet/model.int8-mixed-xup2sc.onnx --text-encoder text_encoder/model.dyn-int8.onnx \
    --vae-decoder vae_decoder/model.int8-full.onnx --tag int8
```

Other presets (`sd15`, `tiny-sd`, `bk-sdm-tiny`, `sd15-lcm`, `lcm-dreamshaper`, `tiny-sd-lcm`, `sd-turbo`, `sdxs-0.9`) follow the same steps; any SD1.x / SD2.x model works with `--repo`. Check each model's license.

## Quantization options

Layers are classified by name (`rp5diff/graph_utils.py`).

| kind | Meaning | mixed | conservative |
|---|---|---|---|
| `attn_matmul` | MatMul without weights (Q·Kᵀ, softmax·V) | FP32 | FP32 |
| `time_emb` | Timestep-embedding path | FP32 | FP32 |
| `io_conv` | conv_in / conv_out | FP32 | FP32 |
| `attn_self`, `attn_cross`, `attn_ff` | Attention linear layers | INT8 | FP32 |
| `attn_proj`, `res_conv`, `resample` | Projection, ResNet and resampling convs | INT8 | INT8 |

- `--preset full` quantizes everything (shows why mixed precision is needed). `--exclude-regex` / `--sensitivity ... --exclude-top-k K` keep more layers in FP32.
- `--weight-bits 4` is a simulation: weights snapped to a per-channel 4-bit grid, then run as INT8 (same file size and speed; the theoretical size is in the json).
- Every output writes `model.<tag>.json` (settings, size, quantized share of compute, SQNR vs FP32).

## Measuring on the Pi

- Active cooler and a 5 V 5 A supply; discard runs whose `throttled` is not `0x0`.
- `--threads 4 --warmup 1 --runs 3`, same prompt and seed, one `--tag` per setting; close other programs.

## Tests

- `bash tests/smoke_test.sh`: export → quantize → benchmark → evaluate on a tiny random-weight model (1–2 min).
- `tests/test_schedulers.py`, `tests/test_pipeline_parity.py`: NumPy samplers and the ONNX pipeline match diffusers. The ONNX ControlNet pipeline matches diffusers within 0.002 (0–1 scale).
- Not tested: `app.py`, `10_mem_sweep.py`, FID, models over 2 GB, and frame extraction in the iPhone browser (it fails; the page then sends the file).

## Notes

- `session.qdqisint8allowed=1` keeps x86 and ARM on the same integer-kernel graph; still check final images on the Pi.
- Models with CFG call the UNet twice per step (batch size 1).
- Export and quantization of an SD1.5-class UNet need 2–3× the model size in RAM.
