# Experiment plan: running a quantized diffusion model on a Raspberry Pi 5

> Written at the start of the project. Later, the main model became SDXS-512 and the Pi turned out to have 2 GB of RAM. See [README.md](README.md) for the results.

For code usage, see [README.md](README.md). This document sets out what to do, in what order, and what to keep.
The numeric targets and the schedule are proposals; adjust them to the course schedule.

## 1. Goals and success criteria

| | Goal | How it is judged |
|---|---|---|
| Primary goal | Generate one 512 px image on the RP5 alone within tens of seconds | Total time from `06_benchmark.py` (excluding loading) |
| Quality | After quantization, the images should look the same as FP32 | Comparison grid, PSNR against FP32, change in CLIP score |
| Memory | Run within 8 GB without swap; know the peak of each stage | Peak RSS per stage |
| Understanding | Explain with numbers how quantization affects quality, speed and memory | Tables and figures from experiments E2–E10 below |

Even if the primary goal is missed, showing per layer where the time goes meets the purpose of the assignment.

## 2. Model choice

Use three models with different structures. With only one model, you cannot tell whether a result is a property of that model or a general effect.

| Role | Preset | Why | Fallback |
|---|---|---|---|
| Main (quantization experiments) | `tiny-sd-lcm` | Small UNet with 4 steps; with several steps, the sensitivity per timestep can be studied too | `lcm-dreamshaper` if the quality is poor |
| Speed candidate | `sdxs` | One step with TAESD; the most likely to meet the primary goal | `sd-turbo` |
| Large-UNet baseline | `sd15-lcm` or `lcm-dreamshaper` | Shows the largest FP32 vs INT8 differences in memory and speed | Skip if the PC does not have enough RAM |

First, check the FP32 images of the three models by eye on the PC. If the images look wrong here, the problem is before quantization.

## 3. Schedule (assuming 4 weeks)

| Week | Tasks | Done when |
|---|---|---|
| 1 | Set up the PC and the Pi, export the three models, check the FP32 images, FP32 baseline on the Pi (E1) | An fp32 row per model in `results/summary.csv`, per-layer profiles |
| 2 | Collect calibration data, sensitivity analysis (E3), quantization per preset (E2), quality evaluation on the PC, speed on the Pi | Draft table of quality, speed and size per preset |
| 3 | Detailed experiments (E4–E8), memory experiment (E9), per-layer analysis (E10) | Drafts of all figures |
| 4 | Demo (`app.py`), video (optional, E12), report, fill in missing measurements | Working demo, report |

## 4. Experiments

| ID | Question | How | Output |
|---|---|---|---|
| E1 | Where is the FP32 bottleneck (UNet step / VAE / loading, which layers)? | `06_benchmark.py --tag fp32 --profile`, once with the VAE and once with `taesd_decoder` | Step time per model, RSS, `fp32.unet.layers.csv` |
| E2 | How do quality and speed change with the preset (full / mixed / conservative)? | `03_quantize.py --preset ...` → `07_evaluate.py`, `06_benchmark.py` | Table of quality, speed and size; comparison grid |
| E3 | Which layers are sensitive to quantization, and what share of the compute can run in INT8? | `04_sensitivity.py --group-by kind --cumulative`, `--group-by block` | Sensitivity ranking, cumulative curve |
| E4 | Effect of the detailed quantization settings | `--act-type qint8/quint8`, `--no-per-channel`, `--calib-method`, `--calib-samples 16/64/128` | SQNR and speed per setting |
| E5 | How much quality does W4A8 lose, and which layers kept at 8 bits recover it? | `--weight-bits 4`, `--w4-keep8-kinds ...` | Quality difference against W8, theoretical size |
| E6 | Is it worth quantizing the text encoder and the decoder too? | `--component text_encoder --mode dynamic`, `--component taesd_decoder --preset full` | Size saving and quality change |
| E7 | Effect of runtime options | `--threads 1/2/3/4`, `--no-arena`, `--low-mem`, `--opt-level` | Thread scaling, memory–speed trade-off |
| E8 | Effect of resolution and number of steps | `01_export_onnx.py --height 384 --width 384`, `--steps 1/2/4/8` | Time and quality curves |
| E9 | How much DRAM is needed for full speed, and how much does quantization lower that point? | `10_mem_sweep.py --limits ...` (FP32 and INT8) | Latency against memory budget |
| E10 | Why does the INT8 gain differ per layer? | `09_analyze_layers.py --fp32 ... --int8 ...` | Gain per kind, compute / memory term breakdown, `layer_table.csv` |
| E11 (optional) | Comparison with other runtimes | Install stable-diffusion.cpp or similar separately and measure with the same model and settings | Runtime comparison table |
| E12 (optional) | Short video | `08_make_video.py` | GIF |

E2 and E3 are a pair: the E3 ranking sets `--exclude-top-k`, and that result is added to the E2 table as one row.

## 5. Improvement ideas (in order of expected effect)

1. **Switch to the TAESD decoder.** The fewer the steps, the larger the share of VAE decoding. Try this first.
2. **Sensitivity-based mixed precision.** Keep in FP32 only the groups that are sensitive but cheap (E3).
3. **Better calibration.** Number of samples, percentile, prompt variety. If minmax is pulled by outliers, try percentile.
4. **Compare activation types and per-channel settings** (E4). Pick the combination that is actually fast on the Pi.
5. **384 px with simple upscaling.** A fallback if 512 px exceeds the target time.
6. **Threads, power and heat.** Performance governor; a cooler is required. Reducing measurement variance is itself an improvement.
7. **Shorter loading.** Save and reuse the graph optimized by ONNX Runtime (not implemented; for how fast the demo feels).
8. **Other runtimes.** An ONNX Runtime build with the XNNPACK execution provider, ncnn, stable-diffusion.cpp (E11).

## 6. Tables and figures for the report

- Table 1. FP32 baseline per model (step time, total, loading, peak RSS, file size): E1
- Figure 1. Time breakdown of one UNet run (per op type, per kind): E1, E10
- Figure 2. Sensitivity ranking and cumulative quantization curve: E3
- Table 2. Quality (PSNR, CLIP), speed and size per quantization setting: E2, E4, E5
- Figure 3. Image comparison grid per setting (`eval/.../grid.png`): E2
- Table 3. Memory: peak per stage and latency per memory budget: E7, E9
- Limitations and open problems: sample size of the quality metrics, numerical differences between the PC and the Pi, W4 being a simulation

## 7. Risks

| Risk | Mitigation |
|---|---|
| The community model (`tiny-sd-lcm`) has low quality | Switch to `lcm-dreamshaper`; check the FP32 images in week 1 |
| Not enough PC RAM to convert and quantize the large UNet | Continue with the two small models; only measure FP32 for the large one |
| The INT8 speed gain is smaller than expected | That is a result, not a failure. Use E10 to show the cause (Q/DQ boundaries, normalizations left in FP32) |
| Images collapse after quantization | Mitigate in this order: `--preset conservative`, `--exclude-top-k`, percentile calibration |
| Measurements fluctuate because of heat or power | Cooler, rated power supply, `--cooldown`, check `throttled` |
| Too few samples for FID | Use PSNR, CLIP and grids as the main metrics and FID only for reference |

## 8. What to keep for after the term

The direction will be decided after the final exam. Keep the following from now on so that it can support that decision.

- All of `results/`, plus `layer_table.csv`, `sensitivity.*.json` and `model.<tag>.json` (for all three models)
- A record of the measurement environment: OS and onnxruntime versions, cooler and power supply, swap location (the `system` entry of `<tag>.json` plus notes)
- A list of results that differed from expectations, especially:
  1. How much the INT8 gain differs by layer kind or resolution stage (E10)
  2. How well a "compute term + memory-movement term" model explains the measurements (R² of E10)
  3. How the point where performance drops as the memory budget shrinks depends on the quantization setting (E9)
