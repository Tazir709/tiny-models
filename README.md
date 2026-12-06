# tiny-models

A collection of small machine-learning models trained as a personal hobby. The project focuses on lightweight image restoration and upscaling, with more models and experiments planned for the future.

## About

This project currently includes two models designed for **2× upscaling of animated and illustrated images**. Both aim to provide fast image restoration and upscaling on older hardware, where larger models can be too slow for practical video processing.

The two architectures are:

- **U-Net:** The original model, included for comparison.
- **SRVGG:** A newer, lighter architecture designed to improve inference speed.

These are lightweight alternatives, not replacements for larger restoration models. Please don't expect Real-ESRGAN-level image quality.

The models have been trained and evaluated on animated-style content. Their performance on live-action images and video has not yet been verified.

### How it works

The models were trained using a modified, lighter version of the degradation pipeline from the [BasicSR](https://github.com/XPixelGroup/BasicSR) repository.

Training degradations include:

- JPEG compression
- Gaussian blur
- Gaussian noise
- Image resizing

The newer SRVGG model uses a lightweight residual architecture with PixelUnshuffle and PixelShuffle. Rather than reconstructing the entire image from scratch, it learns to predict corrections to a bicubic-upscaled input.

It generally works best with lower-quality inputs at native resolutions of 720p or below. As the input quality improves, the amount of correction the models have been trained to apply decreases. Consequently, already-clean images may see little improvement.

**Input dimensions must be divisible by 2.** Images that don't meet this requirement are padded by the inference script before processing.

## Examples

The following comparisons show the degraded input, the model's 2× output and the original high-resolution image.

**Input (JPEG quality 35) → Model output (2×) → Original**

<img width="1012" height="298" alt="cr-ai-tive-anime-8262987_tile" src="https://github.com/user-attachments/assets/6e6ec4a3-5d40-477d-a60f-a2cd5341c414" />

<img width="1012" height="298" alt="eleatell-ninja-7318576_tile" src="https://github.com/user-attachments/assets/d93c7e21-c749-45c6-b667-50a150412c97" />

<img width="1012" height="298" alt="jensenartofficial-girl-7628308_tile" src="https://github.com/user-attachments/assets/f041fe5d-f61f-483f-bf5d-ebbe5b47cf76" />

<img width="1012" height="298" alt="mimosaai-anime-8169104_tile" src="https://github.com/user-attachments/assets/fd0f3a32-b1b0-4e13-823a-53e78a63ee88" />

<img width="1012" height="298" alt="paulos-ai-generated-8619182_tile" src="https://github.com/user-attachments/assets/315bda12-fc19-471e-a99c-f8f39ddc8b7b" />

## Performance

All benchmarks were performed using an NVIDIA GTX 1660 SUPER.

Two model architectures were tested:

- **Original:** U-Net-based model (`unet.pt`).
- **New:** Lightweight SRVGG-inspired model (`SRVGG.pt`), using 32 channels and 3 residual blocks.

### GPU inference throughput

These timings measure model inference throughput only, excluding video decoding and encoding.

| Input → Output | Original U-Net | New SRVGG |
|---|---:|---:|
| 213×120 → 426×240 | 547.82 FPS | 1,688.35 FPS |
| 320×180 → 640×360 | 356.55 FPS | 784.11 FPS |
| 427×240 → 854×480 | 225.01 FPS | 457.36 FPS |
| 640×360 → 1280×720 | 113.90 FPS | 241.68 FPS |
| 960×540 → 1920×1080 | 53.57 FPS | 109.96 FPS |

These figures represent raw model throughput. Actual video processing is slower because decoding, frame preparation, data transfers and encoding introduce additional overhead.

### Video processing throughput

The following results measure complete video processing, including decoding, inference and encoding. Both models were tested using the same 15,327-frame video.

| Input → Output | Original U-Net | New SRVGG |
|---|---:|---:|
| 214×120 → 428×240 | 197.28 FPS | 442.35 FPS |
| 320×180 → 640×360 | 81.77 FPS | 243.81 FPS |
| 428×240 → 854×480 | 53.94 FPS | 142.74 FPS |
| 640×360 → 1280×720 | 20.89 FPS | 70.52 FPS |
| 960×540 → 1920×1080 | 11.83 FPS | 32.82 FPS |

Video processing performance depends on CPU performance, decoding and encoding speeds, and frame batching. A sufficiently capable CPU is important to keep up with the GPU, particularly at lower resolutions where inference is very fast.

Batching multiple frames can also help improve overall throughput.

*Note: Video resolutions may differ slightly from the standalone inference benchmarks to accommodate video encoding requirements.*

## Usage

The repository includes both trained model checkpoints, their model definitions and a basic inference script.

PyTorch with CUDA support is recommended for GPU acceleration.

### Select a model

The newer SRVGG model is selected by default, so you don't need to specify a model when using it:

```bash
python inference.py --input input.jpg --output output.png
```

To explicitly select SRVGG:

```bash
python inference.py --input input.jpg --output output.png --model SRVGG.pt
```

To use the original U-Net model:

```bash
python inference.py --input input.jpg --output output.png --model unet.pt
```

### Included checkpoints

| Checkpoint | Architecture | Description |
|---|---|---|
| `SRVGG.pt` | SRVGG-inspired | New default model |
| `unet.pt` | U-Net | Original model |

## Comparison

For reference, on the same hardware, I typically get around **0.3–0.5 FPS** when running Real-ESRGAN on 480p input.

These projects serve different purposes and aren't directly comparable in terms of restoration quality. The focus here is on keeping the models small and inference fast, particularly on older hardware.

## Test hardware

- **GPU:** NVIDIA GeForce GTX 1660 SUPER
- **RAM:** 16 GB DDR4
- **CPU:** Intel Core i3-10105F

This is a personal project, and the models are still experimental. More experiments and improvements may be added over time.









