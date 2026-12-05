# tiny-models

A collection of small machine-learning models trained as a personal hobby. Currently, only one model is included, with more planned for the future.

## About

The included model is designed for **2× upscaling of animated and illustrated images**. Its main goal is to provide fast image restoration and upscaling on older hardware, where larger models can be too slow for practical video processing.

This is a lightweight alternative, not a replacement for larger restoration models. Please don't expect Real-ESRGAN-level image quality.

The model has only been trained and evaluated on animated-style content. Its performance on live-action images and video has not yet been verified.

### How it works

The model was trained using a modified, lighter version of the degradation pipeline from the [BasicSR](https://github.com/XPixelGroup/BasicSR) repository.

Training degradations include:

- JPEG compression
- Gaussian blur
- Gaussian noise
- Image resizing

The model uses a residual architecture, meaning it learns to predict corrections to an upscaled input rather than reconstructing the entire image from scratch.

It generally works best with lower-quality inputs at native resolutions of 720p or below. As the input quality improves, the amount of correction the model has been trained to apply decreases. Consequently, already-clean images may see little improvement.

**Input dimensions must be divisible by 2.** Images that don't meet this requirement should be padded before inference.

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

### GPU inference throughput

These timings measure model inference throughput only, excluding video decoding and encoding.

| Input → Output | Inference time | Throughput |
|---|---:|---:|
| 213×120 → 426×240 | 1.83 ms/image | 547.82 FPS |
| 320×180 → 640×360 | 2.80 ms/image | 356.55 FPS |
| 427×240 → 854×480 | 4.44 ms/image | 225.01 FPS |
| 640×360 → 1280×720 | 8.78 ms/image | 113.90 FPS |
| 960×540 → 1920×1080 | 18.67 ms/image | 53.57 FPS |

These figures represent raw model throughput. Actual video processing will be slower because decoding, frame preparation, data transfers and encoding introduce additional overhead.

### Video processing throughput

The following results were measured by processing a 15,327-frame video at different input resolutions.

| Input → Output | Processing FPS |
|---|---:|
| 214×120 → 428×240 | 197.28 FPS |
| 320×180 → 640×360 | 81.77 FPS |
| 428×240 → 854×480 | 53.94 FPS |
| 640×360 → 1280×720 | 20.89 FPS |
| 960×540 → 1920×1080 | 11.83 FPS |

Video processing performance depends on the CPU, decoding and encoding speeds, and frame batching. A sufficiently capable CPU is important to keep up with the GPU, particularly at lower resolutions where inference is very fast.

Batching multiple frames can also help improve overall throughput.

## Usage

The repository includes the trained `.pt` checkpoint, model definition and a basic inference script.

PyTorch with CUDA support is required.

Example:

```bash
python inference.py --input input.jpg --output output.png
```

## Comparison

For reference, on the same hardware, I typically get around **0.3–0.5 FPS** when running Real-ESRGAN on 480p input.

These projects serve different purposes and aren't directly comparable in terms of restoration quality. The focus here is on keeping the model small and inference fast, particularly on older hardware.

## Test hardware

- **GPU:** NVIDIA GeForce GTX 1660 SUPER
- **RAM:** 16 GB DDR4
- **CPU:** Intel Core i3-10105F

This is a personal project, and the model is still experimental. More models and improvements may be added over time.









