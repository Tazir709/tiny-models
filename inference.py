#!/usr/bin/env python3

import argparse

import numpy as np
from PIL import Image, ImageOps

import torch
import torch.nn.functional as F

from unetmodel import SuperResolutionModel
from SRVGGmodel import LightweightSRVGG


def load_model(checkpoint_path, device):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    # Support either a raw state_dict or a wrapped checkpoint.
    if isinstance(checkpoint, dict):
        if "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]
        elif "model_state_dict" in checkpoint:
            checkpoint = checkpoint["model_state_dict"]
        elif "model" in checkpoint:
            checkpoint = checkpoint["model"]

    if "reconstruction.weight" in checkpoint:
        model = LightweightSRVGG().to(device)
    elif "tail.weight" in checkpoint:
        model = SuperResolutionModel().to(device)
    else:
        raise ValueError(
            f"Unable to identify model architecture in checkpoint: "
            f"{checkpoint_path}"
        )

    model.load_state_dict(checkpoint, strict=True)
    model.eval()

    return model


def upscale_image(model, image, device):
    # Convert RGB image to float tensor [0, 1].
    array = np.array(image, dtype=np.float32) / 255.0

    tensor = torch.from_numpy(array)
    tensor = tensor.permute(2, 0, 1).unsqueeze(0)
    tensor = tensor.to(device)

    original_h, original_w = tensor.shape[-2:]

    # PixelUnshuffle(2) requires even dimensions.
    pad_h = original_h % 2
    pad_w = original_w % 2

    if pad_h or pad_w:
        tensor = F.pad(
            tensor,
            (0, pad_w, 0, pad_h),
            mode="reflect"
        )

    with torch.inference_mode():
        output = model(tensor)

    # Remove any padding from the upscaled result.
    output = output[:, :, :original_h * 2, :original_w * 2]

    output = output.clamp(0, 1)

    # Convert back to PIL RGB.
    output = (
        output[0]
        .permute(1, 2, 0)
        .mul(255)
        .round()
        .byte()
        .cpu()
        .numpy()
    )

    return Image.fromarray(output, mode="RGB")


def main():
    parser = argparse.ArgumentParser(
        description="Tiny Models 2x image restoration"
    )

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--model",
        default="SRVGG.pt",
        help="Path to an SRVGG or U-Net model checkpoint",
    )

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    model = load_model(args.model, device)

    image = Image.open(args.input)
    image = ImageOps.exif_transpose(image).convert("RGB")

    print(f"Input:  {image.width}x{image.height}")

    output = upscale_image(model, image, device)

    output.save(args.output)

    print(f"Output: {output.width}x{output.height}")
    print(f"Saved:  {args.output}")


if __name__ == "__main__":
    main()
