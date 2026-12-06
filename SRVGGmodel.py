import torch
import torch.nn as nn   
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, channels=32):
        super().__init__()

        self.conv1 = nn.Conv2d(
            channels, channels, 3, padding=1
        )
        self.act = nn.LeakyReLU(0.1, inplace=True)
        self.conv2 = nn.Conv2d(
            channels, channels, 3, padding=1
        )

    def forward(self, x):
        return x + 0.2 * self.conv2(
            self.act(self.conv1(x))
        )


class LightweightSRVGG(nn.Module):
    def __init__(
        self,
        channels=3,
        width=32,
        blocks=3
    ):
        super().__init__()

        self.unshuffle = nn.PixelUnshuffle(2)

        self.head = nn.Conv2d(
            channels * 4,
            width,
            3,
            padding=1
        )

        self.blocks = nn.Sequential(
            *[
                ResidualBlock(width)
                for _ in range(blocks)
            ]
        )

        self.reconstruction = nn.Conv2d(
            width,
            channels * 16,
            3,
            padding=1
        )

        self.shuffle = nn.PixelShuffle(4)

        # Start by behaving like bicubic upscaling.
        nn.init.zeros_(self.reconstruction.weight)
        nn.init.zeros_(self.reconstruction.bias)

    def forward(self, x):
        base = F.interpolate(
            x,
            scale_factor=2,
            mode="bicubic",
            align_corners=False
        )

        features = self.unshuffle(x)
        features = self.head(features)
        features = self.blocks(features)

        correction = self.reconstruction(features)
        correction = self.shuffle(correction)

        return base + correction