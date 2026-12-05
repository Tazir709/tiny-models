import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    def __init__(self, channels):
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


class DownBlock(nn.Module):
    def __init__(self, in_channels, out_channels, blocks=2):
        super().__init__()

        self.down = nn.Conv2d(
            in_channels, out_channels,
            3, stride=2, padding=1
        )

        self.body = nn.Sequential(
            *[ResidualBlock(out_channels) for _ in range(blocks)]
        )

        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x):
        return self.body(self.act(self.down(x)))


class UpBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()

        self.reduce = nn.Conv2d(
            in_channels, out_channels, 3, padding=1
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(
                out_channels + skip_channels,
                out_channels, 3, padding=1
            ),
            nn.LeakyReLU(0.1, inplace=True),
            ResidualBlock(out_channels),
        )

        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x, skip):
        x = F.interpolate(
            x,
            size=skip.shape[-2:],
            mode="nearest"
        )

        x = self.act(self.reduce(x))
        x = torch.cat([x, skip], dim=1)

        return self.fuse(x)


class SuperResolutionModel(nn.Module):
    """
    Tiny U-Net 2x restoration model.

    Input:  (B, 3, H, W)
    Output: (B, 3, 2H, 2W)

    Uses PixelUnshuffle(2), multi-scale U-Net
    features, and a bicubic residual connection.
    """

    def __init__(self, channels=3):
        super().__init__()

        self.unshuffle = nn.PixelUnshuffle(2)
        self.shuffle = nn.PixelShuffle(4)

        # 3 RGB channels * 4 after PixelUnshuffle
        self.head = nn.Sequential(
            nn.Conv2d(channels * 4, 32, 3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            ResidualBlock(32),
            ResidualBlock(32),
        )

        # Encoder
        self.enc2 = DownBlock(32, 48, blocks=2)
        self.down2 = DownBlock(48, 64, blocks=2)

        # Bottleneck
        self.middle = nn.Sequential(
            ResidualBlock(64),
            ResidualBlock(64),
        )

        # Decoder
        self.up2 = UpBlock(64, 48, 48)
        self.up1 = UpBlock(48, 32, 32)

        # RGB * 16 for PixelShuffle(4)
        self.tail = nn.Conv2d(
            32, channels * 16, 3, padding=1
        )

        # Initially behave like bicubic interpolation
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def forward(self, x):

        # Base 2x image
        base = F.interpolate(
            x,
            scale_factor=2,
            mode="bicubic",
            align_corners=False
        )

        # Encoder
        x = self.unshuffle(x)

        e1 = self.head(x)
        e2 = self.enc2(e1)

        # Bottleneck
        middle = self.down2(e2)
        middle = self.middle(middle)

        # Decoder with skip connections
        d2 = self.up2(middle, e2)
        d1 = self.up1(d2, e1)

        # Predict high-resolution correction
        correction = self.shuffle(self.tail(d1))

        return base + correction