"""2D U-Net adapted for continuous MRI intensity regression."""
import torch
from torch import nn
from torch.nn import functional as F


class DoubleConv(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
        )


class UNet2D(nn.Module):
    def __init__(self, in_channels=3, out_channels=1,
                 features=(32, 64, 128, 256), output_activation="identity"):
        super().__init__()
        features = tuple(features)
        if not features or any(not isinstance(n, int) or n < 1 for n in features):
            raise ValueError("features must contain positive integer widths")
        if in_channels < 1 or out_channels < 1:
            raise ValueError("Channel counts must be positive")
        activations = {"identity": nn.Identity, "sigmoid": nn.Sigmoid, "tanh": nn.Tanh}
        if output_activation not in activations:
            raise ValueError("Use identity, sigmoid, or tanh")
        self.in_channels = in_channels
        self.min_size = 2 ** len(features)
        self.pool = nn.MaxPool2d(2)
        self.encoders = nn.ModuleList()
        channels = in_channels
        for width in features:
            self.encoders.append(DoubleConv(channels, width))
            channels = width
        self.bottleneck = DoubleConv(channels, channels * 2)
        channels *= 2
        self.upsamplers = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for width in reversed(features):
            self.upsamplers.append(nn.ConvTranspose2d(channels, width, 2, stride=2))
            self.decoders.append(DoubleConv(width * 2, width))
            channels = width
        self.output = nn.Conv2d(features[0], out_channels, 1)
        self.activation = activations[output_activation]()

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(f"Expected (B, {self.in_channels}, H, W), got {tuple(x.shape)}")
        if min(x.shape[-2:]) < self.min_size:
            raise ValueError(f"H and W must be at least {self.min_size}")
        skips = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for upsample, decoder, skip in zip(self.upsamplers, self.decoders, reversed(skips)):
            x = upsample(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = decoder(torch.cat([skip, x], dim=1))
        return self.activation(self.output(x))


if __name__ == "__main__":
    torch.manual_seed(42)
    model = UNet2D()
    x = torch.rand(1, 3, 64, 64)
    y = 0.2*x[:, :1] + 0.3*x[:, 1:2] + 0.5*x[:, 2:3]
    prediction = model(x)
    loss = F.l1_loss(prediction, y)
    loss.backward()
    assert prediction.shape == y.shape
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    print("Parameters:", sum(p.numel() for p in model.parameters()))
    print("Input:", tuple(x.shape), "Output:", tuple(prediction.shape))
    print("Shape and gradient checks passed (synthetic inputs only).")
