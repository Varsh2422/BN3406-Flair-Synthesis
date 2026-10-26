"""Baseline 2D U-Net for T1n + T1c + T2w -> T2-FLAIR synthesis."""

import torch
from torch import nn
from torch.nn import functional as F


class DoubleConv(nn.Sequential):
    """Two 3x3 convolutions, each followed by ReLU."""

    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )


class UNet2D(nn.Module):
    """
    Input:  (B, 3, H, W), with channels ordered T1n, T1c, T2w.
    Output: (B, 1, H, W), containing predicted FLAIR intensities.

    Default output is linear. Optional activations:
    'sigmoid' for [0, 1] or 'tanh' for [-1, 1] targets.
    """

    def __init__(
        self,
        in_channels=3,
        out_channels=1,
        features=(32, 64, 128, 256),
        output_activation="identity",
    ):
        super().__init__()

        features = tuple(features)

        if not features or any(w <= 0 for w in features):
            raise ValueError("features must contain positive channel widths.")

        if in_channels <= 0 or out_channels <= 0:
            raise ValueError("Channel counts must be positive.")

        activations = {
            "identity": nn.Identity,
            "sigmoid": nn.Sigmoid,
            "tanh": nn.Tanh,
        }

        if output_activation not in activations:
            raise ValueError("Use identity, sigmoid, or tanh.")

        self.in_channels = in_channels
        self.min_size = 2 ** len(features)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Encoder: extract features at progressively smaller resolutions.
        self.encoders = nn.ModuleList()

        channels = in_channels

        for width in features:
            self.encoders.append(DoubleConv(channels, width))
            channels = width

        # Bottleneck: deepest part of the network.
        self.bottleneck = DoubleConv(channels, channels * 2)
        channels *= 2

        # Decoder: upsample and combine with encoder skip connections.
        self.upsamplers = nn.ModuleList()
        self.decoders = nn.ModuleList()

        for width in reversed(features):
            self.upsamplers.append(
                nn.ConvTranspose2d(
                    channels,
                    width,
                    kernel_size=2,
                    stride=2,
                )
            )

            # Concatenation doubles the number of channels.
            self.decoders.append(DoubleConv(width * 2, width))

            channels = width

        # Convert the final feature maps into one FLAIR channel.
        self.output = nn.Conv2d(
            features[0],
            out_channels,
            kernel_size=1,
        )

        self.activation = activations[output_activation]()

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected (B, {self.in_channels}, H, W); "
                f"got {tuple(x.shape)}."
            )

        if min(x.shape[-2:]) < self.min_size:
            raise ValueError(
                f"H and W must each be at least {self.min_size}."
            )

        skips = []

        # Encoder.
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)

        # Bottleneck.
        x = self.bottleneck(x)

        # Decoder.
        for upsample, decoder, skip in zip(
            self.upsamplers,
            self.decoders,
            reversed(skips),
        ):
            x = upsample(x)

            # Handle spatial sizes that do not divide evenly.
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(
                    x,
                    size=skip.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )

            x = torch.cat([skip, x], dim=1)
            x = decoder(x)

        return self.activation(self.output(x))


def check_model():
    """Check shapes and one gradient update using synthetic data only."""

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = UNet2D().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-4,
    )

    # Small artificial batch for checking the implementation.
    inputs = torch.rand(1, 3, 64, 64, device=device)

    # A predictable synthetic relationship, not actual FLAIR data.
    targets = (
        0.2 * inputs[:, 0:1]
        + 0.3 * inputs[:, 1:2]
        + 0.5 * inputs[:, 2:3]
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)

    predictions = model(inputs)

    assert predictions.shape == targets.shape, "Output shape mismatch!"

    loss = F.l1_loss(predictions, targets)

    assert torch.isfinite(loss).item(), "Loss is not finite!"

    loss.backward()

    assert all(
        p.grad is not None and torch.isfinite(p.grad).all().item()
        for p in model.parameters()
        if p.requires_grad
    ), "Missing or non-finite gradients!"

    optimizer.step()

    parameter_count = sum(
        p.numel() for p in model.parameters()
    )

    print("Device:", device)
    print("Input shape:", tuple(inputs.shape))
    print("Output shape:", tuple(predictions.shape))
    print("Parameters:", f"{parameter_count:,}")
    print("Synthetic check loss:", loss.item())
    print("Shape and gradient checks passed.")


if __name__ == "__main__":
    check_model()