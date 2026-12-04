"""PatchGAN discriminator for pix2pix (conditional: sees input scans AND a FLAIR)."""
import torch
from torch import nn


class PatchDiscriminator(nn.Module):
    """Classifies overlapping patches of (condition, FLAIR) as real or fake.

    Input:  (B, cond_channels + 1, H, W) = T1n/T1c/T2w stacked with a FLAIR.
    Output: (B, 1, h, w) raw logits (no sigmoid), one per patch.
    With n_layers=3 the receptive field is 70x70 (the pix2pix default).
    """
    def __init__(self, in_channels=4, base=64, n_layers=3):
        super().__init__()
        if in_channels < 2 or base < 1 or n_layers < 1:
            raise ValueError("Invalid discriminator size")
        self.in_channels = in_channels
        layers = [nn.Conv2d(in_channels, base, 4, stride=2, padding=1),
                  nn.LeakyReLU(0.2, inplace=True)]
        width = base
        for i in range(1, n_layers):
            nxt = min(base * 2 ** i, base * 8)
            layers += [nn.Conv2d(width, nxt, 4, stride=2, padding=1, bias=False),
                       nn.InstanceNorm2d(nxt, affine=True), nn.LeakyReLU(0.2, inplace=True)]
            width = nxt
        nxt = min(width * 2, base * 8)
        layers += [nn.Conv2d(width, nxt, 4, stride=1, padding=1, bias=False),
                   nn.InstanceNorm2d(nxt, affine=True), nn.LeakyReLU(0.2, inplace=True),
                   nn.Conv2d(nxt, 1, 4, stride=1, padding=1)]
        self.net = nn.Sequential(*layers)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.normal_(module.weight, 0.0, 0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, condition, flair):
        x = torch.cat([condition, flair], dim=1)
        if x.shape[1] != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, got {x.shape[1]}")
        return self.net(x)


if __name__ == "__main__":
    d = PatchDiscriminator()
    out = d(torch.rand(2, 3, 192, 192), torch.rand(2, 1, 192, 192))
    print("Discriminator output (B,1,h,w):", tuple(out.shape),
          "| parameters:", sum(p.numel() for p in d.parameters()))
