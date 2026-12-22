"""LW-Net (WNet) PyTorch architecture ported from DiabeticRetinopathy.

Compatible with `/content/drive/MyDrive/DiabeticRetinopathy/exported_models/VesselSegmentation/best_model.pth`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

IN_CHANNELS = 3
NUM_CLASSES = 1
LAYERS = (8, 16, 32)
CONV_BRIDGE = True
SHORTCUT = True


def _conv1x1(in_planes: int, out_planes: int) -> nn.Conv2d:
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=1, bias=False)


class ConvBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, k_sz: int = 3, shortcut: bool = False, pool: bool = True):
        super().__init__()
        self.shortcut = nn.Sequential(_conv1x1(in_c, out_c), nn.BatchNorm2d(out_c)) if shortcut else False
        pad = (k_sz - 1) // 2
        self.pool = nn.MaxPool2d(kernel_size=2) if pool else False
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=k_sz, padding=pad),
            nn.ReLU(),
            nn.BatchNorm2d(out_c),
            nn.Conv2d(out_c, out_c, kernel_size=k_sz, padding=pad),
            nn.ReLU(),
            nn.BatchNorm2d(out_c),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pool:
            x = self.pool(x)
        out = self.block(x)
        if self.shortcut:
            return out + self.shortcut(x)
        return out


class UpsampleBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.block = nn.Sequential(nn.ConvTranspose2d(in_c, out_c, kernel_size=2, stride=2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ConvBridgeBlock(nn.Module):
    def __init__(self, channels: int, k_sz: int = 3):
        super().__init__()
        pad = (k_sz - 1) // 2
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=k_sz, padding=pad),
            nn.ReLU(),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpConvBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, k_sz: int = 3, conv_bridge: bool = False, shortcut: bool = False):
        super().__init__()
        self.conv_bridge = conv_bridge
        self.up_layer = UpsampleBlock(in_c, out_c)
        self.conv_layer = ConvBlock(2 * out_c, out_c, k_sz=k_sz, shortcut=shortcut, pool=False)
        if self.conv_bridge:
            self.conv_bridge_layer = ConvBridgeBlock(out_c, k_sz=k_sz)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        up = self.up_layer(x)
        if self.conv_bridge:
            out = torch.cat([up, self.conv_bridge_layer(skip)], dim=1)
        else:
            out = torch.cat([up, skip], dim=1)
        return self.conv_layer(out)


class UNet(nn.Module):
    def __init__(self, in_c: int, n_classes: int, layers: tuple[int, ...], k_sz: int = 3,
                 conv_bridge: bool = True, shortcut: bool = True):
        super().__init__()
        self.n_classes = n_classes
        self.first = ConvBlock(in_c=in_c, out_c=layers[0], k_sz=k_sz, shortcut=shortcut, pool=False)
        self.down_path = nn.ModuleList([
            ConvBlock(in_c=layers[i], out_c=layers[i + 1], k_sz=k_sz, shortcut=shortcut, pool=True)
            for i in range(len(layers) - 1)
        ])
        rev = list(reversed(layers))
        self.up_path = nn.ModuleList([
            UpConvBlock(in_c=rev[i], out_c=rev[i + 1], k_sz=k_sz, conv_bridge=conv_bridge, shortcut=shortcut)
            for i in range(len(layers) - 1)
        ])
        self.final = nn.Conv2d(layers[0], n_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.first(x)
        downs = []
        for down in self.down_path:
            downs.append(x)
            x = down(x)
        downs.reverse()
        for i, up in enumerate(self.up_path):
            x = up(x, downs[i])
        return self.final(x)


class WNet(nn.Module):
    """Chained dual-UNet matching LW-Net `wnet` checkpoint keys (`unet1`, `unet2`)."""

    def __init__(self, in_c: int = IN_CHANNELS, n_classes: int = NUM_CLASSES,
                 layers: tuple[int, ...] = LAYERS, conv_bridge: bool = CONV_BRIDGE,
                 shortcut: bool = SHORTCUT, mode: str = "eval"):
        super().__init__()
        self.unet1 = UNet(in_c=in_c, n_classes=n_classes, layers=layers, conv_bridge=conv_bridge, shortcut=shortcut)
        self.unet2 = UNet(in_c=in_c + n_classes, n_classes=n_classes, layers=layers, conv_bridge=conv_bridge, shortcut=shortcut)
        self.n_classes = n_classes
        self.mode = mode

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        x1 = self.unet1(x)
        x2 = self.unet2(torch.cat([x, x1], dim=1))
        if self.mode != "train":
            return x2
        return x1, x2


def build_lwnet(checkpoint_path: str | Path | None = None, device: str | torch.device | None = None) -> WNet:
    """Build WNet in eval mode and optionally load `best_model.pth`."""
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = WNet(in_c=IN_CHANNELS, n_classes=NUM_CLASSES, layers=LAYERS,
                 conv_bridge=CONV_BRIDGE, shortcut=SHORTCUT, mode="eval")
    if checkpoint_path is not None:
        ckpt = torch.load(str(checkpoint_path), map_location=dev, weights_only=False)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state)
    model.to(dev)
    model.eval()
    return model


@torch.no_grad()
def predict_vessel_prob_map(model: WNet, image_rgb_uint8: np.ndarray, device: torch.device | None = None) -> np.ndarray:
    """Run LW-Net inference on a `(512, 512, 3)` RGB uint8 image -> `(512, 512)` float32 prob map in `[0, 1]`."""
    dev = device or next(model.parameters()).device
    x = torch.from_numpy(image_rgb_uint8).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    logits = model(x.to(dev))
    probs = torch.sigmoid(logits).squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)
    return probs
