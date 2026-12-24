"""ConvNeXt-Tiny 512x512 semantic encoder matching GraphDR's `(cls_embed, patch_tokens)` contract."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _StubConvNeXt(nn.Module):
    """Lightweight Conv2d stub for fast CPU unit tests without downloading ImageNet weights."""

    def __init__(self, embed_dim: int = 64):
        super().__init__()
        self.embed_dim = embed_dim
        self.net = nn.Sequential(
            nn.Conv2d(3, embed_dim, kernel_size=32, stride=32),
            nn.GELU(),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)  # (B, C, 16, 16) at 512x512


class ConvNeXtSemanticEncoder(nn.Module):
    """ImageNet-pretrained `convnext_tiny` (512x512) outputting 256-d pooled & spatial token embeddings."""

    def __init__(
        self,
        backbone_name: str = "convnext_tiny",
        pretrained: bool = True,
        img_size: int = 512,
        out_dim: int = 256,
        grad_checkpointing: bool = False,
        use_stub: bool = False,
    ):
        super().__init__()
        self.use_stub = use_stub
        self.img_size = int(img_size)

        if use_stub:
            self.backbone = _StubConvNeXt(embed_dim=64)
            feat_dim = self.backbone.embed_dim
        else:
            import timm

            self.backbone = timm.create_model(
                backbone_name,
                pretrained=pretrained,
                num_classes=0,
                global_pool="",
            )
            if grad_checkpointing and hasattr(self.backbone, "set_grad_checkpointing"):
                self.backbone.set_grad_checkpointing(True)
            feat_dim = int(getattr(self.backbone, "num_features", 768))

        self.feat_norm = nn.LayerNorm(feat_dim)
        self.cls_proj = nn.Sequential(
            nn.Linear(feat_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )
        self.token_proj = nn.Sequential(
            nn.Linear(feat_dim, out_dim),
            nn.LayerNorm(out_dim),
        )
        self.register_buffer(
            "imagenet_mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "imagenet_std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Resize to `(self.img_size, self.img_size)`, apply ImageNet norm, return `(pooled_embed, spatial_tokens)`."""
        if x.shape[-2:] != (self.img_size, self.img_size):
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)

        # Applied AFTER PhaseAT converts x' back to RGB [0, 1]
        x = (x - self.imagenet_mean.to(dtype=x.dtype)) / self.imagenet_std.to(dtype=x.dtype)

        fmap = self.backbone.forward_features(x)  # (B, C, H', W') -> (B, 768, 16, 16)
        tokens = fmap.flatten(2).transpose(1, 2)  # (B, H'*W', C)
        pooled = self.feat_norm(tokens.mean(dim=1))  # (B, C)
        return self.cls_proj(pooled), self.token_proj(tokens)
