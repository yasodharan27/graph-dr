"""RETFound ViT-Large/16 semantic stream with PEFT LoRA & gradient checkpointing.

T4 16 GB VRAM safe:
  - Loads official MAE fundus weights (`YukunZhou/RETFound_mae_natureCFP` / `RETFound_mae_natureCFP.pth`)
  - Resizes semantic input to `img_size` (default 224x224; supports bicubic `pos_embed`
    interpolation if testing 384x384 later) while keeping 512x512 for LW-Net & vessel_to_graph
  - Freezes base weights, applies LoRA (`r=8` or `16`, `lora_alpha=16`, target modules `qkv`, `proj`)
  - Enables `timm` gradient checkpointing (`set_grad_checkpointing(True)`)
  - Projects patch tokens + CLS embedding to `embed_dim=256`
"""

from __future__ import annotations

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

RETFOUND_HF_REPO = "YukunZhou/RETFound_mae_natureCFP"
RETFOUND_WEIGHTS_FILENAME = "RETFound_mae_natureCFP.pth"


def interpolate_pos_embed(pos_embed: torch.Tensor, target_num_patches: int) -> torch.Tensor:
    """Bicubic interpolation of ViT `pos_embed` when `img_size != 224` (e.g. 384x384)."""
    cls_tok = pos_embed[:, :1, :]
    patch_pos = pos_embed[:, 1:, :]
    orig_n = patch_pos.shape[1]
    if orig_n == target_num_patches:
        return pos_embed

    orig_size = int(math.isqrt(orig_n))
    new_size = int(math.isqrt(target_num_patches))
    dim = patch_pos.shape[-1]

    patch_pos = patch_pos.reshape(1, orig_size, orig_size, dim).permute(0, 3, 1, 2)
    patch_pos = F.interpolate(patch_pos.float(), size=(new_size, new_size), mode="bicubic", align_corners=False)
    patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, new_size * new_size, dim).to(pos_embed.dtype)
    return torch.cat([cls_tok, patch_pos], dim=1)


class TinyStubViT(nn.Module):
    """Lightweight ViT stub for fast CPU unit tests without downloading RETFound."""

    def __init__(self, img_size: int = 224, patch_size: int = 16, embed_dim: int = 64, depth: int = 2, heads: int = 4):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        num_patches = (img_size // patch_size) ** 2
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=heads, dim_feedforward=embed_dim * 2, batch_first=True, activation="gelu"
        )
        self.blocks = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        b = x.size(0)
        patches = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(b, -1, -1)
        tokens = torch.cat([cls, patches], dim=1) + self.pos_embed[:, : patches.size(1) + 1]
        return self.norm(self.blocks(tokens))


class RETFoundLoRAEncoder(nn.Module):
    """RETFound ViT-L/16 + PEFT LoRA outputting 256-d CLS & patch token projections."""

    def __init__(
        self,
        backbone_name: str = "vit_large_patch16_224",
        pretrained_hf_repo: str | None = "YukunZhou/RETFound_mae_natureCFP",
        img_size: int = 224,
        out_dim: int = 256,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        target_modules: tuple[str, ...] = ("qkv", "proj"),
        grad_checkpointing: bool = True,
        use_stub: bool = False,
        hf_token: str | None = None,
    ):
        super().__init__()
        self.use_stub = use_stub
        self.img_size = int(img_size)

        if use_stub:
            self.backbone = TinyStubViT(img_size=self.img_size, embed_dim=64)
            feat_dim = self.backbone.embed_dim
        else:
            import timm
            from peft import LoraConfig, get_peft_model

            backbone = timm.create_model(
                backbone_name,
                pretrained=False,
                num_classes=0,
                img_size=self.img_size,
            )
            if pretrained_hf_repo:
                self._load_retfound_weights(backbone, pretrained_hf_repo, token=hf_token)

            for p in backbone.parameters():
                p.requires_grad = False

            if grad_checkpointing and hasattr(backbone, "set_grad_checkpointing"):
                backbone.set_grad_checkpointing(True)

            lora_cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=list(target_modules),
                bias="none",
            )
            self.backbone = get_peft_model(backbone, lora_cfg)
            feat_dim = backbone.embed_dim
            trainable_p = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
            total_p = sum(p.numel() for p in self.backbone.parameters())
            print(
                f"[retfound] PEFT LoRA attached ({list(target_modules)}): "
                f"trainable={trainable_p:,} / {total_p:,} ({100.0 * trainable_p / max(1, total_p):.2f}%)"
            )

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

    @staticmethod
    def _load_retfound_weights(
        backbone: nn.Module,
        repo_id: str = RETFOUND_HF_REPO,
        token: str | None = None,
        ckpt_path_override: str | None = None,
    ) -> tuple[int, int]:
        if ckpt_path_override is not None:
            ckpt_path = ckpt_path_override
        else:
            from huggingface_hub import hf_hub_download

            tok = token or os.environ.get("HF_TOKEN")
            ckpt_path = hf_hub_download(
                repo_id=repo_id,
                filename=RETFOUND_WEIGHTS_FILENAME,
                token=tok,
            )

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt

        # Bicubic pos_embed interpolation if img_size != 224
        if "pos_embed" in state and hasattr(backbone, "pos_embed"):
            target_patches = backbone.pos_embed.shape[1] - 1
            state["pos_embed"] = interpolate_pos_embed(state["pos_embed"], target_patches)

        load_res = backbone.load_state_dict(state, strict=False)
        print(
            f"[retfound] Loaded {RETFOUND_WEIGHTS_FILENAME}: "
            f"missing_keys={len(load_res.missing_keys)}, "
            f"unexpected_keys={len(load_res.unexpected_keys)}, "
            f"pos_embed_loaded={'pos_embed' not in load_res.missing_keys}"
        )
        return len(load_res.missing_keys), len(load_res.unexpected_keys)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Resize to `(self.img_size, self.img_size)`, apply ImageNet norm, and return `(cls, tokens)`."""
        if x.shape[-2:] != (self.img_size, self.img_size):
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)

        # Applied AFTER PhaseAT converts x' back to RGB [0, 1]
        x = (x - self.imagenet_mean.to(dtype=x.dtype)) / self.imagenet_std.to(dtype=x.dtype)

        if self.use_stub:
            feats = self.backbone.forward_features(x)
        else:
            base = self.backbone.base_model.model if hasattr(self.backbone, "base_model") else self.backbone
            feats = base.forward_features(x)

        cls_tok = feats[:, 0, :]
        patch_toks = feats[:, 1:, :]
        return self.cls_proj(cls_tok), self.token_proj(patch_toks)
