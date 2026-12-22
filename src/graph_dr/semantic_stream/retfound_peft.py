"""RETFound ViT-Large/16 semantic stream with PEFT LoRA & gradient checkpointing.

T4 16 GB VRAM safe:
  - Freezes base MAE fundus weights
  - Applies LoRA (`r=8` or `16`, `lora_alpha=16`, target modules `qkv`, `proj`)
  - Enables gradient checkpointing
  - Projects patch tokens + CLS embedding to `embed_dim=256`
"""

from __future__ import annotations

import torch
import torch.nn as nn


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
        out_dim: int = 256,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        target_modules: tuple[str, ...] = ("qkv", "proj"),
        grad_checkpointing: bool = True,
        use_stub: bool = False,
        stub_img_size: int = 224,
    ):
        super().__init__()
        self.use_stub = use_stub
        if use_stub:
            self.backbone = TinyStubViT(img_size=stub_img_size, embed_dim=64)
            feat_dim = self.backbone.embed_dim
        else:
            import timm
            from peft import LoraConfig, get_peft_model

            backbone = timm.create_model(backbone_name, pretrained=False, num_classes=0)
            if pretrained_hf_repo:
                self._load_retfound_weights(backbone, pretrained_hf_repo)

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

        self.cls_proj = nn.Sequential(
            nn.Linear(feat_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )
        self.token_proj = nn.Sequential(
            nn.Linear(feat_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    @staticmethod
    def _load_retfound_weights(backbone: nn.Module, repo_id: str) -> None:
        from huggingface_hub import hf_hub_download

        ckpt_path = hf_hub_download(repo_id=repo_id, filename="RETFound_cfp_weights.pth")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
        backbone.load_state_dict(state, strict=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns `(cls_embed: (B, out_dim), patch_tokens: (B, N_patches, out_dim))`."""
        if self.use_stub:
            feats = self.backbone.forward_features(x)
        else:
            base = self.backbone.base_model.model if hasattr(self.backbone, "base_model") else self.backbone
            feats = base.forward_features(x)

        cls_tok = feats[:, 0, :]
        patch_toks = feats[:, 1:, :]
        return self.cls_proj(cls_tok), self.token_proj(patch_toks)
