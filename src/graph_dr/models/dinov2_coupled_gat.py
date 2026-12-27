"""C5: Spatially-Coupled Vessel-Lesion DINOv2 + GATv2 model (`C5_dinov2_coupled_gat`).

Architecture:
  1. DINOv2 ViT (@ 518x518, default `vit_small_patch14_reg4_dinov2.lvd142m`) with pure-PyTorch
     inline `LoRALinear` on all `qkv`/`proj` modules + unfrozen last 4 transformer blocks + final norm.
  2. Spatial Vessel Feature Alignment via `F.grid_sample` at cached normalized `(x, y)` vessel coords.
  3. Weakly supervised Top-K (`K=32`) Lesion-Token Discovery via `LesionEvidenceScorer` with
     confidence-gated projection `c_l * proj(token_l)`.
  4. Heterogeneous Vessel-Lesion-Global 2-layer residual `GATv2Conv` (`heads=4`, `edge_dim=7`).
  5. Pooled 256-d embedding -> `CORNHead` ordinal classifier + optional `return_explain=True` payload.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from graph_dr.fusion_head.corn_head import CORNHead, NUM_THRESHOLDS

try:
    from torch_geometric.nn import GATv2Conv
    HAS_PYG = True
except ImportError:
    GATv2Conv = None
    HAS_PYG = False


HET_EDGE_DIM = 7  # [edge_type_onehot(3), dx, dy, dist, edge_conf]


class LoRALinear(nn.Module):
    """Pure-PyTorch LoRA linear wrapper (avoids external `peft` wrapper overhead)."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.05):
        super().__init__()
        self.base = base
        self.r = int(r)
        self.scaling = float(alpha) / max(1, self.r)
        self.lora_dropout = nn.Dropout(dropout) if float(dropout) > 0.0 else nn.Identity()
        self.lora_A = nn.Parameter(
            torch.empty(self.r, base.in_features, dtype=base.weight.dtype, device=base.weight.device)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, self.r, dtype=base.weight.dtype, device=base.weight.device)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_h = F.linear(self.lora_dropout(x), self.lora_A)
        lora_out = F.linear(lora_h, self.lora_B) * self.scaling
        return base_out + lora_out


class _CoupledGATv2Conv(nn.Module):
    """Pure-PyTorch GATv2Conv fallback supporting `return_attention_weights=True | None`."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = 4,
        edge_dim: int = HET_EDGE_DIM,
        concat: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.heads = heads
        self.out_channels = out_channels
        self.concat = concat
        self.lin_l = nn.Linear(in_channels, heads * out_channels, bias=True)
        self.lin_r = nn.Linear(in_channels, heads * out_channels, bias=True)
        self.lin_edge = nn.Linear(edge_dim, heads * out_channels, bias=False)
        self.att = nn.Parameter(torch.Tensor(1, heads, out_channels))
        nn.init.xavier_uniform_(self.att)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
        return_attention_weights: bool | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        n = x.size(0)
        h_l = self.lin_l(x).view(n, self.heads, self.out_channels)
        h_r = self.lin_r(x).view(n, self.heads, self.out_channels)
        out = torch.zeros_like(h_l)
        alpha_raw_return = torch.zeros((0, self.heads), device=x.device, dtype=x.dtype)

        if edge_index.numel() > 0:
            src, dst = edge_index[0], edge_index[1]
            e = h_l[src] + h_r[dst]
            if edge_attr is not None and edge_attr.numel() > 0:
                e = e + self.lin_edge(edge_attr).view(-1, self.heads, self.out_channels)
            scores = (F.leaky_relu(e, 0.2) * self.att).sum(dim=-1)
            scores_shifted = scores - scores.max(dim=0, keepdim=True)[0]
            alpha_exp = torch.exp(scores_shifted)
            denom = torch.zeros((n, self.heads), device=x.device, dtype=x.dtype)
            denom.index_add_(0, dst, alpha_exp)
            alpha_norm = alpha_exp / (denom[dst] + 1e-12)
            alpha_raw_return = alpha_norm
            alpha = self.dropout(alpha_norm)
            out.index_add_(0, dst, h_l[src] * alpha.unsqueeze(-1))
        else:
            out = h_r

        res = out.reshape(n, self.heads * self.out_channels) if self.concat else out.mean(dim=1)
        if return_attention_weights:
            return res, (edge_index, alpha_raw_return)
        return res


class _SegmentedAttnPool(nn.Module):
    """Per-graph attention pooling supporting graphs with 0 nodes gracefully."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor, batch: torch.Tensor, batch_size: int) -> torch.Tensor:
        out = torch.zeros((batch_size, x.size(-1)), device=x.device, dtype=x.dtype)
        if x.numel() == 0 or batch.numel() == 0:
            return out
        scores = self.gate(x).squeeze(-1)
        weights = torch.exp(scores - scores.max())
        denom = torch.zeros(batch_size, device=x.device, dtype=x.dtype)
        denom.index_add_(0, batch, weights)
        alpha = (weights / (denom[batch] + 1e-12)).unsqueeze(-1)
        out.index_add_(0, batch, x * alpha)
        return out


class DINOv2LoRABackbone(nn.Module):
    """DINOv2 ViT backbone (@ 518x518) with inline LoRA adapters and unfrozen last-K blocks."""

    def __init__(
        self,
        backbone_name: str = "vit_small_patch14_reg4_dinov2.lvd142m",
        pretrained: bool = True,
        backbone_img_size: int = 518,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        unfreeze_last_blocks: int = 4,
        grad_checkpointing: bool = True,
    ):
        super().__init__()
        import timm

        self.backbone_name = str(backbone_name)
        self.backbone_img_size = int(backbone_img_size)
        self.backbone = timm.create_model(self.backbone_name, pretrained=bool(pretrained), num_classes=0)
        self.feat_dim = int(getattr(self.backbone, "embed_dim", getattr(self.backbone, "num_features", 384)))
        self.num_prefix_tokens = int(getattr(self.backbone, "num_prefix_tokens", 5))

        # Freeze entire backbone first
        for p in self.backbone.parameters():
            p.requires_grad = False

        # Attach inline LoRA to qkv & proj on every transformer block
        blocks = list(getattr(self.backbone, "blocks", []))
        for blk in blocks:
            if hasattr(blk, "attn"):
                if hasattr(blk.attn, "qkv") and isinstance(blk.attn.qkv, nn.Linear):
                    blk.attn.qkv = LoRALinear(blk.attn.qkv, r=lora_r, alpha=lora_alpha, dropout=lora_dropout)
                if hasattr(blk.attn, "proj") and isinstance(blk.attn.proj, nn.Linear):
                    blk.attn.proj = LoRALinear(blk.attn.proj, r=lora_r, alpha=lora_alpha, dropout=lora_dropout)

        # Ensure all LoRA parameters remain trainable
        for mod in self.backbone.modules():
            if isinstance(mod, LoRALinear):
                mod.lora_A.requires_grad = True
                mod.lora_B.requires_grad = True

        # Unfreeze last-K transformer blocks + final norm
        k_unfreeze = max(0, int(unfreeze_last_blocks))
        if k_unfreeze > 0 and blocks:
            for blk in blocks[-k_unfreeze:]:
                for p in blk.parameters():
                    p.requires_grad = True
        if hasattr(self.backbone, "norm") and self.backbone.norm is not None:
            for p in self.backbone.norm.parameters():
                p.requires_grad = True

        if grad_checkpointing and hasattr(self.backbone, "set_grad_checkpointing"):
            self.backbone.set_grad_checkpointing(True)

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

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(cls_tok: (B, D), spatial_tokens: (B, H_p*W_p, D), spatial_map: (B, D, H_p, W_p))`."""
        if x.shape[-2:] != (self.backbone_img_size, self.backbone_img_size):
            x = F.interpolate(
                x,
                size=(self.backbone_img_size, self.backbone_img_size),
                mode="bilinear",
                align_corners=False,
            )

        x = (x - self.imagenet_mean.to(dtype=x.dtype)) / self.imagenet_std.to(dtype=x.dtype)
        feats = self.backbone.forward_features(x)  # (B, num_prefix + H_p*W_p, D)

        cls_tok = feats[:, 0, :]
        patch_toks = feats[:, self.num_prefix_tokens :, :]
        n_patches = int(patch_toks.size(1))
        h_p = w_p = int(math.isqrt(n_patches))
        if h_p * w_p != n_patches:
            raise RuntimeError(f"Expected square patch grid after slicing prefix={self.num_prefix_tokens}, got {n_patches}")

        spatial_map = patch_toks.transpose(1, 2).reshape(x.size(0), self.feat_dim, h_p, w_p)
        return cls_tok, patch_toks, spatial_map


class SpatialVesselNodeAligner(nn.Module):
    """Extract DINOv2 local visual features at vessel `(x, y)` coordinates and fuse with normalized vessel geometry."""

    def __init__(
        self,
        visual_dim: int,
        vessel_in_dim: int = 6,
        edge_in_dim: int = 5,
        visual_proj_dim: int = 128,
        geom_proj_dim: int = 64,
        hidden_dim: int = 192,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.register_buffer("node_mean", torch.zeros(vessel_in_dim, dtype=torch.float32))
        self.register_buffer("node_std", torch.ones(vessel_in_dim, dtype=torch.float32))
        self.register_buffer("edge_mean", torch.zeros(edge_in_dim, dtype=torch.float32))
        self.register_buffer("edge_std", torch.ones(edge_in_dim, dtype=torch.float32))

        self.visual_proj = nn.Linear(visual_dim, visual_proj_dim)
        self.geom_proj = nn.Linear(vessel_in_dim, geom_proj_dim)
        self.fuse_mlp = nn.Sequential(
            nn.LayerNorm(visual_proj_dim + geom_proj_dim),
            nn.GELU(),
            nn.Linear(visual_proj_dim + geom_proj_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

    def set_norm_stats(
        self,
        node_mean: torch.Tensor,
        node_std: torch.Tensor,
        edge_mean: torch.Tensor,
        edge_std: torch.Tensor,
    ) -> None:
        self.node_mean.copy_(node_mean.to(self.node_mean.device, dtype=torch.float32))
        self.node_std.copy_(node_std.clamp(min=1e-6).to(self.node_std.device, dtype=torch.float32))
        self.edge_mean.copy_(edge_mean.to(self.edge_mean.device, dtype=torch.float32))
        self.edge_std.copy_(edge_std.clamp(min=1e-6).to(self.edge_std.device, dtype=torch.float32))

    @staticmethod
    def sample_visual_at_coords(
        spatial_map: torch.Tensor,
        coords_xy01: torch.Tensor,
        graph_batch: torch.Tensor,
    ) -> torch.Tensor:
        """Vectorized `F.grid_sample` (`align_corners=False`) at normalized `[0, 1]` `(x, y)` coords."""
        b, d = spatial_map.size(0), spatial_map.size(1)
        n_total = int(coords_xy01.size(0))
        if n_total == 0:
            return spatial_map.new_zeros((0, d))

        counts = torch.bincount(graph_batch, minlength=b)
        max_n = max(1, int(counts.max().item()))
        grid = spatial_map.new_zeros((b, max_n, 1, 2), dtype=torch.float32)
        node_indices_per_img = [torch.nonzero(graph_batch == i, as_tuple=False).squeeze(-1) for i in range(b)]

        coords_grid = 2.0 * coords_xy01.clamp(0.0, 1.0).float() - 1.0
        for i, idx_i in enumerate(node_indices_per_img):
            n_i = int(idx_i.numel())
            if n_i > 0:
                grid[i, :n_i, 0, :] = coords_grid[idx_i]

        sampled = F.grid_sample(
            spatial_map.float(),
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )  # (B, D, max_n, 1)
        sampled = sampled.squeeze(-1).transpose(1, 2)  # (B, max_n, D)

        out = spatial_map.new_zeros((n_total, d), dtype=sampled.dtype)
        for i, idx_i in enumerate(node_indices_per_img):
            n_i = int(idx_i.numel())
            if n_i > 0:
                out[idx_i] = sampled[i, :n_i]
        return out.to(dtype=spatial_map.dtype)

    def forward(
        self,
        spatial_map: torch.Tensor,
        graph_x: torch.Tensor,
        graph_batch: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(vessel_node_feats: (N_v, H), vessel_coords01: (N_v, 2))`."""
        coords01 = graph_x[:, :2].clamp(0.0, 1.0)
        if graph_x.size(0) == 0:
            return spatial_map.new_zeros((0, self.hidden_dim)), coords01

        vis_local = self.sample_visual_at_coords(spatial_map, coords01, graph_batch)
        geom_norm = (graph_x - self.node_mean.to(dtype=graph_x.dtype)) / self.node_std.to(dtype=graph_x.dtype)

        vis_h = self.visual_proj(vis_local.to(dtype=self.visual_proj.weight.dtype))
        geom_h = self.geom_proj(geom_norm.to(dtype=self.geom_proj.weight.dtype))
        vessel_feats = self.fuse_mlp(torch.cat([vis_h, geom_h], dim=-1))
        return vessel_feats, coords01


class LesionEvidenceScorer(nn.Module):
    """2-layer spatial token scorer selecting Top-K lesion nodes with confidence gating."""

    def __init__(self, in_dim: int, hidden_dim: int = 192, top_k: int = 32):
        super().__init__()
        self.top_k = int(top_k)
        self.scorer = nn.Sequential(
            nn.Linear(in_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.lesion_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

    def forward(
        self,
        spatial_tokens: torch.Tensor,
        grid_hw: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(lesion_feats: (B, K, H), lesion_coords: (B, K, 2), lesion_conf: (B, K))`."""
        b, n_p, d = spatial_tokens.shape
        h_p, w_p = grid_hw
        k_sel = min(self.top_k, n_p)

        logits = self.scorer(spatial_tokens).squeeze(-1)  # (B, N_p)
        conf = torch.sigmoid(logits)
        top_conf, top_idx = torch.topk(conf, k=k_sel, dim=1)  # (B, K)

        gy = (torch.arange(h_p, device=spatial_tokens.device, dtype=torch.float32) + 0.5) / float(h_p)
        gx = (torch.arange(w_p, device=spatial_tokens.device, dtype=torch.float32) + 0.5) / float(w_p)
        yy, xx = torch.meshgrid(gy, gx, indexing="ij")
        patch_xy = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)  # (N_p, 2)

        top_coords = patch_xy[top_idx]  # (B, K, 2)
        gather_idx = top_idx.unsqueeze(-1).expand(-1, -1, d)
        top_tokens = torch.gather(spatial_tokens, dim=1, index=gather_idx)  # (B, K, D)
        lesion_feats = top_conf.unsqueeze(-1).to(dtype=spatial_tokens.dtype) * self.lesion_proj(top_tokens)
        return lesion_feats, top_coords, top_conf


class CoupledVesselLesionGATFusion(nn.Module):
    """Heterogeneous Vessel-Lesion-Global 2-layer residual GATv2 encoder & 256-d fusion head."""

    def __init__(
        self,
        visual_dim: int,
        hidden_dim: int = 192,
        out_dim: int = 256,
        heads: int = 4,
        gat_layers: int = 2,
        top_k_lesions: int = 32,
        knn_vessel: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert hidden_dim % heads == 0, "hidden_dim must be divisible by heads"
        self.hidden_dim = int(hidden_dim)
        self.knn_vessel = int(knn_vessel)

        self.lesion_scorer = LesionEvidenceScorer(visual_dim, hidden_dim=hidden_dim, top_k=top_k_lesions)
        self.global_vis_proj = nn.Sequential(
            nn.Linear(visual_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.node_type_emb = nn.Embedding(3, hidden_dim)  # 0=Vessel, 1=Lesion, 2=Global

        conv_cls = GATv2Conv if HAS_PYG else _CoupledGATv2Conv
        head_dim = hidden_dim // heads
        self.convs = nn.ModuleList([
            conv_cls(hidden_dim, head_dim, heads=heads, edge_dim=HET_EDGE_DIM, concat=True, dropout=dropout)
            for _ in range(gat_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(gat_layers)])
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

        self.vessel_pool = _SegmentedAttnPool(hidden_dim)
        self.lesion_pool = _SegmentedAttnPool(hidden_dim)
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim * 4, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def _assemble_heterogeneous_graph(
        self,
        batch_size: int,
        vessel_coords01: torch.Tensor,
        vessel_edge_index: torch.Tensor,
        vessel_edge_attr: torch.Tensor | None,
        vessel_batch: torch.Tensor,
        lesion_coords: torch.Tensor,
        lesion_conf: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Assemble typed `edge_index (2, E)` and `edge_attr (E, 7)` for [Vessel, Lesion, Global]."""
        device = lesion_coords.device
        n_v = int(vessel_coords01.size(0))
        k_l = int(lesion_coords.size(1))
        lesion_offset = n_v
        global_offset = n_v + batch_size * k_l

        edge_idx_parts: list[torch.Tensor] = []
        edge_attr_parts: list[torch.Tensor] = []

        # 1. Type 0: Existing Vessel <-> Vessel edges
        if vessel_edge_index is not None and vessel_edge_index.numel() > 0 and n_v > 0:
            src_v, dst_v = vessel_edge_index[0], vessel_edge_index[1]
            dx = vessel_coords01[dst_v, 0] - vessel_coords01[src_v, 0]
            dy = vessel_coords01[dst_v, 1] - vessel_coords01[src_v, 1]
            dist = torch.hypot(dx, dy)
            if vessel_edge_attr is not None and vessel_edge_attr.size(0) == src_v.numel() and vessel_edge_attr.size(1) >= 5:
                v_conf = vessel_edge_attr[:, 4].clamp(0.0, 1.0)
            else:
                v_conf = torch.ones_like(dist)
            t0 = torch.tensor([1.0, 0.0, 0.0], device=device).view(1, 3).expand(src_v.numel(), 3)
            ea0 = torch.cat([t0, torch.stack([dx, dy, dist, v_conf.float()], dim=-1)], dim=-1)
            edge_idx_parts.append(torch.stack([src_v, dst_v], dim=0))
            edge_attr_parts.append(ea0)

        # 2. Type 1: Lesion <-> k-nearest Vessel edges & Type 2: Vessel/Lesion -> Global edges
        all_coords_parts = [vessel_coords01] if n_v > 0 else []
        all_coords_parts.append(lesion_coords.reshape(batch_size * k_l, 2))
        all_coords_parts.append(torch.full((batch_size, 2), 0.5, device=device))

        for i in range(batch_size):
            g_id = global_offset + i
            l_ids = torch.arange(lesion_offset + i * k_l, lesion_offset + (i + 1) * k_l, device=device)
            l_xy = lesion_coords[i]  # (K, 2)
            l_c = lesion_conf[i].float()  # (K,)

            v_ids = torch.nonzero(vessel_batch == i, as_tuple=False).squeeze(-1)
            n_vi = int(v_ids.numel())

            if n_vi > 0:
                v_xy = vessel_coords01[v_ids]  # (n_vi, 2)
                # k-NN distance matrix (K, n_vi)
                dmat = torch.cdist(l_xy.float(), v_xy.float(), p=2)
                k_eff = min(self.knn_vessel, n_vi)
                nn_dist, nn_local = torch.topk(dmat, k=k_eff, dim=1, largest=False)
                src_l = l_ids.unsqueeze(1).expand(-1, k_eff).reshape(-1)
                dst_v = v_ids[nn_local].reshape(-1)
                c_exp = l_c.unsqueeze(1).expand(-1, k_eff).reshape(-1)

                dx_lv = vessel_coords01[dst_v, 0] - l_xy.unsqueeze(1).expand(-1, k_eff, -1).reshape(-1, 2)[:, 0]
                dy_lv = vessel_coords01[dst_v, 1] - l_xy.unsqueeze(1).expand(-1, k_eff, -1).reshape(-1, 2)[:, 1]
                dist_lv = nn_dist.reshape(-1)
                t1 = torch.tensor([0.0, 1.0, 0.0], device=device).view(1, 3).expand(src_l.numel(), 3)

                # Both directions: L -> V and V -> L
                edge_idx_parts.append(torch.stack([src_l, dst_v], dim=0))
                edge_attr_parts.append(torch.cat([t1, torch.stack([dx_lv, dy_lv, dist_lv, c_exp], dim=-1)], dim=-1))
                edge_idx_parts.append(torch.stack([dst_v, src_l], dim=0))
                edge_attr_parts.append(torch.cat([t1, torch.stack([-dx_lv, -dy_lv, dist_lv, c_exp], dim=-1)], dim=-1))

                # Vessel -> Global
                dx_vg = 0.5 - v_xy[:, 0]
                dy_vg = 0.5 - v_xy[:, 1]
                dist_vg = torch.hypot(dx_vg, dy_vg)
                t2_v = torch.tensor([0.0, 0.0, 1.0], device=device).view(1, 3).expand(n_vi, 3)
                edge_idx_parts.append(torch.stack([v_ids, torch.full((n_vi,), g_id, device=device, dtype=torch.long)], dim=0))
                edge_attr_parts.append(torch.cat([t2_v, torch.stack([dx_vg, dy_vg, dist_vg, torch.ones_like(dist_vg)], dim=-1)], dim=-1))

            # Lesion -> Global
            dx_lg = 0.5 - l_xy[:, 0]
            dy_lg = 0.5 - l_xy[:, 1]
            dist_lg = torch.hypot(dx_lg, dy_lg)
            t2_l = torch.tensor([0.0, 0.0, 1.0], device=device).view(1, 3).expand(k_l, 3)
            edge_idx_parts.append(torch.stack([l_ids, torch.full((k_l,), g_id, device=device, dtype=torch.long)], dim=0))
            edge_attr_parts.append(torch.cat([t2_l, torch.stack([dx_lg, dy_lg, dist_lg, l_c], dim=-1)], dim=-1))

        het_edge_index = torch.cat(edge_idx_parts, dim=1) if edge_idx_parts else torch.zeros((2, 0), dtype=torch.long, device=device)
        het_edge_attr = torch.cat(edge_attr_parts, dim=0) if edge_attr_parts else torch.zeros((0, HET_EDGE_DIM), dtype=torch.float32, device=device)
        return het_edge_index, het_edge_attr

    def forward(
        self,
        cls_tok: torch.Tensor,
        spatial_tokens: torch.Tensor,
        grid_hw: tuple[int, int],
        vessel_feats: torch.Tensor,
        vessel_coords01: torch.Tensor,
        vessel_edge_index: torch.Tensor,
        vessel_edge_attr: torch.Tensor | None,
        vessel_batch: torch.Tensor,
        return_explain: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any] | None]:
        b = cls_tok.size(0)
        device = cls_tok.device

        global_vis = self.global_vis_proj(torch.cat([cls_tok, spatial_tokens.mean(dim=1)], dim=-1))  # (B, H)
        lesion_feats, lesion_coords, lesion_conf = self.lesion_scorer(spatial_tokens, grid_hw=grid_hw)
        k_l = int(lesion_feats.size(1))
        n_v = int(vessel_feats.size(0))

        # Assemble node matrix & type embeddings [Vessel(0), Lesion(1), Global(2)]
        lesion_flat = lesion_feats.reshape(b * k_l, self.hidden_dim)
        node_parts = [vessel_feats] if n_v > 0 else []
        node_parts.extend([lesion_flat, global_vis])
        h = torch.cat(node_parts, dim=0)

        type_parts = [torch.zeros(n_v, dtype=torch.long, device=device)] if n_v > 0 else []
        type_parts.append(torch.ones(b * k_l, dtype=torch.long, device=device))
        type_parts.append(torch.full((b,), 2, dtype=torch.long, device=device))
        node_types = torch.cat(type_parts, dim=0)
        h = h + self.node_type_emb(node_types).to(dtype=h.dtype)

        het_edge_index, het_edge_attr = self._assemble_heterogeneous_graph(
            batch_size=b,
            vessel_coords01=vessel_coords01,
            vessel_edge_index=vessel_edge_index,
            vessel_edge_attr=vessel_edge_attr,
            vessel_batch=vessel_batch,
            lesion_coords=lesion_coords,
            lesion_conf=lesion_conf,
        )
        het_edge_attr_t = het_edge_attr.to(dtype=h.dtype)

        attn_pair: tuple[torch.Tensor, torch.Tensor] | None = None
        last_idx = len(self.convs) - 1
        for idx_l, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            if return_explain and idx_l == last_idx:
                delta, attn_pair = conv(h, het_edge_index, edge_attr=het_edge_attr_t, return_attention_weights=True)
            else:
                delta = conv(h, het_edge_index, edge_attr=het_edge_attr_t)
            h = norm(h + self.drop(self.act(delta)))

        lesion_offset = n_v
        global_offset = n_v + b * k_l

        h_vessel = h[:n_v] if n_v > 0 else h.new_zeros((0, self.hidden_dim))
        h_lesion = h[lesion_offset:global_offset]
        h_global = h[global_offset : global_offset + b]
        lesion_batch = torch.arange(b, device=device).repeat_interleave(k_l)

        p_vessel = self.vessel_pool(h_vessel, vessel_batch, batch_size=b)
        p_lesion = self.lesion_pool(h_lesion, lesion_batch, batch_size=b)

        fused = self.out_proj(torch.cat([global_vis, h_global, p_vessel, p_lesion], dim=-1))

        if not return_explain:
            return fused, None

        explain_dict = self._build_explain_payload(
            batch_size=b,
            n_v=n_v,
            k_l=k_l,
            vessel_coords01=vessel_coords01,
            vessel_batch=vessel_batch,
            lesion_coords=lesion_coords,
            lesion_conf=lesion_conf,
            attn_pair=attn_pair,
        )
        return fused, explain_dict

    @staticmethod
    def _build_explain_payload(
        batch_size: int,
        n_v: int,
        k_l: int,
        vessel_coords01: torch.Tensor,
        vessel_batch: torch.Tensor,
        lesion_coords: torch.Tensor,
        lesion_conf: torch.Tensor,
        attn_pair: tuple[torch.Tensor, torch.Tensor] | None,
        top_edges_per_image: int = 24,
    ) -> dict[str, Any]:
        lesion_offset = n_v
        global_offset = n_v + batch_size * k_l
        top_cross_edges: list[list[dict[str, Any]]] = [[] for _ in range(batch_size)]

        if attn_pair is not None and attn_pair[0].numel() > 0:
            ei, aw = attn_pair
            if aw.ndim > 1:
                aw_mean = aw.mean(dim=-1).detach().float().cpu()
            else:
                aw_mean = aw.detach().float().cpu()
            ei_cpu = ei.detach().cpu()
            vc_cpu = vessel_coords01.detach().float().cpu()
            vb_cpu = vessel_batch.detach().cpu()
            lc_cpu = lesion_coords.detach().float().cpu()
            lconf_cpu = lesion_conf.detach().float().cpu()

            src_arr = ei_cpu[0].numpy()
            dst_arr = ei_cpu[1].numpy()
            w_arr = aw_mean.numpy()

            for idx_e in range(len(w_arr)):
                u, v = int(src_arr[idx_e]), int(dst_arr[idx_e])
                u_is_v = u < n_v
                v_is_v = v < n_v
                u_is_l = lesion_offset <= u < global_offset
                v_is_l = lesion_offset <= v < global_offset

                if u_is_l and v_is_v:
                    l_rel = u - lesion_offset
                    img_i, l_k = divmod(l_rel, k_l)
                    if int(vb_cpu[v].item()) == img_i:
                        top_cross_edges[img_i].append({
                            "src_type": "lesion",
                            "dst_type": "vessel",
                            "src_coord": [float(lc_cpu[img_i, l_k, 0]), float(lc_cpu[img_i, l_k, 1])],
                            "dst_coord": [float(vc_cpu[v, 0]), float(vc_cpu[v, 1])],
                            "attention": float(w_arr[idx_e]),
                            "lesion_conf": float(lconf_cpu[img_i, l_k]),
                        })
                elif u_is_v and v_is_l:
                    l_rel = v - lesion_offset
                    img_i, l_k = divmod(l_rel, k_l)
                    if int(vb_cpu[u].item()) == img_i:
                        top_cross_edges[img_i].append({
                            "src_type": "vessel",
                            "dst_type": "lesion",
                            "src_coord": [float(vc_cpu[u, 0]), float(vc_cpu[u, 1])],
                            "dst_coord": [float(lc_cpu[img_i, l_k, 0]), float(lc_cpu[img_i, l_k, 1])],
                            "attention": float(w_arr[idx_e]),
                            "lesion_conf": float(lconf_cpu[img_i, l_k]),
                        })

            for i in range(batch_size):
                top_cross_edges[i].sort(key=lambda r: r["attention"], reverse=True)
                top_cross_edges[i] = top_cross_edges[i][:top_edges_per_image]

        return {
            "lesion_coords": lesion_coords.detach().float().cpu(),
            "lesion_confidence": lesion_conf.detach().float().cpu(),
            "top_cross_edges": top_cross_edges,
        }


class DINOv2CoupledGATModel(nn.Module):
    """Unified C5 model compatible with `train.py` (`forward`) and `eval_runner.py` (`forward_with_features`)."""

    uses_spatial_coords: bool = True

    def __init__(
        self,
        ablation: str = "C5_dinov2_coupled_gat",
        backbone_name: str = "vit_small_patch14_reg4_dinov2.lvd142m",
        pretrained: bool = True,
        backbone_img_size: int = 518,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        unfreeze_last_blocks: int = 4,
        grad_checkpointing: bool = True,
        vessel_in_dim: int = 6,
        edge_in_dim: int = 5,
        node_hidden_dim: int = 192,
        gat_heads: int = 4,
        gat_layers: int = 2,
        top_k_lesions: int = 32,
        knn_vessel: int = 4,
        embed_dim: int = 256,
        num_thresholds: int = NUM_THRESHOLDS,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.ablation = ablation
        self.semantic_encoder = DINOv2LoRABackbone(
            backbone_name=backbone_name,
            pretrained=pretrained,
            backbone_img_size=backbone_img_size,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            unfreeze_last_blocks=unfreeze_last_blocks,
            grad_checkpointing=grad_checkpointing,
        )
        feat_dim = self.semantic_encoder.feat_dim
        self.graph_encoder = SpatialVesselNodeAligner(
            visual_dim=feat_dim,
            vessel_in_dim=vessel_in_dim,
            edge_in_dim=edge_in_dim,
            visual_proj_dim=128,
            geom_proj_dim=64,
            hidden_dim=node_hidden_dim,
        )
        self.fusion = CoupledVesselLesionGATFusion(
            visual_dim=feat_dim,
            hidden_dim=node_hidden_dim,
            out_dim=embed_dim,
            heads=gat_heads,
            gat_layers=gat_layers,
            top_k_lesions=top_k_lesions,
            knn_vessel=knn_vessel,
            dropout=dropout,
        )
        self.corn_head = CORNHead(in_dim=embed_dim, num_thresholds=num_thresholds)

    def forward_with_features(
        self,
        images: torch.Tensor | None = None,
        graph_x: torch.Tensor | None = None,
        graph_edge_index: torch.Tensor | None = None,
        graph_edge_attr: torch.Tensor | None = None,
        graph_batch: torch.Tensor | None = None,
        return_explain: bool = False,
    ) -> dict[str, Any]:
        """Forward returning `logits`, `embedding` (256-d), and optional `explain` dict."""
        if images is None:
            raise ValueError("C5_dinov2_coupled_gat requires `images`.")
        b = images.size(0)
        device = images.device

        if graph_x is None or graph_x.size(0) == 0:
            g_x = torch.zeros((0, int(self.graph_encoder.node_mean.numel())), device=device, dtype=images.dtype)
            g_ei = torch.zeros((2, 0), device=device, dtype=torch.long)
            g_ea = torch.zeros((0, int(self.graph_encoder.edge_mean.numel())), device=device, dtype=images.dtype)
            g_batch = torch.zeros((0,), device=device, dtype=torch.long)
        else:
            g_x = graph_x
            g_ei = graph_edge_index if graph_edge_index is not None else torch.zeros((2, 0), device=device, dtype=torch.long)
            g_ea = graph_edge_attr
            g_batch = graph_batch if graph_batch is not None else torch.zeros(g_x.size(0), device=device, dtype=torch.long)

        cls_tok, spatial_tokens, spatial_map = self.semantic_encoder(images)
        grid_hw = (spatial_map.size(-2), spatial_map.size(-1))
        vessel_feats, vessel_coords01 = self.graph_encoder(spatial_map, g_x, g_batch)
        emb, explain = self.fusion(
            cls_tok=cls_tok,
            spatial_tokens=spatial_tokens,
            grid_hw=grid_hw,
            vessel_feats=vessel_feats,
            vessel_coords01=vessel_coords01,
            vessel_edge_index=g_ei,
            vessel_edge_attr=g_ea,
            vessel_batch=g_batch,
            return_explain=return_explain,
        )
        logits = self.corn_head(emb)
        out: dict[str, Any] = {"logits": logits, "embedding": emb, "emb": emb}
        if return_explain and explain is not None:
            out["explain"] = explain
        return out

    def forward(
        self,
        images: torch.Tensor | None = None,
        graph_x: torch.Tensor | None = None,
        graph_edge_index: torch.Tensor | None = None,
        graph_edge_attr: torch.Tensor | None = None,
        graph_batch: torch.Tensor | None = None,
        return_explain: bool = False,
    ) -> torch.Tensor | dict[str, Any]:
        out = self.forward_with_features(
            images=images,
            graph_x=graph_x,
            graph_edge_index=graph_edge_index,
            graph_edge_attr=graph_edge_attr,
            graph_batch=graph_batch,
            return_explain=return_explain,
        )
        if return_explain:
            return out
        return out["logits"]
