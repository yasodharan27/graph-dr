"""Cross-modal attention fusion and unified ablation model (`A1`–`A4`)."""

from __future__ import annotations

import torch
import torch.nn as nn

from graph_dr.fusion_head.corn_head import CORNHead, NUM_THRESHOLDS


class CrossModalFusion(nn.Module):
    """Bidirectional gated cross-modal attention fusing semantic tokens and vascular graph embeddings."""

    def __init__(self, embed_dim: int = 256, graph_node_dim: int = 128, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.node_proj = nn.Linear(graph_node_dim, embed_dim)
        self.sem_to_graph_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.graph_to_sem_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)

        self.norm_sem = nn.LayerNorm(embed_dim)
        self.norm_graph = nn.LayerNorm(embed_dim)

        self.gate = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        sem_cls: torch.Tensor,
        sem_tokens: torch.Tensor,
        graph_embed: torch.Tensor,
        node_embed: torch.Tensor,
        graph_batch: torch.Tensor,
    ) -> torch.Tensor:
        """Fuse semantic `(B, D)` + `(B, P, D)` and graph `(B, D)` + `(N, D_n)` -> `(B, D)`."""
        b = sem_cls.size(0)
        device = sem_cls.device

        # Pad variable-length graph node embeddings into (B, max_nodes, D) + key_padding_mask
        counts = torch.bincount(graph_batch, minlength=b)
        max_n = max(1, int(counts.max().item()))
        node_proj = self.node_proj(node_embed)
        padded_nodes = torch.zeros((b, max_n, sem_cls.size(-1)), device=device, dtype=node_proj.dtype)
        pad_mask = torch.ones((b, max_n), device=device, dtype=torch.bool)

        for i in range(b):
            mask_i = graph_batch == i
            n_i = int(mask_i.sum().item())
            if n_i > 0:
                padded_nodes[i, :n_i] = node_proj[mask_i]
                pad_mask[i, :n_i] = False
            else:
                pad_mask[i, 0] = False

        # Semantic CLS attends to graph nodes
        sem_q = sem_cls.unsqueeze(1)
        sem_ctx, _ = self.sem_to_graph_attn(sem_q, padded_nodes, padded_nodes, key_padding_mask=pad_mask)
        sem_fused = self.norm_sem(sem_cls + sem_ctx.squeeze(1))

        # Graph embed attends to semantic patch tokens
        graph_q = graph_embed.unsqueeze(1)
        graph_ctx, _ = self.graph_to_sem_attn(graph_q, sem_tokens, sem_tokens)
        graph_fused = self.norm_graph(graph_embed + graph_ctx.squeeze(1))

        # Gated fusion
        concat = torch.cat([sem_fused, graph_fused], dim=-1)
        g = self.gate(concat)
        blended = g * sem_fused + (1.0 - g) * graph_fused
        return self.out_proj(torch.cat([blended, sem_fused - graph_fused], dim=-1))


class GraphDRModel(nn.Module):
    """Unified ablation-aware model supporting A1-A4 and C1-C4."""

    def __init__(
        self,
        ablation: str,
        semantic_encoder: nn.Module | None = None,
        graph_encoder: nn.Module | None = None,
        fusion: CrossModalFusion | None = None,
        embed_dim: int = 256,
        num_thresholds: int = NUM_THRESHOLDS,
    ):
        super().__init__()
        self.ablation = ablation
        self.semantic_encoder = semantic_encoder
        self.graph_encoder = graph_encoder
        self.fusion = fusion
        self.corn_head = CORNHead(in_dim=embed_dim, num_thresholds=num_thresholds)

    def forward_with_features(
        self,
        images: torch.Tensor | None = None,
        graph_x: torch.Tensor | None = None,
        graph_edge_index: torch.Tensor | None = None,
        graph_edge_attr: torch.Tensor | None = None,
        graph_batch: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return logits plus backbone-agnostic 256-d pre-CORN embeddings for MedGate/calibration."""
        if self.semantic_encoder is not None and self.graph_encoder is None:
            assert images is not None
            sem_cls, _ = self.semantic_encoder(images)
            return {"logits": self.corn_head(sem_cls), "embedding": sem_cls, "sem_cls": sem_cls}

        if self.graph_encoder is not None and self.semantic_encoder is None:
            assert graph_x is not None
            graph_embed, _ = self.graph_encoder(graph_x, graph_edge_index, graph_edge_attr, graph_batch)
            return {"logits": self.corn_head(graph_embed), "embedding": graph_embed, "graph_embed": graph_embed}

        if self.semantic_encoder is not None and self.graph_encoder is not None and self.fusion is not None:
            assert images is not None and graph_x is not None
            sem_cls, sem_tokens = self.semantic_encoder(images)
            graph_embed, node_embed = self.graph_encoder(graph_x, graph_edge_index, graph_edge_attr, graph_batch)
            if graph_batch is None:
                graph_batch = torch.zeros(graph_x.size(0), dtype=torch.long, device=graph_x.device)
            fused = self.fusion(sem_cls, sem_tokens, graph_embed, node_embed, graph_batch)
            return {
                "logits": self.corn_head(fused),
                "embedding": fused,
                "sem_cls": sem_cls,
                "graph_embed": graph_embed,
            }

        raise ValueError(f"Invalid module configuration for ablation={self.ablation!r}")

    def forward(
        self,
        images: torch.Tensor | None = None,
        graph_x: torch.Tensor | None = None,
        graph_edge_index: torch.Tensor | None = None,
        graph_edge_attr: torch.Tensor | None = None,
        graph_batch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.forward_with_features(
            images=images,
            graph_x=graph_x,
            graph_edge_index=graph_edge_index,
            graph_edge_attr=graph_edge_attr,
            graph_batch=graph_batch,
        )["logits"]
