"""3-layer GATv2Conv vascular-topology encoder -> 256-d structural embedding."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import GATv2Conv, global_max_pool, global_mean_pool
    HAS_PYG = True
except ImportError:
    GATv2Conv = None
    HAS_PYG = False


class _FallbackGATv2Conv(nn.Module):
    """Pure-PyTorch GATv2Conv fallback for CPU unit tests when PyG is not installed."""

    def __init__(self, in_channels: int, out_channels: int, heads: int = 4,
                 edge_dim: int = 5, concat: bool = True, dropout: float = 0.0):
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

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_attr: torch.Tensor | None = None) -> torch.Tensor:
        n = x.size(0)
        h_l = self.lin_l(x).view(n, self.heads, self.out_channels)
        h_r = self.lin_r(x).view(n, self.heads, self.out_channels)
        out = torch.zeros_like(h_l)

        if edge_index.numel() > 0:
            src, dst = edge_index[0], edge_index[1]
            e = h_l[src] + h_r[dst]
            if edge_attr is not None and edge_attr.numel() > 0:
                e = e + self.lin_edge(edge_attr).view(-1, self.heads, self.out_channels)
            alpha_raw = (F.leaky_relu(e, 0.2) * self.att).sum(dim=-1)  # (E, H)
            # Numerically stable segment softmax over dst
            alpha_exp = torch.exp(alpha_raw - alpha_raw.max(dim=0, keepdim=True)[0])
            denom = torch.zeros((n, self.heads), device=x.device, dtype=x.dtype)
            denom.index_add_(0, dst, alpha_exp)
            alpha = self.dropout(alpha_exp / (denom[dst] + 1e-12))
            msg = h_l[src] * alpha.unsqueeze(-1)
            out.index_add_(0, dst, msg)
        else:
            out = h_r

        if self.concat:
            return out.reshape(n, self.heads * self.out_channels)
        return out.mean(dim=1)


def _segment_pool(x: torch.Tensor, batch: torch.Tensor, mode: str) -> torch.Tensor:
    if HAS_PYG:
        return global_mean_pool(x, batch) if mode == "mean" else global_max_pool(x, batch)
    num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
    out = torch.zeros((num_graphs, x.size(-1)), device=x.device, dtype=x.dtype)
    if mode == "mean":
        counts = torch.zeros((num_graphs, 1), device=x.device, dtype=x.dtype)
        out.index_add_(0, batch, x)
        counts.index_add_(0, batch, torch.ones((x.size(0), 1), device=x.device, dtype=x.dtype))
        return out / counts.clamp(min=1.0)
    # max pool
    out.fill_(-1e9)
    for g in range(num_graphs):
        mask = batch == g
        if mask.any():
            out[g] = x[mask].max(dim=0)[0]
        else:
            out[g] = 0.0
    return out


class AttentionPool(nn.Module):
    """Gated global attention pooling per graph."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        scores = self.gate(x).squeeze(-1)  # (N,)
        num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        scores_shifted = scores - scores.max()
        weights = torch.exp(scores_shifted)
        denom = torch.zeros(num_graphs, device=x.device, dtype=x.dtype)
        denom.index_add_(0, batch, weights)
        alpha = (weights / (denom[batch] + 1e-12)).unsqueeze(-1)
        out = torch.zeros((num_graphs, x.size(-1)), device=x.device, dtype=x.dtype)
        out.index_add_(0, batch, x * alpha)
        return out


class VascularGATEncoder(nn.Module):
    """3-layer GATv2Conv with LayerNorm, GELU, residual connections, and mean+max+attn pooling."""

    def __init__(
        self,
        in_dim: int = 6,
        edge_dim: int = 5,
        hidden_dim: int = 128,
        out_dim: int = 256,
        heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert hidden_dim % heads == 0, "hidden_dim must be divisible by heads"
        head_dim = hidden_dim // heads
        conv_cls = GATv2Conv if HAS_PYG else _FallbackGATv2Conv

        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.register_buffer("node_mean", torch.zeros(in_dim, dtype=torch.float32))
        self.register_buffer("node_std", torch.ones(in_dim, dtype=torch.float32))
        self.register_buffer("edge_mean", torch.zeros(edge_dim, dtype=torch.float32))
        self.register_buffer("edge_std", torch.ones(edge_dim, dtype=torch.float32))
        self.convs = nn.ModuleList([
            conv_cls(hidden_dim, head_dim, heads=heads, edge_dim=edge_dim, concat=True, dropout=dropout)
            for _ in range(3)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(3)])
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

        self.attn_pool = AttentionPool(hidden_dim)
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim * 3, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def set_norm_stats(
        self,
        node_mean: torch.Tensor,
        node_std: torch.Tensor,
        edge_mean: torch.Tensor,
        edge_std: torch.Tensor,
    ) -> None:
        """Set train-split-only standardization statistics."""
        self.node_mean.copy_(node_mean.to(self.node_mean.device, dtype=torch.float32))
        self.node_std.copy_(node_std.clamp(min=1e-6).to(self.node_std.device, dtype=torch.float32))
        self.edge_mean.copy_(edge_mean.to(self.edge_mean.device, dtype=torch.float32))
        self.edge_std.copy_(edge_std.clamp(min=1e-6).to(self.edge_std.device, dtype=torch.float32))

    def _normalize_inputs(
        self,
        x: torch.Tensor,
        edge_attr: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x_norm = (x - self.node_mean.to(dtype=x.dtype)) / self.node_std.to(dtype=x.dtype)
        if edge_attr is None or edge_attr.numel() == 0:
            return x_norm, edge_attr
        # Clip extreme tortuosity (col 2) and lengths (cols 0, 1) before standardizing
        ea = edge_attr.clone()
        ea[:, 0:2] = ea[:, 0:2].clamp(max=1024.0)
        ea[:, 2] = ea[:, 2].clamp(max=10.0)
        ea_norm = (ea - self.edge_mean.to(dtype=ea.dtype)) / self.edge_std.to(dtype=ea.dtype)
        return x_norm, ea_norm

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
        batch: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns `(graph_embed: (B, out_dim), node_embed: (N, hidden_dim))`."""
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        x_n, ea_n = self._normalize_inputs(x, edge_attr)
        h = self.input_proj(x_n)
        for conv, norm in zip(self.convs, self.norms):
            delta = conv(h, edge_index, edge_attr=ea_n)
            h = norm(h + self.drop(self.act(delta)))

        p_mean = _segment_pool(h, batch, "mean")
        p_max = _segment_pool(h, batch, "max")
        p_attn = self.attn_pool(h, batch)
        graph_embed = self.out_proj(torch.cat([p_mean, p_max, p_attn], dim=-1))
        return graph_embed, h
