"""Synchronized image and vessel-node coordinate transforms for spatially-coupled models (`C5`).

Cached vessel graphs store normalized coordinates in `graph.x[:, 0]` (`x_norm` in `[0, 1]`,
left-to-right width axis) and `graph.x[:, 1]` (`y_norm` in `[0, 1]`, top-to-bottom height axis).
All geometric operations preserve exact correspondence with PyTorch `(C, H, W)` / `(B, C, H, W)` tensors:
  - `hflip` (`dims=[-1]`): `x -> 1 - x`
  - `vflip` (`dims=[-2]`): `y -> 1 - y`
  - `rot90(k)` (`dims=[-2, -1]`, counter-clockwise):
      k=1: `(x, y) -> (y, 1 - x)`
      k=2: `(x, y) -> (1 - x, 1 - y)`
      k=3: `(x, y) -> (1 - y, x)`
"""

from __future__ import annotations

from copy import copy
from typing import Any

import torch


def transform_graph_coords_tensor(
    graph_x: torch.Tensor,
    hflip: bool = False,
    vflip: bool = False,
    rot90_k: int = 0,
) -> torch.Tensor:
    """Return a cloned `(N, F)` node feature tensor with synchronized `[x_norm, y_norm]`."""
    out = graph_x.clone()
    if out.numel() == 0:
        return out

    x = out[:, 0].clone()
    y = out[:, 1].clone()
    if hflip:
        x = 1.0 - x
    if vflip:
        y = 1.0 - y

    k = int(rot90_k) % 4
    if k == 1:
        x, y = y, 1.0 - x
    elif k == 2:
        x, y = 1.0 - x, 1.0 - y
    elif k == 3:
        x, y = 1.0 - y, x

    out[:, 0] = x.clamp(0.0, 1.0)
    out[:, 1] = y.clamp(0.0, 1.0)
    return out


def transform_graph_coords(
    graph_data: Any,
    hflip: bool = False,
    vflip: bool = False,
    rot90_k: int = 0,
) -> Any:
    """Return a shallow-copied graph container whose `x[:, :2]` coordinates match the transform."""
    if not hflip and not vflip and (int(rot90_k) % 4 == 0):
        return graph_data

    new_x = transform_graph_coords_tensor(graph_data.x, hflip=hflip, vflip=vflip, rot90_k=rot90_k)
    if hasattr(graph_data, "clone") and callable(graph_data.clone):
        cloned = graph_data.clone()
        cloned.x = new_x
        return cloned

    cloned = copy(graph_data)
    cloned.x = new_x
    return cloned


def augment_rgb_and_graph(
    img_t: torch.Tensor,
    graph_data: Any,
    sync_graph_coords: bool = True,
    apply_color_jitter: bool = True,
) -> tuple[torch.Tensor, Any]:
    """Apply J-crop training augmentations, synchronizing flip/rot90 on vessel coordinates when enabled."""
    do_hflip = bool(torch.rand(()).item() < 0.5)
    do_vflip = bool(torch.rand(()).item() < 0.5)
    rot_k = int(torch.randint(0, 4, ()).item())

    out_img = img_t
    if do_hflip:
        out_img = torch.flip(out_img, dims=[-1])
    if do_vflip:
        out_img = torch.flip(out_img, dims=[-2])
    if rot_k > 0:
        out_img = torch.rot90(out_img, k=rot_k, dims=[-2, -1])

    if apply_color_jitter:
        contrast = float(0.9 + 0.2 * torch.rand(()).item())
        brightness = float(-0.05 + 0.10 * torch.rand(()).item())
        out_img = (out_img * contrast + brightness).clamp(0.0, 1.0)

    out_graph = (
        transform_graph_coords(graph_data, hflip=do_hflip, vflip=do_vflip, rot90_k=rot_k)
        if sync_graph_coords
        else graph_data
    )
    return out_img, out_graph
