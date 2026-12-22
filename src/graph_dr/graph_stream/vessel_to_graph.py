"""Vascular-topology graph extraction from 512x512 LW-Net vessel probability maps.

Pipeline:
  1. Threshold vessel probability map (default 0.4196) + morphological cleanup.
  2. Medial-axis skeletonization (`skimage.morphology.skeletonize`) + Euclidean distance
     transform (`scipy.ndimage.distance_transform_edt`) for local vessel caliber.
  3. Extract nodes at bifurcations (degree >= 3) and endpoints (degree == 1):
       - Node features (6): [x_norm, y_norm, degree, caliber, mean_prob, branching_density]
  4. Trace skeleton segments between nodes to extract edges:
       - Edge features (5): [euclid_len, arc_len, tortuosity, mean_caliber, mean_prob]
  5. Safe fallback dummy graph (1 zero-feature node, 0 edges) for empty skeletons.
  6. Resumable chunked caching (1,000 images per `.pt` chunk) to `GraphDR/cache/graphs/`.
"""

from __future__ import annotations

import math
import os
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from scipy import ndimage
from skimage.morphology import remove_small_objects, skeletonize

try:
    from torch_geometric.data import Data as PyGData
except ImportError:
    PyGData = None


NODE_FEAT_DIM = 6
EDGE_FEAT_DIM = 5


class GraphData:
    """Lightweight fallback container mirroring `torch_geometric.data.Data` when PyG is absent."""

    def __init__(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor, **kwargs: Any):
        self.x = x
        self.edge_index = edge_index
        self.edge_attr = edge_attr
        for k, v in kwargs.items():
            setattr(self, k, v)

    @property
    def num_nodes(self) -> int:
        return int(self.x.size(0))

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.size(1))


def make_graph_data(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    **kwargs: Any,
) -> Any:
    if PyGData is not None:
        return PyGData(x=x, edge_index=edge_index, edge_attr=edge_attr, **kwargs)
    return GraphData(x=x, edge_index=edge_index, edge_attr=edge_attr, **kwargs)


def dummy_graph(image_id: str | None = None) -> Any:
    """Single zero-feature node fallback so empty skeletons never crash batching."""
    x = torch.zeros((1, NODE_FEAT_DIM), dtype=torch.float32)
    edge_index = torch.zeros((2, 0), dtype=torch.long)
    edge_attr = torch.zeros((0, EDGE_FEAT_DIM), dtype=torch.float32)
    extra = {"image_id": image_id} if image_id is not None else {}
    return make_graph_data(x=x, edge_index=edge_index, edge_attr=edge_attr, **extra)


def _skeleton_degree(skel: np.ndarray) -> np.ndarray:
    """8-connected pixel degree for each True pixel in `skel`."""
    kernel = np.ones((3, 3), dtype=np.int32)
    kernel[1, 1] = 0
    deg = ndimage.convolve(skel.astype(np.int32), kernel, mode="constant", cval=0)
    return deg * skel.astype(np.int32)


def _local_mean_prob(prob_map: np.ndarray, r: int, c: int, radius: int = 1) -> float:
    h, w = prob_map.shape
    r0, r1 = max(0, r - radius), min(h, r + radius + 1)
    c0, c1 = max(0, c - radius), min(w, c + radius + 1)
    return float(prob_map[r0:r1, c0:c1].mean())


def vessel_prob_to_graph(
    prob_map: np.ndarray,
    threshold: float = 0.4196,
    min_object_size: int = 32,
    branching_radius_px: float = 32.0,
    image_id: str | None = None,
) -> Any:
    """Convert a `(H, W)` vessel probability map into a PyG `Data` graph."""
    prob = np.asarray(prob_map, dtype=np.float32)
    if prob.ndim != 2:
        raise ValueError(f"Expected 2D probability map, got shape {prob.shape}")
    h, w = prob.shape

    binary = prob >= threshold
    if min_object_size > 0 and binary.any():
        binary = remove_small_objects(binary, min_size=min_object_size)

    if not binary.any():
        return dummy_graph(image_id=image_id)

    caliber_map = 2.0 * ndimage.distance_transform_edt(binary).astype(np.float32)
    skel = skeletonize(binary)
    if not skel.any():
        return dummy_graph(image_id=image_id)

    deg_map = _skeleton_degree(skel)
    # Nodes are bifurcations (deg >= 3) and endpoints (deg == 1).
    bif_mask = deg_map >= 3
    end_mask = deg_map == 1
    node_mask = bif_mask | end_mask

    if not node_mask.any():
        # Closed loop with no endpoints/bifurcations: pick one anchor pixel.
        ys, xs = np.nonzero(skel)
        node_mask[ys[0], xs[0]] = True

    # Group adjacent node pixels into connected components so thick junctions form 1 node.
    struct8 = np.ones((3, 3), dtype=np.int32)
    comp_map, num_nodes = ndimage.label(node_mask, structure=struct8)
    if num_nodes == 0:
        return dummy_graph(image_id=image_id)

    node_coords = np.zeros((num_nodes, 2), dtype=np.float32)  # (y, x)
    node_degrees = np.zeros(num_nodes, dtype=np.float32)
    node_calibers = np.zeros(num_nodes, dtype=np.float32)
    node_probs = np.zeros(num_nodes, dtype=np.float32)
    is_bif = np.zeros(num_nodes, dtype=bool)

    for nid in range(1, num_nodes + 1):
        ys, xs = np.nonzero(comp_map == nid)
        cy, cx = float(ys.mean()), float(xs.mean())
        idx = nid - 1
        node_coords[idx] = (cy, cx)
        max_d = int(deg_map[ys, xs].max())
        node_degrees[idx] = float(max_d)
        is_bif[idx] = max_d >= 3
        node_calibers[idx] = float(caliber_map[ys, xs].mean())
        node_probs[idx] = _local_mean_prob(prob, int(round(cy)), int(round(cx)))

    # Local branching density: number of bifurcation nodes within `branching_radius_px`.
    bif_coords = node_coords[is_bif]
    branching_density = np.zeros(num_nodes, dtype=np.float32)
    if len(bif_coords) > 0:
        dists = np.linalg.norm(node_coords[:, None, :] - bif_coords[None, :, :], axis=-1)
        # Exclude self if node itself is a bifurcation
        within = (dists <= branching_radius_px).sum(axis=1) - is_bif.astype(np.int32)
        branching_density = np.maximum(0, within).astype(np.float32)

    x_norm = node_coords[:, 1] / max(1.0, float(w - 1))
    y_norm = node_coords[:, 0] / max(1.0, float(h - 1))
    node_features = np.stack(
        [x_norm, y_norm, node_degrees, node_calibers, node_probs, branching_density],
        axis=1,
    ).astype(np.float32)

    # Trace edges along non-node skeleton pixels between node components.
    non_node_skel = skel & (comp_map == 0)
    visited = np.zeros_like(non_node_skel, dtype=bool)

    neighbors_8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    src_list: list[int] = []
    dst_list: list[int] = []
    edge_feats: list[list[float]] = []

    # First, direct adjacency between distinct node components
    for r, c in zip(*np.nonzero(comp_map > 0)):
        u = int(comp_map[r, c]) - 1
        for dr, dc in neighbors_8:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w:
                v_comp = int(comp_map[nr, nc])
                if v_comp > 0 and (v_comp - 1) > u:
                    v = v_comp - 1
                    step = math.hypot(dr, dc)
                    cal = 0.5 * (node_calibers[u] + node_calibers[v])
                    pr = 0.5 * (node_probs[u] + node_probs[v])
                    feat = [step, step, 1.0, cal, pr]
                    src_list.extend([u, v])
                    dst_list.extend([v, u])
                    edge_feats.extend([feat, feat])

    # Trace connected segments of `non_node_skel`
    seg_ys, seg_xs = np.nonzero(non_node_skel)
    for sy, sx in zip(seg_ys, seg_xs):
        if visited[sy, sx]:
            continue
        q = deque([(int(sy), int(sx))])
        visited[sy, sx] = True
        seg_pixels: list[tuple[int, int]] = []
        touching_nodes: set[int] = set()
        arc_len = 0.0

        while q:
            r, c = q.popleft()
            seg_pixels.append((r, c))
            for dr, dc in neighbors_8:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < h and 0 <= nc < w):
                    continue
                if comp_map[nr, nc] > 0:
                    touching_nodes.add(int(comp_map[nr, nc]) - 1)
                elif non_node_skel[nr, nc] and not visited[nr, nc]:
                    visited[nr, nc] = True
                    arc_len += math.hypot(dr, dc)
                    q.append((nr, nc))

        if len(touching_nodes) >= 2:
            nodes_sorted = sorted(touching_nodes)
            mean_cal = float(np.mean([caliber_map[r, c] for r, c in seg_pixels]))
            mean_pr = float(np.mean([prob[r, c] for r, c in seg_pixels]))
            # Connect pairs of endpoints touching this segment
            for i in range(len(nodes_sorted)):
                for j in range(i + 1, len(nodes_sorted)):
                    u, v = nodes_sorted[i], nodes_sorted[j]
                    dy = float(node_coords[u, 0] - node_coords[v, 0])
                    dx = float(node_coords[u, 1] - node_coords[v, 1])
                    euclid = max(1e-6, math.hypot(dy, dx))
                    seg_arc = max(euclid, arc_len + 2.0)
                    tort = seg_arc / euclid
                    feat = [euclid, seg_arc, tort, mean_cal, mean_pr]
                    src_list.extend([u, v])
                    dst_list.extend([v, u])
                    edge_feats.extend([feat, feat])

    if len(src_list) == 0:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, EDGE_FEAT_DIM), dtype=torch.float32)
    else:
        edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
        edge_attr = torch.tensor(edge_feats, dtype=torch.float32)

    x_tensor = torch.from_numpy(node_features)
    extra = {"image_id": image_id} if image_id is not None else {}
    return make_graph_data(x=x_tensor, edge_index=edge_index, edge_attr=edge_attr, **extra)


def build_single_graph_chunk(
    image_ids: Sequence[str],
    prob_loader: Callable[[str], np.ndarray],
    chunk_path: str | Path,
    total_images: int | None = None,
    **graph_kwargs: Any,
) -> Path:
    """Build and atomically save one `graphs_chunk_XXXX.pt` file."""
    chunk_path = Path(chunk_path)
    chunk_path.parent.mkdir(parents=True, exist_ok=True)
    if chunk_path.exists():
        return chunk_path

    t0 = time.time()
    graphs = {}
    for img_id in image_ids:
        prob = prob_loader(img_id)
        graphs[img_id] = vessel_prob_to_graph(prob, image_id=img_id, **graph_kwargs)

    tmp = chunk_path.with_suffix(".tmp.pt")
    torch.save(graphs, tmp)
    os.replace(tmp, chunk_path)
    denom = total_images if total_images is not None else len(image_ids)
    print(f"[graphs] Saved {chunk_path.name} ({len(image_ids)} imgs, total={denom}) in {time.time() - t0:.1f}s", flush=True)
    return chunk_path


def cache_graphs_in_chunks(
    image_ids: Sequence[str],
    prob_loader: Callable[[str], np.ndarray],
    out_dir: str | Path,
    chunk_size: int = 1000,
    heartbeat_fn: Callable[[], None] | None = None,
    **graph_kwargs: Any,
) -> list[Path]:
    """Extract and save graphs in resumable chunks of `chunk_size` (default 1,000) images."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_chunks: list[Path] = []

    for start in range(0, len(image_ids), chunk_size):
        chunk_idx = start // chunk_size
        chunk_path = out_dir / f"graphs_chunk_{chunk_idx:04d}.pt"
        if not chunk_path.exists():
            batch_ids = image_ids[start : start + chunk_size]
            build_single_graph_chunk(
                batch_ids, prob_loader, chunk_path, total_images=len(image_ids), **graph_kwargs
            )
            if heartbeat_fn is not None:
                heartbeat_fn()
        saved_chunks.append(chunk_path)

    return saved_chunks


def build_vessel_prob_loader(
    df: Any,
    vessel_cache_dir: str | Path,
    local_tmp_dir: str | Path = "/content/tmp_vessels",
) -> Callable[[str], np.ndarray]:
    """Fast O(1) vessel probability loader avoiding per-image Drive FUSE `glob()`."""
    import shutil
    from graph_dr.frontend.preprocess import retry_io

    v_dir = Path(vessel_cache_dir)
    tmp_dir = Path(local_tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    npz_by_id: dict[str, str] = {}
    if "source_kind" in df.columns and "shard_path" in df.columns:
        for _, row in df.iterrows():
            if row["source_kind"] == "crop_npy_shard" and row["shard_path"]:
                npz_name = f"ves_{row['dataset']}_{Path(str(row['shard_path'])).stem}.npz"
                npz_by_id[str(row["image_id"])] = npz_name

    cache: dict[str, Any] = {"name": None, "data": None}

    def _load(iid: str) -> np.ndarray:
        npz_name = npz_by_id.get(iid)
        if npz_name is not None:
            if cache["name"] != npz_name:
                src = v_dir / npz_name
                dst = tmp_dir / npz_name
                if not dst.exists():
                    retry_io(lambda: shutil.copy2(str(src), str(dst)))
                with np.load(dst) as z:
                    cache["data"] = {k: z[k] for k in z.files}
                cache["name"] = npz_name
                try:
                    dst.unlink()
                except OSError:
                    pass
            return cache["data"][iid].astype(np.float32) / 255.0

        npy_p = v_dir / f"{iid}.npy"
        return retry_io(lambda: np.load(npy_p))

    return _load
