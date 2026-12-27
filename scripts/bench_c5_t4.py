"""2-minute Colab T4 benchmark for C5 DINOv2-Small vs DINOv2-Base (512->518 + 300-node coupled GAT)."""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from graph_dr.fusion_head.corn_head import corn_loss
from graph_dr.models.dinov2_coupled_gat import DINOv2CoupledGATModel

BACKBONES = (
    "vit_small_patch14_reg4_dinov2.lvd142m",
    "vit_base_patch14_reg4_dinov2.lvd142m",
)
TRAIN_IMAGES_PER_EPOCH = 8763  # 2921 APTOS + 5842 EyePACS


def _synthetic_coupled_batch(
    batch_size: int,
    nodes_per_graph: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    imgs = torch.rand(batch_size, 3, 512, 512, device=device)
    grades = torch.randint(0, 5, (batch_size,), device=device)

    xs, eis, eas, batches = [], [], [], []
    offset = 0
    for i in range(batch_size):
        coords = torch.rand(nodes_per_graph, 2)
        other = torch.rand(nodes_per_graph, 4)
        xs.append(torch.cat([coords, other], dim=-1))
        idx = torch.arange(nodes_per_graph - 1, dtype=torch.long)
        src = torch.cat([idx, idx + 1]) + offset
        dst = torch.cat([idx + 1, idx]) + offset
        eis.append(torch.stack([src, dst], dim=0))
        eas.append(torch.rand(src.numel(), 5))
        batches.append(torch.full((nodes_per_graph,), i, dtype=torch.long))
        offset += nodes_per_graph

    gx = torch.cat(xs, dim=0).to(device)
    gei = torch.cat(eis, dim=1).to(device)
    gea = torch.cat(eas, dim=0).to(device)
    gb = torch.cat(batches, dim=0).to(device)
    return imgs, gx, gei, gea, gb, grades


def bench_one(
    backbone_name: str,
    batch_size: int,
    steps: int = 20,
    nodes_per_graph: int = 300,
    pretrained: bool = True,
    grad_checkpointing: bool = True,
) -> dict[str, float | str]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    model = DINOv2CoupledGATModel(
        backbone_name=backbone_name,
        pretrained=pretrained,
        backbone_img_size=518,
        grad_checkpointing=grad_checkpointing,
    ).to(device)
    model.train()

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=1e-2)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    imgs, gx, gei, gea, gb, grades = _synthetic_coupled_batch(batch_size, nodes_per_graph, device)

    if use_amp:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    # 2 warmup steps excluded from timing
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            lg = model(images=imgs, graph_x=gx, graph_edge_index=gei, graph_edge_attr=gea, graph_batch=gb)
            loss = corn_loss(lg, grades)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    if use_amp:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            lg = model(images=imgs, graph_x=gx, graph_edge_index=gei, graph_edge_attr=gea, graph_batch=gb)
            loss = corn_loss(lg, grades)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    if use_amp:
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    sec_per_step = dt / max(1, steps)
    peak_vram_gb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if use_amp else 0.0
    steps_per_ep = TRAIN_IMAGES_PER_EPOCH / float(batch_size)
    proj_min_ep = (sec_per_step * steps_per_ep) / 60.0

    del model, optimizer, scaler, imgs, gx, gei, gea, gb, grades
    gc.collect()
    if use_amp:
        torch.cuda.empty_cache()

    return {
        "backbone": backbone_name,
        "batch_size": float(batch_size),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "sec_per_step": round(sec_per_step, 4),
        "proj_train_min_per_epoch": round(proj_min_ep, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark C5 DINOv2 Small vs Base on T4 GPU.")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--nodes", type=int, default=300)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[8, 16])
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-grad-ckpt", action="store_true")
    args = parser.parse_args()

    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[bench_c5_t4] Device={dev_name} | steps={args.steps} | nodes/graph={args.nodes} | grad_ckpt={not args.no_grad_ckpt}", flush=True)
    for bb in BACKBONES:
        for bs in args.batch_sizes:
            try:
                res = bench_one(
                    bb,
                    batch_size=int(bs),
                    steps=int(args.steps),
                    nodes_per_graph=int(args.nodes),
                    pretrained=not args.no_pretrained,
                    grad_checkpointing=not args.no_grad_ckpt,
                )
                print(
                    f"  {res['backbone']} | bs={int(res['batch_size'])} | "
                    f"peak_vram={res['peak_vram_gb']:.2f} GB | {res['sec_per_step']:.3f} s/step | "
                    f"proj_train={res['proj_train_min_per_epoch']:.1f} min/epoch",
                    flush=True,
                )
            except RuntimeError as exc:
                print(f"  {bb} | bs={bs} | FAILED ({type(exc).__name__}: {str(exc)[:120]})", flush=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
