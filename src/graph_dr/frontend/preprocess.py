"""Deterministic fundus preprocessing & ShardFrameReader for `crop-frames-v1` `.npy` shards.

Verified against `crop_frames.py` in DiabeticRetinopathy:
  - Shards are `float16`, shape `(N, 512, 512, 3)`, pixel range `[0.0, 1.0]`, channel order `RGB`.
  - Preprocessing pipeline for raw images (`DDR`, `IDRiD`, `Messidor-2`):
    1. Assert input path points to `raw/` (or local extracted `ddr_raw`) and NEVER `processed/`.
    2. Fundus crop: grey > 12, > 2% lit pixels per row/col, min box 10%, resize 512x512.
    3. Gamma Correction (gamma = 1.2) via 256-entry LUT.
    4. LAB L-channel CLAHE (8x8 tile grid, clip limit 2.0).
"""

from __future__ import annotations

import os
import shutil
import tarfile
import time
from collections import OrderedDict
from pathlib import Path
from typing import Callable, Tuple, TypeVar

import cv2
import numpy as np

T = TypeVar("T")


class PreprocessingPathError(ValueError):
    """Raised when an input violates `raw/`-only or no-double-preprocessing invariants."""


def retry_io(fn: Callable[[], T], max_attempts: int = 5, base_delay: float = 1.0) -> T:
    """Retry transient Drive FUSE `OSError`s with exponential backoff."""
    for attempt in range(max_attempts):
        try:
            return fn()
        except OSError:
            if attempt == max_attempts - 1:
                raise
            time.sleep(base_delay * (2 ** attempt))
    raise RuntimeError("unreachable")


def assert_raw_input_path(input_path: str | Path) -> Path:
    """Enforce that `input_path` points to a `raw/` (or `ddr_raw`) directory and NEVER `processed/`."""
    p = Path(input_path)
    parts_lower = [part.lower() for part in p.parts]
    if "processed" in parts_lower:
        raise PreprocessingPathError(
            f"Refusing to preprocess {input_path!r}: path contains 'processed/'. "
            "Preprocessing must only run on raw inputs so it is never applied twice."
        )
    if "raw" not in parts_lower and "ddr_raw" not in parts_lower:
        raise PreprocessingPathError(
            f"Refusing to preprocess {input_path!r}: path must contain 'raw/' or 'ddr_raw/'."
        )
    return p


def apply_gamma_correction(image_bgr: np.ndarray, gamma: float = 1.2) -> np.ndarray:
    """Power-law gamma correction via 256-entry uint8 LUT."""
    if gamma <= 0:
        raise ValueError(f"gamma must be > 0, got {gamma}")
    inv_gamma = 1.0 / float(gamma)
    table = np.array([((i / 255.0) ** inv_gamma) * 255.0 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(image_bgr, table)


def apply_lab_clahe(
    image_bgr: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE strictly to the L channel in CIE LAB space."""
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tuple(tile_grid_size))
    if image_bgr.ndim == 2:
        return clahe.apply(image_bgr)
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_ch = clahe.apply(l_ch)
    merged = cv2.merge((l_ch, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def crop_fundus_and_resize(
    image_bgr: np.ndarray,
    grey_threshold: int = 12,
    lit_fraction: float = 0.02,
    min_box_fraction: float = 0.10,
    image_size: int = 512,
) -> np.ndarray:
    """Crop black borders around the fundus disk and resize to `(image_size, image_size)`."""
    h, w = image_bgr.shape[:2]
    grey = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr

    lit = grey > grey_threshold
    rows = np.flatnonzero(lit.mean(axis=1) > lit_fraction)
    cols = np.flatnonzero(lit.mean(axis=0) > lit_fraction)

    if len(rows) > 0 and len(cols) > 0:
        y0, y1 = int(rows[0]), int(rows[-1]) + 1
        x0, x1 = int(cols[0]), int(cols[-1]) + 1
        if (y1 - y0) >= min_box_fraction * h and (x1 - x0) >= min_box_fraction * w:
            image_bgr = image_bgr[y0:y1, x0:x1]

    return cv2.resize(image_bgr, (image_size, image_size), interpolation=cv2.INTER_AREA)


def preprocess_array(
    image_bgr: np.ndarray,
    gamma: float = 1.2,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
    grey_threshold: int = 12,
    lit_fraction: float = 0.02,
    min_box_fraction: float = 0.10,
    image_size: int = 512,
    is_preprocessed: bool = False,
) -> np.ndarray:
    """Deterministic preprocessing: Fundus crop + resize(512) -> Gamma(1.2) -> LAB CLAHE(2.0, 8x8)."""
    if is_preprocessed:
        raise PreprocessingPathError("Refusing to run Gamma+CLAHE on already preprocessed frame.")
    cropped = crop_fundus_and_resize(
        image_bgr,
        grey_threshold=grey_threshold,
        lit_fraction=lit_fraction,
        min_box_fraction=min_box_fraction,
        image_size=image_size,
    )
    toned = apply_gamma_correction(cropped, gamma=gamma)
    return apply_lab_clahe(toned, clip_limit=clip_limit, tile_grid_size=tile_grid_size)


def preprocess_file(
    input_path: str | Path,
    output_path: str | Path,
    is_preprocessed: bool = False,
    **kwargs,
) -> Path:
    """Read a `raw/` image, preprocess deterministically, and write to `output_path`."""
    if is_preprocessed:
        raise PreprocessingPathError("Refusing to preprocess an already preprocessed sample.")
    src = assert_raw_input_path(input_path)
    dst = Path(output_path)
    if os.path.abspath(src) == os.path.abspath(dst):
        raise PreprocessingPathError("Refusing to overwrite raw input image in place.")

    img = retry_io(lambda: cv2.imread(str(src)))
    if img is None:
        raise ValueError(f"Failed to read image at {src}")

    out = preprocess_array(img, is_preprocessed=False, **kwargs)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(dst), out):
        raise IOError(f"Failed to write preprocessed image to {dst}")
    return dst


def extract_ddr_tar(tar_path: str | Path, dest_dir: str | Path = "/content/ddr_raw") -> Path:
    """Copy `ddr_grading_test_3725.tar` once locally and extract it to `dest_dir`."""
    dest = Path(dest_dir)
    marker = dest / ".EXTRACTED_OK"
    if marker.exists():
        return dest

    dest.mkdir(parents=True, exist_ok=True)
    local_tar = dest / Path(tar_path).name
    if not local_tar.exists():
        retry_io(lambda: shutil.copy2(str(tar_path), str(local_tar)))

    with tarfile.open(local_tar, "r") as tf:
        tf.extractall(dest)

    try:
        local_tar.unlink()
    except OSError:
        pass
    marker.write_text("ok", encoding="utf-8")
    return dest


class ShardFrameReader:
    """Bounded-disk reader for `crop-frames-v1` `.npy` shards (`float16`, `(N, 512, 512, 3)`, RGB `[0, 1]`).

    Keeps rotating shards on local disk as long as `free_gb >= min_free_gb` (default 15.0 GB)
    so later epochs reuse local files without re-copying from Drive FUSE; evicts oldest unpinned
    `.npy` files only when free disk drops below `min_free_gb`.
    """

    def __init__(
        self,
        local_cache_dir: str | Path = "/content/tmp_shards",
        max_cached_shards: int = 2,
        on_copy_fn: Callable[[], None] | None = None,
        min_free_gb: float = 15.0,
    ):
        self.local_cache_dir = Path(local_cache_dir)
        self.local_cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_cached_shards = max(1, int(max_cached_shards))
        self.min_free_gb = float(min_free_gb)
        self._cached: OrderedDict[str, tuple[Path, np.ndarray]] = OrderedDict()
        self._disk_lru: OrderedDict[Path, None] = OrderedDict()
        self._pinned_files: set[Path] = set()
        self.copy_count: int = 0
        self.on_copy_fn = on_copy_fn

    def reset_copy_count(self) -> int:
        c = self.copy_count
        self.copy_count = 0
        return c

    def close(self) -> None:
        """Close all open mmap handles."""
        while self._cached:
            _, (_, old_arr) = self._cached.popitem(last=False)
            try:
                if hasattr(old_arr, "_mmap") and old_arr._mmap is not None:
                    old_arr._mmap.close()
            except Exception:
                pass
            del old_arr

    def _evict_disk_if_low(self) -> None:
        """Evict oldest unpinned local `.npy` shards only when free disk < `min_free_gb`."""
        while self._disk_lru:
            free_gb = shutil.disk_usage(self.local_cache_dir).free / (1024.0 ** 3)
            if free_gb >= self.min_free_gb:
                break
            victim = None
            for cand in self._disk_lru:
                if cand not in self._pinned_files:
                    victim = cand
                    break
            if victim is None:
                break
            self._disk_lru.pop(victim, None)
            if victim.exists():
                try:
                    victim.unlink()
                except OSError:
                    pass

    def _load_local_mmap(self, shard_path: str | Path, pin: bool = False) -> tuple[Path, np.ndarray]:
        src = Path(shard_path)
        local_file = self.local_cache_dir / f"{src.parent.parent.name}_{src.name}"
        if pin:
            self._pinned_files.add(local_file)

        src_size = src.stat().st_size if src.exists() else -1
        needs_copy = not local_file.exists() or (src_size >= 0 and local_file.stat().st_size != src_size)
        if needs_copy:
            self._evict_disk_if_low()
            if self.on_copy_fn is not None:
                self.on_copy_fn()
            t0 = time.time()
            retry_io(lambda: shutil.copy2(str(src), str(local_file)))
            copy_s = time.time() - t0
            self.copy_count += 1
            sz_mb = local_file.stat().st_size / (1024.0 * 1024.0)
            mb_s = sz_mb / max(copy_s, 1e-6)
            free_gb = shutil.disk_usage(self.local_cache_dir).free / (1024.0 ** 3)
            print(
                f"[shard] copy {src.name} {sz_mb:.0f}MB in {copy_s:.1f}s ({mb_s:.1f} MB/s) | free={free_gb:.1f}GB",
                flush=True,
            )
            if self.on_copy_fn is not None:
                self.on_copy_fn()

        self._disk_lru[local_file] = None
        self._disk_lru.move_to_end(local_file)

        arr = np.load(local_file, mmap_mode="r")
        if arr.ndim != 4 or arr.shape[1:] != (512, 512, 3):
            raise ValueError(f"Unexpected shard shape {arr.shape} in {shard_path}")
        if arr.dtype not in (np.float16, np.float32):
            raise ValueError(f"Unexpected shard dtype {arr.dtype} in {shard_path}; expected float16/float32 RGB [0, 1]")
        return local_file, arr

    def _get_shard_array(self, shard_path: str | Path, pin: bool = False) -> np.ndarray:
        key = str(shard_path)
        if key in self._cached:
            local_file = self._cached[key][0]
            if pin:
                self._pinned_files.add(local_file)
            self._disk_lru[local_file] = None
            self._disk_lru.move_to_end(local_file)
            self._cached.move_to_end(key)
            return self._cached[key][1]

        while len(self._cached) >= self.max_cached_shards:
            _, (old_local, old_arr) = self._cached.popitem(last=False)
            try:
                if hasattr(old_arr, "_mmap") and old_arr._mmap is not None:
                    old_arr._mmap.close()
            except Exception:
                pass
            del old_arr
            self._evict_disk_if_low()

        local_file, arr = self._load_local_mmap(shard_path, pin=pin)
        self._cached[key] = (local_file, arr)
        return arr

    def read_frame_rgb01(self, shard_path: str | Path, shard_index: int, pin: bool = False) -> np.ndarray:
        """Return `(512, 512, 3)` `float32` RGB frame in `[0.0, 1.0]`."""
        arr = self._get_shard_array(shard_path, pin=pin)
        frame = np.asarray(arr[int(shard_index)], dtype=np.float32)
        fmin, fmax = float(frame.min()), float(frame.max())
        if fmin < -1e-4 or fmax > 1.0 + 1e-4:
            raise ValueError(f"Shard frame out of [0, 1] range: min={fmin}, max={fmax}")
        return np.clip(frame, 0.0, 1.0)
