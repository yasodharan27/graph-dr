"""Deterministic fundus preprocessing ported from DiabeticRetinopathy.

Pipeline:
  1. Assert input path points to `raw/` and NEVER `processed/` (especially IDRiD).
  2. Fundus crop: grey > 12, > 2% lit pixels per row/col, min box 10%, resize 512x512.
  3. Gamma Correction (gamma = 1.2) via 256-entry LUT.
  4. LAB L-channel CLAHE (8x8 tile grid, clip limit 2.0).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


class PreprocessingPathError(ValueError):
    """Raised when an input image path violates the `raw/`-only invariant."""


def assert_raw_input_path(input_path: str | Path) -> Path:
    """Enforce that `input_path` points to a `raw/` directory and NEVER `processed/`.

    Prevents double-preprocessing (e.g. on IDRiD or already-preprocessed caches).
    """
    p = Path(input_path)
    parts_lower = [part.lower() for part in p.parts]
    if "processed" in parts_lower:
        raise PreprocessingPathError(
            f"Refusing to preprocess {input_path!r}: path contains 'processed/'. "
            "Preprocessing must only run on 'raw/' inputs so it is never applied twice."
        )
    if "raw" not in parts_lower:
        raise PreprocessingPathError(
            f"Refusing to preprocess {input_path!r}: path must contain a 'raw/' directory."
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
    """Crop black borders around the fundus disk and resize to `(image_size, image_size)`.

    Rules:
      - Greyscale mask: `grey > grey_threshold` (default 12).
      - Keep rows/cols where fraction of lit pixels exceeds `lit_fraction` (default 2%).
      - If resulting bounding box width or height < `min_box_fraction` of original (default 10%),
        fall back to full image before resizing to avoid degenerate crops.
    """
    h, w = image_bgr.shape[:2]
    if image_bgr.ndim == 3:
        grey = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    else:
        grey = image_bgr

    lit = grey > grey_threshold
    row_frac = lit.mean(axis=1)
    col_frac = lit.mean(axis=0)

    rows = np.flatnonzero(row_frac > lit_fraction)
    cols = np.flatnonzero(col_frac > lit_fraction)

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
) -> np.ndarray:
    """Deterministic preprocessing: Fundus crop + resize(512) -> Gamma(1.2) -> LAB CLAHE(2.0, 8x8)."""
    cropped = crop_fundus_and_resize(
        image_bgr,
        grey_threshold=grey_threshold,
        lit_fraction=lit_fraction,
        min_box_fraction=min_box_fraction,
        image_size=image_size,
    )
    toned = apply_gamma_correction(cropped, gamma=gamma)
    enhanced = apply_lab_clahe(toned, clip_limit=clip_limit, tile_grid_size=tile_grid_size)
    return enhanced


def preprocess_file(
    input_path: str | Path,
    output_path: str | Path,
    **kwargs,
) -> Path:
    """Read a `raw/` image, preprocess deterministically, and write to `output_path`."""
    src = assert_raw_input_path(input_path)
    dst = Path(output_path)
    if os.path.abspath(src) == os.path.abspath(dst):
        raise PreprocessingPathError("Refusing to overwrite raw input image in place.")

    img = cv2.imread(str(src))
    if img is None:
        raise ValueError(f"Failed to read image at {src}")

    out = preprocess_array(img, **kwargs)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(dst), out):
        raise IOError(f"Failed to write preprocessed image to {dst}")
    return dst
