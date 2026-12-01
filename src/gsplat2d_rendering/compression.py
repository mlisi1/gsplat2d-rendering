# SPDX-License-Identifier: Apache-2.0
"""In-memory splat compression, applied right after a PLY is read.

Three levels, the same idea and same real effect as offline PLY-compression
tools in the Gaussian-Splatting ecosystem, applied to already-loaded arrays
rather than writing a separate cached `.ply` file to disk -- if a caller
loads the same model repeatedly (an interactive viewer would), it's their
job to cache the compressed result themselves; this module only compresses
what's already in memory.

Level 0: no change.
Level 1: every field stored as float16: half the model's VRAM (232 to 116
         bytes per splat at SH degree 3) and half the bytes the kernel's
         memory-bound per-splat stage reads, which it reads as stored (no
         per-frame float32 copy). Measured ~48 dB against float32.
Level 2: level 1 + SH `f_rest` truncated to `target_sh_degree` (default 1):
         44 bytes per splat at degree 1.
Level 3: level 1 + SH dropped entirely (degree 0, view-independent colour):
         26 bytes per splat.

Levels 2 and 3 are a memory feature only. The kernel evaluates colour
just for on-screen splats, so dropping SH saves no measurable render
time, while losing view-dependent colour costs ~22 dB on a real model.
Use them when a scene would not otherwise fit in VRAM or RAM.
"""
from __future__ import annotations

import numpy as np

from gsplat2d_rendering._log import warning

FP16_MAX = 65504.0


def to_fp16_safe(arr: np.ndarray, label: str = "") -> np.ndarray:
    """Converts to float16 (NaN/Inf zeroed, overflow clipped at the 99.9th
    percentile first since fp16's dynamic range is much narrower than
    fp32's -- see FP16_MAX). Returned as float16, genuinely smaller than
    the input, not round-tripped back to float32."""
    arr = arr.astype(np.float32)
    n_bad = int(np.sum(~np.isfinite(arr)))
    if n_bad > 0:
        warning(__name__, f"{label}: zeroing {n_bad:,} NaN/Inf values before fp16 conversion")
        arr = np.where(np.isfinite(arr), arr, 0.0)
    max_abs = float(np.abs(arr).max()) if arr.size else 0.0
    if max_abs > FP16_MAX:
        threshold = float(min(np.percentile(np.abs(arr), 99.9), FP16_MAX))
        n_clip = int(np.sum(np.abs(arr) > threshold))
        warning(__name__, f"{label}: clipping {n_clip:,} fp16-overflow values to ±{threshold:.1f}")
        arr = np.clip(arr, -threshold, threshold)
    return arr.astype(np.float16)


def prune_low_opacity(arrays: dict[str, np.ndarray], opacity_threshold: float) -> tuple[dict[str, np.ndarray], int]:
    """Permanently drops splats with activated opacity <= opacity_threshold
    -- not a compression technique (doesn't touch what survives, only
    removes what doesn't), a one-time load-time prune of splats that are
    already near-mathematically invisible. On real trained models it is
    common for a majority of splats to sit at very low opacity, so this is
    rarely a marginal cut -- it reduces N itself, which helps every
    downstream stage (octree size, VRAM, per-frame gather baseline), not
    just the specific frames a per-frame culling technique happens to trim.

    `arrays["opacity"]` is the raw (pre-sigmoid) field per io/ply.py's
    contract; sigmoid is applied here only to decide what to keep, the
    stored field for whatever survives stays in its original raw form.

    threshold <= 0.0 is a true no-op (returns arrays unchanged, 0 removed)
    rather than "keep everything with opacity > 0" -- so the off-by-default
    case really means off, not silently dropping exactly-zero-opacity
    splats."""
    if opacity_threshold <= 0.0:
        return arrays, 0
    activated_opacity = 1.0 / (1.0 + np.exp(-arrays["opacity"][:, 0].astype(np.float64)))
    keep = activated_opacity > opacity_threshold
    n_removed = int((~keep).sum())
    pruned = {name: arr[keep] for name, arr in arrays.items()}
    return pruned, n_removed


def truncate_sh(features_rest: np.ndarray, current_degree: int, target_degree: int) -> tuple[np.ndarray, int]:
    """features_rest: [N, K, 3] with K = (current_degree+1)**2 - 1.
    Returns (truncated_features_rest, new_degree)."""
    new_degree = min(current_degree, target_degree)
    if new_degree >= current_degree:
        return features_rest, current_degree
    keep = (new_degree + 1) ** 2 - 1
    return features_rest[:, :keep, :], new_degree


def apply_compression(
    arrays: dict[str, np.ndarray],
    degree: int,
    level: int,
    target_sh_degree: int = 1,
) -> tuple[dict[str, np.ndarray], int]:
    """arrays: xyz / opacity / scaling / rotation / features_dc / features_rest,
    as produced by io/ply.py before the torch conversion. Returns the
    (possibly modified) arrays dict and the (possibly reduced) SH degree."""
    if level <= 0:
        return arrays, degree

    fp16_fields = ("xyz", "opacity", "scaling", "rotation", "features_dc", "features_rest")
    arrays = dict(arrays)
    for name in fp16_fields:
        if arrays[name].size:
            arrays[name] = to_fp16_safe(arrays[name], name)

    if level == 2:
        arrays["features_rest"], degree = truncate_sh(arrays["features_rest"], degree, target_sh_degree)
    elif level >= 3:
        arrays["features_rest"], degree = truncate_sh(arrays["features_rest"], degree, 0)

    return arrays, degree
