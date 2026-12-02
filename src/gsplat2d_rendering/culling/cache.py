# SPDX-License-Identifier: Apache-2.0
"""On-disk cache wrapper around octree.py's build_octree -- the entry point
most callers actually want: load a cached index if present, build (and
cache) one on request, or return None to mean "culling disabled, render
every splat every frame."
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from gsplat2d_rendering._log import warning
from gsplat2d_rendering.culling.octree import Octree, build_octree, load_octree, save_octree


DEFAULT_LEAF_MAX = 5000
DEFAULT_MAX_DEPTH = 8


def index_cache_path(ply_path: str | Path, opacity_threshold: float = 0.0,
                     leaf_max: int = DEFAULT_LEAF_MAX,
                     max_depth: int = DEFAULT_MAX_DEPTH) -> Path:
    """<ply_dir>/.gsplat2d_rendering/<ply_stem>[_opacityN][_leafN_depthN].idx.npz

    `opacity_threshold` changes *which* splats exist (see
    compression.py's prune_low_opacity), not just how they're stored --
    an octree built at one threshold is structurally invalid for a model
    loaded at a different one (wrong point count, wrong point identities).
    Suffixing the cache filename only when nonzero keeps every existing
    cache built before opacity pruning existed valid and reachable at its
    original path (opacity_threshold=0.0 is still the default).

    `leaf_max`/`max_depth` are suffixed the same way, only when not the
    defaults: a cache built at one leaf size used to be returned for any
    other, silently, and callers sharing one PLY (several projects) may
    want different sizes side by side."""
    ply_path = Path(ply_path)
    suffix = f"_opacity{opacity_threshold:g}" if opacity_threshold > 0.0 else ""
    if (leaf_max, max_depth) != (DEFAULT_LEAF_MAX, DEFAULT_MAX_DEPTH):
        suffix += f"_leaf{leaf_max}_depth{max_depth}"
    return ply_path.parent / ".gsplat2d_rendering" / f"{ply_path.stem}{suffix}.idx.npz"


def load_or_build_octree(
    ply_path: str | Path,
    xyz: np.ndarray,
    leaf_max: int = DEFAULT_LEAF_MAX,
    max_depth: int = DEFAULT_MAX_DEPTH,
    build_index: bool = False,
    opacity_threshold: float = 0.0,
) -> Octree | None:
    """Loads a cached index if present; builds (and caches) one if
    `build_index` is set and no cache exists; otherwise returns None
    (culling disabled -- the caller renders every splat every frame).

    `opacity_threshold` must be the same value the model was actually
    loaded with (see index_cache_path) -- passed through here only to pick
    the right cache file, this function doesn't prune anything itself.
    A loaded cache whose point count doesn't match `xyz` (e.g. a stale
    cache, or `xyz` itself changed on disk) fails loudly here rather than
    crashing confusingly later in GaussianModel.reorder_ with an
    out-of-range index."""
    # Cache-decision-level messages only, below -- load_octree/build_octree/
    # save_octree already report their own leaf counts/timing themselves
    # (see culling/octree.py), so this function doesn't repeat those figures.
    cache_path = index_cache_path(ply_path, opacity_threshold, leaf_max, max_depth)
    if cache_path.is_file():
        octree = load_octree(cache_path)
        if octree.flat_indices.shape[0] != xyz.shape[0]:
            raise ValueError(
                f"Cached octree at {cache_path} covers {octree.flat_indices.shape[0]:,} points, "
                f"but the loaded model has {xyz.shape[0]:,} -- stale cache (e.g. from a different "
                f"opacity_threshold, or the PLY changed on disk). Delete {cache_path} or pass "
                "build_index=True to regenerate it."
            )
        return octree
    if not build_index:
        warning(__name__, f"No octree index at {cache_path} and build_index=False -- culling disabled")
        return None

    octree = build_octree(xyz, leaf_max=leaf_max, max_depth=max_depth)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    save_octree(cache_path, octree)
    return octree
