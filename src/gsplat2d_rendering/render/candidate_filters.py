# SPDX-License-Identifier: Apache-2.0
"""Narrow-phase filters over the candidate rows that survived the octree
broad phase (or every row, brute force), right before rasterizing. They
narrow a row index rather than copying tensors (see leaf_gather.py). Split out of
rasterizer.py's core render() loop -- the filter list has grown from two
(culling_narrow_phase, screen_size_culling) to five (+ sparsity, crop-box
bounds, live opacity threshold), and inlining all of them was pushing that
file past this repo's soft line-count cap.

Each filter is opt-in (its disabled value is a no-op) and independent of
the others; `apply_candidate_filters` runs them in a fixed order --
cheapest/most-reducing first -- and laps the profiler after each one under
the same stage names rasterizer.py has always used, so existing
get_last_timings()/get_profiling_stats() consumers see no renamed/merged
stages from this split.

`culling_narrow_phase`/`screen_size_culling` stay gated on `has_leaf_gather`
(only meaningful once an octree broad phase has already reduced N -> K --
see rasterizer.py's class docstring); `sparsity`/`bounds`/`min_opacity` are
plain display/debug filters with no such precondition, so they run
unconditionally, octree or not.
"""
from __future__ import annotations

from typing import Callable

import torch

from gsplat2d_rendering.camera import Camera
from gsplat2d_rendering.culling.frustum import splat_reach
from gsplat2d_rendering.culling import (
    visible_point_mask_bounds_torch,
    visible_point_mask_exact_torch,
)

_XYZ, _OPACITY, _SCALING, _ROTATION, _FEATURES_DC, _FEATURES_REST = range(6)

Bounds = tuple[tuple[float, float], tuple[float, float], tuple[float, float]]


def _narrow(index: torch.Tensor | None, keep: torch.Tensor) -> torch.Tensor:
    return torch.nonzero(keep, as_tuple=True)[0] if index is None else index[keep]


def apply_candidate_filters(
    fields: tuple[torch.Tensor, ...], index: torch.Tensor | None, camera: Camera,
    has_leaf_gather: bool, lap: Callable[[str], None], *,
    narrow_phase: bool, margin: float,
    screen_size: bool, min_pixel_radius: float,
    sparsity: int,
    bounds: Bounds | None,
    min_opacity: float,
    lowpass: bool = True,
) -> torch.Tensor | None:
    """`fields`: the model's full raw tensors; `index`: the candidate rows
    (None = all of them). Returns the surviving rows, in order. Each test
    reads only the fields it needs, at the candidate rows."""
    def rows(field: torch.Tensor) -> torch.Tensor:
        return field if index is None else field[index]

    if sparsity > 1:
        n = fields[_XYZ].shape[0]
        index = (torch.arange(0, n, sparsity, device=fields[_XYZ].device) if index is None
                 else index[::sparsity])
    lap("sparsity")

    def reach():
        # Where each candidate can draw (splat_reach), for both tests below.
        return splat_reach(rows(fields[_XYZ]).float(), rows(fields[_SCALING]),
                           rows(fields[_OPACITY]), camera.world_view_transform,
                           min(camera.fx, camera.fy), lowpass)

    if narrow_phase and has_leaf_gather:
        world, _ = reach()
        keep = visible_point_mask_exact_torch(rows(fields[_XYZ]).float(), camera.full_proj_transform,
                                              margin=margin, reach=world)
        index = _narrow(index, keep)
    lap("narrow_cull")

    if screen_size and has_leaf_gather:
        # Lossy by design: drops splats whose whole footprint, low-pass blob
        # included, is under min_pixel_radius.
        _, pixel = reach()
        index = _narrow(index, pixel >= min_pixel_radius)
    lap("screen_size_cull")

    if bounds is not None:
        keep = visible_point_mask_bounds_torch(rows(fields[_XYZ]).float(), bounds)
        index = _narrow(index, keep)
    lap("bounds_cull")

    if min_opacity > 0.0:
        # Non-destructive per-frame equivalent of compression.py's
        # prune_low_opacity -- that one rebuilds the model and invalidates
        # any octree cache built at a different threshold; this is just a
        # mask, safe to change every frame (e.g. a GUI slider).
        keep = torch.sigmoid(rows(fields[_OPACITY]).float().squeeze(-1)) >= min_opacity
        index = _narrow(index, keep)
    lap("opacity_cull")

    return index
