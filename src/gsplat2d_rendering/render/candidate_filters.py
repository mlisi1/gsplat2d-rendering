# SPDX-License-Identifier: Apache-2.0
"""Display/debug filters over the candidate rows that survived the octree
cull (or every row, brute force), right before rasterizing: sparsity,
crop box, live opacity threshold. They narrow a row index rather than
copying tensors (see leaf_gather.py).

Each filter is opt-in (its disabled value is a no-op) and independent of
the others; `apply_candidate_filters` runs them in a fixed order and laps
the profiler after each one.

The per-splat narrow-phase and screen-size culls that used to live here
were removed (2026-12-02): correct, but they cost time without saving
rasterizer work, since the kernel rejects off-screen and tiny splats
cheaply itself.
"""
from __future__ import annotations

from typing import Callable

import torch

from gsplat2d_rendering.culling import visible_point_mask_bounds_torch

_XYZ, _OPACITY, _SCALING, _ROTATION, _FEATURES_DC, _FEATURES_REST = range(6)

Bounds = tuple[tuple[float, float], tuple[float, float], tuple[float, float]]


def _narrow(index: torch.Tensor | None, keep: torch.Tensor) -> torch.Tensor:
    return torch.nonzero(keep, as_tuple=True)[0] if index is None else index[keep]


def apply_candidate_filters(
    fields: tuple[torch.Tensor, ...], index: torch.Tensor | None,
    lap: Callable[[str], None], *,
    sparsity: int,
    bounds: Bounds | None,
    min_opacity: float,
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
