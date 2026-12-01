# SPDX-License-Identifier: Apache-2.0
"""Which model rows a frame renders, and how they reach the kernel.

Plain leaf culling passes the visible leaves as row ranges
(`rasterize(..., row_ranges=)`): the kernel packs their rows itself, with
no per-frame index. Candidate filters need a row index, which they narrow
(`rasterize(..., index=)`). Either way the kernel reads rows in place;
only LOD proxies and point/disk modes, which render modified attributes,
gather copies. A gathered copy of every visible splat (~230 bytes each at
SH degree 3) used to cost about as much as rendering them.

PRECONDITION: the model is in the octree's leaf-contiguous order
(`model.reorder_(torch.from_numpy(octree.flat_indices))`), so leaf j's
rows are `node_offsets[j]:node_offsets[j+1]`. Otherwise the index silently
selects the wrong splats.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from gsplat2d_rendering.culling.frustum import (
    SPLAT_REACH_SIGMAS,
    leaf_reach_aabbs,
    lowpass_pad_ndc,
    padded_aabbs,
    splat_reach_aabbs,
    visible_leaf_mask_torch,
)
from gsplat2d_rendering.render.candidate_filters import apply_candidate_filters
from gsplat2d_rendering.render.lod_blend import append_proxies


def leaf_cull_boxes(node_aabbs: torch.Tensor, node_offsets: torch.Tensor, model):
    """`visible_leaves`' reach and opaque boxes for a model in leaf order,
    computed once per model: culling tests where splats can draw, not just
    their centres."""
    return (splat_reach_aabbs(node_offsets, model.xyz, model.raw_opacity, model.raw_scaling),
            leaf_reach_aabbs(node_aabbs, node_offsets, model.raw_scaling))


def visible_leaves(reach_aabbs: torch.Tensor, opaque_aabbs: torch.Tensor,
                   node_aabbs: torch.Tensor, camera, *, lowpass: bool, render_mode: str,
                   point_size: float) -> torch.Tensor:
    """[L] bool: leaves with any splat the kernel can draw from `camera`.
    `reach_aabbs` bound each splat's own reach (`splat_reach_aabbs`);
    disk mode draws every splat opaque, so it uses `opaque_aabbs` (each
    leaf's largest scale at full opacity, `leaf_reach_aabbs`); point mode
    replaces every scale with `point_size`, so it grows the centre boxes
    by that. Low-pass blobs widen the frustum by their pixel radius."""
    if render_mode == "disk":
        reach_aabbs = opaque_aabbs
    elif render_mode == "point":
        reach_aabbs = padded_aabbs(node_aabbs, SPLAT_REACH_SIGMAS * point_size)
    pad = lowpass_pad_ndc(camera.width, camera.height) if lowpass else (0.0, 0.0)
    return visible_leaf_mask_torch(reach_aabbs, camera.full_proj_transform, pad)


def leaf_row_index(node_offsets: torch.Tensor, leaf_mask: torch.Tensor) -> torch.Tensor:
    """int64 rows of every True leaf, leaf by leaf in model order.

    `.item()` on the row count is a deliberate, small sync: a
    variable-length index is data-dependent. Its payload is
    O(visible leaves), not O(N)."""
    visible = torch.nonzero(leaf_mask, as_tuple=True)[0]
    if visible.numel() == 0:
        return torch.zeros(0, dtype=torch.int64, device=leaf_mask.device)
    starts = node_offsets[visible]
    lengths = node_offsets[visible + 1] - starts
    total = int(lengths.sum().item())
    return torch.repeat_interleave(starts, lengths) + (
        torch.arange(total, device=starts.device)
        - torch.repeat_interleave(torch.cumsum(lengths, 0) - lengths, lengths)
    )


@dataclass
class Selection:
    raw: tuple                            # attribute tensors to rasterize
    index: torch.Tensor | None            # rows of `raw` to render, or None
    row_ranges: tuple | None              # (leaf offsets, visible leaves), or None
    count: tuple | None                   # (_async_count result) when row_ranges is set


def select_rows(model, leaf_fine, leaf_coarse, node_offsets, leaf_lengths, proxies, camera,
                lap: Callable[[str], None], *, render_mode: str, **filters) -> Selection:
    """`filters`: apply_candidate_filters' keyword options."""
    fields = (model.xyz, model.raw_opacity, model.raw_scaling,
              model.raw_rotation, model.features_dc, model.features_rest)
    if render_mode != "gaussian":
        # Their reach tests use the trained scale and opacity, which these
        # modes override.
        filters = {**filters, "narrow_phase": False, "screen_size": False}
    coarse = leaf_coarse is not None and bool(leaf_coarse.any())
    filtered = (filters["sparsity"] > 1 or filters["bounds"] is not None
                or filters["min_opacity"] > 0.0 or (
                    leaf_fine is not None and (filters["narrow_phase"] or filters["screen_size"])))
    if leaf_fine is not None and not (filtered or coarse or render_mode != "gaussian"):
        return Selection(fields, None, (node_offsets, leaf_fine), _async_count(leaf_lengths, leaf_fine))

    index = leaf_row_index(node_offsets, leaf_fine) if leaf_fine is not None else None
    index = apply_candidate_filters(fields, index, camera, has_leaf_gather=leaf_fine is not None,
                                    lap=lap, **filters)
    if coarse or render_mode != "gaussian":
        raw = fields if index is None else tuple(f[index] for f in fields)
        return Selection(append_proxies(leaf_coarse, raw, proxies), None, None, None)
    return Selection(fields, index, None, None)


def _async_count(lengths: torch.Tensor, mask: torch.Tensor):
    """Rows in the masked leaves, copied to pinned host memory without a
    sync. Returns (host tensor, event): read it after event.synchronize()."""
    total = (lengths * mask).sum()
    host = torch.empty((), dtype=total.dtype, pin_memory=True)
    host.copy_(total, non_blocking=True)
    event = torch.cuda.Event()
    event.record()
    return host, event
