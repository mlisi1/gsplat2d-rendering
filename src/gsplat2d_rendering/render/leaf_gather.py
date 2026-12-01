# SPDX-License-Identifier: Apache-2.0
"""Model rows of the leaves that pass the octree broad phase, as one index
tensor. The rasterizer reads those rows in place (`_raster.rasterize(...,
index=)`), so culling never copies splat attributes: a gathered copy of
every visible splat (~230 bytes each at SH degree 3) used to cost about
as much as rendering them.

PRECONDITION: the model is in the octree's leaf-contiguous order
(`model.reorder_(torch.from_numpy(octree.flat_indices))`), so leaf j's
rows are `node_offsets[j]:node_offsets[j+1]`. Otherwise the index silently
selects the wrong splats.
"""
from __future__ import annotations

import torch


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
