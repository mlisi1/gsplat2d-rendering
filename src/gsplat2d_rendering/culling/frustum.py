# SPDX-License-Identifier: Apache-2.0
"""GPU-native frustum/screen-size visibility tests, all torch (not numpy):
render/rasterizer.py's per-frame gather works from leaf-contiguous index
ranges (GaussianModel.reorder_ + Octree.node_offsets), not a per-point
boolean mask, so there's never a reason to materialize an N-length mask on
CPU.

Gribb & Hartmann's plane-extraction-from-clip-matrix method, a standard
generic graphics technique -- the matrix convention matches camera.py
(`clip_row = point_row @ full_proj_transform`, so planes are extracted from
*columns* of `full_proj_transform`, not rows).

Only 5 planes are tested (left/right/top/bottom/near); the far plane is
deliberately omitted because the CUDA rasterizer itself doesn't hard-clip at
zfar, so culling against it would incorrectly drop splats it would have
still rendered.
"""
from __future__ import annotations

import torch


def _frustum_planes(full_proj_transform: torch.Tensor):
    m = full_proj_transform
    planes = torch.stack([
        m[:, 0] + m[:, 3],  # left
        m[:, 3] - m[:, 0],  # right
        m[:, 1] + m[:, 3],  # bottom
        m[:, 3] - m[:, 1],  # top
        m[:, 2],            # near
    ], dim=0)
    return planes[:, :3], planes[:, 3]  # normals [5,3], d_vals [5]


def visible_leaf_mask_torch(node_aabbs: torch.Tensor, full_proj_transform: torch.Tensor) -> torch.Tensor:
    """Gribb-Hartmann p-vertex test, vectorized over all leaves -> [L] bool,
    entirely in torch on `full_proj_transform`'s own device. `node_aabbs`
    must already be a torch tensor on that device. This is the frustum
    broad-phase test -- see module docstring."""
    normals, d_vals = _frustum_planes(full_proj_transform)

    aabb_min = node_aabbs[:, :3]
    aabb_max = node_aabbs[:, 3:]

    pos_mask = normals.unsqueeze(1) >= 0  # [5, 1, 3]
    p_vertex = torch.where(pos_mask, aabb_max.unsqueeze(0), aabb_min.unsqueeze(0))  # [5, L, 3]
    dots = (p_vertex * normals.unsqueeze(1)).sum(dim=2) + d_vals.unsqueeze(1)
    return (dots >= 0).all(dim=0)


# Reach of a splat in standard deviations: o * exp(-rho/2) >= 1/255 needs
# rho <= 2 ln(255 o) <= 2 ln 255, the rasterizer's default alpha_min cutoff.
SPLAT_REACH_SIGMAS = 3.33


def leaf_reach_aabbs(node_aabbs: torch.Tensor, node_offsets: torch.Tensor,
                     log_scales: torch.Tensor) -> torch.Tensor:
    """Leaf AABBs grown by how far their splats can draw: SPLAT_REACH_SIGMAS
    times each leaf's largest scale. An octree bounds splat *centres*, and
    a large splat centred just outside the frustum still draws inside it
    (measured on a real 7.2M-splat model: splats culled by centre-only
    boxes covered 35% of the image). Same rule as the far plane: culling
    something the rasterizer would draw is a correctness bug. Rows must be
    in leaf-contiguous order (GaussianModel.reorder_); computed once per
    model, not per frame."""
    lengths = (node_offsets[1:] - node_offsets[:-1]).to(torch.int64)
    largest = log_scales.float().amax(dim=1).exp()
    reach = torch.segment_reduce(largest, "max", lengths=lengths, unsafe=True, initial=0.0)
    pad = (SPLAT_REACH_SIGMAS * reach.clamp_min(0.0)).to(node_aabbs.dtype).unsqueeze(1)
    return torch.cat([node_aabbs[:, :3] - pad, node_aabbs[:, 3:] + pad], dim=1)


def visible_point_mask_exact_torch(
    xyz: torch.Tensor, full_proj_transform: torch.Tensor, margin: float = 0.0,
) -> torch.Tensor:
    """Exact per-point Gribb-Hartmann test against the same 5 planes as
    `visible_leaf_mask_torch` (no far plane, same rationale), but on point
    centers directly instead of a leaf's AABB -- a narrow-phase refinement
    meant to run only on the (much smaller) candidate set that already
    passed the leaf-level broad phase, not the full point cloud, so it
    stays cheap.

    `margin`: this tests splat *centers*, which have zero screen-space
    extent, unlike the splats actually being rendered -- at margin=0 a
    splat can visibly pop out right as its center crosses the frustum edge,
    before its rendered footprint has actually left the screen. Inflates
    the plane test by this amount to compensate; tune from what you
    actually see at the frame edges, this isn't derived from splat scale."""
    normals, d_vals = _frustum_planes(full_proj_transform)
    dots = xyz @ normals.T + d_vals  # [K, 5]
    return (dots >= -margin).all(dim=1)


def visible_point_mask_screen_size_torch(
    xyz: torch.Tensor, scales: torch.Tensor, world_view_transform: torch.Tensor,
    focal_x: float, focal_y: float, cutoff: float = 3.0, min_pixel_radius: float = 1.0,
) -> torch.Tensor:
    """Screen-space size test: culls candidates whose projected footprint
    is smaller than `min_pixel_radius` pixels -- a splat that small
    contributes negligible unique detail. Meant to run only on points that
    already passed the frustum broad phase, same reasoning as
    `visible_point_mask_exact_torch`. Also reusable (with cutoff=1.0) for a
    leaf-level LOD fine/coarse decision, applied to a leaf's own
    center/radius instead of one splat's.

    Deliberately a coarse, conservative proxy rather than the rasterizer's
    exact projected-conic footprint (docs/rasterizer.md): the standard
    pinhole approximation, projected radius ~= focal * world_radius /
    depth, with `world_radius` the *larger* in-plane scale axis (worst
    case, so this never underestimates and over-culls) times `cutoff`.
    The rasterizer's own cutoff is sqrt(2 ln(255 * opacity)) standard
    deviations, at most ~3.33; the default 3.0 covers nearly all of it.
    Points behind the camera (depth <= 0)
    are never culled here -- that's frustum culling's job, not this test's;
    a non-positive depth just means 'not testable, keep it'."""
    n = xyz.shape[0]
    ones = xyz.new_ones((n, 1))
    xyz_h = torch.cat([xyz, ones], dim=-1)
    p_view = xyz_h @ world_view_transform
    depth = p_view[:, 2]

    world_radius = scales.amax(dim=-1) * cutoff
    focal = (focal_x + focal_y) * 0.5
    safe_depth = torch.clamp(depth, min=1e-6)
    pixel_radius = focal * world_radius / safe_depth

    return (depth <= 0) | (pixel_radius >= min_pixel_radius)


def visible_point_mask_bounds_torch(
    xyz: torch.Tensor,
    bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
) -> torch.Tensor:
    """Axis-aligned world-space AABB filter ("crop box"): keeps points whose
    center falls within `bounds = ((xmin, xmax), (ymin, ymax), (zmin,
    zmax))`. A display filter, not a visibility test -- combine with the
    frustum/octree mask via `&` rather than using it as a replacement for
    one. Same "narrow-phase mask on an already leaf-gathered candidate set"
    shape as `visible_point_mask_exact_torch`/`visible_point_mask_screen_size_torch`."""
    (xmin, xmax), (ymin, ymax), (zmin, zmax) = bounds
    lo = xyz.new_tensor([xmin, ymin, zmin])
    hi = xyz.new_tensor([xmax, ymax, zmax])
    return ((xyz >= lo) & (xyz <= hi)).all(dim=-1)
