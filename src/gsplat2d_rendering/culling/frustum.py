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


def _frustum_planes(full_proj_transform: torch.Tensor, pad_ndc: tuple[float, float] = (0.0, 0.0)):
    m = full_proj_transform
    wx, wy = (1.0 + pad_ndc[0]) * m[:, 3], (1.0 + pad_ndc[1]) * m[:, 3]
    planes = torch.stack([
        m[:, 0] + wx,  # left
        wx - m[:, 0],  # right
        m[:, 1] + wy,  # bottom
        wy - m[:, 1],  # top
        m[:, 2],       # near
    ], dim=0)
    return planes[:, :3], planes[:, 3]  # normals [5,3], d_vals [5]


def visible_leaf_mask_torch(node_aabbs: torch.Tensor, full_proj_transform: torch.Tensor,
                            pad_ndc: tuple[float, float] = (0.0, 0.0)) -> torch.Tensor:
    """Gribb-Hartmann p-vertex test, vectorized over all leaves -> [L] bool,
    entirely in torch on `full_proj_transform`'s own device. `node_aabbs`
    must already be a torch tensor on that device. This is the frustum
    broad-phase test -- see module docstring. `pad_ndc`: (x, y) widening
    of the side planes in NDC units (2 / width per pixel), for footprints
    with a fixed pixel size such as the low-pass blob (`lowpass_pad_ndc`)."""
    normals, d_vals = _frustum_planes(full_proj_transform, pad_ndc)

    aabb_min = node_aabbs[:, :3]
    aabb_max = node_aabbs[:, 3:]

    pos_mask = normals.unsqueeze(1) >= 0  # [5, 1, 3]
    p_vertex = torch.where(pos_mask, aabb_max.unsqueeze(0), aabb_min.unsqueeze(0))  # [5, L, 3]
    dots = (p_vertex * normals.unsqueeze(1)).sum(dim=2) + d_vals.unsqueeze(1)
    return (dots >= 0).all(dim=0)


# Reach of a splat in standard deviations: o * exp(-rho/2) >= 1/255 needs
# rho <= 2 ln(255 o) <= 2 ln 255, the rasterizer's default alpha_min cutoff.
SPLAT_REACH_SIGMAS = 3.33
# The low-pass blob's radius at full opacity, in pixels: sqrt(ln 255), plus
# half a pixel since pixels are sampled at their centres (as splat_reach).
LOWPASS_BLOB_PIXELS = SPLAT_REACH_SIGMAS * 0.70710678 + 0.5


def lowpass_pad_ndc(width: int, height: int, lowpass_scale: float = 1.0) -> tuple[float, float]:
    """`visible_leaf_mask_torch`'s pad for low-pass models. A blob has a
    fixed pixel size, so a tiny splat centred just outside the image still
    draws inside it, however far away; no world-space growth of the leaf
    boxes covers that at every depth. `lowpass_scale`: the kernel's."""
    r = LOWPASS_BLOB_PIXELS * lowpass_scale
    return 2.0 * r / width, 2.0 * r / height


def padded_aabbs(node_aabbs: torch.Tensor, pad: float) -> torch.Tensor:
    """Leaf boxes grown by `pad` world units on every side."""
    return torch.cat([node_aabbs[:, :3] - pad, node_aabbs[:, 3:] + pad], dim=1)



def fp16_slack_aabbs(boxes: torch.Tensor) -> torch.Tensor:
    """Boxes computed from float32 splats, grown to hold the same splats
    read as fp16 (compression level 1+): rounding moves a centre by up to
    2^-11 of its magnitude and a scale by about |log scale| * 2^-11 (~1%)."""
    extent = (boxes[:, 3:] - boxes[:, :3]).amax(dim=1, keepdim=True).clamp_min(0.0)
    magnitude = boxes.abs().amax(dim=1, keepdim=True)
    return padded_aabbs(boxes, 2.0 ** -10 * magnitude + 0.02 * extent)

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
    return padded_aabbs(node_aabbs, (SPLAT_REACH_SIGMAS * reach.clamp_min(0.0))
                        .to(node_aabbs.dtype).unsqueeze(1))



def splat_reach_aabbs(node_offsets: torch.Tensor, xyz: torch.Tensor,
                      opacity_logits: torch.Tensor | None, log_scales: torch.Tensor | None,
                      alpha_min: float = 1.0 / 255.0, batch_rows: int = 1 << 20) -> torch.Tensor:
    """[L, 6] per-leaf boxes that every splat's drawn disc fits in: the
    union of each splat's centre +- its own reach, sqrt(2 ln(o/alpha_min))
    standard deviations of its larger scale. Exact like `leaf_reach_aabbs`
    but tighter, since one large or opaque splat no longer grows its whole
    leaf (10-16% fewer splats past leaf culling on real models). It needs
    every splat: SplatRenderer computes it once per model, a chunk
    manifest stores it (`Octree.reach_aabbs`). The low-pass
    blob is not included: it has a fixed pixel size (`lowpass_pad_ndc`).
    Rows must be in leaf-contiguous order. Splats the kernel culls as
    degenerate are left out; a leaf with none left gets an empty box,
    which no frustum test passes. Works through ~`batch_rows` rows at a
    time, whole leaves each, to bound the temporary memory (~45 B/row).
    With `opacity_logits`/`log_scales` None, the boxes bound the centres."""
    offsets = node_offsets.to(device="cpu", dtype=torch.int64)
    parts, leaf = [], 0
    while leaf < len(offsets) - 1:
        # At least one leaf per batch, however large.
        end = max(int(torch.searchsorted(offsets, offsets[leaf] + batch_rows, right=True)) - 1,
                  leaf + 1)
        lo, hi = int(offsets[leaf]), int(offsets[end])
        rows = lambda t: None if t is None else t[lo:hi]
        parts.append(_reach_boxes(offsets[leaf:end + 1] - lo, xyz[lo:hi], rows(opacity_logits),
                                  rows(log_scales), alpha_min))
        leaf = end
    if not parts:
        return xyz.new_zeros((0, 6), dtype=torch.float32)
    return torch.cat(parts)


def _reach_boxes(offsets, xyz, opacity_logits, log_scales, alpha_min):
    xyz = xyz.float()
    if opacity_logits is None:
        reach = xyz.new_zeros((xyz.shape[0], 1))
    else:
        o = torch.sigmoid(opacity_logits.float().reshape(-1))
        # 1.001: rounding slack against the kernel's own (log-space) alpha test.
        reach = (1.001 * torch.sqrt(2.0 * torch.log(o / alpha_min).clamp_min(0.0))
                 * log_scales.float().amax(dim=-1).exp()).unsqueeze(1)
    ok = (torch.isfinite(xyz).all(dim=1) & torch.isfinite(reach[:, 0])).unsqueeze(1)
    inf = torch.tensor(float("inf"), device=xyz.device)
    lo = torch.where(ok, xyz - reach, inf)
    hi = torch.where(ok, xyz + reach, -inf)
    lengths = (offsets[1:] - offsets[:-1]).to(xyz.device)
    seg = lambda t, op: torch.segment_reduce(t, op, lengths=lengths, axis=0, unsafe=True,
                                             initial=float("inf") if op == "min" else -float("inf"))
    return torch.cat([seg(lo, "min"), seg(hi, "max")], dim=1)


def splat_reach(xyz: torch.Tensor, log_scales: torch.Tensor, opacity_logits: torch.Tensor,
                world_view_transform: torch.Tensor, focal: float, lowpass: bool,
                alpha_min: float = 1.0 / 255.0) -> tuple[torch.Tensor, torch.Tensor]:
    """How far each splat can draw, as (world radius, pixel radius), with
    the rasterizer's own cutoff: o * exp(-rho/2) >= alpha_min, i.e.
    r = sqrt(2 ln(o / alpha_min)) standard deviations of the larger scale.
    With the 2DGS low-pass a splat also draws a screen-space blob of radius
    r / sqrt(2) px around its projected centre, however small it is; that
    is folded into both radii (in world units at the splat's depth).
    Splats behind the camera get infinite radii (never culled here)."""
    o = torch.sigmoid(opacity_logits.float().reshape(-1))
    r = torch.sqrt(2.0 * torch.log(o / alpha_min).clamp_min(0.0))
    world = r * log_scales.float().amax(dim=-1).exp()
    depth = (torch.cat([xyz, xyz.new_ones((xyz.shape[0], 1))], dim=-1) @ world_view_transform)[:, 2]
    safe = depth.clamp_min(1e-6)
    pixel = focal * world / safe
    if lowpass:
        blob = r * 0.70710678 + 0.5
        pixel = torch.maximum(pixel, blob)
        world = world + blob * safe / focal
    inf = torch.full_like(world, float("inf"))
    behind = depth <= 0
    return torch.where(behind, inf, world), torch.where(behind, inf, pixel)


def visible_point_mask_exact_torch(
    xyz: torch.Tensor, full_proj_transform: torch.Tensor, margin: float = 0.0,
    reach: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-splat frustum test against the same planes as
    `visible_leaf_mask_torch` (no far plane, same rationale), meant for the
    candidates that already passed the leaf-level broad phase.

    `reach`: each splat's world radius (`splat_reach`). A splat is kept
    while any of it can be in front of every side plane; the near plane
    tests the centre only, as the rasterizer does. Without `reach` only
    centres are tested, which drops splats centred just outside the view
    that still draw inside it (on a real 1M-splat model: 39 dB against
    rendering them). `margin`: extra slack, in world units when `reach` is
    given, else in raw clip-plane units."""
    normals, d_vals = _frustum_planes(full_proj_transform)
    dots = xyz @ normals.T + d_vals  # [K, 5]
    if reach is None:
        return (dots >= -margin).all(dim=1)
    dist = dots / normals.norm(dim=1)
    side = (dist[:, :4] >= -(reach.unsqueeze(1) + margin)).all(dim=1)
    return side & (dist[:, 4] >= -margin)


def visible_point_mask_screen_size_torch(
    xyz: torch.Tensor, scales: torch.Tensor, world_view_transform: torch.Tensor,
    focal_x: float, focal_y: float, cutoff: float = 3.0, min_pixel_radius: float = 1.0,
) -> torch.Tensor:
    """Screen-size estimate: keeps points whose radius, focal * cutoff *
    larger scale / depth, is at least `min_pixel_radius` pixels. For
    splats, prefer `splat_reach`'s pixel radius: this estimate ignores
    opacity and the low-pass blob, which keeps sub-pixel splats ~2 px wide.
    Points behind the camera are kept: that is frustum culling's job."""
    n = xyz.shape[0]
    xyz_h = torch.cat([xyz, xyz.new_ones((n, 1))], dim=-1)
    depth = (xyz_h @ world_view_transform)[:, 2]
    world_radius = scales.amax(dim=-1) * cutoff
    focal = (focal_x + focal_y) * 0.5
    radius = focal * world_radius / torch.clamp(depth, min=1e-6)
    return (depth <= 0) | (radius >= min_pixel_radius)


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
