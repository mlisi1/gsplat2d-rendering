# SPDX-License-Identifier: Apache-2.0
"""Narrow public entry point: a built Camera in, RGB (+ depth) out as plain
numpy arrays. No project-specific types -- callers own pose/intrinsics
conventions and image-processing decisions (JPEG quality, distortion,
publishing, etc.); this layer only runs the rasterizer and moves the
result to CPU.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gsplat2d_rendering.camera import Camera
from gsplat2d_rendering.culling import Octree
from gsplat2d_rendering.model import GaussianModel
from gsplat2d_rendering.render.candidate_filters import Bounds
from gsplat2d_rendering.render.display_modes import RenderMode
from gsplat2d_rendering.render.rasterizer import SplatRenderer


@dataclass
class RenderResult:
    rgb: np.ndarray             # (H, W, 3) uint8
    depth: np.ndarray | None    # (H, W) float32, model-space units
    num_rendered: int           # splats actually rendered this frame (post-culling)
    # Only populated when Renderer(with_extras=True); see RenderOutput in
    # rasterizer.py for what each field is raw/un-rotated relative to.
    alpha: np.ndarray | None = None        # (H, W) float32
    normal: np.ndarray | None = None       # (3, H, W) float32, camera-space
    middepth: np.ndarray | None = None     # (H, W) float32


def _to_host(tensors: list) -> list:
    """GPU tensors -> numpy, via one non-blocking copy each into pinned
    memory and a single sync. Pinned copies run about twice as fast as
    pageable `.cpu()` (11 MB per 1559x1039 frame: 0.8 vs 1.4 ms). Each array
    gets its own buffer from torch's caching host allocator, which reuses a
    buffer only after its array is gone, so a caller can keep frames."""
    import torch

    out = []
    for t in tensors:
        if t is None or not t.is_cuda:
            out.append(t)
            continue
        host = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
        host.copy_(t, non_blocking=True)
        out.append(host)
    if any(t is not None and t.is_cuda for t in tensors):
        torch.cuda.current_stream().synchronize()
    return [None if t is None else t.numpy() for t in out]


class Renderer:
    """One instance per loaded model. Holds the model + culling/LOD
    configuration; `render()` is the per-frame entry point, taking an
    already-built `Camera` (see camera.py)."""

    def __init__(self, model: GaussianModel, device: str = "cuda",
                 with_depth: bool = True, octree: Octree | None = None,
                 culling_enabled: bool = True, culling_narrow_phase: bool = False,
                 culling_margin: float = 0.0, screen_size_culling: bool = False,
                 screen_size_min_pixels: float = 1.0, octree_lod: bool = False,
                 lod_leaf_pixel_threshold: float = 16.0, with_extras: bool = False,
                 exact_tiles: bool = False, max_sigma: float = 0.0,
                 near_crossing: bool = False, fast_sort: bool = False):
        self.device = device
        self.with_depth = with_depth
        self._rasterizer = SplatRenderer(
            model, device=device, octree=octree, culling_enabled=culling_enabled,
            culling_narrow_phase=culling_narrow_phase,
            culling_margin=culling_margin, screen_size_culling=screen_size_culling,
            screen_size_min_pixels=screen_size_min_pixels, octree_lod=octree_lod,
            lod_leaf_pixel_threshold=lod_leaf_pixel_threshold, with_extras=with_extras,
            exact_tiles=exact_tiles, max_sigma=max_sigma, near_crossing=near_crossing,
            fast_sort=fast_sort)

    @property
    def last_visible_count(self) -> int:
        return self._rasterizer.last_visible_count

    def enable_profiling(self) -> None:
        """Turn on per-stage timing collection. Off by default -- see
        get_last_timings()/get_profiling_stats() to read results, and
        profiling.py for why this is opt-in rather than a render() kwarg."""
        self._rasterizer.enable_profiling()

    def disable_profiling(self) -> None:
        self._rasterizer.disable_profiling()

    def get_last_timings(self) -> dict[str, float] | None:
        """Per-stage ms for the most recent render() call (including this
        layer's CPU copy-back), or None if profiling is off."""
        return self._rasterizer.get_last_timings()

    def get_profiling_stats(self) -> dict[str, dict[str, float]]:
        """Per-stage {count, mean_ms, min_ms, max_ms, total_ms} accumulated
        since enable_profiling() or the last reset_profiling()."""
        return self._rasterizer.get_profiling_stats()

    def reset_profiling(self) -> None:
        self._rasterizer.reset_profiling()

    def render(
        self, camera: Camera, *,
        render_mode: RenderMode = "gaussian", point_size: float = 0.01,
        sparsity: int = 1, bounds: Bounds | None = None, min_opacity: float = 0.0,
        depth_ratio: float = 0.0,
    ) -> RenderResult:
        """See SplatRenderer.render() for what each keyword-only param does
        -- forwarded straight through."""
        import torch

        with torch.no_grad():
            output = self._rasterizer.render(
                camera, render_mode=render_mode, point_size=point_size, sparsity=sparsity,
                bounds=bounds, min_opacity=min_opacity, depth_ratio=depth_ratio,
                want_rgb8=True,
            )
            depth = output.depth if self.with_depth else None
            rgb, depth, alpha, normal, middepth = _to_host(
                [output.rgb8, depth, output.alpha, output.normal, output.middepth])
            # _to_host synchronized on the copies, so this lap is honest.
            self._rasterizer.profiler.lap("copy_to_cpu")
        return RenderResult(
            rgb=rgb, depth=depth, num_rendered=output.num_rendered,
            alpha=alpha, normal=normal, middepth=middepth,
        )
