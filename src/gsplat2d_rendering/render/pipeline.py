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
from gsplat2d_rendering.render.rasterizer import RenderOutput, SplatRenderer
from gsplat2d_rendering.render import supersample as ss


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
    """One instance per loaded model. Holds the model + culling
    configuration; `render()` is the per-frame entry point, taking an
    already-built `Camera` (see camera.py)."""

    def __init__(self, model: GaussianModel, device: str = "cuda",
                 with_depth: bool = True, octree: Octree | None = None,
                 culling_enabled: bool = True, culling_narrow_phase: bool = False,
                 culling_margin: float = 0.0, screen_size_culling: bool = False,
                 screen_size_min_pixels: float = 1.0, with_extras: bool = False,
                 exact_tiles: bool = False, max_sigma: float = 0.0,
                 near_crossing: bool = False, fast_sort: bool = False,
                 supersample: int = 1):
        """`supersample=k` renders k x k samples per pixel and reduces them
        on the GPU (render/supersample.py): less aliasing and shimmer on
        sub-pixel detail, for roughly k^2 times the raster work. Depth
        is the nearest hit, not a mean. 1 (default) renders as before."""
        if int(supersample) != supersample or supersample < 1:
            raise ValueError(f"supersample must be a positive integer, got {supersample}")
        self.device = device
        self.with_depth = with_depth
        self.supersample = int(supersample)
        self._rasterizer = SplatRenderer(
            model, device=device, octree=octree, culling_enabled=culling_enabled,
            culling_narrow_phase=culling_narrow_phase,
            culling_margin=culling_margin, screen_size_culling=screen_size_culling,
            screen_size_min_pixels=screen_size_min_pixels, with_extras=with_extras,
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

        k = self.supersample
        with torch.no_grad():
            output = self._rasterizer.render(
                ss.supersample_camera(camera, k) if k > 1 else camera,
                render_mode=render_mode, point_size=point_size, sparsity=sparsity,
                bounds=bounds, min_opacity=min_opacity, depth_ratio=depth_ratio,
                want_rgb8=k == 1,
            )
            if k > 1:
                output = self._reduce(output, k)
            depth = output.depth if self.with_depth else None
            rgb, depth, alpha, normal, middepth = _to_host(
                [output.rgb8, depth, output.alpha, output.normal, output.middepth])
            # _to_host synchronized on the copies, so this lap is honest.
            self._rasterizer.profiler.lap("copy_to_cpu")
        return RenderResult(
            rgb=rgb, depth=depth, num_rendered=output.num_rendered,
            alpha=alpha, normal=normal, middepth=middepth,
        )

    def _reduce(self, out: RenderOutput, k: int) -> RenderOutput:
        extras = out.normal is not None
        depth, idx = None, None
        if extras:
            depth, idx = ss.nearest_hit(out.depth, k, with_index=True)
        elif self.with_depth:
            depth = ss.nearest_hit(out.depth, k)
        reduced = RenderOutput(
            rgb=ss.downsample_mean(out.rgb, k), depth=depth, num_rendered=out.num_rendered,
            alpha=None if out.alpha is None else ss.downsample_mean(out.alpha, k),
            normal=None if not extras else ss.take_sample(out.normal, idx),
            middepth=None if out.middepth is None else ss.take_sample(out.middepth, idx),
            num_pairs=out.num_pairs)
        reduced.rgb8 = ss.to_rgb8(reduced.rgb)
        self._rasterizer.profiler.lap("supersample")
        return reduced
