# SPDX-License-Identifier: Apache-2.0
"""Cameras and ablation configs for tools/bench.py. Kept free of model or
dataset paths: everything specific to a scene comes in on the command line."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np
import torch

import gsplat2d_rendering as gs2d

# name -> (load kwargs, Renderer kwargs). "octree": True attaches the
# model's octree (built or loaded next to the PLY, see load_or_build_octree).
CONFIGS: dict[str, tuple[dict, dict]] = {
    "brute": ({}, {}),
    "culled": ({}, {"octree": True}),
    "culled_narrow": ({}, {"octree": True, "culling_narrow_phase": True}),
    "culled_screen": ({}, {"octree": True, "screen_size_culling": True}),
    "max_sigma3": ({}, {"max_sigma": 3.0}),
    "fast_sort": ({}, {"fast_sort": True}),
    "fast_culled": ({}, {"octree": True, "fast_sort": True}),
    "fp16": ({"compression_level": 1}, {}),
    "fp16_culled": ({"compression_level": 1}, {"octree": True}),
    "sh1": ({"compression_level": 2, "target_sh_degree": 1}, {}),
    "sh0": ({"compression_level": 3}, {}),
    # Ablations: octree leaf size (default 5000), Gaussian truncation, LOD.
    "leaf1k": ({}, {"octree": {"leaf_max": 1000}}),
    "leaf2k": ({}, {"octree": {"leaf_max": 2000}}),
    "leaf20k": ({}, {"octree": {"leaf_max": 20000}}),
    "leaf50k": ({}, {"octree": {"leaf_max": 50000}}),
    "max_sigma2": ({}, {"max_sigma": 2.0}),
    "max_sigma2.5": ({}, {"max_sigma": 2.5}),
    "lod8": ({}, {"octree": {"lod": True}, "octree_lod": True, "lod_leaf_pixel_threshold": 8.0}),
    "lod16": ({}, {"octree": {"lod": True}, "octree_lod": True, "lod_leaf_pixel_threshold": 16.0}),
    "lod32": ({}, {"octree": {"lod": True}, "octree_lod": True, "lod_leaf_pixel_threshold": 32.0}),
}
DEFAULT_CONFIGS = "brute,culled,fast_sort,fp16,max_sigma3"


@dataclass
class Scene:
    ply: str
    cameras: list = field(default_factory=list)


def eval_cameras(path: str, every: int, device: str = "cuda") -> list:
    """Cameras from a JSON with a "views" list of {width, height, fx, fy,
    cx, cy, w2c_3x4_row_major} (x_cam = R x_world + t, OpenCV axes)."""
    views = json.load(open(path))["views"][::every]
    cams = []
    for v in views:
        m = np.asarray(v["w2c_3x4_row_major"], dtype=np.float64).reshape(3, 4)
        k = gs2d.Intrinsics(width=v["width"], height=v["height"], fx=v["fx"], fy=v["fy"],
                            cx=v["cx"], cy=v["cy"])
        cams.append(gs2d.Camera.from_w2c(m[:, :3], m[:, 3], k, device=device))
    return cams


def orbit_cameras(xyz: torch.Tensor, n: int, width: int, height: int, fov_deg: float,
                  up: str, radius_pct: float = 50.0, device: str = "cuda") -> list:
    """n cameras on a circle around the splats' median, at the radius
    enclosing radius_pct% of them, looking at the median. Deterministic."""
    g = torch.Generator().manual_seed(0)
    sample = xyz[torch.randperm(len(xyz), generator=g)[:200_000].to(xyz.device)].float().cpu().numpy()
    centre = np.median(sample, axis=0)
    radius = np.percentile(np.linalg.norm(sample - centre, axis=1), radius_pct)
    axis = {"x": 0, "y": 1, "z": 2}[up]
    a, b = [i for i in range(3) if i != axis]
    up_vec = np.eye(3)[axis]
    k = gs2d.Intrinsics.from_fov(width, height, fov_x=math.radians(fov_deg))
    cams = []
    for i in range(n):
        t = 2 * math.pi * i / n
        eye = centre.copy()
        eye[a] += radius * math.cos(t)
        eye[b] += radius * math.sin(t)
        eye[axis] += 0.4 * radius
        cams.append(gs2d.Camera.look_at(eye=eye, target=centre, intrinsics=k, up=up_vec, device=device))
    return cams


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = float(((a.clamp(0, 1) - b.clamp(0, 1)) ** 2).mean())
    return float("inf") if mse == 0 else 10 * math.log10(1.0 / mse)
