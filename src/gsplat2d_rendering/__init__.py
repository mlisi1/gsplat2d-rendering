# SPDX-License-Identifier: Apache-2.0
"""Rendering for trained 2D Gaussian Splatting (surfel) and 3D Gaussian
Splatting (3DGS) models: load a PLY, optionally build an octree for
culling, render from any camera pose with the library's own rasterizer.
Documentation: https://mlisi1.github.io/gsplat2d-rendering/
"""
from gsplat2d_rendering._log import (
    NORMAL,
    SILENT,
    VERBOSE,
    get_verbosity,
    set_verbosity,
)
from gsplat2d_rendering.camera import Camera, Intrinsics
from gsplat2d_rendering.culling import (
    Octree,
    build_octree,
    load_octree,
    load_or_build_octree,
    save_octree,
)
from gsplat2d_rendering.io import (
    ChunkedPlyReader,
    detect_sh_degree,
    load_gaussian_model,
    load_gaussian_model_range,
    resolve_ply_path,
    write_gaussian_model,
)
from gsplat2d_rendering.model import GaussianModel, concat_gaussian_models
from gsplat2d_rendering.render import (
    Bounds,
    Renderer,
    RenderMode,
    RenderResult,
    depth_to_normal,
    depth_to_points,
)
from gsplat2d_rendering.streaming import ChunkManager

__all__ = [
    "ChunkManager",
    "GaussianModel",
    "concat_gaussian_models",
    "load_gaussian_model",
    "write_gaussian_model",
    "load_gaussian_model_range",
    "ChunkedPlyReader",
    "detect_sh_degree",
    "resolve_ply_path",
    "Camera",
    "Intrinsics",
    "Octree",
    "build_octree",
    "save_octree",
    "load_octree",
    "load_or_build_octree",
    "Renderer",
    "RenderResult",
    "depth_to_normal",
    "depth_to_points",
    "RenderMode",
    "Bounds",
    "set_verbosity",
    "get_verbosity",
    "SILENT",
    "NORMAL",
    "VERBOSE",
]

__version__ = "0.1.0"
