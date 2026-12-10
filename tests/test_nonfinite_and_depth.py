# SPDX-License-Identifier: Apache-2.0
"""Load-time handling of non-finite PLY values, and depth back-projection."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from plyfile import PlyData, PlyElement

import gsplat2d_rendering as gs2d
from gsplat2d_rendering.compression import neutralize_nonfinite


def _arrays(n=6):
    return {
        "xyz": np.zeros((n, 3), np.float32), "opacity": np.zeros((n, 1), np.float32),
        "scaling": np.full((n, 3), -2.0, np.float32),
        "rotation": np.tile(np.float32([1, 0, 0, 0]), (n, 1)),
        "features_dc": np.zeros((n, 1, 3), np.float32), "features_rest": np.zeros((n, 9), np.float32),
    }


def test_nonfinite_rows_become_invisible_not_visible():
    a = _arrays()
    a["opacity"][0] = -np.inf           # dead splat: must stay dead
    a["opacity"][1] = np.inf
    a["scaling"][2, 2] = np.nan         # even in the collapsed third axis
    a["xyz"][3, 0] = np.nan
    a["rotation"][4, 1] = np.inf
    a["features_rest"][5, 3] = np.nan   # colour only: zeroed, row kept
    out = neutralize_nonfinite(a)
    assert all(np.isfinite(v).all() for v in out.values())
    sig = 1 / (1 + np.exp(-out["opacity"][:, 0]))
    assert sig[0] < 1e-12 and sig[1] > 1 - 1e-12
    for row in (2, 3, 4):
        assert not out["rotation"][row].any() and sig[row] < 1e-12
        assert (out["scaling"][row] == -30).all()
    assert out["rotation"][5, 0] == 1 and out["features_rest"][5, 3] == 0


def test_loader_drops_dead_splats(tmp_path):
    n = 4
    names = ["x", "y", "z", "opacity", "scale_0", "scale_1", "rot_0", "rot_1", "rot_2", "rot_3",
             "f_dc_0", "f_dc_1", "f_dc_2"]
    data = np.zeros(n, dtype=[(k, "f4") for k in names])
    data["scale_0"] = data["scale_1"] = -2.0
    data["rot_0"] = 1.0
    data["opacity"][0] = -np.inf
    data["scale_0"][1] = np.nan
    path = tmp_path / "m.ply"
    PlyData([PlyElement.describe(data, "vertex")]).write(str(path))
    model = gs2d.load_gaussian_model(str(path), device="cpu", opacity_threshold=0.005)
    assert model.num_points == 2       # both bad rows fall under any positive threshold
    model = gs2d.load_gaussian_model(str(path), device="cpu", opacity_threshold=0.0)
    assert torch.sigmoid(model.raw_opacity[:2]).max() < 1e-12
    assert not model.raw_rotation[1].any()


def test_depth_to_points_casts_through_pixel_centres():
    """Width 5 with cx = 2.5: pixel 2's centre is on the optical axis."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    k = gs2d.Intrinsics(width=5, height=3, fx=4.0, fy=4.0, cx=2.5, cy=1.5)
    cam = gs2d.Camera.from_w2c(np.eye(3), np.zeros(3), k)
    pts = gs2d.depth_to_points(cam, torch.full((3, 5), 2.0, device="cuda"))
    assert torch.allclose(pts[1, 2], torch.tensor([0.0, 0.0, 2.0], device="cuda"), atol=1e-5)
    assert torch.allclose(pts[0, 0], torch.tensor([-1.0, -0.5, 2.0], device="cuda"), atol=1e-5)
