# SPDX-License-Identifier: Apache-2.0
"""Per-splat culls must keep every splat that can draw on screen."""
from __future__ import annotations

import math

import numpy as np
import torch

import gsplat2d_rendering as gs2d
from gsplat2d_rendering.culling import splat_reach, visible_point_mask_exact_torch

K = gs2d.Intrinsics(width=200, height=100, fx=100.0, fy=100.0)
CAM = gs2d.Camera.from_w2c(np.eye(3), np.zeros(3), K, device="cpu")  # looks down +z


def _logit(o):
    return math.log(o / (1 - o))


def test_big_splat_centred_outside_is_kept():
    # Left frustum edge at x = -z (cx = 100, fx = 100); centres 0.2 outside it.
    xyz = torch.tensor([[-2.2, 0.0, 2.0], [-2.2, 0.0, 2.0]])
    log_scales = torch.log(torch.tensor([[0.5, 0.5], [0.01, 0.01]]))
    logits = torch.full((2,), _logit(0.9))
    world, _ = splat_reach(xyz, log_scales, logits, CAM.world_view_transform, 100.0, lowpass=False)
    keep = visible_point_mask_exact_torch(xyz, CAM.full_proj_transform, reach=world)
    assert keep.tolist() == [True, False]
    assert not visible_point_mask_exact_torch(xyz, CAM.full_proj_transform).any()


def test_lowpass_blob_sets_the_minimum_pixel_radius():
    xyz = torch.tensor([[0.0, 0.0, 50.0]])
    log_scales = torch.log(torch.tensor([[1e-4, 1e-4]]))
    logits = torch.full((1,), _logit(0.9))
    _, bare = splat_reach(xyz, log_scales, logits, CAM.world_view_transform, 100.0, lowpass=False)
    _, blob = splat_reach(xyz, log_scales, logits, CAM.world_view_transform, 100.0, lowpass=True)
    assert bare.item() < 0.01 and blob.item() > 2.0  # r/sqrt(2) + 0.5 at o = 0.9


def test_behind_camera_is_never_culled_by_reach():
    xyz = torch.tensor([[0.0, 0.0, -1.0]])
    world, pixel = splat_reach(xyz, torch.zeros(1, 2), torch.zeros(1), CAM.world_view_transform,
                               100.0, lowpass=True)
    assert math.isinf(world.item()) and math.isinf(pixel.item())
