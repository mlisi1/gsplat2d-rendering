# SPDX-License-Identifier: Apache-2.0
"""Renderer(supersample=k): the scaled camera is exactly the k-times finer
grid, the reduction averages colour and alpha and takes the nearest hit
for depth (with normal/median depth from the same sub-sample), and
culling stays exact at the finer grid."""
from __future__ import annotations

import numpy as np
import pytest
import torch

pytest.importorskip("gsplat2d_rendering._raster._C")
if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

import gsplat2d_rendering as gs2d  # noqa: E402
from gsplat2d_rendering.render import supersample as ss  # noqa: E402
from gsplat2d_rendering.render.rasterizer import SplatRenderer  # noqa: E402
from test_renderer_paths import CAMS, K, _model, _octree  # noqa: E402


@pytest.mark.parametrize("k", [2, 3])
def test_scaled_camera_is_the_finer_grid(k):
    cam = CAMS[0]
    fine_k = gs2d.Intrinsics(width=K.width * k, height=K.height * k, fx=K.fx * k, fy=K.fy * k,
                             cx=K.cx * k, cy=K.cy * k)
    ref = gs2d.Camera.from_w2c(np.array(cam.w2c).reshape(3, 4)[:, :3],
                               np.array(cam.w2c).reshape(3, 4)[:, 3], fine_k)
    got = ss.supersample_camera(cam, k)
    for f in ("width", "height", "fx", "fy", "cx", "cy", "w2c", "campos"):
        assert getattr(got, f) == pytest.approx(getattr(ref, f)), f
    torch.testing.assert_close(got.full_proj_transform, ref.full_proj_transform)


def test_nearest_hit_and_take_sample():
    depth = torch.tensor([[0.0, 3.0, 0.0, 0.0],
                          [2.0, 5.0, 0.0, 0.0]], device="cuda")
    nearest, idx = ss.nearest_hit(depth, 2, with_index=True)
    assert nearest.tolist() == [[2.0, 0.0]]
    assert ss.nearest_hit(depth, 2).tolist() == [[2.0, 0.0]]
    normal = torch.arange(3 * 2 * 4, dtype=torch.float32, device="cuda").reshape(3, 2, 4)
    picked = ss.take_sample(normal, idx)
    assert picked[:, 0, 0].tolist() == normal[:, 1, 0].tolist()  # sub-sample (1, 0)


@pytest.fixture(scope="module")
def scene():
    model = _model()
    return model, _octree(model)


@pytest.mark.parametrize("cam", range(len(CAMS)))
def test_reduction_matches_manual(scene, cam):
    model, _ = scene
    k = 2
    res = gs2d.Renderer(model, with_extras=True, supersample=k).render(CAMS[cam])
    fine = SplatRenderer(model, with_extras=True).render(ss.supersample_camera(CAMS[cam], k),
                                                         lowpass_scale=k)
    assert res.rgb.shape == (K.height, K.width, 3)
    rgb = torch.nn.functional.avg_pool2d(fine.rgb[None], k)[0]
    np.testing.assert_array_equal(res.rgb, ss.to_rgb8(rgb).cpu().numpy())
    np.testing.assert_allclose(res.alpha, torch.nn.functional.avg_pool2d(
        fine.alpha[None, None], k)[0, 0].cpu().numpy(), rtol=1e-6, atol=1e-7)
    blocks = fine.depth.reshape(K.height, k, K.width, k).permute(0, 2, 1, 3).reshape(K.height, K.width, -1)
    hit = torch.where(blocks > 0, blocks, torch.inf).amin(-1)
    want = torch.where(torch.isinf(hit), 0.0, hit).cpu().numpy()
    np.testing.assert_array_equal(res.depth, want)
    assert res.normal.shape == (3, K.height, K.width)
    assert res.middepth.shape == (K.height, K.width)


def test_supersample_one_is_unchanged(scene):
    model, _ = scene
    a = gs2d.Renderer(model).render(CAMS[1])
    b = gs2d.Renderer(model, supersample=1).render(CAMS[1])
    np.testing.assert_array_equal(a.rgb, b.rgb)
    np.testing.assert_array_equal(a.depth, b.depth)


@pytest.mark.parametrize("cam", range(len(CAMS)))
def test_culled_equals_brute(scene, cam):
    model, octree = scene
    brute = gs2d.Renderer(model, supersample=2).render(CAMS[cam])
    culled = gs2d.Renderer(model, octree=octree, supersample=2).render(CAMS[cam])
    np.testing.assert_array_equal(brute.rgb, culled.rgb)
    np.testing.assert_array_equal(brute.depth, culled.depth)


@pytest.mark.parametrize("k", [2, 3])
def test_subpixel_splat_keeps_its_trained_weight(k):
    """A low-pass model's blob is sized in the pixels it was trained at. A
    lone sub-pixel splat must cover about as much of the native image
    (summed alpha) supersampled as at native resolution, not 1/k^2 of it."""
    one = lambda t: t.cuda()[None]
    model = gs2d.GaussianModel(
        xyz=one(torch.tensor([0.013, -0.021, 10.0])), raw_opacity=one(torch.tensor([0.0])),
        raw_scaling=one(torch.tensor([-9.0, -9.0])), raw_rotation=one(torch.tensor([1.0, 0, 0, 0])),
        features_dc=one(torch.ones(1, 3)), features_rest=torch.zeros(1, 0, 3, device="cuda"),
        active_sh_degree=0)
    cam = gs2d.Camera.from_w2c(np.eye(3), np.zeros(3), K)
    native = gs2d.Renderer(model, with_extras=True).render(cam).alpha.sum()
    sampled = gs2d.Renderer(model, with_extras=True, supersample=k).render(cam).alpha.sum()
    assert sampled == pytest.approx(native, rel=0.03)
    fine = SplatRenderer(model, with_extras=True).render(ss.supersample_camera(cam, k))
    shrunk = fine.alpha.sum().item() / k ** 2  # the blob left at fine-pixel size
    assert shrunk < native / (k * k) * 1.1


def test_rejects_bad_factor(scene):
    with pytest.raises(ValueError):
        gs2d.Renderer(scene[0], supersample=0)
