# SPDX-License-Identifier: Apache-2.0
"""Every SplatRenderer/Renderer path on a 3D Gaussian (3DGS) model against
brute force, bit for bit, as test_renderer_paths.py does for surfels.
Culling tests world boxes while the kernel draws an affine (EWA)
footprint, so these also check that the boxes and the low-pass pad cover
everything the kernel can draw."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from reference_render import random_scene
from test_renderer_paths import CAMS, K, _octree, _render, assert_same

import gsplat2d_rendering as gs2d  # noqa: E402
from gsplat2d_rendering.render.rasterizer import SplatRenderer  # noqa: E402

N, SH = 6000, 2


def _model(dtype=torch.float32, antialiased=False, seed=3, spread=3.0, scale_range=(-4.0, -1.5)):
    means, quats, ls, logits, dc, rest = random_scene(N, sh_degree=SH, seed=seed, spread=spread,
                                                      scale_range=scale_range, num_scales=3)
    f = lambda t: t.to("cuda", dtype)
    return gs2d.GaussianModel(xyz=means.cuda(), raw_opacity=f(logits[:, None]), raw_scaling=f(ls),
                              raw_rotation=f(quats), features_dc=f(dc), features_rest=f(rest),
                              active_sh_degree=SH, antialiased=antialiased)


@pytest.fixture(scope="module")
def scene():
    model = _model()
    return model, _octree(model)


def test_primitive():
    assert _model().primitive == "3dgs" and _model().lowpass


@pytest.mark.parametrize("cam", range(len(CAMS)))
def test_leaf_culling_matches_brute_force(scene, cam):
    model, octree = scene
    brute = _render(SplatRenderer(model, with_extras=True), CAMS[cam])
    culled = _render(SplatRenderer(model, octree=octree, with_extras=True), CAMS[cam])
    assert_same(brute, culled)
    assert culled.num_rendered < N and culled.normal is None


def test_large_gaussians_near_the_camera():
    """Big, close Gaussians: where an affine footprint could reach further
    than the world-space box culling tests."""
    model = _model(seed=4, spread=1.5, scale_range=(-2.0, 0.0))
    octree = _octree(model)
    for c in CAMS:
        assert_same(_render(SplatRenderer(model), c), _render(SplatRenderer(model, octree=octree), c))


@pytest.mark.parametrize("cam", range(len(CAMS)))
def test_index_path_matches_row_ranges(scene, cam):
    model, octree = scene
    brute = _render(SplatRenderer(model), CAMS[cam])
    for r in (SplatRenderer(model), SplatRenderer(model, octree=octree)):
        assert_same(brute, _render(r, CAMS[cam], min_opacity=0.5 / 255))


@pytest.mark.parametrize("mode,point_size", [("disk", 0.01), ("point", 0.01), ("point", 0.3)])
def test_display_modes_culled_match_brute_force(scene, mode, point_size):
    model, octree = scene
    for c in CAMS:
        assert_same(_render(SplatRenderer(model), c, render_mode=mode, point_size=point_size),
                    _render(SplatRenderer(model, octree=octree), c, render_mode=mode,
                            point_size=point_size))


@pytest.mark.parametrize("antialiased", [False, True])
def test_fp16_and_antialiased_culled_match_brute_force(antialiased):
    model = _model(torch.float16, antialiased=antialiased)
    octree = _octree(model)
    for c in CAMS:
        assert_same(_render(SplatRenderer(model), c), _render(SplatRenderer(model, octree=octree), c))


@pytest.mark.parametrize("cam", range(len(CAMS)))
def test_supersample_culled_equals_brute(scene, cam):
    model, octree = scene
    brute = gs2d.Renderer(model, supersample=2, with_extras=True).render(CAMS[cam])
    culled = gs2d.Renderer(model, octree=octree, supersample=2, with_extras=True).render(CAMS[cam])
    np.testing.assert_array_equal(brute.rgb, culled.rgb)
    np.testing.assert_array_equal(brute.depth, culled.depth)
    assert culled.normal is None and culled.middepth.shape == (K.height, K.width)


def test_ply_round_trip(tmp_path):
    model = _model(antialiased=True)
    gs2d.write_gaussian_model(tmp_path / "m.ply", model)
    back = gs2d.load_gaussian_model(tmp_path / "m.ply", device="cuda")
    assert back.primitive == "3dgs" and back.antialiased and back.raw_scaling.shape == (N, 3)
    assert torch.equal(back.raw_scaling, model.raw_scaling)
    assert not gs2d.load_gaussian_model(tmp_path / "m.ply", device="cuda", antialiased=False).antialiased
