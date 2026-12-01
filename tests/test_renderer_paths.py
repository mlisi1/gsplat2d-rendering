# SPDX-License-Identifier: Apache-2.0
"""Every SplatRenderer/Renderer path against brute force, bit for bit.

Culling hands the kernel visible leaves as row ranges, the candidate
filters a row index, LOD and the point/disk modes a gathered copy. All of
them must draw exactly what brute force draws, where they select the
same splats: culling may only drop splats the kernel would not draw."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from reference_render import random_scene, reference_render

pytest.importorskip("gsplat2d_rendering._raster._C")
if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

import gsplat2d_rendering as gs2d  # noqa: E402
from gsplat2d_rendering import _log  # noqa: E402
from gsplat2d_rendering._raster import rasterize  # noqa: E402
from gsplat2d_rendering.lod import build_leaf_proxies  # noqa: E402
from gsplat2d_rendering.render.leaf_gather import visible_leaves  # noqa: E402
from gsplat2d_rendering.render.lod_blend import lod_split  # noqa: E402
from gsplat2d_rendering.render.rasterizer import SplatRenderer  # noqa: E402

N, SH = 6000, 2
K = gs2d.Intrinsics(width=96, height=64, fx=80.0, fy=78.0, cx=45.0, cy=33.0)


def _camera(eye, target=(0.3, 0.2, 0.0)):
    return gs2d.Camera.look_at(eye=eye, target=target, intrinsics=K)


# Inside the scene, so most of it is behind or beside the camera.
CAMS = [_camera((0.5, -2.0, 0.6)), _camera((-1.5, 1.0, 0.3), (2.0, 0.0, -0.5)),
        _camera((0.0, 0.0, 2.5), (0.1, 0.4, -2.0))]


def _model(dtype=torch.float32) -> gs2d.GaussianModel:
    means, quats, ls, logits, dc, rest = random_scene(N, sh_degree=SH, seed=3, spread=3.0)
    f = lambda t: t.to("cuda", dtype)
    return gs2d.GaussianModel(xyz=means.cuda(), raw_opacity=f(logits[:, None]), raw_scaling=f(ls),
                              raw_rotation=f(quats), features_dc=f(dc), features_rest=f(rest),
                              active_sh_degree=SH)


def _octree(model: gs2d.GaussianModel, lod: bool = False) -> gs2d.Octree:
    """Builds the octree and reorders `model` into its leaf order."""
    xyz = model.xyz.float().cpu().numpy()
    octree = gs2d.build_octree(xyz, leaf_max=48)
    if lod:
        np_ = lambda t: t.float().cpu().numpy()
        (octree.proxy_xyz, octree.proxy_scale, octree.proxy_rotation, octree.proxy_opacity,
         octree.proxy_features_dc) = build_leaf_proxies(
            octree, xyz, np_(model.get_opacity), np_(model.get_scaling),
            np_(model.get_rotation), np_(model.features_dc))
    model.reorder_(torch.from_numpy(octree.flat_indices).cuda())
    return octree


@pytest.fixture(scope="module")
def scene():
    """(model in leaf order, its octree with LOD proxies)."""
    model = _model()
    return model, _octree(model, lod=True)


def _leaves(r: SplatRenderer, cam) -> torch.Tensor:
    return visible_leaves(r._cull_aabbs_gpu, r._opaque_aabbs_gpu, r._node_aabbs_gpu, cam,
                          lowpass=r.model.surfel_lowpass,
                          render_mode="gaussian", point_size=0.0)


def _render(renderer, cam, **kw):
    with torch.no_grad():
        return renderer.render(cam, **kw)


def assert_same(a, b):
    assert torch.equal(a.rgb, b.rgb), (a.rgb - b.rgb).abs().max().item()
    assert torch.equal(a.depth, b.depth), (a.depth - b.depth).abs().max().item()


def _raw(model, rows=None):
    fields = (model.xyz, model.raw_rotation, model.raw_scaling, model.raw_opacity,
              model.features_dc, model.features_rest)
    return fields if rows is None else tuple(f[rows] for f in fields)


def _rasterize(fields, cam, sh=SH, lowpass=True):
    xyz, rot, ls, op, dc, rest = fields
    with torch.no_grad():
        return rasterize(xyz, rot, ls, op, dc, rest, sh, w2c=cam.w2c, fx=cam.fx, fy=cam.fy,
                         cx=cam.cx, cy=cam.cy, width=cam.width, height=cam.height,
                         campos=cam.campos, near_z=cam.znear, lowpass=lowpass)


def test_brute_force_matches_reference(scene):
    model, _ = scene
    cam = CAMS[0]
    out = _render(SplatRenderer(model), cam)
    f = [t.cpu() for t in _raw(model)]
    ref = reference_render(f[0], f[1], f[2], f[3], f[4], f[5], SH,
                           w2c=torch.tensor(cam.w2c).reshape(3, 4), fx=cam.fx, fy=cam.fy,
                           cx=cam.cx, cy=cam.cy, width=cam.width, height=cam.height,
                           campos=torch.tensor(cam.campos), near_z=cam.znear)
    assert (out.rgb.double().cpu() - ref["rgb"]).abs().max() < 1e-4
    assert out.num_rendered == N


@pytest.mark.parametrize("cam", range(len(CAMS)))
def test_leaf_culling_matches_brute_force(scene, cam):
    model, octree = scene
    brute = _render(SplatRenderer(model), CAMS[cam])
    culled_r = SplatRenderer(model, octree=octree)
    culled = _render(culled_r, CAMS[cam])
    assert_same(brute, culled)
    # The row-range path, and it actually culled something.
    leaves = _leaves(culled_r, CAMS[cam])
    lengths = np.diff(octree.node_offsets)
    assert culled.num_rendered == int(lengths[leaves.cpu().numpy()].sum())
    assert 0 < culled.num_rendered < N


@pytest.mark.parametrize("lowpass", [True, False])
def test_lowpass_blob_past_the_edge_is_kept(lowpass):
    """Tiny, far splats centred up to 2.5 px right of the image: only their
    low-pass blob reaches in, which no world-space growth of the leaf boxes
    covers. Clusters in view and behind the camera make the octree split."""
    g = torch.Generator().manual_seed(0)
    n = 2000
    z = 20 + 10 * torch.rand(n, generator=g)
    u = K.width + 2.5 * torch.rand(n, generator=g)
    v = K.height * torch.rand(n, generator=g)
    edge = torch.stack([(u - K.cx) / K.fx * z, (v - K.cy) / K.fy * z, z], 1)
    inside = torch.rand(n, 3, generator=g) * torch.tensor([4.0, 4.0, 1.0]) + torch.tensor([-2, -2, 25])
    behind = inside * torch.tensor([1.0, 1.0, -1.0])
    xyz = torch.cat([edge, inside, behind])
    m = len(xyz)
    model = gs2d.GaussianModel(
        xyz=xyz.cuda(), raw_opacity=torch.full((m, 1), 3.0, device="cuda"),
        raw_scaling=torch.full((m, 2), -9.0, device="cuda"),
        raw_rotation=torch.randn(m, 4, generator=g).cuda(),
        features_dc=torch.rand(m, 1, 3, generator=g).cuda(),
        features_rest=torch.zeros(m, 0, 3, device="cuda"), active_sh_degree=0,
        surfel_lowpass=lowpass)
    octree = _octree(model)
    cam = gs2d.Camera.from_w2c(np.eye(3), np.zeros(3), K)
    brute = _render(SplatRenderer(model), cam)
    culled = _render(SplatRenderer(model, octree=octree), cam)
    assert_same(brute, culled)
    assert culled.num_rendered < m
    if lowpass:
        assert (brute.rgb[:, :, -3:] > 0).any()  # the blobs do reach in


def test_disk_mode_keeps_faint_splats_it_makes_opaque():
    """Faint large splats 0.95-1.25 past the left edge (x = 0, cx = 0): as
    Gaussians (o = 0.018, reach 1.75 sigma = 0.88) they stay outside, as
    opaque disks (3.33 sigma = 1.66) they reach in. Per-splat reach boxes,
    sized by opacity, would cull them in disk mode."""
    g = torch.Generator().manual_seed(2)
    n = 1000
    rand = lambda *shape: torch.rand(*shape, generator=g)
    k = gs2d.Intrinsics(width=96, height=64, fx=80.0, fy=78.0, cx=0.0, cy=33.0)
    faint = torch.stack([-0.95 - 0.3 * rand(n), (rand(n) - 0.5) * 6,
                         torch.full((n,), 10.0)], 1)
    inside = rand(n, 3) * torch.tensor([4.0, 4.0, 1.0]) + torch.tensor([1, -2, 25])
    behind = inside * torch.tensor([1.0, 1.0, -1.0])
    xyz = torch.cat([faint, inside, behind])
    m = len(xyz)
    logits = torch.cat([torch.full((n, 1), -4.0), torch.full((2 * n, 1), 2.0)])
    log_scales = torch.cat([torch.full((n, 2), float(np.log(0.5))), torch.full((2 * n, 2), -4.0)])
    quats = torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(m, 1)  # facing the camera
    model = gs2d.GaussianModel(
        xyz=xyz.cuda(), raw_opacity=logits.cuda(), raw_scaling=log_scales.cuda(),
        raw_rotation=quats.cuda(), features_dc=rand(m, 1, 3).cuda(),
        features_rest=torch.zeros(m, 0, 3, device="cuda"), active_sh_degree=0,
        surfel_lowpass=False)
    octree = _octree(model)
    cam = gs2d.Camera.from_w2c(np.eye(3), np.zeros(3), k)
    for mode in ("gaussian", "disk"):
        brute = _render(SplatRenderer(model), cam, render_mode=mode)
        culled = _render(SplatRenderer(model, octree=octree), cam, render_mode=mode)
        assert_same(brute, culled)
        assert culled.num_rendered < m
    assert (brute.rgb[:, :, :2] > 0).any()  # the disks do reach in


@pytest.mark.parametrize("cam", range(len(CAMS)))
def test_index_path_matches_row_ranges(scene, cam):
    """min_opacity below alpha_min only drops splats the kernel drops too,
    but forces the row-index path, with and without an octree."""
    model, octree = scene
    c = CAMS[cam]
    brute = _render(SplatRenderer(model), c)
    for r in (SplatRenderer(model), SplatRenderer(model, octree=octree)):
        assert_same(brute, _render(r, c, min_opacity=0.5 / 255))
        everything = ((-1e3, 1e3),) * 3
        assert_same(brute, _render(r, c, bounds=everything))


def test_sparsity_renders_every_nth_row(scene):
    model, _ = scene
    c = CAMS[0]
    out = _render(SplatRenderer(model), c, sparsity=3)
    ref = _rasterize(_raw(model, slice(None, None, 3)), c)
    assert torch.equal(out.rgb, ref.rgb) and torch.equal(out.depth, ref.depth)
    assert out.num_rendered == len(range(0, N, 3))


def test_bounds_crop(scene):
    model, octree = scene
    c = CAMS[0]
    bounds = ((-0.5, 1.0), (-1.0, 1.5), (-0.5, 0.5))
    inside = torch.ones(N, dtype=torch.bool, device="cuda")
    for axis, (lo, hi) in enumerate(bounds):
        inside &= (model.xyz[:, axis] >= lo) & (model.xyz[:, axis] <= hi)
    ref = _rasterize(_raw(model, inside), c)
    for r in (SplatRenderer(model), SplatRenderer(model, octree=octree)):
        out = _render(r, c, bounds=bounds)
        assert torch.equal(out.rgb, ref.rgb) and torch.equal(out.depth, ref.depth)


@pytest.mark.parametrize("mode,point_size", [("disk", 0.01), ("point", 0.01), ("point", 0.3)])
def test_display_modes_culled_match_brute_force(scene, mode, point_size):
    """The gather path. A point size larger than the trained splats must
    not let leaf culling (sized by trained scales) drop visible points."""
    model, octree = scene
    for c in CAMS:
        brute = _render(SplatRenderer(model), c, render_mode=mode, point_size=point_size)
        culled = _render(SplatRenderer(model, octree=octree), c, render_mode=mode,
                         point_size=point_size)
        assert_same(brute, culled)


def test_lod_thresholds(scene):
    model, octree = scene
    c = CAMS[0]
    culled = _render(SplatRenderer(model, octree=octree), c)
    # Threshold 0: every visible leaf is fine, nothing changes.
    all_fine = _render(SplatRenderer(model, octree=octree, octree_lod=True,
                                     lod_leaf_pixel_threshold=0.0), c)
    assert_same(culled, all_fine)

    # A mixed split: fine leaves' rows, then coarse leaves' proxies.
    r = SplatRenderer(model, octree=octree, octree_lod=True, lod_leaf_pixel_threshold=20.0)
    out = _render(r, c)
    vis = _leaves(r, c)
    fine, coarse = lod_split(vis, c, r._proxy_xyz_gpu, r._leaf_center_gpu, r._leaf_radius_gpu, 20.0)
    assert fine.any() and coarse.any()
    offsets = octree.node_offsets
    rows = np.concatenate([np.arange(offsets[j], offsets[j + 1])
                           for j in np.flatnonzero(fine.cpu().numpy())])
    xyz, op, ls, rot, dc, rest = r._proxies_raw
    pick = torch.nonzero(coarse, as_tuple=True)[0]
    proxies = (xyz[pick], rot[pick], ls[pick], op[pick], dc[pick], rest[pick])
    fields = tuple(torch.cat([f, p]) for f, p in zip(_raw(model, torch.from_numpy(rows).cuda()),
                                                     proxies))
    ref = _rasterize(fields, c)
    assert torch.equal(out.rgb, ref.rgb) and torch.equal(out.depth, ref.depth)
    assert out.num_rendered == len(rows) + len(pick)


def test_fp16_culled_matches_brute_force():
    model = _model(torch.float16)
    octree = _octree(model)
    for c in CAMS:
        assert_same(_render(SplatRenderer(model), c),
                    _render(SplatRenderer(model, octree=octree), c))


def test_render_camera_decouples_selection(scene):
    """Culling follows `camera`; the image comes from `render_camera`."""
    model, octree = scene
    sel, view = CAMS[0], CAMS[1]
    r = SplatRenderer(model, octree=octree)
    out = _render(r, sel, render_camera=view)
    leaves = _leaves(r, sel).cpu().numpy()
    offsets = octree.node_offsets
    rows = np.concatenate([np.arange(offsets[j], offsets[j + 1]) for j in np.flatnonzero(leaves)])
    ref = _rasterize(_raw(model, torch.from_numpy(rows).cuda()), view)
    assert torch.equal(out.rgb, ref.rgb) and torch.equal(out.depth, ref.depth)


def test_renderer_host_copy(scene):
    model, octree = scene
    gpu = SplatRenderer(model, octree=octree, with_extras=True)
    host = gs2d.Renderer(model, octree=octree, with_extras=True)
    first = host.render(CAMS[0])
    for c in CAMS:
        a = _render(gpu, c, want_rgb8=True)
        b = host.render(c)
        assert np.array_equal(b.rgb, a.rgb8.cpu().numpy())
        assert np.array_equal(b.depth, a.depth.cpu().numpy())
        assert np.array_equal(b.alpha, a.alpha.cpu().numpy())
        assert np.array_equal(b.normal, a.normal.cpu().numpy())
        assert np.array_equal(b.middepth, a.middepth.cpu().numpy())
        assert b.num_rendered == a.num_rendered
    # A kept frame is not overwritten by later renders (pinned buffers).
    again = host.render(CAMS[0])
    assert np.array_equal(first.rgb, again.rgb) and np.array_equal(first.depth, again.depth)
    assert gs2d.Renderer(model, with_depth=False).render(CAMS[0]).depth is None


def test_deprecated_options_warn_once_and_stay_exact(scene, capsys, monkeypatch):
    model, octree = scene
    monkeypatch.setattr(_log, "_deprecations_shown", set())
    monkeypatch.setattr(_log, "_level", _log.NORMAL)
    opts = dict(exact_tiles=True, culling_narrow_phase=True, screen_size_culling=True,
                screen_size_min_pixels=0.0)
    renderers = [gs2d.Renderer(model, octree=octree, **opts) for _ in range(2)]
    printed = capsys.readouterr().out
    for option in opts:
        if option != "screen_size_min_pixels":
            assert printed.count(f"{option} is deprecated") == 1, printed
    # Narrow phase and a zero-pixel screen cull drop nothing the kernel draws.
    plain = gs2d.Renderer(model, octree=octree)
    for c in CAMS:
        a, b = plain.render(c), renderers[0].render(c)
        assert np.array_equal(a.rgb, b.rgb) and np.array_equal(a.depth, b.depth)
        assert b.num_rendered <= a.num_rendered
