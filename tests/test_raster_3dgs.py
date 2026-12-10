# SPDX-License-Identifier: Apache-2.0
"""3D Gaussians (log_scales [N, 3]) against the brute-force reference: every
mode, the edge cases tile renderers get wrong, and the index/range paths."""
from __future__ import annotations

import itertools
import math

import pytest
import torch

from reference_render import random_scene
from test_raster import CAM, TOL, W2C, assert_close, campos_of, max_err, rasterize, run_both
from test_raster_edges import IDENT, NEAR, px_to_xyz, quat

W, H = CAM["width"], CAM["height"]


def scene3(n=1500, seed=1, sh=2, scale_range=(-4.0, -1.5)):
    return random_scene(n, sh_degree=sh, seed=seed, scale_range=scale_range, num_scales=3)


@pytest.mark.parametrize("lowpass,aux,fast,half", list(itertools.product([False, True], repeat=4)))
def test_modes_match_reference(lowpass, aux, fast, half):
    ref, out = run_both(scene3(), 2, W2C, half=half, lowpass=lowpass, aux=aux, fast_sort=fast)
    assert_close(ref, out, aux)
    if aux:
        assert out.normal.abs().max().item() == 0.0


@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_antialiased_matches_reference(scale):
    ref, out = run_both(scene3(seed=3, scale_range=(-6.0, -2.0)), 2, W2C, lowpass=True,
                        antialiased=True, lowpass_scale=scale, aux=True)
    assert_close(ref, out, True)


@pytest.mark.parametrize("max_sigma", [2.0, 3.0])
def test_max_sigma(max_sigma):
    ref, out = run_both(scene3(seed=5), 2, W2C, lowpass=True, max_sigma=max_sigma)
    assert_close(ref, out, False)


@pytest.mark.parametrize("sh_degree", [-1, 0, 1, 3])
def test_sh_degrees(sh_degree):
    scene = random_scene(600, sh_degree=max(sh_degree, 0), seed=9, num_scales=3)
    ref, out = run_both(scene, sh_degree, W2C, lowpass=True)
    assert_close(ref, out, False)


def test_jacobian_clamp_matches_reference():
    """Large Gaussians centred off-screen, where the clamp changes J."""
    means, quats, ls, logits, dc, rest = scene3(n=400, seed=12, scale_range=(-2.0, -0.5))
    means = means * torch.tensor([4.0, 4.0, 1.0])
    for clamp in (0.0, 1.3):
        ref, out = run_both((means, quats, ls, logits, dc, rest), 2, W2C, lowpass=True,
                            jacobian_clamp=clamp)
        assert_close(ref, out, False)
    a, b = (run_both((means, quats, ls, logits, dc, rest), 2, W2C, lowpass=True,
                     jacobian_clamp=c)[1] for c in (0.0, 1.3))
    assert not torch.equal(a.rgb, b.rgb)


def scene(splats, sh=0):
    """splats: list of (xyz, quat, (s0, s1, s2), opacity, rgb); camera at the
    origin looking down +z."""
    means = torch.tensor([s[0] for s in splats], dtype=torch.float32)
    quats = torch.stack([s[1] for s in splats])
    ls = torch.log(torch.tensor([s[2] for s in splats], dtype=torch.float32))
    o = torch.tensor([s[3] for s in splats], dtype=torch.float32)
    rgb = torch.tensor([s[4] for s in splats], dtype=torch.float32)
    dc = ((rgb - 0.5) / 0.28209479177387814)[:, None, :]
    return means, quats, ls, torch.log(o / (1 - o)), dc, torch.zeros(len(splats), 0, 3)


FACING = quat((1, 0, 0), 0.0)
BG = ((0.0, 0.0, 5.0), FACING, (4.0, 4.0, 0.5), 0.6, (0.2, 0.3, 0.4))
CASES = {
    "centre_just_past_near": [((0.01, 0.0, NEAR + 1e-3), FACING, (0.01, 0.02, 0.01), 0.9, (1, 0, 0)), BG],
    "straddles_near_plane": [((0.0, 0.0, 0.3), FACING, (0.2, 0.5, 0.4), 0.9, (0, 1, 0)), BG],
    "behind_camera": [((0.0, 0.0, -1.0), FACING, (3.0, 3.0, 3.0), 0.9, (1, 0, 0)), BG],
    "fills_screen": [((0.0, 0.0, 1.0), quat((0, 1, 0), 0.3), (3.0, 3.0, 1.0), 0.8, (1, 1, 0))],
    "off_left": [(px_to_xyz(-3, 20, 2.0), FACING, (0.1, 0.05, 0.05), 0.9, (1, 0, 1))],
    "off_bottom": [(px_to_xyz(30, H + 4, 2.0), quat((0, 0, 1), 0.7), (0.1, 0.03, 0.05), 0.9, (0, 1, 1))],
    "last_row_col": [(px_to_xyz(W + 0.6, H + 0.6, 2.0), FACING, (0.03, 0.03, 0.03), 0.99, (1, 1, 1))],
    "needle": [((0.05, 0.02, 2.0), quat((1, 1, 0), 0.4), (0.5, 1e-6, 1e-6), 0.9, (1, 0.5, 0)), BG],
    "flat_edge_on": [((0.0, 0.0, 2.0), quat((1, 0, 0), math.pi / 2), (0.5, 0.5, 1e-7), 0.95,
                      (0, 0, 1)), BG],
    "sub_pixel": [((0.02, -0.01, 30.0), FACING, (1e-4, 1e-4, 1e-4), 0.9, (1, 1, 1)), BG],
    "huge_off_axis": [((40.0, 0.0, 2.0), FACING, (20.0, 1.0, 1.0), 0.9, (1, 0, 0)), BG],
    "alpha_min_above": [((0.0, 0.0, 2.0), FACING, (0.3, 0.3, 0.3), (1 / 255) * 1.01, (1, 1, 1))],
    "alpha_min_below": [((0.0, 0.0, 2.0), FACING, (0.3, 0.3, 0.3), (1 / 255) * 0.99, (1, 1, 1))],
    "equal_depth": [((0.0, 0.0, 2.0), FACING, (0.3, 0.3, 0.3), 0.5, (1, 0, 0)),
                    ((0.05, 0.0, 2.0), FACING, (0.3, 0.3, 0.3), 0.5, (0, 0, 1))],
}


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("lowpass", [False, True])
@pytest.mark.parametrize("fast", [False, True])
def test_edge_case(name, lowpass, fast):
    ref, out = run_both(scene(CASES[name]), 0, IDENT, near_z=NEAR, lowpass=lowpass, aux=True,
                        fast_sort=fast)
    assert_close(ref, out, True)


def test_degenerate_rows_draw_nothing():
    inf, nan = float("inf"), float("nan")
    junk = [((0.0, 0.0, inf), FACING, (0.3, 0.3, 0.3), 0.9, (1, 0, 0)),
            ((nan, 0.0, 2.0), FACING, (0.3, 0.3, 0.3), 0.9, (1, 0, 0)),
            ((0.0, 0.0, 2.0), FACING, (0.3, inf, 0.3), 0.9, (1, 0, 0)),
            ((0.0, 0.0, 2.0), torch.zeros(4), (0.3, 0.3, 0.3), 0.9, (1, 0, 0))]
    kw = dict(w2c=IDENT, campos=(0.0, 0.0, 0.0), near_z=NEAR, **CAM)
    clean = rasterize(*[t.cuda() for t in scene([BG])], 0, **kw)
    dirty = rasterize(*[t.cuda() for t in scene(junk + [BG])], 0, **kw)
    assert dirty.num_pairs == clean.num_pairs
    assert torch.equal(dirty.rgb, clean.rgb) and torch.equal(dirty.depth, clean.depth)


@pytest.mark.parametrize("half", [False, True])
def test_index_and_ranges_match_gathered_rows(half):
    dev = [t.cuda() for t in scene3(n=3000, seed=6, scale_range=(-3.0, -1.0))]
    if half:
        dev = [t.half() for t in dev]
    kw = dict(w2c=W2C, campos=campos_of(W2C), lowpass=True, aux=True, **CAM)
    g = torch.Generator().manual_seed(1)
    idx = torch.randperm(3000, generator=g)[:1200].cuda()
    gathered = rasterize(*[t[idx] for t in dev], 2, **kw)
    indexed = rasterize(*dev, 2, index=idx, **kw)
    offsets = torch.tensor([0, 700, 700, 1500, 2600, 3000], device="cuda")
    visible = torch.tensor([True, True, False, True, False], device="cuda")
    rows = torch.cat([torch.arange(int(offsets[r]), int(offsets[r + 1]), device="cuda")
                      for r in range(5) if visible[r]])
    copied = rasterize(*[t[rows] for t in dev], 2, **kw)
    ranged = rasterize(*dev, 2, row_ranges=(offsets, visible), **kw)
    for a, b in ((gathered, indexed), (copied, ranged)):
        for k in ("rgb", "depth", "alpha", "median_depth"):
            assert torch.equal(getattr(a, k), getattr(b, k)), k
        assert a.num_pairs == b.num_pairs
