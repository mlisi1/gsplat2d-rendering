# SPDX-License-Identifier: Apache-2.0
"""The CUDA rasterizer against the brute-force reference, in every mode."""
from __future__ import annotations

import itertools

import pytest
import torch

from reference_render import look_at_w2c, random_scene, reference_render

pytest.importorskip("gsplat2d_rendering._raster._C")
if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

from gsplat2d_rendering._raster import rasterize  # noqa: E402

TOL = 1e-4
W, H = 64, 48
CAM = dict(fx=60.0, fy=58.0, cx=31.0, cy=25.0, width=W, height=H)


def campos_of(w2c):
    return -w2c[:, :3].T @ w2c[:, 3]


def run_both(scene, sh_degree, w2c, cam=CAM, half=False, **opts):
    means, quats, ls, logits, dc, rest = scene
    if half:
        quats, ls, logits, dc, rest = (t.half() for t in (quats, ls, logits, dc, rest))
    campos = campos_of(w2c)
    perf = {k: opts.pop(k) for k in ("fast_sort",) if k in opts}
    ref = reference_render(means, quats.float(), ls.float(), logits.float(), dc.float(),
                           rest.float(), sh_degree, w2c=w2c, campos=campos, **cam, **opts)
    dev = [t.cuda() for t in (means, quats, ls, logits, dc, rest)]
    out = rasterize(*dev, sh_degree, w2c=w2c, campos=campos, **cam, **opts, **perf)
    return ref, out


def max_err(ref, out, aux):
    """Absolute error for colour/alpha/normal; depths relative (float32
    rounding grows with depth)."""
    def err(k):
        d = (getattr(out, k).double().cpu() - ref[k]).abs()
        if "depth" in k:
            d = d / ref[k].abs().clamp_min(1.0)
        return d.max().item()
    keys = ["rgb", "depth", "alpha"] + (["normal", "median_depth"] if aux else [])
    return {k: err(k) for k in keys}


def assert_close(ref, out, aux, tol=TOL):
    errs = max_err(ref, out, aux)
    assert all(e <= tol for e in errs.values()), errs


W2C = look_at_w2c((0.3, -3.0, 0.8), (0.0, 0.0, 0.0))


@pytest.mark.parametrize("lowpass,aux,fast,half",
                         list(itertools.product([False, True], repeat=4)))
def test_modes_match_reference(lowpass, aux, fast, half):
    scene = random_scene(1500, sh_degree=2, seed=1)
    ref, out = run_both(scene, 2, W2C, half=half, lowpass=lowpass, aux=aux, fast_sort=fast)
    assert_close(ref, out, aux)


@pytest.mark.parametrize("scale,fast", [(0.5, False), (2.0, False), (3.0, True)])
def test_lowpass_scale_matches_reference(scale, fast):
    """Tiny splats, so the blob decides most of their footprint."""
    means, quats, ls, logits, dc, rest = random_scene(1500, sh_degree=1, seed=11)
    scene = (means, quats, ls - 3.0, logits, dc, rest)
    ref, out = run_both(scene, 1, W2C, lowpass=True, aux=True, fast_sort=fast,
                        lowpass_scale=scale)
    errs = max_err(ref, out, True)
    assert all(e <= TOL for k, e in errs.items() if k != "median_depth"), errs
    # Median depth jumps where T crosses 0.5: float vs float64 can flip a
    # pixel sitting on that tie.
    off = (out.median_depth.double().cpu() - ref["median_depth"]).abs() > 1e-4 * ref["median_depth"].abs().clamp_min(1)
    assert int(off.sum()) <= 2


@pytest.mark.parametrize("max_sigma", [2.0, 3.0])
@pytest.mark.parametrize("lowpass", [False, True])
def test_max_sigma(max_sigma, lowpass):
    scene = random_scene(1000, seed=5)
    ref, out = run_both(scene, 1, W2C, lowpass=lowpass, max_sigma=max_sigma)
    assert_close(ref, out, False)


@pytest.mark.parametrize("sh_degree", [-1, 0, 1, 3])
def test_sh_degrees(sh_degree):
    scene = random_scene(800, sh_degree=max(sh_degree, 0), seed=2)
    if sh_degree < 0:
        scene = scene[:4] + (torch.rand(800, 1, 3),) + (torch.zeros(800, 0, 3),)
    ref, out = run_both(scene, sh_degree, W2C, lowpass=False)
    assert_close(ref, out, False)


def test_background_and_rgb8():
    scene = random_scene(300, seed=3)
    ref, out = run_both(scene, 1, W2C, lowpass=False, background=(0.2, 0.5, 1.0))
    assert_close(ref, out, False)
    dev = [t.cuda() for t in scene]
    o8 = rasterize(*dev, 1, w2c=W2C, campos=campos_of(W2C), **CAM, lowpass=False,
                   background=(0.2, 0.5, 1.0), rgb8=True).rgb8
    expect = (out.rgb.clamp(0, 1).permute(1, 2, 0) * 255).to(torch.uint8)
    assert torch.equal(o8, expect)


def test_empty_and_all_culled():
    z = torch.zeros
    out = rasterize(z(0, 3).cuda(), z(0, 4).cuda(), z(0, 2).cuda(), z(0).cuda(), z(0, 1, 3).cuda(),
                    z(0, 0, 3).cuda(), 0, w2c=W2C, campos=campos_of(W2C), **CAM,
                    background=(0.1, 0.2, 0.3))
    assert out.num_pairs == 0
    assert torch.allclose(out.rgb[:, 0, 0].cpu(), torch.tensor([0.1, 0.2, 0.3]))
    assert out.alpha.abs().max().item() == 0.0


def test_rejects_three_scales():
    scene = random_scene(10)
    dev = [t.cuda() for t in scene]
    dev[2] = torch.zeros(10, 3, device="cuda")
    with pytest.raises(ValueError):
        rasterize(*dev, 1, w2c=W2C, campos=campos_of(W2C), **CAM)


@pytest.mark.parametrize("half", [False, True])
def test_index_matches_gathered_copy(half):
    """Rendering rows through `index` must equal rendering gathered copies
    of those rows, bit for bit (half: every attribute, positions too)."""
    scene = random_scene(4000, seed=5, scale_range=(-3.0, -1.0))
    dev = [t.cuda() for t in scene]
    if half:
        dev = [t.half() for t in dev]
    g = torch.Generator().manual_seed(1)
    idx = torch.randperm(4000, generator=g)[:1500].cuda()
    kw = dict(w2c=W2C, campos=campos_of(W2C), lowpass=True, aux=True, **CAM)
    gathered = rasterize(*[t[idx] for t in dev], 1, **kw)
    indexed = rasterize(*dev, 1, index=idx, **kw)
    for k in ("rgb", "depth", "alpha", "normal", "median_depth"):
        assert torch.equal(getattr(gathered, k), getattr(indexed, k)), k
    assert gathered.num_pairs == indexed.num_pairs

    bad = torch.cat([idx, torch.tensor([-1, 4000, 10**6], device="cuda")])
    skipped = rasterize(*dev, 1, index=bad, **kw)
    assert torch.equal(skipped.rgb, indexed.rgb)


def test_row_ranges_match_gathered_rows():
    """Rendering with row_ranges must equal rendering a copy of the rows of
    the visible ranges, bit for bit; empty and all-hidden ranges too."""
    scene = random_scene(4000, seed=6, scale_range=(-3.0, -1.0))
    dev = [t.cuda() for t in scene]
    offsets = torch.tensor([0, 700, 700, 1500, 2600, 2600, 4000], device="cuda")
    visible = torch.tensor([True, True, False, True, False, True], device="cuda")
    kw = dict(w2c=W2C, campos=campos_of(W2C), lowpass=True, aux=True, **CAM)
    rows = torch.cat([torch.arange(int(offsets[r]), int(offsets[r + 1]), device="cuda")
                      for r in range(6) if visible[r]])
    gathered = rasterize(*[t[rows] for t in dev], 1, **kw)
    ranged = rasterize(*dev, 1, row_ranges=(offsets, visible), **kw)
    for k in ("rgb", "depth", "alpha", "normal", "median_depth"):
        assert torch.equal(getattr(gathered, k), getattr(ranged, k)), k
    assert gathered.num_pairs == ranged.num_pairs

    hidden = rasterize(*dev, 1, row_ranges=(offsets, torch.zeros_like(visible)), **kw)
    assert hidden.num_pairs == 0 and hidden.alpha.abs().max().item() == 0.0
    with pytest.raises(RuntimeError):
        rasterize(*dev, 1, row_ranges=(offsets, visible), index=rows.int(), **kw)


@pytest.mark.parametrize("lowpass", [False, True])
def test_fast_sort_matches_reference(lowpass):
    """The 32-bit log-depth key: random scenes have no near-equal depths, so
    the order, and the image, must match the reference."""
    scene = random_scene(300, seed=7)
    ref, out = run_both(scene, 1, W2C, lowpass=lowpass, aux=True, fast_sort=True)
    assert_close(ref, out, True)


def test_fast_sort_single_tile_and_flat_depth():
    """One tile leaves every key bit to depth (capped at 24); all splats at
    one depth make the log range empty."""
    scene = random_scene(50, seed=8)
    cam = dict(fx=12.0, fy=12.0, cx=7.5, cy=7.5, width=16, height=16)
    ref, out = run_both(scene, 1, W2C, cam=cam, lowpass=True, fast_sort=True)
    assert_close(ref, out, False)
    means = scene[0].clone()
    means[:, 1] = 0.0  # W2C looks along about +y: every splat at about one depth
    flat = (means,) + tuple(scene[1:])
    a = rasterize(*[t.cuda() for t in flat], 1, w2c=W2C, campos=campos_of(W2C), **CAM)
    b = rasterize(*[t.cuda() for t in flat], 1, w2c=W2C, campos=campos_of(W2C), fast_sort=True, **CAM)
    assert torch.isfinite(b.rgb).all() and b.num_pairs == a.num_pairs
