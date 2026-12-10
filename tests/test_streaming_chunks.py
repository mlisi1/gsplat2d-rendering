# SPDX-License-Identifier: Apache-2.0
"""ChunkManager residency end to end: with no hop margins, the chunks it
loads must hold every splat that draws in view, so the streamed render is
the brute-force render of the whole model, bit for bit."""
from __future__ import annotations

import time

import numpy as np
import pytest
import torch

pytest.importorskip("gsplat2d_rendering._raster._C")
if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

import gsplat2d_rendering as gs2d  # noqa: E402
from gsplat2d_rendering import _log  # noqa: E402
from gsplat2d_rendering.culling import splat_reach_aabbs  # noqa: E402
from gsplat2d_rendering.render.rasterizer import SplatRenderer  # noqa: E402

K = gs2d.Intrinsics(width=96, height=64, fx=80.0, fy=78.0, cx=45.0, cy=33.0)
CAM = gs2d.Camera.from_w2c(np.eye(3), np.zeros(3), K)  # looks down +z
# Turned 0.4 rad about y: the view moves onto chunks CAM left on disk.
_c, _s = np.cos(0.4), np.sin(0.4)
TURNED = gs2d.Camera.from_w2c(np.array([[_c, 0, -_s], [0, 1, 0], [_s, 0, _c]]), np.zeros(3), K)


def _scene(lowpass: bool, scales: int = 2) -> gs2d.GaussianModel:
    """Clusters that need culling: tiny far splats centred just right of
    the image (only their low-pass blob reaches in), large splats centred
    just left of it, splats in view, and splats behind the camera.
    `scales=3`: the same as 3D Gaussians."""
    g = torch.Generator().manual_seed(1)
    n = 1500
    rand = lambda *shape: torch.rand(*shape, generator=g)
    z = torch.full((n,), 25.0)  # one depth: their centre boxes stay outside the view
    u, v = K.width + 2.5 * rand(n), K.height * rand(n)
    edge = torch.stack([(u - K.cx) / K.fx * z, (v - K.cy) / K.fy * z, z], 1)
    # Reach ~2 (3.3 sigma of 0.61) from 0.5-1.5 past the left edge at z = 10.
    big = torch.stack([-K.cx / K.fx * 10 - 0.5 - rand(n), (rand(n) - 0.5) * 6,
                       torch.full((n,), 10.0)], 1)
    inside = rand(n, 3) * torch.tensor([6.0, 4.0, 2.0]) + torch.tensor([-3.0, -2.0, 15.0])
    behind = inside * torch.tensor([1.0, 1.0, -1.0])
    xyz = torch.cat([edge, big, inside, behind])
    log_scales = torch.cat([torch.full((n, scales), -9.0), torch.full((n, scales), -0.5),
                            -4 + 2 * rand(2 * n, scales)])
    m = len(xyz)
    return gs2d.GaussianModel(
        xyz=xyz, raw_opacity=torch.full((m, 1), 3.0), raw_scaling=log_scales,
        raw_rotation=torch.randn(m, 4, generator=g), features_dc=torch.rand(m, 1, 3, generator=g),
        features_rest=torch.zeros(m, 3, 3), active_sh_degree=1, surfel_lowpass=lowpass)


def _chunked(model: gs2d.GaussianModel, tmp_path, reach: bool = True):
    """Writes `model` as a chunk-contiguous PLY, as an offline tool would;
    returns (path, manifest)."""
    manifest = gs2d.build_octree(model.xyz.numpy(), leaf_max=200)
    model.reorder_(torch.from_numpy(manifest.flat_indices))
    if reach:
        manifest.reach_aabbs = splat_reach_aabbs(
            torch.from_numpy(manifest.node_offsets), model.xyz, model.raw_opacity,
            model.raw_scaling).numpy()
    path = str(tmp_path / "chunked.ply")
    gs2d.write_gaussian_model(path, model)
    saved = tmp_path / "manifest.npz"
    gs2d.save_octree(saved, manifest)
    return path, gs2d.load_octree(saved)


def _render(model, cam, octree=None):
    with torch.no_grad():
        return SplatRenderer(model, octree=octree).render(cam)


def _assert_same(a, b):
    assert torch.equal(a.rgb, b.rgb), (a.rgb - b.rgb).abs().max().item()
    assert torch.equal(a.depth, b.depth), (a.depth - b.depth).abs().max().item()


@pytest.mark.parametrize("lowpass,scales", [(True, 2), (False, 2), (True, 3)])
def test_streamed_render_matches_the_whole_model(tmp_path, lowpass, scales):
    model = _scene(lowpass, scales)
    path, manifest = _chunked(model, tmp_path)
    assert manifest.reach_aabbs is not None
    whole = model.to("cuda")
    mgr = gs2d.ChunkManager(path, manifest, "cuda")
    streamed, octree = mgr.initial_sync_load(CAM)
    assert streamed.num_points < whole.num_points  # something stayed on disk
    _assert_same(_render(whole, CAM), _render(streamed, CAM, octree))

    # A turned camera: update() reads the newly visible chunks in the
    # background and a rebuild lands the new composition.
    swap, deadline = None, time.monotonic() + 30
    while time.monotonic() < deadline:
        mgr.update(TURNED)
        swap = mgr.drain_pending_swap() or swap
        if swap is not None and set(mgr.chunk_states()) == mgr.visible_chunk_ids(TURNED):
            if mgr._rebuild.last_rebuilt_ids == set(mgr.chunk_states()):
                break
        time.sleep(0.05)
    assert swap is not None
    streamed, octree = swap
    _assert_same(_render(whole, TURNED), _render(streamed, TURNED, octree))
    time.sleep(0.2)  # let the background threads finish before teardown


def test_centre_boxes_miss_chunks_and_warn(tmp_path, capsys, monkeypatch):
    """The failure the reach boxes fix, and the warning for old manifests."""
    monkeypatch.setattr(_log, "_level", _log.NORMAL)
    model = _scene(True)
    path, manifest = _chunked(model, tmp_path, reach=False)
    mgr = gs2d.ChunkManager(path, manifest, "cuda")
    assert "no reach_aabbs" in capsys.readouterr().out
    streamed, octree = mgr.initial_sync_load(CAM)
    assert not torch.equal(_render(model.to("cuda"), CAM).rgb, _render(streamed, CAM, octree).rgb)


def test_fp16_reads_stay_complete(tmp_path):
    model = _scene(True)
    path, manifest = _chunked(model, tmp_path)
    mgr = gs2d.ChunkManager(path, manifest, "cuda", compression_level=1)
    streamed, octree = mgr.initial_sync_load(CAM)
    whole = gs2d.load_gaussian_model(path, device="cuda", compression_level=1)
    _assert_same(_render(whole, CAM), _render(streamed, CAM, octree))


def test_reach_boxes_contain_every_drawn_disc():
    xyz = torch.tensor([[0.0, 0, 0], [1, 0, 0], [5, 5, 5], [float("nan"), 0, 0]])
    logits = torch.tensor([[3.0], [-10.0], [3.0], [3.0]])  # splat 1: below alpha_min
    log_scales = torch.log(torch.tensor([[0.1, 0.2], [5.0, 5.0], [0.1, 0.1], [1.0, 1.0]]))
    boxes = splat_reach_aabbs(torch.tensor([0, 2, 3, 4]), xyz, logits, log_scales)
    r0 = 1.001 * float(2 * np.log(torch.sigmoid(torch.tensor(3.0)).item() * 255)) ** 0.5 * 0.2
    assert torch.allclose(boxes[0], torch.tensor([-r0, -r0, -r0, 1, r0, r0], dtype=torch.float32), atol=1e-6)
    assert torch.isinf(boxes[2]).all()  # only a degenerate splat: an empty box


def test_reach_boxes_batching_changes_nothing():
    g = torch.Generator().manual_seed(4)
    offsets = torch.cat([torch.zeros(1, dtype=torch.int64),
                         torch.randint(0, 40, (300,), generator=g).cumsum(0)])
    n = int(offsets[-1])
    args = (torch.randn(n, 3, generator=g), torch.randn(n, 1, generator=g),
            torch.randn(n, 2, generator=g) - 3)
    whole = splat_reach_aabbs(offsets, *args, batch_rows=n + 1)
    for batch in (1, 7, 500):
        assert torch.equal(whole, splat_reach_aabbs(offsets, *args, batch_rows=batch))
