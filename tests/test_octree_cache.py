# SPDX-License-Identifier: Apache-2.0
"""The octree cache: one file per build setting, no GPU."""
from __future__ import annotations

import numpy as np

import gsplat2d_rendering as gs2d
from gsplat2d_rendering.culling import index_cache_path


def test_cache_is_keyed_by_leaf_size(tmp_path):
    ply = tmp_path / "scene.ply"
    xyz = np.random.default_rng(0).random((3000, 3)).astype(np.float32)
    default = gs2d.load_or_build_octree(ply, xyz, build_index=True)
    small = gs2d.load_or_build_octree(ply, xyz, leaf_max=100, build_index=True)
    assert len(small.node_aabbs) > len(default.node_aabbs)
    assert gs2d.load_or_build_octree(ply, xyz, leaf_max=100).node_offsets.tolist() == \
        small.node_offsets.tolist()
    assert len(gs2d.load_or_build_octree(ply, xyz).node_aabbs) == len(default.node_aabbs)
    # Default settings keep the path caches have always had.
    assert index_cache_path(ply).name == "scene.idx.npz"
    assert index_cache_path(ply, 0.01, leaf_max=100).name == "scene_opacity0.01_leaf100_depth8.idx.npz"
