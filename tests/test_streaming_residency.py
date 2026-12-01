# SPDX-License-Identifier: Apache-2.0
"""Chunk-streaming residency math: no GPU, no files."""
from __future__ import annotations

import numpy as np

from gsplat2d_rendering.streaming import (
    apply_resident_moves,
    build_chunk_adjacency,
    compute_desired_tiers,
    disk_read_candidates,
)


def test_resident_moves():
    vram, ram = {1: "a", 2: "b", 5: "e"}, {3: "c", 4: "d"}
    apply_resident_moves(vram, ram, desired_vram={1, 3}, desired_ram={2, 7}, inflight={4})
    # 3 promoted, 2 demoted, 5 dropped, 4 kept because a read is in flight
    assert vram == {1: "a", 3: "c"}
    assert ram == {2: "b", 4: "d"}


def test_disk_read_candidates():
    vram, ram = disk_read_candidates(
        resident_vram={1, 3}, resident_ram={2, 4}, desired_vram={1, 3, 6, 8},
        desired_ram={2, 7, 9}, inflight={9}, cooled_down=lambda c: c != 8,
    )
    assert vram == {6} and ram == {7}


def test_tier_invariant_on_a_grid():
    g = np.stack(np.meshgrid(np.arange(6), np.arange(6), np.arange(2), indexing="ij"), -1)
    g = g.reshape(-1, 3).astype(float)
    adjacency = build_chunk_adjacency(np.concatenate([g, g + 0.95], 1))
    tiers = compute_desired_tiers(adjacency, frustum_visible={0, 1, 2},
                                  vram_margin_hops=1, ram_margin_hops=1)
    assert all(j in tiers.vram for i in tiers.strict for j in adjacency[i])
    assert all(j in tiers.vram or j in tiers.ram for i in tiers.margin for j in adjacency[i])
