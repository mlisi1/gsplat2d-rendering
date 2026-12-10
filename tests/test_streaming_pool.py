# SPDX-License-Identifier: Apache-2.0
"""Chunk streaming's background work: the transition pool's slot policy and
OOM handling, and what a compression change must invalidate. No GPU."""
from __future__ import annotations

import threading
import time

import torch

from gsplat2d_rendering import GaussianModel
from gsplat2d_rendering.streaming.fine_octree import FineOctreeCache
from gsplat2d_rendering.streaming.rebuild import RebuildScheduler
from gsplat2d_rendering.streaming.transitions import TransitionPool, spawn_tier_transitions


def _wait(cond, timeout=5.0):
    end = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.005)


def test_prefetch_keeps_a_slot_while_promotions_are_in_flight():
    gates = {cid: threading.Event() for cid in range(20)}
    pool = TransitionPool(lambda cid: gates[cid].wait(5) and cid, max_concurrent=3)
    spawn_tier_transitions(pool, {1, 2, 3}, {10}, "vram", "ram")
    assert pool.inflight_count("vram") == 2 and pool.inflight_count("ram") == 1
    gates[10].set()
    _wait(lambda: 10 not in pool.inflight)
    # The freed slot is the prefetch slot: two promotions still hold theirs.
    spawn_tier_transitions(pool, {4, 5}, {11}, "vram", "ram")
    assert 11 in pool.inflight and pool.inflight_count("vram") == 2 and len(pool.inflight) == 3
    for g in gates.values():
        g.set()
    _wait(lambda: not pool.inflight)


def test_torch_host_oom_cools_the_chunk_down():
    def load(cid):
        raise RuntimeError("[enforce fail at alloc_cpu.cpp:118] DefaultCPUAllocator: "
                           "can't allocate memory: you tried to allocate 1073741824 bytes.")
    seen = []
    pool = TransitionPool(load, on_oom=seen.append)
    pool.spawn(7, "vram")
    _wait(lambda: not pool.inflight)
    assert seen == [7] and pool.last_oom_chunk_id == 7 and not pool.cooled_down(7)
    assert pool.drain()[0].payload is None


def test_rebuild_reset_drops_landed_and_running_results():
    gate = threading.Event()
    sched = RebuildScheduler(lambda snap: gate.wait(5) and sorted(snap), throttle_s=0.0)
    sched.maybe_kick({1: "a"})
    sched.reset()                      # while that rebuild is still running
    gate.set()
    _wait(lambda: not sched._busy)
    assert sched.drain() is None and sched.last_rebuilt_ids == frozenset()

    sched.maybe_kick({2: "b"})
    _wait(lambda: not sched._busy)
    sched.reset()                      # after it landed, before drain
    assert sched.drain() is None
    sched.maybe_kick({3: "c"})
    _wait(lambda: not sched._busy)
    assert sched.drain() == [3] and sched.last_rebuilt_ids == {3}


def _cpu_model(n=64):
    g = torch.Generator().manual_seed(0)
    return GaussianModel(
        xyz=torch.rand(n, 3, generator=g), raw_opacity=torch.zeros(n, 1),
        raw_scaling=torch.full((n, 2), -3.0), raw_rotation=torch.tensor([1.0, 0, 0, 0]).repeat(n, 1),
        features_dc=torch.zeros(n, 1, 3), features_rest=torch.zeros(n, 0, 3), active_sh_degree=0)


def test_fine_octree_ignores_reads_from_before_clear():
    cache = FineOctreeCache(leaf_max=8)
    generation = cache.generation
    cache.clear()                      # e.g. set_compression() mid-read
    cache.ensure(0, _cpu_model(), generation=generation, verbose_log=False)
    assert 0 not in cache._octrees
    cache.ensure(0, _cpu_model(), generation=cache.generation, verbose_log=False)
    assert 0 in cache._octrees
