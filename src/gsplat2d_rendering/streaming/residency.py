# SPDX-License-Identifier: Apache-2.0
"""The per-frame residency diff `ChunkManager.update` applies once the
desired tiers are known (`tiers.compute_desired_tiers`): what moves
between the two resident tiers, what is dropped, and what still needs a
disk read. Plain dicts and sets, no I/O, no GPU, so it is testable on its
own like `tiers.py`.

Chunk source data is CPU-resident in both tiers (see manager.py), so a
tier change of an already-resident chunk is a dict move, and an unload is
a dict drop: neither needs the background transition pool.
"""
from __future__ import annotations

from typing import Callable, TypeVar

T = TypeVar("T")


def apply_resident_moves(vram: dict[int, T], ram: dict[int, T], desired_vram: set[int],
                         desired_ram: set[int], inflight: set[int]) -> None:
    """In place: promotes RAM chunks now wanted in VRAM, demotes VRAM chunks
    now only wanted in RAM, and drops chunks wanted in neither. Chunks in
    flight are never dropped: a disk-read worker may be about to land a
    result for them."""
    for cid in list(desired_vram & ram.keys()):
        vram[cid] = ram.pop(cid)
    for cid in list((set(vram.keys()) - desired_vram) & desired_ram):
        ram[cid] = vram.pop(cid)
    for cid in set(vram.keys()) - desired_vram - desired_ram - inflight:
        del vram[cid]
    for cid in set(ram.keys()) - desired_ram - desired_vram - inflight:
        del ram[cid]


def disk_read_candidates(resident_vram: set[int], resident_ram: set[int], desired_vram: set[int],
                         desired_ram: set[int], inflight: set[int],
                         cooled_down: Callable[[int], bool]) -> tuple[set[int], set[int]]:
    """(VRAM-tier, RAM-tier) chunks that are wanted, resident in neither
    tier, not already being read, and not cooling down after a failed read.
    Run after `apply_resident_moves`, so every candidate is a real disk read."""
    vram = {cid for cid in desired_vram - resident_vram - inflight if cooled_down(cid)}
    ram = {cid for cid in desired_ram - resident_ram - resident_vram - inflight if cooled_down(cid)}
    return vram, ram
