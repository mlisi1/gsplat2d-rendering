# Chunk streaming

Culling and compression still assume the whole model fits in host RAM
and VRAM. `ChunkManager` is for when it doesn't: partition the model into
disk chunks once, offline, then keep only the chunks near the camera
resident, streaming the rest in and out as the camera moves. Per-frame
octree culling keeps working on top of whatever is resident.

## Offline: build the chunks

```python
import torch
import gsplat2d_rendering as gs2d

model = gs2d.load_gaussian_model("scene.ply", device="cpu")
xyz = model.xyz.float().cpu().numpy()
manifest = gs2d.build_octree(xyz, leaf_max=500_000)        # coarse: target splats per chunk
model.reorder_(torch.from_numpy(manifest.flat_indices.astype("int64")))

# Where each chunk's splats can draw, so residency loads every chunk that
# reaches into view, not only those whose centres are in it.
manifest.reach_aabbs = gs2d.culling.splat_reach_aabbs(
    torch.from_numpy(manifest.node_offsets), model.xyz, model.raw_opacity,
    model.raw_scaling).numpy()

gs2d.write_gaussian_model("scene_chunked.ply", model)
with open("scene_chunks.idx", "wb") as fh:
    gs2d.save_octree(fh, manifest)
```

## At runtime

```python
manifest = gs2d.load_octree("scene_chunks.idx")
chunks = gs2d.ChunkManager("scene_chunked.ply", manifest, device="cuda",
                           vram_margin_hops=1, ram_margin_hops=1)
model, octree = chunks.initial_sync_load(camera)      # blocking, once
renderer = gs2d.Renderer(model, octree=octree, culling_enabled=True)

while running:
    chunks.update(camera, max_load_hops=3)             # non-blocking, once per frame
    swap = chunks.drain_pending_swap()
    if swap is not None:
        model, octree = swap
        renderer = gs2d.Renderer(model, octree=octree, culling_enabled=True)
    result = renderer.render(camera)
```

A streamed frame equals the whole model's, up to the order of splats at
exactly equal depth.

## Settings

| Argument | Default | Meaning |
|---|---|---|
| `vram_margin_hops` | 0 | chunks this many adjacency hops beyond the visible ones are also composited, so turning the camera needs no reload |
| `ram_margin_hops` | 0 | chunks this many hops further out are read into host RAM, ready to promote |
| `max_load_hops` (`update`) | `None` | caps how far from the visible chunks residency may reach |
| `fine_leaf_max` | 5000 | leaf size of the per-chunk culling octrees |
| `rebuild_throttle_s` | 0.4 | minimum time between recompositions |
| `compression_level` | 0 | as in `load_gaussian_model`; change later with `set_compression` |

Inspect residency with `chunk_states()` (chunk id → `"vram"`,
`"vram_margin"` or `"ram"`; absent means on disk only),
`visible_chunk_ids(camera)` and `stats()`.

## How it works

- **Residency follows where splats can draw.** Chunks are tested with the
  manifest's `reach_aabbs`, widened by the low-pass blob. Centre-only
  boxes missed chunks covering up to 38% of the image on a real scene. A
  manifest without `reach_aabbs` still works, with a warning, but relies
  on hop margins.
- **Two tiers, both in host memory.** Only the composited model is on
  the GPU, so promoting a chunk from the RAM tier is a dictionary move,
  not a copy.
- **Adjacency is padded-box overlap**, not K-nearest centroids: a fixed K
  missed real neighbours on irregular scenes, breaking the guarantee that
  every resident chunk's neighbours are resident too.
- **Per-chunk culling octrees are built once and stitched**, at a cost
  that scales with leaf count, not splat count.
- **Disk reads run in a bounded background pool**, so several newly
  visible chunks load at once. A failed read leaves the previous state
  untouched.
- **Recompositing is throttled and runs in the background.**

!!! note "Short scripts"
    The background threads touch CUDA. A short script can abort at exit
    while they finish; sleep briefly before exiting. Long-running
    callers such as viewers aren't affected.
