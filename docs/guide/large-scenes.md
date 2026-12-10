# Large scenes

Three independent techniques, each opt-in, each a trade-off. None of the
defaults is right for every scene: measure on yours with
[`tools/bench.py`](../development.md#benchmarks).

## Octree culling

```python
xyz = model.xyz.float().cpu().numpy()
octree = gs2d.load_or_build_octree("scene.ply", xyz, build_index=True)
model.reorder_(torch.from_numpy(octree.flat_indices).to("cuda"))
renderer = gs2d.Renderer(model, octree=octree, culling_enabled=True)
```

Only splats in octree leaves that can draw into the view are rendered.
The test uses where each splat can actually draw (its reach, low-pass
blob included), so culled frames are **bit-identical to brute force**.
Visible leaves are passed to the kernel as row ranges and read in place:
nothing is copied.

- **Reorder first.** `model.reorder_(flat_indices)` puts each leaf's
  splats next to each other; culling relies on it and renders the wrong
  splats without it.
- **Caching.** `load_or_build_octree` caches the octree in
  `.gsplat2d_rendering/<name>.idx.npz` next to the PLY, keyed by
  `opacity_threshold`, `leaf_max` and `max_depth`. Without
  `build_index=True` it only loads a cache, and returns `None` when
  there is none.
- **Leaf size** (`leaf_max`, default 5000) hardly matters, measured:
  1000–2000 is 1–2% faster on a 7M-splat scene, 50000 up to 6% slower.
- **When it pays.** About 10% at 7M splats; on 1M-splat models it costs
  ~0.1 ms more than brute force, because the kernel already rejects
  off-screen splats cheaply.

## In-memory compression

`load_gaussian_model(compression_level=1)` stores everything as fp16:
half the VRAM and slightly faster, at ~48 dB against fp32. Levels 2 and 3
also truncate spherical harmonics; they save memory only. Details in
[Loading models](models.md#compression-and-pruning).

## Opacity pruning

`load_gaussian_model(opacity_threshold=t)` drops splats at or under
activated opacity `t` at load time, for good. On real trained models this
is often most of the splats. For a per-frame, reversible version use
`render(..., min_opacity=t)`.

## Removed options

Removed on 2026-12-02 (passing them raises `TypeError`): `exact_tiles`,
`culling_narrow_phase`, `culling_margin`, `screen_size_culling`,
`screen_size_min_pixels`, and octree LOD. Each was measured to cost time
without saving rasterizer work, or to lose too much quality.

## Too big for memory

When a model doesn't fit in host RAM or VRAM at all, use
[chunk streaming](streaming.md).
