# gsplat2d-rendering

General-purpose rendering for trained **2D Gaussian Splatting** (surfel) and
**3D Gaussian Splatting** (3DGS) models: load a PLY, render it from any
camera pose, and keep it fast at splat counts that would otherwise choke a
laptop GPU — via octree frustum culling, chunk streaming, and in-memory
fp16/SH compression.

This library owns the "pose in, image out" rendering core shared across
several unrelated projects (viewers, robot sensor simulators, offline
tools). It has no opinion on where a project's camera poses come from, what
UI it has, or what it does with the rendered image — those stay in the
downstream project.

## Install

```bash
TORCH_CUDA_ARCH_LIST="8.6;12.0" pip install --no-build-isolation -e .
```

This builds the library's own CUDA rasterizer (`gsplat2d_rendering._raster`)
against the installed PyTorch, so it needs `nvcc` matching PyTorch's CUDA
version (`CUDA_HOME` pointing at it), and `--no-build-isolation` so the
build sees that PyTorch. Set `TORCH_CUDA_ARCH_LIST` to your GPUs' compute
capabilities (e.g. 8.6 Ampere, 8.9 Ada, 12.0 Blackwell, 8.7 Jetson Orin).

The rasterizer core also builds on its own with CMake, with no Python or
torch, for C++ users such as Gazebo plugins. See `docs/rasterizer.md`.

### License

Apache-2.0 (see `LICENSE` and `NOTICE`). The rasterizer is this project's
own, written from the 2D/3D Gaussian Splatting papers (provenance in
`docs/rasterizer.md`); there is no non-commercial dependency. `sh.py`'s
spherical-harmonics constants are BSD-2-Clause (PlenOctree), noted in
`NOTICE`.

## Quickstart

```python
import numpy as np
import torch
import gsplat2d_rendering as gs2d

model = gs2d.load_gaussian_model("scene.ply", device="cuda")

# Optional but recommended for big scenes: build/cache an octree and put
# the model into its leaf-contiguous order for fast per-frame culling.
xyz_np = model.xyz.float().cpu().numpy()
octree = gs2d.load_or_build_octree("scene.ply", xyz_np, build_index=True)
model.reorder_(torch.from_numpy(octree.flat_indices).to("cuda"))

renderer = gs2d.Renderer(model, octree=octree, culling_enabled=True)

intrinsics = gs2d.Intrinsics.from_fov(1280, 720, fov_x=np.radians(60))
camera = gs2d.Camera.look_at(eye=[0, -5, 2], target=[0, 0, 0], intrinsics=intrinsics)

result = renderer.render(camera)
# result.rgb: (H, W, 3) uint8 -- result.depth: (H, W) float32 -- result.num_rendered: int
```

See `examples/render_ply.py` for a runnable end-to-end script.

## Camera poses

`Camera` is deliberately decoupled from any one project's pose convention.
Build one from whatever you have:

| Constructor | Use it when you have |
|---|---|
| `Camera.from_c2w(r_c2w, t_c2w, intrinsics)` | a rotation matrix + camera position in world coords |
| `Camera.from_c2w_matrix(c2w_4x4, intrinsics)` | a single 4x4 camera-to-world matrix (common NeRF/3DGS pose-file layout) |
| `Camera.from_w2c(r_w2c, t_w2c, intrinsics)` | a world-to-camera matrix (e.g. straight from COLMAP) |
| `Camera.look_at(eye, target, intrinsics)` | an orbit/free-fly viewer camera |

All of them expect the pose already resolved to the optical-frame axis
convention (x-right, y-down, z-forward) — the one every Gaussian-Splatting
training pipeline stores poses in. If your pose source uses a different
convention (e.g. a ROS `base_link`, or a Z-up robotics frame), resolve that
in your own project before building a `Camera`; this library has no
opinion on it.

`Intrinsics(width, height, fx, fy, cx=None, cy=None)` takes a principal
point. It defaults to the image centre, with pixel `(i, j)` centred at
`(i + 0.5, j + 0.5)`.

## 3DGS models

`load_gaussian_model` reads standard 3DGS PLYs (the Inria layout that
Inria, gsplat, nerfstudio and most exporters write) and renders them as 3D
Gaussians with EWA splatting; every option, culling, streaming,
compression and supersampling works the same. The primitive comes from
the file: 2 scales per splat are surfels, 3 are 3D Gaussians unless the
third is collapsed (a surfel trainer keeping 3DGS's layout). Pass
`primitive="surfel"|"3dgs"` to override; `model.primitive` says which.

- **`antialiased`** (`load_gaussian_model(antialiased=True)`): for models
  trained with opacity compensation for the screen-space dilation (gsplat's
  `antialiased` mode, Mip-Splatting's 2D filter). Standard 3DGS models are
  not; rendering with the wrong setting costs 14-27 dB. The layout can't
  tell, so pass it when you know (`write_gaussian_model` records it).
- **Depth** is each Gaussian's centre depth, alpha-weighted; there is no
  surface, so `normal` is `None` (median depth and alpha work as usual).

Measured on spirula's 3DGS models (1M Gaussians) against the trainer's own
renders of its eval views: 51.1 dB on bonsai (37 views) and garden (24),
about what 8-bit rounding alone gives; 3.7 / 2.5 ms per frame at
1559×1039 / ~1250×830 (bonsai's surfel model of the same scene: 4.9 ms).
Against gsplat's rasterizer on the same views: 77-85 dB on average, same
depth to ~1e-7, about twice as fast (gsplat also supports training, which
this library doesn't). Details in `docs/rasterizer.md`.

## Rendering options

- **Low-pass** (`surfel_lowpass` in `load_gaussian_model`, default on): the
  2DGS screen-space filter that keeps sub-pixel discs from vanishing. A
  model must be rendered the way it was trained. Models from the original
  2DGS code, and spirula models trained before 2026-11-18, used it. Newer
  spirula models don't. Nothing in the PLY says which, so pass it when you
  know and keep it with the model.
- **Extras** (`with_extras=True`): alpha, camera-space normal, and median
  depth. `render(..., depth_ratio=r)` blends expected depth toward median
  depth.
- **`fast_sort`**: sorts on a 32-bit key with a log-depth code: about half
  the sort time, but splats within ~1e-5 relative depth may swap order
  (a few hundred pixels per frame at most, measured).
- **`max_sigma`**: truncates splats at that many standard deviations
  instead of at their exact `alpha_min` contour, low-pass blobs included.
  Measured, it is a poor trade: 2 is 8-22% faster at 29-38 dB against the
  default, 3 saves little and still costs 37 dB on a model with many
  sub-pixel splats.
- **`supersample=k`** (`Renderer` only): renders k×k samples per pixel and
  reduces them on the GPU. It cuts aliasing and frame-to-frame shimmer on
  detail finer than a pixel, at roughly k² times the raster work. Colour
  and alpha are box means. Depth is the nearest sub-sample that hit
  anything, not a mean, so depth edges get no in-between "flying" pixels;
  normal and median depth come from that same sub-sample. A low-pass
  model's blob keeps its trained size in native pixels (the kernel's
  `lowpass_scale = k`); left at the fine pixels' size, sub-pixel splats
  covered 1/k² of their trained area. 2× costs 2.1–2.6× the frame time,
  3× 4–5×. Mean PSNR against the trainer's own renders of its eval views
  and against the photos (spirula models, 2026-12-10):

  | | native | 2× | 3× | 2×, blob not scaled |
  |---|---|---|---|---|
  | bonsai, 37 views: vs trainer / vs photo | 49.0 / 28.9 dB | 48.3 / 28.9 | 48.1 / 28.9 | 42.2 / 28.7 |
  | garden, 24 views: vs trainer / vs photo | 38.3 / 25.4 dB | 37.9 / 25.4 | 37.8 / 25.4 | 31.3 / 24.4 |

  Supersampled frames stay as close to the photos as native ones while
  aliasing less; the trainer's renders are point-sampled at native
  resolution, so they are not the anti-aliased target.
- **`near_crossing`**: draws the in-front part of discs that cross the near
  plane. Off by default: the previous renderer never drew them, and each
  one costs a whole-image footprint.

## Rendering large scenes

Three independent techniques, each opt-in and each with a real cost/quality
tradeoff — tune against your own scene, none of the defaults below are
universally correct:

- **Measuring:** `tools/bench.py MODEL.ply --orbit 5` (or `--cameras
  eval_cameras.json`) ablates these options on your own model: time per
  frame, splats, image PSNR against brute force. Whether an option pays
  depends on the scene and camera.
- **Octree culling** (`culling_enabled=True` + an `Octree`): only fetches
  and rasterizes splats whose octree leaf intersects the view frustum.
  `leaf_max` (see `build_octree`) is the key knob — bigger leaves mean
  cheaper index-building and coarser culling, smaller leaves mean tighter
  culling at more per-frame overhead. Measured, it hardly matters: 1000
  to 2000 is 1-2% faster than the default 5000 on a 7M-splat scene,
  50000 up to 6% slower. Culled splats are read in place by the kernel,
  never copied, and culled renders are bit-identical to brute force. It
  pays on large scenes (~10% at 7M splats); on 1M-splat models it costs
  ~0.1 ms more than brute force.
- **In-memory compression** (`compression_level=0..3` in
  `load_gaussian_model`). Level 1 stores everything as fp16: half the
  VRAM (232 to 116 bytes per splat at SH degree 3) and slightly faster
  rendering, at ~48 dB against fp32. Levels 2 and 3 also truncate the
  spherical harmonics to degree 1 or 0 (44 and 26 bytes per splat). That
  is a memory feature only: it saves no render time, and losing
  view-dependent colour costs ~22 dB. Use it when a scene would not
  otherwise fit (fp16 fits ~30M splats in 8 GB of VRAM, degree 1 ~80M).
- **Opacity pruning** (`opacity_threshold` in `load_gaussian_model`):
  permanently drops splats at or under a given activated opacity at load
  time — on real trained models this is often a majority of all splats.

Every technique above is documented in more depth in its own module's
docstring (`culling/octree.py`, `compression.py`).

Removed on 2026-12-02 (passing them is now a `TypeError`): `exact_tiles`,
which no longer saved time, and `culling_narrow_phase`/`culling_margin`
and `screen_size_culling`/`screen_size_min_pixels`, which were correct but
on every model measured cost time without saving rasterizer work, since
the kernel rejects off-screen and tiny splats itself.

## Chunk streaming for a scene too large to load at once

The techniques above all still assume the whole model fits in host RAM and
VRAM at once — `streaming.ChunkManager` is for when it doesn't. It's a
second, coarser optimization layered *on top of* octree culling above (that
still cuts rasterizer cost; this cuts the load/upload cost that happens
before a single splat is even rasterized): partition a model into disk
chunks once, offline, then keep only the chunks near the current camera
resident in RAM/VRAM at all, streaming the rest in/out as the camera moves.

```python
import torch
import gsplat2d_rendering as gs2d

# Offline, once: partition + physically reorder into chunk-contiguous order.
model = gs2d.load_gaussian_model("scene.ply", device="cpu")
xyz_np = model.xyz.float().cpu().numpy()
manifest = gs2d.build_octree(xyz_np, leaf_max=500_000)   # coarse -- target splats/chunk
model.reorder_(torch.from_numpy(manifest.flat_indices.astype("int64")))
# Where each chunk's splats can draw, so residency loads every chunk that
# reaches into view, not just those whose centres are in it.
manifest.reach_aabbs = gs2d.culling.splat_reach_aabbs(
    torch.from_numpy(manifest.node_offsets), model.xyz, model.raw_opacity,
    model.raw_scaling).numpy()
gs2d.write_gaussian_model("scene_chunked.ply", model)
with open("scene_chunks.idx", "wb") as fh:
    gs2d.save_octree(fh, manifest)

# At runtime:
manifest = gs2d.load_octree("scene_chunks.idx")
chunks = gs2d.ChunkManager("scene_chunked.ply", manifest, device="cuda",
                            vram_margin_hops=1, ram_margin_hops=1)
model, octree = chunks.initial_sync_load(camera)          # blocking, once at startup
renderer = gs2d.Renderer(model, octree=octree, culling_enabled=True)

# Per frame:
chunks.update(camera, max_load_hops=3)                      # non-blocking
swap = chunks.drain_pending_swap()
if swap is not None:
    model, octree = swap
    # install into your renderer the same way you would after a fresh load
```

Key ideas, each documented in depth in its own module:

- **Residency loads every chunk whose splats can draw in view**
  (`manager.py`), tested against the manifest's `reach_aabbs` (each splat's
  own reach, unioned per chunk) and a frustum widened by the low-pass
  blob. Centre-only chunk boxes left out chunks covering up to 38% of the
  image on a real scene with no hop margins. A manifest without
  `reach_aabbs` still works, with a warning, but relies on hop margins.
- **Two residency tiers, both CPU-resident** (`manager.py`): "VRAM tier"
  (composited into the model you actually render, `vram_margin_hops` beyond
  the camera's strict frustum) and "RAM tier" (`ram_margin_hops` further
  out, prefetched but not yet composited). Neither tier holds a persistent
  per-chunk GPU tensor — only the one merged/composited model ever touches
  the GPU, so promoting a chunk from RAM to VRAM tier is a synchronous,
  zero-cost dict move, not a `.to("cuda")` copy.
- **Adjacency is a padded-AABB-overlap graph, not K-nearest-centroids**
  (`adjacency.py`): margin/prefetch reach is defined in adjacency-graph hops
  (`streaming.tiers.compute_desired_tiers`), which only gives the intended
  "every resident chunk's neighbors are also resident (or one tier out)"
  guarantee if the graph actually contains every genuine spatial neighbor
  pair — a fixed-K graph turned out not to, on real scenes with irregular
  chunk sizes; see `adjacency.py`'s own docstring for what broke and why.
- **Per-chunk fine-grained culling octrees are cached and stitched, not
  rebuilt from scratch on every composition change** (`fine_octree.py`): a
  chunk's own point set never changes for the life of a session, so its
  local octree only needs building once; `FineOctreeCache.stitch()`
  assembles a combined octree over any resident subset by concatenating
  already-built per-chunk pieces, at a cost that scales with leaf-node
  count (hundreds), not point count (millions).
- **Bounded background I/O** (`transitions.py`): up to a fixed number of
  chunk reads run concurrently, so a single newly-exposed frustum edge
  uncovering several chunks at once doesn't serialize into several seconds
  of visibly gray, not-yet-loaded chunks.
- **Throttled, backgrounded recompositing** (`rebuild.py`): re-stitching the
  actually-rendered model is time-throttled and runs off the calling
  thread, since it can be a real cost at high chunk counts.

### Profiling

Per-stage timings (cull, gather, SH eval, rasterize, depth
extract, CPU copy) are off by default — measuring them forces a
`torch.cuda.synchronize()` per stage, which is real overhead the hot path
shouldn't pay just to have profiling available. Turn it on/off and pull
results with plain methods on `Renderer` (or `SplatRenderer`), no `render()`
kwarg needed:

```python
renderer.enable_profiling()
renderer.render(camera)
renderer.get_last_timings()      # {"cull": 0.03, "rasterize": 44.8, ...} for that one call
renderer.get_profiling_stats()   # {"rasterize": {"count": 1, "mean_ms": 44.8, "min_ms": ..., "max_ms": ..., "total_ms": ...}, ...}
renderer.reset_profiling()       # clear accumulated stats, keep profiling enabled
renderer.disable_profiling()
```

## Architecture

```
src/gsplat2d_rendering/
├── model.py              GaussianModel: raw tensors + activation functions
├── compression.py        fp16 storage, SH truncation, opacity pruning
├── sh.py                 Spherical-harmonics basis evaluation (degree 0-3)
├── camera.py             Camera + Intrinsics: pose/intrinsics -> render-ready matrices
├── math_utils/
│   └── rotations.py       Quaternion <-> rotation-matrix helpers
├── io/
│   ├── ply.py             load_gaussian_model, write_gaussian_model, detect_sh_degree
│   ├── layout.py          Primitive (surfel/3DGS) and per-model header flags
│   ├── chunked_ply.py     ChunkedPlyReader: cheap repeated row-range reads of one PLY
│   └── paths.py           resolve_ply_path (direct .ply or training-output dir)
├── culling/
│   ├── octree.py          Octree: build / save / load
│   ├── frustum.py         GPU-native frustum + screen-size visibility tests
│   └── cache.py           On-disk octree index cache wrapper
├── _raster/                The surfel / 3D Gaussian rasterizer: CUDA core (no torch) + torch binding
│                           (math and provenance: docs/rasterizer.md)
├── render/
│   ├── rasterizer.py       SplatRenderer: culling/filters around the rasterizer
│   ├── leaf_gather.py      Visible leaves and how their rows reach the kernel
│   ├── supersample.py      k×k supersampling: finer camera, GPU reduction
│   └── pipeline.py         Renderer: Camera in, RGB/depth numpy arrays out
└── streaming/              Load-time chunk streaming for scenes too large to load whole
    ├── manager.py           ChunkManager: the public entry point, composes the below
    ├── adjacency.py         Padded-AABB-overlap chunk adjacency graph + BFS hop expansion
    ├── tiers.py             Pure VRAM/RAM residency math over that graph
    ├── transitions.py       Bounded background disk-read worker pool
    ├── fine_octree.py       Per-chunk culling-octree cache + stitch into one composited octree
    └── rebuild.py           Throttled, backgrounded recompositing scheduler
```

Each file stays focused on one concern; when one starts covering two, split
it rather than letting it grow (see `render/leaf_gather.py` and
`render/candidate_filters.py`, split out of `render/rasterizer.py` for
exactly this reason).

## Design history

This library generalizes the rendering core originally built independently
for `gs_sensors` (a ROS 2 Gaussian-Splat sensor simulator) — dropping that
project's ROS/ROS-pose-specific bits
(camera YAML profiles, a Sim(3) world<->training-frame transform) in favor
of the plain `Camera`/`Intrinsics` API above — informed by prior art in
[`Kestrel`](https://github.com/mlisi1/Kestrel) (a PyQt 2D-GS viewer), which
independently validated reordering a model into octree leaf-contiguous
order for fast per-frame gathers at large scale, and later validated
`streaming.ChunkManager` end to end (built there first as project-specific
code, then generalized back into this library once proven).
