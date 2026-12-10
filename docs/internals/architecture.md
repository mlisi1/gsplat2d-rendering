# Architecture

```
src/gsplat2d_rendering/
├── model.py              GaussianModel: raw tensors, activations, primitive
├── compression.py        fp16 storage, SH truncation, opacity pruning
├── sh.py                 spherical-harmonics evaluation (degree 0-3)
├── camera.py             Camera + Intrinsics: pose and intrinsics -> render-ready values
├── math_utils/
│   └── rotations.py       quaternion <-> rotation-matrix helpers
├── io/
│   ├── ply.py             load_gaussian_model, write_gaussian_model, detect_sh_degree
│   ├── layout.py          primitive (surfel/3DGS) and per-model header flags
│   ├── chunked_ply.py     ChunkedPlyReader: cheap repeated row-range reads of one PLY
│   └── paths.py           resolve_ply_path
├── culling/
│   ├── octree.py          Octree: build / save / load
│   ├── frustum.py         GPU frustum tests, splat reach boxes
│   └── cache.py           on-disk octree cache
├── _raster/               the rasterizer: CUDA core (no torch) + torch binding
├── render/
│   ├── rasterizer.py       SplatRenderer: culling and filters around the rasterizer
│   ├── leaf_gather.py      which rows a frame renders: leaf ranges, an index, or a gather
│   ├── candidate_filters.py sparsity, crop box, opacity filters
│   ├── display_modes.py    point and disk modes
│   ├── extras.py           alpha, normal, median depth, depth_ratio
│   ├── depth_normal.py     depth map -> world points -> normals
│   ├── supersample.py      k×k supersampling: finer camera, GPU reduction
│   ├── profiling.py        opt-in stage timings
│   └── pipeline.py         Renderer: Camera in, numpy arrays out
└── streaming/             chunk streaming for scenes too large to load whole
    ├── manager.py           ChunkManager, composes the modules below
    ├── adjacency.py         padded-box-overlap chunk adjacency graph, hop expansion
    ├── tiers.py             pure VRAM/RAM residency math over that graph
    ├── transitions.py       bounded background disk-read pool
    ├── fine_octree.py       per-chunk culling octrees, stitched into one
    └── rebuild.py           throttled background recompositing
```

## Layers

- **`_raster`** is the kernel: raw attributes in, images out. Its core
  is CUDA C++ with no torch, usable from C++ alone
  ([C++ use](../guide/cpp.md)); the torch binding is a thin layer over it.
- **`SplatRenderer`** decides which rows a frame renders (culling,
  filters, display modes) and calls the kernel. Culling hands the kernel
  row ranges or a row index; splat data is never copied.
- **`Renderer`** adds supersampling and the copy to host memory.
- **`streaming`** sits beside all of this: it decides which part of a
  model exists in memory, and hands the renderer a model and octree to
  use.

Each file covers one concern; when one starts covering two, it is split.
The streaming helpers don't import `manager.py`, so each can be used on
its own: `tiers.compute_desired_tiers` is a pure function over plain
numpy.

## Design history

The library generalizes the rendering core first built for `gs_sensors`
(a ROS 2 Gaussian Splatting sensor simulator), without its ROS-specific
parts (camera YAML profiles, a Sim(3) world-to-training-frame
transform), in favour of the plain `Camera`/`Intrinsics` API. It drew on
[Kestrel](https://github.com/mlisi1/Kestrel), a PyQt 2DGS viewer that
first validated leaf-contiguous model order for fast culling, and where
chunk streaming was built and proven before moving here.

The rasterizer replaced a wrapper around the Inria
`diff-surfel-rasterization` on 2026-11-24, to make the library
Apache-2.0 throughout; 3DGS support followed on 2026-12-10.
