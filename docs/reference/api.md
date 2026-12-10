# API reference

Everything below is importable as `gs2d.<name>` after
`import gsplat2d_rendering as gs2d`, except where a module is given.

## Files

### `load_gaussian_model`

```python
load_gaussian_model(path, sh_degree=-1, device="cuda", compression_level=0,
                    target_sh_degree=1, opacity_threshold=0.0,
                    surfel_lowpass=None, primitive=None, antialiased=None) -> GaussianModel
```

| Argument | Meaning |
|---|---|
| `path` | a `.ply` file |
| `sh_degree` | the file's SH degree; −1 detects it |
| `device` | where the tensors go |
| `compression_level` | 0 float32; 1 fp16; 2 fp16 and SH degree `target_sh_degree`; 3 fp16 and SH degree 0 |
| `target_sh_degree` | SH degree kept at level 2 |
| `opacity_threshold` | drop splats with activated opacity ≤ this |
| `surfel_lowpass` | surfels: render with the 2DGS low-pass; `None` reads the header, else on |
| `primitive` | `"surfel"` or `"3dgs"`; `None` reads the header, else the scale count |
| `antialiased` | 3DGS: opacity-compensated dilation; `None` reads the header, else off |

See [Loading models](../guide/models.md).

### `write_gaussian_model`

`write_gaussian_model(path, model)`: writes the model's raw tensors in the
layout `load_gaussian_model` reads, with `primitive`, `surfel_lowpass`
and (3DGS) `antialiased` header comments.

### `load_gaussian_model_range`, `ChunkedPlyReader`

`load_gaussian_model_range(path, row_start, row_count, ...)` (the other
arguments as in `load_gaussian_model`) reads a contiguous row range of a
PLY without parsing the rest: the building block of chunk streaming. `ChunkedPlyReader(path)` keeps the
header parsed for repeated reads.

### `detect_sh_degree`, `resolve_ply_path`

`detect_sh_degree(path)` returns a PLY's SH degree from its `f_rest_*`
count. `resolve_ply_path(path, iterations=30000)` returns `path` if it is
a `.ply`, else `<path>/point_cloud/iteration_<iterations>/point_cloud.ply`.

## GaussianModel

Raw, unactivated tensors as trained, one row per splat:

| Field | Shape | Content |
|---|---|---|
| `xyz` | `[N, 3]` | positions |
| `raw_opacity` | `[N, 1]` | opacity logits |
| `raw_scaling` | `[N, 2]` surfels, `[N, 3]` 3DGS | log scales |
| `raw_rotation` | `[N, 4]` | quaternions `(w, x, y, z)`, unnormalized |
| `features_dc` | `[N, 1, 3]` | SH degree-0 coefficients |
| `features_rest` | `[N, K, 3]` | higher SH coefficients |
| `active_sh_degree` | int | |
| `surfel_lowpass`, `antialiased` | bool | how to render it, see above |

| Member | |
|---|---|
| `primitive` | `"surfel"` or `"3dgs"`, from the scale count |
| `num_points` | N |
| `get_xyz`, `get_opacity`, `get_scaling`, `get_rotation`, `get_features` | activated float32 values |
| `to(device)` | a copy on another device |
| `reorder_(perm)` | permute rows in place (octree leaf order, before culling) |

`concat_gaussian_models(models)` joins several models of the same kind.

## Camera, Intrinsics

```python
Intrinsics(width, height, fx, fy, cx=None, cy=None)
Intrinsics.from_fov(width, height, fov_x, fov_y=None)

Camera.from_c2w(r_c2w, t_c2w, intrinsics, znear=0.01, zfar=100.0, device="cuda")
Camera.from_c2w_matrix(c2w, intrinsics, znear=0.01, zfar=100.0, device="cuda")
Camera.from_w2c(r_w2c, t_w2c, intrinsics, znear=0.01, zfar=100.0, device="cuda")
Camera.look_at(eye, target, intrinsics, up=(0, 0, 1), znear=0.01, zfar=100.0, device="cuda")
```

Optical-frame axes (x right, y down, z forward). See [Cameras](../guide/cameras.md).

## Renderer

```python
Renderer(model, device="cuda", with_depth=True, octree=None, culling_enabled=True,
         with_extras=False, max_sigma=0.0, near_crossing=False, fast_sort=False,
         supersample=1)

renderer.render(camera, *, render_mode="gaussian", point_size=0.01, sparsity=1,
                bounds=None, min_opacity=0.0, depth_ratio=0.0) -> RenderResult
```

Also `last_visible_count`, and the profiling methods
`enable_profiling`, `disable_profiling`, `get_last_timings`,
`get_profiling_stats`, `reset_profiling`. See [Rendering](../guide/rendering.md).

### RenderResult

| Field | |
|---|---|
| `rgb` | `(H, W, 3)` uint8 |
| `depth` | `(H, W)` float32 or `None` (`with_depth=False`) |
| `num_rendered` | splats rendered after culling |
| `alpha`, `middepth` | `(H, W)` float32, with `with_extras` |
| `normal` | `(3, H, W)` float32 camera space, with `with_extras`; `None` for 3DGS |

## SplatRenderer

`gsplat2d_rendering.render.SplatRenderer`: the GPU-side renderer that
`Renderer` wraps.

```python
SplatRenderer(model, device="cuda", octree=None, culling_enabled=True, with_extras=False,
              max_sigma=0.0, near_crossing=False, fast_sort=False, verbose_log=False)

splat_renderer.render(camera, *, render_camera=None, render_mode="gaussian", point_size=0.01,
                      sparsity=1, bounds=None, min_opacity=0.0, depth_ratio=0.0,
                      want_rgb8=False, lowpass_scale=1.0) -> RenderOutput
```

`render_camera` renders the splats `camera` selects from another
viewpoint (for auditing culling). `background` sets the RGB background.

### RenderOutput

`rgb` `[3, H, W]` float, `depth` `[H, W]`, `num_rendered`, `num_pairs`
(splat-tile pairs, a cost measure); with extras `alpha`, `normal`,
`middepth`; with `want_rgb8` `rgb8` `[H, W, 3]` uint8. All on the GPU.

## Depth helpers

`depth_to_points(camera, depth)` returns `[H, W, 3]` world points, one
per pixel centre. `depth_to_normal(camera, depth)` returns `[H, W, 3]`
normals from the depth map by central differences (border pixels 0).

## Octree

```python
build_octree(xyz, leaf_max=5000, max_depth=8) -> Octree
load_or_build_octree(ply_path, xyz, leaf_max=5000, max_depth=8, build_index=False,
                     opacity_threshold=0.0) -> Octree | None
save_octree(path_or_file, octree)
load_octree(path_or_file) -> Octree
```

`Octree` fields: `node_aabbs` `[L, 6]`, `node_offsets` `[L+1]`,
`flat_indices` `[N]` (the leaf-order permutation), `reach_aabbs`
(optional, `[L, 6]`, where each leaf's splats can draw:
`gsplat2d_rendering.culling.splat_reach_aabbs`).

## ChunkManager

```python
ChunkManager(chunked_ply_path, manifest, device, vram_margin_hops=0, ram_margin_hops=0,
             fine_leaf_max=5000, rebuild_throttle_s=0.4, compression_level=0,
             surfel_lowpass=None)
```

| Method | |
|---|---|
| `initial_sync_load(camera, anchor=None)` | blocking first load; returns `(model, octree)` |
| `update(camera, anchor=None, max_load_hops=None)` | non-blocking, once per frame |
| `drain_pending_swap()` | `(model, octree)` when a new composition is ready, else `None` |
| `set_margins(vram_margin_hops, ram_margin_hops)`, `set_compression(level)` | change settings live |
| `chunk_states()`, `visible_chunk_ids(camera)`, `stats()` | inspect residency |

See [Chunk streaming](../guide/streaming.md).

## Types and logging

`RenderMode`: `"gaussian" | "point" | "disk"`. `Bounds`:
`((xmin, xmax), (ymin, ymax), (zmin, zmax))`.
`set_verbosity(level)`, `get_verbosity()`, levels `SILENT`, `NORMAL`,
`VERBOSE`: see [Profiling and logging](../guide/profiling.md).
