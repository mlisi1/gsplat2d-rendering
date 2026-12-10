# Rendering

## Two entry points

| | `Renderer` | `SplatRenderer` |
|---|---|---|
| Import | `gs2d.Renderer` | `gsplat2d_rendering.render.SplatRenderer` |
| Returns | [`RenderResult`](../reference/api.md#renderresult): numpy arrays | [`RenderOutput`](../reference/api.md#renderoutput): GPU tensors |
| Use it for | almost everything | staying on the GPU: custom post-processing, downstream torch code |
| Supersampling | yes | no |

`Renderer` wraps a `SplatRenderer` and copies the result to the host
through pinned memory (about 0.8 ms for a 1559×1039 frame).

## Outputs

| Field | Shape | When |
|---|---|---|
| `rgb` | `(H, W, 3)` uint8 | always |
| `depth` | `(H, W)` float32, expected depth in model units, 0 where nothing was hit | `with_depth=True` (default) |
| `alpha` | `(H, W)` float32 | `with_extras=True` |
| `normal` | `(3, H, W)` float32, camera space | `with_extras=True`, surfels only |
| `middepth` | `(H, W)` float32, depth where transmittance crosses 0.5 | `with_extras=True` |
| `num_rendered` | int | always |

For 3D Gaussians, depth is each Gaussian's centre depth, alpha-weighted:
there is no surface, so `normal` is `None`.

```python
renderer = gs2d.Renderer(model, with_extras=True)
result = renderer.render(camera, depth_ratio=0.5)   # blend expected depth toward median depth
points = gs2d.depth_to_points(camera, torch.from_numpy(result.depth).cuda())   # (H, W, 3) world points
normals = gs2d.depth_to_normal(camera, torch.from_numpy(result.depth).cuda())  # from the depth map
```

Background colour: `SplatRenderer.background = (1, 1, 1)` (RGB in
[0, 1], black by default).

## Per-frame options

Keyword arguments of `render(camera, ...)`:

| Option | Default | Effect |
|---|---|---|
| `render_mode` | `"gaussian"` | `"disk"`: opaque, at each splat's trained extent. `"point"`: small opaque points of `point_size` world units |
| `point_size` | 0.01 | point size for `"point"` mode; scene-scale dependent |
| `sparsity` | 1 | render every Nth candidate splat |
| `bounds` | `None` | world-space crop box `((xmin, xmax), (ymin, ymax), (zmin, zmax))` |
| `min_opacity` | 0 | skip splats at or under this activated opacity, this frame only |
| `depth_ratio` | 0 | blend expected depth toward median depth (needs `with_extras`) |

## Quality and speed options

Constructor arguments of `Renderer` (and `SplatRenderer`, except
`supersample`):

**`supersample=k`**
:   Renders k×k samples per pixel and reduces them on the GPU: less
    aliasing and shimmer on detail finer than a pixel, for 2.1–2.6× the
    frame time at 2×, 4–5× at 3×. Colour and alpha are box means; depth
    is the nearest sub-sample that hit something, so depth edges get no
    in-between "flying" pixels. Low-pass blobs and 3DGS dilation keep
    their trained size in native pixels.

**`fast_sort`**
:   Sorts on a 32-bit key: about half the sort time, but splats within
    ~1e-5 relative depth may swap (a few hundred pixels per frame at
    most, measured).

**`max_sigma`**
:   Truncates splats at that many standard deviations instead of their
    exact visibility contour. A poor trade, measured: 2σ is 8–22% faster
    but only 29–38 dB against the default.

**`near_crossing`**
:   Draws the in-front part of surfels that cross the near plane. Off by
    default: each costs a whole-image footprint.

**`culling_enabled`, `octree`**
:   Octree frustum culling; see [Large scenes](large-scenes.md).

`tools/bench.py` measures every option on your own model; see
[Development](../development.md#benchmarks).
