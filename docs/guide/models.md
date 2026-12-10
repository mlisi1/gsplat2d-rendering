# Loading models

```python
model = gs2d.load_gaussian_model("scene.ply", device="cuda")
print(model.primitive, model.num_points)   # "surfel" or "3dgs"
```

For a training output directory, `gs2d.resolve_ply_path(run_dir)` finds
`point_cloud/iteration_30000/point_cloud.ply` (pass `iterations=` for
another checkpoint).

## Surfels or 3D Gaussians

The loader reads the PLY layout that 2DGS and 3DGS trainers write
(`x y z`, `f_dc_*`, `f_rest_*`, `opacity`, `scale_*`, `rot_*`) and picks
the primitive from the scales:

| `scale_*` properties | Rendered as |
|---|---|
| 2 | surfels (original 2DGS code) |
| 3, third collapsed (≈ exp(−20)) | surfels (a surfel trainer keeping 3DGS's layout, e.g. spirula) |
| 3 | 3D Gaussians (Inria, gsplat, nerfstudio and most exporters) |

A `comment primitive surfel|3dgs` header line overrides that, and so does
`load_gaussian_model(primitive=...)`. `write_gaussian_model` writes the
header, so a chunk of a model can't be taken for the other kind.

Quaternions are stored `(w, x, y, z)`. Rows with a non-finite position,
scale or rotation, or a NaN opacity, become invisible instead of
corrupting the frame; any positive `opacity_threshold` prunes them.

## Flags the layout can't tell

A model has to be rendered the way it was trained, and two choices leave
no trace in the PLY layout. Pass them when you know; our own
`write_gaussian_model` records both as header comments, so they travel
with the file from then on.

=== "Surfels: `surfel_lowpass`"

    The 2DGS screen-space low-pass filter, which keeps discs smaller than a
    pixel from vanishing. Default on. Models from the original 2DGS code
    use it; spirula models trained after 2026-11-18 don't.

    ```python
    model = gs2d.load_gaussian_model("scene.ply", surfel_lowpass=False)
    ```

    Header: `comment surfel_lowpass 0|1`.

=== "3DGS: `antialiased`"

    For models trained with opacity compensation for the screen-space
    dilation: gsplat's `antialiased` mode, Mip-Splatting's 2D filter.
    Default off, which is right for standard 3DGS models. The wrong
    setting costs 14–27 dB.

    ```python
    model = gs2d.load_gaussian_model("scene.ply", antialiased=True)
    ```

    Header: `comment antialiased 0|1`. Every 3DGS model gets the
    standard 0.3 px² screen dilation.

## Compression and pruning

| Argument | Effect |
|---|---|
| `compression_level=0` | float32, as stored (232 bytes per splat at SH degree 3) |
| `compression_level=1` | everything fp16: half the VRAM, slightly faster, ~48 dB against fp32 |
| `compression_level=2` | fp16 and SH truncated to `target_sh_degree` (default 1): 44 bytes per splat |
| `compression_level=3` | fp16 and SH degree 0: 26 bytes per splat |
| `opacity_threshold=t` | drops splats with activated opacity ≤ t at load; often most of a trained model |
| `sh_degree=d` | the file's SH degree; −1 (default) detects it from the `f_rest_*` count |

Levels 2 and 3 save memory, not time, and losing view-dependent colour
costs ~22 dB. Use them when a scene wouldn't fit otherwise: fp16 fits
about 30M splats in 8 GB of VRAM, SH degree 1 about 80M.

## The model object

`GaussianModel` holds the raw, unactivated tensors as trained:
`xyz`, `raw_opacity` (logits), `raw_scaling` (log scales, 2 or 3
columns), `raw_rotation` (quaternions), `features_dc`, `features_rest`.
The `get_*` accessors return activated float32 values. See the
[API reference](../reference/api.md#gaussianmodel).

## Writing models

```python
gs2d.write_gaussian_model("out.ply", model)
```

Writes the same layout back, raw values included, plus the header
comments above. Offline tools use it to write reordered or chunked
models ([Chunk streaming](streaming.md)).
