# The rasterizer (`gsplat2d_rendering._raster`): surfels and 3D Gaussians

## Provenance

Written for this project from public descriptions only:

- the 2DGS paper (Huang et al., SIGGRAPH 2024): the surfel model, the
  ray–splat intersection, the depth and normal definitions, the
  screen-space low-pass
- the 3DGS paper (Kerbl et al., 2023): tile binning, depth sorting,
  front-to-back compositing, and the 3D Gaussian model (projected
  covariance J W Σ Wᵀ Jᵀ)
- EWA splatting (Zwicker et al., 2001): projecting a 3D Gaussian through
  the local affine approximation of the perspective map
- Mip-Splatting (Yu et al., 2024): 3DGS's 0.3 px² screen dilation and the
  2D Mip filter's opacity compensation (our `antialiased`)
- the CUB documentation (radix sort, scan)

No code was taken or translated from `diff-surfel-rasterization`,
`diff-gaussian-rasterization`, `gaussian-splatting`, or any GPL
implementation. The 3DGS Jacobian clamp (below) was chosen by measuring
against a trainer's renders, not taken from code. The real-SH constants
come from PlenOctree (BSD-2-Clause; see `NOTICE`) by way of `sh.py`.
The library is Apache-2.0.

## Layout

```
_raster/
├── __init__.py              rasterize(...) -> RasterOutput
└── csrc/
    ├── torch_binding.cpp    torch tensors <-> core; scratch from torch's allocator
    └── core/                CUDA C++, no torch
        ├── surfel_raster.h  public API: SurfelInputs/Camera/Options/Outputs, surfel_render()
        ├── math.cuh         vector helpers, quaternion columns, real SH
        ├── preprocess.cuh   tile coverage shared by count and emit
        ├── preprocess.cu    per-splat transform, cull, colour, footprint
        ├── gaussian3d.cuh   3D Gaussian (EWA) footprint, for preprocess
        ├── binning.cu       pair emission, tile ranges
        ├── raster.cu        per-tile compositing
        ├── render.cu        surfel_render: preprocess -> scan -> emit -> sort -> ranges -> raster
        ├── scratch_arena.*  growing device-memory arena for C++ callers
        └── CMakeLists.txt   standalone build + installable CMake package
```

### C++ use (no Python, no torch)

```bash
cmake -S src/gsplat2d_rendering/_raster/csrc/core -B build \
      -DCMAKE_CUDA_ARCHITECTURES="86;87;120" [-DBUILD_SHARED_LIBS=ON]
cmake --build build && cmake --install build --prefix <prefix>
```

A consumer calls `find_package(surfel_raster)` and links
`surfel_raster::surfel_raster`. `tests/cpp/` is such a consumer: it renders
one disc through `surfel_render` with a `ScratchArena`. Build it against
the install prefix with `-DCMAKE_PREFIX_PATH=<prefix>`, and its exit code
says pass or fail.

Render only: no backward pass, no gradients, no training buffers.

## Per-splat math

Camera: `x_c = R x_w + t` (OpenCV axes), pinhole `fx, fy, cx, cy`, pixel
`(i, j)` centred at `(i + 0.5, j + 0.5)`. Pixel ray `d = ((x - cx)/fx, (y - cy)/fy, 1)`.

For a splat with mean `μ`, quaternion `q`, log scales `(ls_u, ls_v)`,
opacity logit `ℓ`:

- `p = R μ + t`; `t_u, t_v` = first two columns of `R · rot(q/|q|)`;
  `n = t_u × t_v`; `s = exp(ls)`; `o = sigmoid(ℓ)`.
- Culled if `o < alpha_min`, `p.z <= near_z`, or the splat is degenerate
  (zero or non-finite quaternion, non-finite position or scale). Some real
  PLYs carry millions of zero-filled rows, which would otherwise bin to
  the whole image while drawing nothing.
- `c = p · n`; if `c > 0`, flip `n` and `c`, so the normal faces the camera.
- `a_u = t_u / s_u`, `b_u = p · a_u` (same for `v`).
- Ray hit with the splat's plane: `τ = c / (d · n)`, which is camera z
  because `d.z = 1`. Disc coordinates `u = τ (d · a_u) - b_u`,
  `v = τ (d · a_v) - b_v`, `ρ = u² + v²`.
- Colour: `max(SH(μ - campos) + 0.5, 0)`, or the stored RGB when `sh_degree = -1`.

The splat contributes `α = min(alpha_max, o·exp(-ρ/2))` where
`α >= alpha_min`, i.e. exactly inside `ρ <= r²`, `r² = 2 ln(o / alpha_min)`.

### Low-pass

Models trained with the 2DGS low-pass need it at render time:
`ρ = min(ρ_disc, 2·|pixel - centre_px|²)`, a screen-space blob of about
0.7 px that keeps sub-pixel splats from vanishing. Where the blob term
wins, or the ray misses the plane (`|d · n| < 1e-12` or `τ <= near_z`),
**the depth is the splat centre's `p.z`**, not the plane hit. A nearly
edge-on disc's plane hit can be arbitrarily far from the disc, and using
it put depths of ~100 into a scene 3 units away during testing.

The blob is sized in the pixels the model was trained at. A frame
rendered at k times that resolution (supersampling) passes
`lowpass_scale = k`: `ρ = 2·|d|²/k²`, and the blob's tile footprint and
the culling pad grow to match. At k = 1 the image is bit-identical to
before. Without it a supersampled sub-pixel splat covered 1/k² of its
trained area: indoor/outdoor-scene 2× renders scored 42.2/31.3 dB against
spirula's eval renders, against 48.3/37.9 dB with it (native:
49.0/38.3). It costs ~1% at 2× and 3× (2% more pairs, a large indoor scan).

`GaussianModel.surfel_lowpass` says which a model needs. It defaults to
true for every PLY layout, overridable with a `comment surfel_lowpass 0|1`
header line (which `write_gaussian_model` writes). The plan this kernel was
built from assumed spirula's 3-scale models render without it, but spirula's
own eval renders say otherwise. Against them, two views of an indoor scene score
49.0 / 49.2 dB with low-pass on and 39.3 / 42.0 dB with it off; two outdoor-scene
views score 37.7 / 38.5 dB on and 28.7 / 29.7 dB off.

## Footprint

`H = K · [s_u t_u | s_v t_v | p]` maps disc coordinates `(u, v, 1)` to
pixels, so the cutoff disc projects to the conic with dual matrix
`D = H · diag(r², r², -1) · Hᵀ`.

When the whole cutoff disc is in front of the near plane
(`p.z - r·sqrt((s_u t_u.z)² + (s_v t_v.z)²) > near_z`, which implies
`D33 < 0`), the image of the disc is an ellipse with

- centre `(D13, D23) / D33`
- centred form `{centre + X : Xᵀ M⁻¹ X <= 1}`, where
  `M_ij = (D_i3 D_j3 - D_ij D33) / D33²`
- half-extents `sqrt(M11)`, `sqrt(M22)`.

Otherwise the disc crosses the near plane. By default such splats are
**culled**, as the previous kernel did (black-box tests show it never drew
them). With `near_crossing=True` the footprint becomes the whole image, and
the raster stage's `τ > near_z` test removes what lies in front of the plane.
That is more faithful but expensive: each such splat is binned to every tile. With low-pass on, the box also covers the circle of radius
`r/√2` around `centre_px`.

`max_sigma > 0` caps the cutoff at that many standard deviations
(`r² = min(r², max_sigma²)`, applied in the raster test too): fewer pairs,
slightly different image.

### Evaluating it in float

Evaluated literally, `D13² - D11·D33` cancels catastrophically: both
terms carry `p_x² p_z²` (times `f²` and the `c_x·z` terms in pixels), and
in float the result is noise for ordinary splats. Expanding by hand in
normalized camera coordinates (`h1 = s_u t_u`, `h2 = s_v t_v`, no `K`)
cancels those terms exactly:

```
Q      = p_z² - r²(h1z² + h2z²)  = (p_z - r·ez)(p_z + r·ez)  > 0 in front
centre = (p_a p_z - r²(h1a h1z + h2a h2z)) / Q              a ∈ {x, y}
M_ab   = r² (g1a g1b + g2a g2b - r² g0a g0b) / Q²
         gka = hka p_z - hkz p_a,   g0a = h1a h2z - h1z h2a
```

(the `p pᵀ` part leaves `r²·Σ gk gkᵀ`; the rank-2 part leaves the
Cauchy–Binet minor `-r⁴ g0 g0ᵀ`). Pixels are an axis scaling plus the
principal point: `centre_px = f·centre + c`, `M_px = diag(f) M diag(f)`.

This runs in float. The one ill-conditioned case left is `Q` when the
disc nearly reaches the camera plane, so splats with
`p_z - r·ez < 0.05·p_z` redo the same formula in double. On a consumer GPU
(FP64 at 1/64 rate) the double version used to be most of the preprocess
time: 7.2M splats, 1280×720, brute force went from 12.7 to 6.9 ms with
bit-identical images.

All analytic bounds are padded by `0.01 + 1e-3·max(hx, hy)` px, so float
rounding, here and in the per-pixel test, can never put a contributing
pixel outside its binned tiles. The relative term covers thin ellipses,
whose half width is the square root of a small difference and so has an
error of about `sqrt(eps)` times the long axis.

### Exact tiles (removed)

`exact_tiles` used to bin a splat only to the tiles its ellipse touches
(per tile row, the ellipse's x-interval over the row band). It cut pairs
by about 20%, but once the raster stage skipped splats per warp patch,
pairs that miss most of a tile cost little and it became slower (5M
splats: 12.6 against 12.2 ms), while adding a second tile-coverage path
to the count/emit invariant and 32 bytes of scratch per splat. The
option was removed on 2026-12-02.

### Ellipse test in the per-warp skip (rejected)

Tried 2026-12-02: a separating-axis test along each ellipse's minor
axis (16 more bytes per splat: the axis, and the footprint's interval on
it, low-pass circle included), on top of the box test when staging a
batch. Bit-identical images, but slower in alternating A/B runs of the
two builds: 5M splats culled 7.46 → 7.70 ms, brute 8.06 → 8.26 ms;
a large indoor scan culled 5.93 → 6.21 ms. Most splats are a pixel or two across,
so the box already rejects nearly every patch the ellipse would, and
the extra load per staged splat costs more than the few skips save.

### Per-warp splat lists

Added 2026-12-10. Each warp used to walk all 256 staged splats and
test its bit for each; it now compacts the slots whose box touches its
patch into a shared list (`__ballot_sync`, 2 KB of shared memory per
block) and walks only that. Images are bit-identical (same order). Raster
kernel GPU time in alternating A/B runs of the two builds, culled
(another process shared the GPU, so frame times were noisy; the kernel
times were consistent):

| model | raster kernel |
|---|---|
| 1M 3DGS, 1559×1039 eval views | 3.5 → 2.5 ms |
| 7.2M surfels, 1280×720 orbit | 3.2 → 2.6 ms |
| 5M surfels, SH 3, low-pass off, 1280×720 orbit | 9.0 → 7.0 ms |

### Coalesced SH loads (not attempted, measured first)

Each preprocess thread reads its splat's 45 SH-rest floats as scalar
loads, 180 bytes apart across a warp. Bound, 2026-12-02 (5M splats, SH 3,
1280×720 orbit): rendering at SH degree 0 instead of 3 saves 0.95 ms of
preprocess, for ~304 MB of SH-rest data per frame (~1.7M on-screen
splats × 180 B). That is ~320 GB/s, the same as a device-to-device copy
on this GPU (315 GB/s): the L1 already merges the strided loads, and
there is nothing left to recover.

## 3D Gaussians

`log_scales` with 3 columns (`SurfelInputs.primitive = Gaussian3D`) renders
3D Gaussians. Binning, sorting, compositing, the per-warp skip and every
option except `near_crossing` are shared; preprocess and raster take a
`GS3D` template parameter, so the surfel path compiles unchanged.

Per Gaussian, with camera point p and M = W R diag(s):

- J (pixels) is the Jacobian of the perspective map at p, rows
  (f/z)(e_x − t_x e_z) and (f/z)(e_y − t_y e_z), t = p_xy / p_z. With
  `jacobian_clamp` c > 0 (default 1.3), t is clamped to c times the image's
  extent from the principal axis before J is formed.
- Σ₂ = (J M)(J M)ᵀ + d I, d = 0.3 · lowpass_scale² px² when `lowpass`
  (every standard 3DGS model; `GaussianModel.lowpass` is always true for
  3DGS). det Σ₂ is computed as a sum of squared 2×2 minors of J M
  (Cauchy–Binet) plus d(a + c) + d², which stays accurate for needles.
- `antialiased`: o' = o · sqrt(det(Σ₂ − d I) / det Σ₂).
- Pixel weight o' exp(−ρ/2), ρ = (x − c)ᵀ Σ₂⁻¹ (x − c), c the projected
  centre; footprint ρ ≤ 2 ln(o'/α_min), whose axis-aligned half extents
  are sqrt(r² Σ₂ₓₓ), sqrt(r² Σ₂ᵧᵧ). Depth is p_z (sort key and depth
  output); normal is 0. Culled: p_z ≤ near_z, o' < α_min, singular Σ₂,
  non-finite or degenerate rows.

The records keep the surfel stride (4 float4): r0 = (centre, p_z),
r1 = conic, r3 = (rgb, log o'); the raster stage loads only those three.

**The Jacobian clamp is not optional.** Unclamped, a large Gaussian far
off-axis gets an affine footprint that smears across the image: spirula's
3DGS indoor/outdoor scenes scored 11.2 / 12.4 dB against spirula's own eval
renders. Clamped (2026-12-10, mean / worst view):

| clamp | indoor | outdoor |
|---|---|---|
| 1.2 | 51.16 / 51.06 | 51.23 / 50.76 |
| **1.3** | **51.14 / 51.12** | **51.13 / 51.12** |
| 1.4 | 51.12 / 51.00 | 50.89 / 49.62 |
| 2.0 | 50.71 / 48.06 | 47.65 / 40.26 |

51 dB with worst ≈ mean is the 8-bit rounding difference (our rgb8
truncates, the PNGs are rounded), so 1.3 matches exactly. The same models
without the dilation, or with `antialiased`, score 37 / 24 dB: they are
standard 3DGS models. Culled frames are bit-identical to brute force on
both models (all views); 3.73 / 2.47 ms brute, fp16 49.5 / 42.0 dB.

**Against gsplat** (1.5.3, Apache-2.0; black box: its public
`rasterization()` in a separate environment, outputs only, same views,
float images, 2026-12-10):

| | indoor (37 views) | outdoor (24 views) |
|---|---|---|
| RGB, classic: mean / worst view | 83.1 / 74.9 dB | 77.1 / 74.3 dB |
| RGB, antialiased: mean / worst view | 84.9 / 74.9 dB | 82.3 / 78.2 dB |
| pixels off by more than 2/255 | 0.002% | 0.009% |
| depth (alpha > 0.5), median relative difference | 1.4e-7 | 1.7e-7 |
| alpha, largest difference at any pixel | 0.03 | 0.09 |
| vs spirula's renders, float (gsplat / ours) | 58.92 / 58.90 dB | 58.91 / 58.84 dB |
| time per frame, RGB + depth (gsplat / ours) | 7.0 / 3.6 ms | 4.4-5.0 / 2.2-2.4 ms |

The remaining differences sit in a few pixels' alpha (under 0.01% of
pixels change by more than 2/255); not investigated further. gsplat is
also a differentiable training rasterizer and ours is render-only, so
the times compare different jobs.

## Binning and raster

1. Preprocess writes 64-byte records `(a_u,b_u) (a_v,b_v) (n,c) (rgb,log o)`,
   plus `(centre_px, p.z)` on the low-pass path, the splat's inclusive
   pixel bounding box (its tile rectangle is that box divided by 16), and
   a tile count.
2. `cub::DeviceScan::InclusiveSum` over the counts, then one 8-byte copy
   to the host to size the pair buffers. This is the frame's only sync.
3. Emit: `key = (tile_id << 31) | float_bits(p.z)`, value = splat index.
   `p.z > 0`, so its bits fit in 31.
4. `cub::DeviceRadixSort::SortPairs` over bits `[begin, 31 + bit_width(num_tiles - 1))`.
   `begin` drops just enough low depth-mantissa bits (at most 6) to fit
   the key in 40 bits, one 8-bit radix pass fewer at common resolutions;
   it only reorders splats within ~1e-6 relative depth of each other
   (measured: ≥ 75 dB PSNR against the full key). The sort is stable,
   and emit order follows splat index, so tied depths keep index order.

   `fast_sort` (opt-in) uses a 32-bit key instead: the tile id above a
   log-depth code, `round((log z - log z_min) / (log z_max - log z_min) · (2^b - 1))`
   over this frame's on-screen depth range (`b = min(32 - tile bits, 24)`;
   preprocess reduces `z_min`/`z_max` with one atomic per warp). That
   resolves ~3e-6 to 1e-5 relative depth at 720p, where raw float bits in
   the same width would give ~5e-4, their exponent covering depths no
   frame uses. Half the key bytes and one pass fewer halve the sort:

   | | sort ms | frame ms | PSNR vs default | pixels off > 1/255 |
   |---|---|---|---|---|
   | indoor scene, 1559×1039 | 0.70 → 0.27 | 4.85 → 4.65 | 73 dB | |
   | 7.2M splats, 720p | 1.42 → 0.66 | 6.20 → 5.35 | 53 dB | 0–0.07% |
   | 5M splats, 720p | 1.75 → 0.86 | 9.70 → ~9.4 | 79 dB | |

   The 53 dB is near-coplanar splats (~10 µm apart at 10 m) swapping
   order, which changes blended colour on a few hundred pixels. Off by
   default because of that.
5. Per-tile `[start, end)` ranges over the sorted keys.
6. Raster: one 16×16 block per tile, records staged through shared memory
   256 at a time, front to back. Each warp covers an 8×4 patch of the
   tile; while staging a batch, each splat's pixel box is tested against
   the eight patches, and each warp lists, in order, the splats that touch
   its patch (one ballot per 32 slots) and composites only those (most
   splats are much smaller than a tile). The `alpha_min` test is
   done in log space (`log o - ρ/2 < log alpha_min`), so `exp` only runs
   for fragments that contribute:

```
T = 1
for each splat:
    α = ...; skip if α < alpha_min
    if T·(1-α) < t_min: stop (this splat is not added)
    w = α·T;  C += w·rgb;  Dz += w·τ;  [N += w·n;  if T > 0.5: zmed = τ]
    T = T·(1-α)
rgb = C + T·bg;  alpha = 1-T;  depth = Dz/alpha (0 if alpha == 0)
```

`aux` and `lowpass` are template parameters, so the plain RGB+depth path
computes no normals and no blob term. The 2DGS depth-distortion channel
is not produced: it is a training loss, not a viewer output.

Attributes may be float16 (`compression_level >= 1`), positions included;
all but positions share one dtype. Preprocess reads them directly, so
compression costs no per-frame float32 copy.

`index` (int32, optional) renders only those attribute rows, in that
order: splat `i` is row `index[i]`, and entries outside the rows are
skipped. `row_ranges` (int64 offsets `[R+1]`, bool visible `[R]`) instead
names contiguous row ranges, e.g. octree leaves: the core sums the visible
ranges' lengths, scans them over the R ranges (one small sync for the
total), and thread `i` finds its row by binary search over the packed
starts. Every per-splat stage and buffer is then sized by the visible
splats with no per-frame index. `SplatRenderer` uses ranges for plain
culling and an index when candidate filters narrow rows further, so
culling never copies attributes. Preprocess is memory-bound (it reads
every attribute of every splat in front of the camera), so the copy cost
about as much as the render: 7.2M splats with culling went from 11.2 to
6.8 ms per frame. With ranges instead of an index, culling beats brute
force (cameras inside that scene: 5.4 against 5.9 ms, bit-identical); on
1M-splat models where it removes nothing on screen it costs ~0.1 ms.

## Tests

`tests/reference_render.py` is a brute-force float64 implementation of
the math above: every pixel against every splat, no tiles. The tests
require the kernel to match it to `1e-4`:

- `tests/test_raster.py`: every combination of low-pass, aux,
  fast_sort and fp16 inputs; every SH degree; background and `rgb8`;
  `index` and `row_ranges` against gathered copies, bit for bit.
- `tests/test_raster_edges.py`: centre just past the near plane, a disc
  crossing it, edge-on and degenerate discs, discs off every image edge
  and on the last row and column, opacity just above and below
  `alpha_min`, an off-centre principal point, equal depths.
- `tests/test_raster_3dgs.py`: the same for 3D Gaussians, plus the
  antialiased compensation, the Jacobian clamp, needles, flat edge-on
  Gaussians, huge off-axis ones; `tests/test_renderer_paths_3dgs.py`:
  every renderer path on a 3DGS model, bit for bit against brute force.

Run with `PYTHONPATH=src:tests python3 -m pytest tests`.

## Parity with the previous (Inria) kernel

Measured once, from a separate checkout of the previous commit, on a
7.2M-splat model trained with the original 2DGS code: 5 orbit poses,
1280×720, brute force (no culling), RTX 5070 Laptop.

| | PSNR vs old | depth rel. err p99 | old ms | new ms |
|---|---|---|---|---|
| default | 38–53 dB | ≤ 0.19 | 46–63 | 29–39 |
| default, near-crossing discs removed from both | 52–57 dB | ≤ 0.004 | 46–63 | 16–17 |
| `max_sigma=3` | 39–49 dB | ≤ 0.19 | 46–63 | 16–21 |

The first row was measured before near-crossing culling became the default;
its gap was those discs, which the old kernel never drew. The default now
matches the second row.

Known remaining difference: around the projected centre of strongly tilted
splats, the old kernel's low-pass gives somewhat different alpha (up to
~0.2 on single pixels). Fitting simple variants of the blob term (scale, a
half-pixel offset) did not reproduce it. This kernel follows the formula
above, which the brute-force reference checks.
