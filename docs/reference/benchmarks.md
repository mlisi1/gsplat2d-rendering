# Benchmarks

Measured on an RTX 5070 Laptop GPU (8 GB), 2026-12. Two real captures,
1M splats each, trained by one trainer as both surfels and 3DGS, scored
on the trainer's held-out eval views: an indoor scene (1559×1039, 37
views) and an outdoor one (~1250×830, 24 views). "vs trainer" compares against the
trainer's own renders of those views, "vs photo" against the photos.
Run your own with [`tools/bench.py`](../development.md#benchmarks).

## 3D Gaussians

| | indoor | outdoor |
|---|---|---|
| vs trainer, mean / worst view | 51.14 / 51.12 dB | 51.13 / 51.12 dB |
| vs photo | 29.69 dB | 26.94 dB |
| brute force | 3.73 ms | 2.47 ms |
| culled (bit-identical to brute) | 3.80 ms | 2.55 ms |
| fp16 culled | 3.84 ms, 49.5 dB | 2.40 ms, 42.0 dB |
| 2× supersampling | 11.24 ms | 6.18 ms |

51 dB with the worst view equal to the mean is 8-bit rounding: the
renders match.

### Against gsplat

gsplat 1.5.3 (Apache-2.0) through its public `rasterization()`, same
views, float images:

| | indoor | outdoor |
|---|---|---|
| RGB, classic: mean / worst view | 83.1 / 74.9 dB | 77.1 / 74.3 dB |
| RGB, antialiased: mean / worst view | 84.9 / 74.9 dB | 82.3 / 78.2 dB |
| pixels off by more than 2/255 | 0.002% | 0.009% |
| depth, median relative difference | 1.4e-7 | 1.7e-7 |
| time, RGB and depth (gsplat / ours) | 7.0 / 3.6 ms | 4.4–5.0 / 2.2–2.4 ms |

gsplat is also a differentiable training rasterizer and this library is
render-only, so the times compare different jobs.

## Surfels: supersampling

Mean PSNR, vs trainer / vs photo:

| | native | 2× | 3× |
|---|---|---|---|
| indoor | 49.0 / 28.9 dB | 48.3 / 28.9 | 48.1 / 28.9 |
| outdoor | 38.3 / 25.4 dB | 37.9 / 25.4 | 37.8 / 25.4 |

Supersampled frames stay as close to the photos while aliasing less; the
trainer's renders are point-sampled at native resolution, so they are
not the anti-aliased target. 2× costs 2.1–2.6× the frame time, 3× 4–5×.

## Options, in short

| Option | Speed | Quality |
|---|---|---|
| octree culling | ~10% faster at 7M splats; +0.1 ms at 1M | bit-identical |
| fp16 (`compression_level=1`) | slightly faster, half the VRAM | ~48 dB |
| SH degree 1 / 0 | no faster; 44 / 26 bytes per splat | ~22 dB |
| `fast_sort` | about half the sort time | a few hundred pixels may differ |
| `max_sigma=2` | 8–22% faster | 29–38 dB |

More measurements, with the rasterizer's design decisions, are in
[Rasterizer internals](../rasterizer.md).
