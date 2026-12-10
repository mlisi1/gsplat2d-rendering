---
hide:
  - navigation
---

<div class="hero" markdown>

# gsplat2d-rendering

<p class="tagline">Render trained <strong>2D Gaussian Splatting</strong> (surfel) and
<strong>3D Gaussian Splatting</strong> (3DGS) models from any camera pose, fast,
on a single GPU.</p>

[Get started](getting-started/installation.md){ .md-button .md-button--primary }
[User guide](guide/models.md){ .md-button }
[GitHub](https://github.com/mlisi1/gsplat2d-rendering){ .md-button }

</div>

Load a PLY, build a camera, get RGB and depth back, as numpy arrays or
GPU tensors. The library is the "pose in, image out" core shared by
viewers, robot sensor simulators and offline tools. It has no opinion on
where your poses come from, what UI you have, or what you do with the
image.

<div class="grid cards" markdown>

-   :material-rocket-launch:{ .lg .middle } **Getting started**

    ---

    Install the package, build its CUDA rasterizer, render a first frame.

    [:octicons-arrow-right-24: Installation](getting-started/installation.md)

-   :material-book-open-variant:{ .lg .middle } **User guide**

    ---

    Models and PLY layouts, cameras, rendering options, large scenes,
    chunk streaming.

    [:octicons-arrow-right-24: Loading models](guide/models.md)

-   :material-api:{ .lg .middle } **API reference**

    ---

    Every public class and function, with its arguments and defaults.

    [:octicons-arrow-right-24: Reference](reference/api.md)

-   :material-chip:{ .lg .middle } **Internals**

    ---

    The rasterizer's math and provenance, the architecture, measurements.

    [:octicons-arrow-right-24: Rasterizer](rasterizer.md)

</div>

## Features

- **Its own CUDA rasterizer**, render-only, Apache-2.0, written from the
  papers. Surfels use the 2DGS ray-splat intersection; 3D Gaussians use
  EWA splatting. It also builds as a standalone C++/CMake package with no
  Python or torch.
- **Both model families**, from the same PLY loader: original 2DGS,
  surfel trainers that keep 3DGS's layout, and standard 3DGS models
  (Inria, gsplat, nerfstudio exports).
- **Octree frustum culling** that is bit-identical to brute force and
  never copies splat data.
- **Chunk streaming** for scenes too large for host RAM or VRAM.
- **In-memory compression**: fp16 storage (half the VRAM at ~48 dB),
  spherical-harmonics truncation, opacity pruning.
- **Supersampling**, depth, alpha, normals, median depth, point and disk
  display modes, per-stage profiling.

## At a glance

```python
import numpy as np
import gsplat2d_rendering as gs2d

model = gs2d.load_gaussian_model("scene.ply", device="cuda")
renderer = gs2d.Renderer(model)

intrinsics = gs2d.Intrinsics.from_fov(1280, 720, fov_x=np.radians(60))
camera = gs2d.Camera.look_at(eye=[0, -5, 2], target=[0, 0, 0], intrinsics=intrinsics)

result = renderer.render(camera)   # result.rgb: (720, 1280, 3) uint8, result.depth: (720, 1280) float32
```

On an RTX 5070 Laptop GPU (8 GB), 1M-splat scenes render in 2.5–5 ms per frame at
about a megapixel ([benchmarks](reference/benchmarks.md)).

## License

Apache-2.0 (`LICENSE`, `NOTICE`). The rasterizer is the project's own,
written from the 2D/3D Gaussian Splatting papers ([provenance](rasterizer.md#provenance));
there is no non-commercial dependency. The spherical-harmonics constants
are BSD-2-Clause (PlenOctree), noted in `NOTICE`.
