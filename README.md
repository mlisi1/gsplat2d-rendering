# gsplat2d-rendering

Render trained **2D Gaussian Splatting** (surfel) and **3D Gaussian
Splatting** (3DGS) models from any camera pose, fast, on a single GPU:
load a PLY, build a camera, get RGB and depth back.

**Documentation: https://mlisi1.github.io/gsplat2d-rendering/**

- Its own render-only CUDA rasterizer, Apache-2.0, written from the
  papers; also a standalone C++/CMake package
- Original 2DGS models, surfel trainers using 3DGS's layout, and standard
  3DGS models (Inria, gsplat, nerfstudio exports), from one loader
- Octree frustum culling, bit-identical to brute force
- Chunk streaming for scenes larger than RAM or VRAM
- fp16 storage, SH truncation, opacity pruning, supersampling, depth,
  alpha, normals, profiling

## Install

```bash
CUDA_HOME=/usr/local/cuda-12.8 TORCH_CUDA_ARCH_LIST="8.6;12.0" \
    pip install --no-build-isolation -e .
```

`CUDA_HOME` must match your PyTorch's CUDA version, and
`TORCH_CUDA_ARCH_LIST` your GPUs' compute capabilities. See
[Installation](https://mlisi1.github.io/gsplat2d-rendering/getting-started/installation/).

## Quickstart

```python
import numpy as np
import gsplat2d_rendering as gs2d

model = gs2d.load_gaussian_model("scene.ply", device="cuda")
renderer = gs2d.Renderer(model)

intrinsics = gs2d.Intrinsics.from_fov(1280, 720, fov_x=np.radians(60))
camera = gs2d.Camera.look_at(eye=[0, -5, 2], target=[0, 0, 0], intrinsics=intrinsics)

result = renderer.render(camera)
# result.rgb: (H, W, 3) uint8 -- result.depth: (H, W) float32
```

`examples/render_ply.py` is a runnable end-to-end script. The
[user guide](https://mlisi1.github.io/gsplat2d-rendering/guide/models/)
covers model formats, cameras, rendering options, culling and streaming.

## License

Apache-2.0 (`LICENSE`, `NOTICE`). The rasterizer is this project's own,
written from the 2D/3D Gaussian Splatting papers
([provenance](https://mlisi1.github.io/gsplat2d-rendering/rasterizer/#provenance));
there is no non-commercial dependency. The spherical-harmonics constants
are BSD-2-Clause (PlenOctree), noted in `NOTICE`.
