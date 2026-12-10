# C++ use

The rasterizer core is plain CUDA C++ with no Python or torch
dependency, and builds as an installable CMake package: for C++ hosts
such as Gazebo plugins. It renders only: no backward pass, no gradients.

## Build and install

```bash
cmake -S src/gsplat2d_rendering/_raster/csrc/core -B build \
      -DCMAKE_CUDA_ARCHITECTURES="86;87;120" [-DBUILD_SHARED_LIBS=ON]
cmake --build build && cmake --install build --prefix <prefix>
```

A consumer calls `find_package(surfel_raster)` and links
`surfel_raster::surfel_raster` (configure it with
`-DCMAKE_PREFIX_PATH=<prefix>`).

## Render a frame

Everything is in `surfel_raster.h`. Inputs and outputs are device
pointers you own; scratch memory comes from an allocator callback, or
from the bundled `ScratchArena`, which grows and reuses one buffer.

```cpp
#include <surfel_raster.h>
#include <scratch_arena.h>
namespace sr = surfel_raster;

sr::SurfelInputs in;
in.n = num_splats;
in.means = d_means;                  // [n,3] float, world
in.quats = d_quats;                  // [n,4] (w,x,y,z)
in.log_scales = d_log_scales;        // [n,2] surfels, or [n,3] with:
in.primitive = sr::Primitive::Surfel;  // sr::Primitive::Gaussian3D
in.opacity_logits = d_opacity;       // [n]
in.features_dc = d_dc;               // [n,3]
in.features_rest = d_rest;           // [n,rest_stride,3]
in.rest_stride = 15;
in.sh_degree = 3;

sr::SurfelCamera cam{};              // w2c row-major 3x4, OpenCV axes
/* fill cam.w2c, fx, fy, cx, cy, width, height, near_z, campos */

sr::SurfelOptions opt;               // lowpass, antialiased, fast_sort, background, ...
opt.lowpass = true;

sr::SurfelOutputs out;               // caller-allocated device buffers
out.rgb = d_rgb;                     // [3,H,W]
out.depth = d_depth;                 // [H,W]
out.alpha = d_alpha;                 // [H,W]

sr::ScratchArena arena;
long long pairs = sr::surfel_render(in, cam, opt, out, sr::ScratchArena::alloc, &arena, stream);
if (pairs < 0) std::fprintf(stderr, "%s\n", sr::surfel_error_string(pairs));
```

Attributes may also be fp16 (`attr_dtype`, `means_dtype`), and a frame
can render a subset of rows through `index` or `range_offsets`, as the
Python side's culling does. `tests/cpp/` is a complete consumer that
renders one disc and exits non-zero on failure.

The options and their math are documented in
[Rasterizer internals](../rasterizer.md).
