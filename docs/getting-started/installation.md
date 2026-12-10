# Installation

## Requirements

- An NVIDIA GPU and a CUDA toolkit whose `nvcc` matches the CUDA version
  your PyTorch was built with
- PyTorch with CUDA
- Python 3.10 or newer

## Install from source

```bash
git clone https://github.com/mlisi1/gsplat2d-rendering
cd gsplat2d-rendering
CUDA_HOME=/usr/local/cuda-12.8 TORCH_CUDA_ARCH_LIST="8.6;12.0" \
    pip install --no-build-isolation -e .
```

This compiles the library's CUDA rasterizer (`gsplat2d_rendering._raster`)
against the PyTorch already installed:

- **`CUDA_HOME`** points at the toolkit matching PyTorch's CUDA version
  (`python -c "import torch; print(torch.version.cuda)"`).
- **`--no-build-isolation`** lets the build see that PyTorch, instead of
  a fresh one in an isolated environment.
- **`TORCH_CUDA_ARCH_LIST`** lists your GPUs' compute capabilities, for
  example 8.6 (Ampere), 8.7 (Jetson Orin), 8.9 (Ada), 12.0 (Blackwell).

!!! tip "Moved the checkout?"
    An editable install records the checkout's absolute path. If
    `import gsplat2d_rendering` fails after moving or renaming the
    directory, run the install command again.

## Check the install

```bash
python -c "import gsplat2d_rendering as gs2d; print(gs2d.__version__)"
python examples/render_ply.py /path/to/point_cloud.ply out.png
```

## C++ only

The rasterizer core also builds on its own with CMake, without Python or
torch, for C++ users such as Gazebo plugins. See [C++ use](../guide/cpp.md).
