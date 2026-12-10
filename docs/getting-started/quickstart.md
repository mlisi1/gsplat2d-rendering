# Quickstart

## Render one frame

```python
import numpy as np
import gsplat2d_rendering as gs2d
from PIL import Image

model = gs2d.load_gaussian_model("scene.ply", device="cuda")
renderer = gs2d.Renderer(model)

intrinsics = gs2d.Intrinsics.from_fov(1280, 720, fov_x=np.radians(60))
camera = gs2d.Camera.look_at(eye=[0, -5, 2], target=[0, 0, 0], intrinsics=intrinsics)

result = renderer.render(camera)
Image.fromarray(result.rgb).save("frame.png")
```

`result` is a [`RenderResult`](../reference/api.md#renderresult):
`rgb` is `(H, W, 3)` uint8, `depth` is `(H, W)` float32 in the model's
units, and `num_rendered` counts the splats drawn.

`load_gaussian_model` works out whether the file holds surfels or 3D
Gaussians; see [Loading models](../guide/models.md).

## Add culling for big scenes

An octree lets the renderer skip splats outside the view. It is optional,
and pays on large scenes (millions of splats):

```python
import torch

xyz = model.xyz.float().cpu().numpy()
octree = gs2d.load_or_build_octree("scene.ply", xyz, build_index=True)  # cached next to the PLY
model.reorder_(torch.from_numpy(octree.flat_indices).to("cuda"))       # required, see below
renderer = gs2d.Renderer(model, octree=octree, culling_enabled=True)
```

!!! warning "Reorder the model"
    Culling assumes each octree leaf's splats sit next to each other in
    the model. Without `model.reorder_(...)` it silently renders the
    wrong splats.

Culled frames are bit-identical to brute force. More in
[Large scenes](../guide/large-scenes.md).

## A runnable script

`examples/render_ply.py` loads a PLY, optionally builds the octree,
renders one frame from an orbit camera and saves it:

```bash
python examples/render_ply.py /path/to/point_cloud.ply out.png --build-index
```

## Next

- [Cameras](../guide/cameras.md): building a `Camera` from the pose you have
- [Rendering](../guide/rendering.md): depth, alpha, normals, display modes, quality options
