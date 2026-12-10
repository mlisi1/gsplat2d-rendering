# Cameras

`Camera` is deliberately decoupled from any project's pose convention.
Build one from whatever you have:

| Constructor | Use it when you have |
|---|---|
| `Camera.from_c2w(r_c2w, t_c2w, intrinsics)` | a rotation matrix and the camera position in world coordinates |
| `Camera.from_c2w_matrix(c2w, intrinsics)` | one 4×4 camera-to-world matrix (the usual NeRF/3DGS pose-file layout) |
| `Camera.from_w2c(r_w2c, t_w2c, intrinsics)` | a world-to-camera transform (e.g. straight from COLMAP) |
| `Camera.look_at(eye, target, intrinsics, up=(0, 0, 1))` | an orbit or free-fly viewer camera |

Each takes `znear` (default 0.01) and `zfar` (default 100); splats in
front of `znear` are not drawn. `zfar` is not a clip plane: anything
visible beyond it still renders.

## Axis convention

Poses must already be in the optical frame: **x right, y down, z
forward**, the convention every Gaussian Splatting trainer stores. If
yours differ (a ROS `base_link`, a Z-up robot frame), convert in your
own code before building a `Camera`.

!!! note "Quaternion order"
    The camera helpers in `math_utils.rotations` take quaternions
    `(x, y, z, w)`, the usual robotics and graphics order. Splat
    rotations in a model are `(w, x, y, z)`, the training order.

## Intrinsics

```python
K = gs2d.Intrinsics(width=1280, height=720, fx=900.0, fy=900.0, cx=640.0, cy=360.0)
K = gs2d.Intrinsics.from_fov(1280, 720, fov_x=np.radians(60))   # fov_y = fov_x * height / width
```

`from_fov`'s default `fov_y` scales the angle linearly, so `fx` and `fy`
differ slightly; pass `fov_y`, or build `Intrinsics` directly, when they
must be equal. `cx`, `cy` default to the image centre. Pixel `(i, j)` is centred at
`(i + 0.5, j + 0.5)`. An off-centre principal point is honoured by
both the rasterizer and the culling.
