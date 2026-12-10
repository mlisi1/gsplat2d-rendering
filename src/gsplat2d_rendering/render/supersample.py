# SPDX-License-Identifier: Apache-2.0
"""Opt-in k x k supersampling: render at k times the resolution, then
reduce each k x k block to one pixel on the GPU before quantisation.

The kernel point-samples each pixel at its centre, so detail finer than a
pixel (blinds, grating, low-pass blobs) aliases and shimmers as the camera
moves; averaging k^2 samples integrates over the pixel instead. 2x costs
about 2-2.5x the frame time.

A low-pass model's blob has its trained size in native pixels, so the
fine frame is rendered with `lowpass_scale=k`. At the fine pixels' own
size, each sub-pixel splat covered 1/k^2 of its trained area after the
reduction: 7 dB further from the trainer's own renders on two models.

Pixel centres sit at i + 0.5 (camera.py), so scaling the image size, focal
lengths and principal point by k makes native pixel i exactly sub-pixels
k*i .. k*i+k-1. The projection matrix depends only on their ratios, so it
stays the same and culling sees the same frustum.

Colour and alpha average (the pixel-area integral). Depth does not: a mean
across a depth edge invents a surface between foreground and background
("flying pixels" in a point cloud). It takes the nearest sub-sample that
hit anything (depth > 0, the kernel's 0 means no hit), and normal/median
depth come from that same sub-sample so the extras stay consistent.
"""
from __future__ import annotations

import dataclasses

import torch
import torch.nn.functional as F

from gsplat2d_rendering.camera import Camera


def supersample_camera(camera: Camera, k: int) -> Camera:
    """The same camera with a k-times finer pixel grid."""
    return dataclasses.replace(
        camera, width=camera.width * k, height=camera.height * k,
        fx=camera.fx * k, fy=camera.fy * k, cx=camera.cx * k, cy=camera.cy * k)


def downsample_mean(t: torch.Tensor, k: int) -> torch.Tensor:
    """Box mean of [C, H*k, W*k] or [H*k, W*k] -> native size."""
    if t.dim() == 2:
        return F.avg_pool2d(t[None, None], k)[0, 0]
    return F.avg_pool2d(t[None], k)[0]


def nearest_hit(depth: torch.Tensor, k: int, with_index: bool = False):
    """Per native pixel, the smallest positive sub-sample depth (0 if none
    hit). With `with_index`, also each one's flat index into the fine
    image, for `take_sample`. One max-pool over negated depth, misses at
    -inf: a min with an argmin, without materialising the k*k blocks."""
    neg = torch.where(depth > 0, -depth, float("-inf"))[None, None]
    if with_index:
        best, idx = F.max_pool2d(neg, k, return_indices=True)
        idx = idx[0, 0]
    else:
        best, idx = F.max_pool2d(neg, k), None
    nearest = (-best[0, 0]).nan_to_num(posinf=0.0)
    return (nearest, idx) if with_index else nearest


def take_sample(t: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Picks the fine-image pixel `idx` (flat, from `nearest_hit`) for each
    native pixel of [C, H*k, W*k] or [H*k, W*k]."""
    if t.dim() == 2:
        return t.reshape(-1)[idx]
    return t.flatten(1)[:, idx]


def to_rgb8(rgb: torch.Tensor) -> torch.Tensor:
    """[3, H, W] float -> [H, W, 3] uint8, truncating like the kernel's own
    rgb8 output so supersample=1 and k>1 quantise the same way."""
    return (rgb.clamp(0.0, 1.0) * 255.0).to(torch.uint8).permute(1, 2, 0).contiguous()
