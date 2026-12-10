# SPDX-License-Identifier: Apache-2.0
"""What a PLY's layout and header say about how to render it: the primitive
(2DGS surfels or 3DGS Gaussians) and the per-model flags a layout cannot
carry, as `comment <key> <value>` header lines that write_gaussian_model
writes and the loaders read."""
from __future__ import annotations

import numpy as np

from gsplat2d_rendering._log import warning

# A surfel PLY written by a 3DGS-layout trainer keeps a collapsed third log
# scale (~-20); the surfel rasterizer takes exactly 2 per splat.
COLLAPSED_LOG_SCALE = -15.0
LOWPASS_COMMENT = "surfel_lowpass"
ANTIALIASED_COMMENT = "antialiased"
PRIMITIVE_COMMENT = "primitive"
PRIMITIVES = ("surfel", "3dgs")


def collapsed_third(scaling: np.ndarray) -> bool:
    third = scaling[:, 2]
    return bool(np.median(third) < COLLAPSED_LOG_SCALE
                and np.all(third <= scaling[:, :2].max(axis=1)))


def scales_for(scaling: np.ndarray, primitive: str | None, source: str) -> np.ndarray:
    """[N, 2] for surfels, [N, 3] for 3DGS. Without an explicit primitive:
    2 scales are surfels; 3 are 3DGS unless the third is collapsed (a
    surfel trainer keeping 3DGS's layout)."""
    cols = scaling.shape[1]
    if cols not in (2, 3):
        raise ValueError(f"{source}: expected 2 or 3 scale_ properties, got {cols}")
    if primitive is None:
        primitive = "surfel" if cols == 2 or (len(scaling) and collapsed_third(scaling)) else "3dgs"
    if primitive not in PRIMITIVES:
        raise ValueError(f"primitive must be one of {PRIMITIVES}, got {primitive!r}")
    if primitive == "3dgs":
        if cols != 3:
            raise ValueError(f"{source} has 2 scales per splat: a surfel model, not 3DGS")
        return scaling
    if cols == 3 and len(scaling) and not collapsed_third(scaling):
        warning(__name__, f"{source}: rendering a model with 3 non-collapsed scales as surfels "
                          "(primitive='surfel'); the third scale is dropped")
    return np.ascontiguousarray(scaling[:, :2])


def comment_value(comments, key: str, allowed) -> str | None:
    """`comment <key> <value>` header lines (written by write_gaussian_model,
    or added by a trainer)."""
    for c in comments:
        parts = c.split()
        if len(parts) == 2 and parts[0] == key and parts[1] in allowed:
            return parts[1]
    return None


def lowpass_from_comments(comments, default: bool) -> bool:
    value = comment_value(comments, LOWPASS_COMMENT, ("0", "1"))
    return default if value is None else value == "1"
