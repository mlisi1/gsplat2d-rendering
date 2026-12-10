// SPDX-License-Identifier: Apache-2.0
//
// The 3D Gaussian (3DGS) footprint, used by preprocess with GS3D. Math and
// sources (EWA splatting, 3DGS, Mip-Splatting) in docs/rasterizer.md
// "3D Gaussians".
#pragma once

#include "preprocess.cuh"

namespace surfel_raster {

// 3DGS's screen-space dilation, added to every footprint covariance
// (pixels^2; described in the Mip-Splatting paper, sec. 4).
constexpr float kDilationPx2 = 0.3f;

__device__ __forceinline__ Vec3 rotate(const float* W, Vec3 v) {
  return v3(W[0] * v.x + W[1] * v.y + W[2] * v.z, W[4] * v.x + W[5] * v.y + W[6] * v.z,
            W[8] * v.x + W[9] * v.y + W[10] * v.z);
}

// 3D Gaussians (EWA splatting; docs/rasterizer.md "3D Gaussians"): the
// camera-space covariance M M^T, M = W R diag(s), through the Jacobian of
// the perspective map at the centre, plus the dilation. Fills the pixel
// bounds and the records r0 = (centre_px, p.z, 0), r1 = (conic a, b, c, 0);
// lowers o by the antialiased compensation. False: culled.
template <typename T>
__device__ __forceinline__ bool gaussian_footprint(const T* ls, long long src, float qw, float qx,
                                                   float qy, float qz, Vec3 p,
                                                   const SurfelCamera& cam, const SurfelOptions& opt,
                                                   float cx_px, float cy_px, float& o, float& x_lo,
                                                   float& x_hi, float& y_lo, float& y_hi,
                                                   float4& r0, float4& r1) {
  float s0 = expf(ld(ls, 3 * src)), s1 = expf(ld(ls, 3 * src + 1)), s2 = expf(ld(ls, 3 * src + 2));
  if (!(s0 > 0.f) || !(s1 > 0.f) || !(s2 > 0.f) || !isfinite(s0) || !isfinite(s1) || !isfinite(s2))
    return false;
  Vec3 c0, c1, c2;
  quat_columns(qw, qx, qy, qz, c0, c1);
  c2 = cross(c0, c1);
  const float* W = cam.w2c;
  Vec3 m0 = scale(rotate(W, c0), s0), m1 = scale(rotate(W, c1), s1), m2 = scale(rotate(W, c2), s2);
  float iz = 1.f / p.z;
  float tx = p.x * iz, ty = p.y * iz;
  if (opt.jacobian_clamp > 0.f) {
    float k = opt.jacobian_clamp;
    tx = fminf(fmaxf(tx, -k * cam.cx / cam.fx), k * (cam.width - cam.cx) / cam.fx);
    ty = fminf(fmaxf(ty, -k * cam.cy / cam.fy), k * (cam.height - cam.cy) / cam.fy);
  }
  // T = J M, row by row: J's rows are (f/z)(e_x - tx e_z), (f/z)(e_y - ty e_z).
  float jx = cam.fx * iz, jy = cam.fy * iz;
  float t00 = jx * (m0.x - tx * m0.z), t01 = jx * (m1.x - tx * m1.z), t02 = jx * (m2.x - tx * m2.z);
  float t10 = jy * (m0.y - ty * m0.z), t11 = jy * (m1.y - ty * m1.z), t12 = jy * (m2.y - ty * m2.z);
  float a = t00 * t00 + t01 * t01 + t02 * t02;
  float b = t00 * t10 + t01 * t11 + t02 * t12;
  float c = t10 * t10 + t11 * t11 + t12 * t12;
  // det(T T^T) as a sum of squared 2x2 minors (Cauchy-Binet): never
  // negative, and accurate for needle-thin footprints where a c - b^2
  // cancels.
  float u0 = t00 * t11 - t01 * t10, u1 = t00 * t12 - t02 * t10, u2 = t01 * t12 - t02 * t11;
  float det = u0 * u0 + u1 * u1 + u2 * u2;
  if (opt.lowpass) {
    float d = kDilationPx2 * opt.lowpass_scale * opt.lowpass_scale;
    float det_d = det + d * (a + c) + d * d;
    if (opt.antialiased) o *= sqrtf(det / det_d);
    a += d;
    c += d;
    det = det_d;
  }
  if (!(det > 0.f) || !isfinite(det) || !(o >= opt.alpha_min)) return false;
  float r2 = 2.f * logf(o / opt.alpha_min);
  if (opt.max_sigma > 0.f) r2 = fminf(r2, opt.max_sigma * opt.max_sigma);
  // The ellipse rho <= r2 has axis-aligned half extents sqrt(r2 Sigma_xx),
  // sqrt(r2 Sigma_yy).
  float hx = sqrtf(r2 * a), hy = sqrtf(r2 * c);
  if (!isfinite(hx) || !isfinite(hy) || !isfinite(cx_px) || !isfinite(cy_px)) return false;
  float pad = footprint_pad(fmaxf(hx, hy));
  x_lo = cx_px - hx - 0.5f - pad;
  x_hi = cx_px + hx - 0.5f + pad;
  y_lo = cy_px - hy - 0.5f - pad;
  y_hi = cy_px + hy - 0.5f + pad;
  float idet = 1.f / det;
  r0 = make_float4(cx_px, cy_px, p.z, 0.f);
  r1 = make_float4(c * idet, -b * idet, a * idet, 0.f);
  return true;
}

}  // namespace surfel_raster
