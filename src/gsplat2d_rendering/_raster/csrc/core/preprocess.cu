// SPDX-License-Identifier: Apache-2.0
//
// Per-splat stage: transform, cull, colour, and the screen footprint that
// binning uses. One thread per splat. Footprint math (cutoff radius, dual
// conic, centred ellipse form) is derived in docs/rasterizer.md.
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

#include "preprocess.cuh"

namespace cg = cooperative_groups;

namespace surfel_raster {
namespace {

// Analytic bounds are padded so float rounding, here and in the per-pixel
// test, can never put a contributing pixel outside the tiles it was binned
// to. The relative term covers the float footprint math below: the half
// width of a thin ellipse is a square root of a small difference, so its
// error scales with sqrt(eps) times the ellipse's larger axis.
__device__ __forceinline__ float footprint_pad(float extent) { return 0.01f + 1e-3f * extent; }

// Below this gap/z ratio the disc nearly reaches the camera plane, Q below
// loses most of its digits in float, and the footprint is redone in double.
constexpr float kFloatGap = 0.05f;

struct Ellipse {  // pixel units; {c + X : X^T M^-1 X <= 1}
  float xc, yc, m12, m22, hx, hy, det, pad;
  bool valid;
};

// Image of the cutoff disc {p + u h1 + v h2 : u^2 + v^2 <= r2}, h = s t
// in camera space. Its dual conic is D = H diag(r2, r2, -1) H^T with
// H = [h1 | h2 | p]; expanding the centred form of D by hand cancels the
// p p^T terms exactly, leaving cross products that float handles well:
//   Q = pz^2 - r2 (h1z^2 + h2z^2) > 0 (disc in front)
//   centre = (p_xy pz - r2 (h1_xy h1z + h2_xy h2z)) / Q
//   M_ab = r2 (g1a g1b + g2a g2b - r2 g0a g0b) / Q^2, with
//   gka = hka pz - hkz pa, g0a = h1a h2z - h1z h2a.
// Pixels are an axis scaling plus the principal point, so M scales by fx, fy.
template <typename R>
__device__ __forceinline__ Ellipse image_ellipse(Vec3 p, Vec3 h1, Vec3 h2, float r2f,
                                                 const SurfelCamera& cam) {
  R r2 = r2f, px = p.x, py = p.y, pz = p.z;
  R ax = h1.x, ay = h1.y, az = h1.z, bx = h2.x, by = h2.y, bz = h2.z;
  R ez2 = az * az + bz * bz;
  R r = sqrt(r2), ez = sqrt(ez2);
  R Q = (pz - r * ez) * (pz + r * ez);
  R iq = R(1) / Q;
  R xc = (px * pz - r2 * (ax * az + bx * bz)) * iq;
  R yc = (py * pz - r2 * (ay * az + by * bz)) * iq;
  R g1x = ax * pz - az * px, g2x = bx * pz - bz * px, g0x = ax * bz - az * bx;
  R g1y = ay * pz - az * py, g2y = by * pz - bz * py, g0y = ay * bz - az * by;
  R s = r2 * iq * iq;
  R fx = cam.fx, fy = cam.fy;
  R m11 = s * (g1x * g1x + g2x * g2x - r2 * g0x * g0x) * fx * fx;
  R m12 = s * (g1x * g1y + g2x * g2y - r2 * g0x * g0y) * fx * fy;
  R m22 = s * (g1y * g1y + g2y * g2y - r2 * g0y * g0y) * fy * fy;
  Ellipse e{};
  e.xc = (float)(fx * xc + R(cam.cx));
  e.yc = (float)(fy * yc + R(cam.cy));
  e.m12 = (float)m12;
  e.m22 = (float)m22;
  R hx = sqrt(m11 > R(0) ? m11 : R(0)), hy = sqrt(m22 > R(0) ? m22 : R(0));
  R det = m11 * m22 - m12 * m12;
  e.hx = (float)hx;
  e.hy = (float)hy;
  e.det = (float)(det > R(0) ? det : R(0));
  e.valid = isfinite(e.xc) && isfinite(e.yc) && isfinite(e.hx) && isfinite(e.hy);
  e.pad = footprint_pad(fmaxf(e.hx, e.hy));
  return e;
}

// The last range starting at or before row src (offsets ascending, from 0),
// so empty ranges are passed over. Neighbouring threads search for
// neighbouring rows, so the loads stay in cache.
__device__ __forceinline__ int range_of(const long long* offsets, int num_ranges, long long src) {
  int lo = 0, hi = num_ranges;
  while (hi - lo > 1) {
    int mid = (lo + hi) >> 1;
    if (offsets[mid] <= src) lo = mid;
    else hi = mid;
  }
  return lo;
}

template <typename T>
__global__ void preprocess_kernel(SurfelInputs in, const long long* compact_starts, SurfelCamera cam,
                                  SurfelOptions opt, int tiles_x, int tiles_y, SplatRecords out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= in.n) return;
  out.count[i] = 0;
  long long src = i;
  if (in.index) {
    src = in.index[i];
    if (src < 0 || src >= in.rows) return;
  }
  if (compact_starts) {  // i-th row of the visible ranges, packed back to back
    int r = range_of(compact_starts, in.num_ranges, i);
    src = in.range_offsets[r] + (i - compact_starts[r]);
  }

  const float* W = cam.w2c;
  Vec3 mu = v3(ld_dyn(in.means, in.means_dtype, 3 * src), ld_dyn(in.means, in.means_dtype, 3 * src + 1),
               ld_dyn(in.means, in.means_dtype, 3 * src + 2));
  Vec3 p = v3(W[0] * mu.x + W[1] * mu.y + W[2] * mu.z + W[3],
              W[4] * mu.x + W[5] * mu.y + W[6] * mu.z + W[7],
              W[8] * mu.x + W[9] * mu.y + W[10] * mu.z + W[11]);
  if (!(p.z > cam.near_z)) return;

  const T* op = static_cast<const T*>(in.opacity_logits);
  float o = 1.f / (1.f + expf(-ld(op, src)));
  if (!(o >= opt.alpha_min)) return;

  const T* q = static_cast<const T*>(in.quats);
  float qw = ld(q, 4 * src), qx = ld(q, 4 * src + 1), qy = ld(q, 4 * src + 2), qz = ld(q, 4 * src + 3);
  // A zero or non-finite quaternion has no orientation (e.g. a NaN row a
  // loader zero-filled). Left in, its NaNs would fail every footprint test
  // and bin it to the whole image while drawing nothing.
  float qn2 = qw * qw + qx * qx + qy * qy + qz * qz;
  if (!(qn2 > 1e-30f) || !isfinite(qn2) || !isfinite(p.x) || !isfinite(p.y)) return;
  Vec3 r0, r1;
  quat_columns(qw, qx, qy, qz, r0, r1);
  Vec3 tu = v3(W[0] * r0.x + W[1] * r0.y + W[2] * r0.z, W[4] * r0.x + W[5] * r0.y + W[6] * r0.z,
               W[8] * r0.x + W[9] * r0.y + W[10] * r0.z);
  Vec3 tv = v3(W[0] * r1.x + W[1] * r1.y + W[2] * r1.z, W[4] * r1.x + W[5] * r1.y + W[6] * r1.z,
               W[8] * r1.x + W[9] * r1.y + W[10] * r1.z);
  Vec3 n = cross(tu, tv);
  const T* ls = static_cast<const T*>(in.log_scales);
  float su = expf(ld(ls, 2 * src)), sv = expf(ld(ls, 2 * src + 1));
  if (!(su > 0.f) || !(sv > 0.f) || !isfinite(su) || !isfinite(sv)) return;

  float c = dot(p, n);
  if (c > 0.f) {  // make the normal face the camera
    n = scale(n, -1.f);
    c = -c;
  }
  Vec3 au = scale(tu, 1.f / su), av = scale(tv, 1.f / sv);

  // Footprint. The fragment weight o*exp(-rho/2) drops below alpha_min
  // exactly outside rho = r2.
  float r2 = 2.f * logf(o / opt.alpha_min);
  if (opt.max_sigma > 0.f) r2 = fminf(r2, opt.max_sigma * opt.max_sigma);
  float r = sqrtf(r2);
  float cx_px = cam.fx * p.x / p.z + cam.cx, cy_px = cam.fy * p.y / p.z + cam.cy;

  int W_px = cam.width, H_px = cam.height;
  float x_lo = 0.f, x_hi = W_px - 1, y_lo = 0.f, y_hi = H_px - 1;  // pixel-index bounds
  bool have_conic = false;
  Vec3 h1 = scale(tu, su), h2 = scale(tv, sv);
  float ez = sqrtf(h1.z * h1.z + h2.z * h2.z);
  float gap = p.z - r * ez;  // camera z of the cutoff disc's nearest point
  bool in_front = gap > cam.near_z;
  if (!in_front && !opt.near_crossing) return;
  Ellipse e{};
  if (in_front) {
    e = gap > kFloatGap * p.z ? image_ellipse<float>(p, h1, h2, r2, cam)
                              : image_ellipse<double>(p, h1, h2, r2, cam);
    if (e.valid) {
      x_lo = e.xc - e.hx - 0.5f - e.pad;
      x_hi = e.xc + e.hx - 0.5f + e.pad;
      y_lo = e.yc - e.hy - 0.5f - e.pad;
      y_hi = e.yc + e.hy - 0.5f + e.pad;
      have_conic = true;
    }
  }
  if (opt.lowpass) {
    // Screen-space blob 2*|d|^2 <= r2, i.e. a circle of radius r/sqrt(2).
    float rl = r * 0.70710678f + footprint_pad(r);
    if (have_conic) {
      x_lo = fminf(x_lo, cx_px - rl - 0.5f);
      x_hi = fmaxf(x_hi, cx_px + rl - 0.5f);
      y_lo = fminf(y_lo, cy_px - rl - 0.5f);
      y_hi = fmaxf(y_hi, cy_px + rl - 0.5f);
    }
    have_conic = false;  // the union is not one conic
  }
  // Clamp in float before converting: a huge footprint must not overflow int.
  int ix0 = (int)fmaxf(ceilf(x_lo), 0.f), ix1 = (int)fminf(floorf(x_hi), (float)(W_px - 1));
  int iy0 = (int)fmaxf(ceilf(y_lo), 0.f), iy1 = (int)fminf(floorf(y_hi), (float)(H_px - 1));
  if (ix0 > ix1 || iy0 > iy1) return;
  int4 box = make_int4(ix0, iy0, ix1, iy1), rect = tile_rect(box);

  // Colour, only for splats that land on screen: the SH coefficients are
  // most of the bytes this kernel reads.
  const T* dc = static_cast<const T*>(in.features_dc);
  Vec3 rgb;
  if (in.sh_degree < 0) {
    rgb = v3(ld(dc, 3 * src), ld(dc, 3 * src + 1), ld(dc, 3 * src + 2));
  } else {
    Vec3 dir = v3(mu.x - cam.campos[0], mu.y - cam.campos[1], mu.z - cam.campos[2]);
    dir = scale(dir, rsqrtf(fmaxf(dot(dir, dir), 1e-30f)));
    const T* rest = static_cast<const T*>(in.features_rest);
    long long rbase = 3ll * in.rest_stride * src;
    rgb = eval_sh(in.sh_degree, dir, [&](int k) {
      if (k == 0) return v3(ld(dc, 3 * src), ld(dc, 3 * src + 1), ld(dc, 3 * src + 2));
      long long b = rbase + 3ll * (k - 1);
      return v3(ld(rest, b), ld(rest, b + 1), ld(rest, b + 2));
    });
    rgb = v3(fmaxf(rgb.x + 0.5f, 0.f), fmaxf(rgb.y + 0.5f, 0.f), fmaxf(rgb.z + 0.5f, 0.f));
  }

  out.rec[4 * i + 0] = make_float4(au.x, au.y, au.z, dot(p, au));
  out.rec[4 * i + 1] = make_float4(av.x, av.y, av.z, dot(p, av));
  out.rec[4 * i + 2] = make_float4(n.x, n.y, n.z, c);
  out.rec[4 * i + 3] = make_float4(rgb.x, rgb.y, rgb.z, logf(o));
  if (opt.lowpass) out.blob[i] = make_float4(cx_px, cy_px, p.z, 0.f);
  uint32_t zbits = __float_as_uint(p.z);
  out.zkey[i] = zbits;
  if (opt.fast_sort) {
    // The frame's on-screen depth range, for the log-depth sort key: one
    // atomic per warp.
    auto lanes = cg::coalesced_threads();
    uint32_t zlo = cg::reduce(lanes, zbits, cg::less<uint32_t>());
    uint32_t zhi = cg::reduce(lanes, zbits, cg::greater<uint32_t>());
    if (lanes.thread_rank() == 0) {
      atomicMin(&out.zrange[0], zlo);
      atomicMax(&out.zrange[1], zhi);
    }
  }
  out.box[i] = box;

  ExactConic ec;
  ec.valid = false;
  if (opt.exact_tiles && have_conic) {
    ec.valid = true;
    ec.xc = e.xc; ec.yc = e.yc; ec.m12 = e.m12; ec.m22 = e.m22;
    ec.hx = e.hx;
    ec.det = e.det;
    ec.pad = e.pad;
    store_conic(out.conic, i, ec);
  } else if (out.conic) {
    store_conic(out.conic, i, ec);
  }
  out.count[i] = count_tiles(rect, ec, cam.width);
}

}  // namespace

__global__ void visible_lengths_kernel(const long long* offsets, const uint8_t* visible, int num_ranges,
                                       long long* lengths) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r < num_ranges) lengths[r] = visible[r] ? offsets[r + 1] - offsets[r] : 0;
}

cudaError_t launch_visible_lengths(const SurfelInputs& in, long long* lengths, cudaStream_t stream) {
  visible_lengths_kernel<<<(in.num_ranges + 255) / 256, 256, 0, stream>>>(
      in.range_offsets, in.range_visible, in.num_ranges, lengths);
  return cudaGetLastError();
}

cudaError_t launch_preprocess(const SurfelInputs& in, const long long* compact_starts,
                              const SurfelCamera& cam, const SurfelOptions& opt, int tiles_x,
                              int tiles_y, const SplatRecords& out, cudaStream_t stream) {
  if (in.n == 0) return cudaSuccess;
  int blocks = (in.n + 255) / 256;
  if (in.attr_dtype == DType::F16)
    preprocess_kernel<__half><<<blocks, 256, 0, stream>>>(in, compact_starts, cam, opt, tiles_x, tiles_y, out);
  else
    preprocess_kernel<float><<<blocks, 256, 0, stream>>>(in, compact_starts, cam, opt, tiles_x, tiles_y, out);
  return cudaGetLastError();
}

}  // namespace surfel_raster
