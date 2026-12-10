// SPDX-License-Identifier: Apache-2.0
//
// Front-to-back compositing, one 16x16 block per tile, one thread per
// pixel. Splat records are staged through shared memory in batches of 256.
// Each warp covers an 8x4 patch of the tile and composites only the splats
// whose pixel box touches its patch, listed in order by a ballot: most
// splats are much smaller than a tile, so a warp skips most of a batch.
#include "preprocess.cuh"

namespace surfel_raster {
namespace {

template <bool AUX, bool LOWPASS, bool GS3D>
__global__ void __launch_bounds__(kBlock)
    raster_kernel(SplatRecords rec, const uint32_t* vals, const uint2* ranges, SurfelCamera cam,
                  SurfelOptions opt, SurfelOutputs out, int tiles_x) {
  __shared__ float4 s_rec[4 * kBlock];
  __shared__ float4 s_blob[LOWPASS && !GS3D ? kBlock : 1];
  __shared__ uint8_t s_warps[kBlock];  // bit w: the splat's box touches warp w's patch
  __shared__ uint8_t s_list[kBlock / 32][kBlock];  // per warp: the batch slots it composites
  static_assert(kBlock <= 256, "s_list holds batch slots as uint8_t");

  int tid = threadIdx.y * kTile + threadIdx.x;
  int warp = tid >> 5, lane = tid & 31;
  int ox = blockIdx.x * kTile, oy = blockIdx.y * kTile;
  int px = ox + (warp & 1) * 8 + (lane & 7), py = oy + (warp >> 1) * 4 + (lane >> 3);
  bool inside = px < cam.width && py < cam.height;
  float fx_px = px + 0.5f, fy_px = py + 0.5f;
  Vec3 d = v3((fx_px - cam.cx) / cam.fx, (fy_px - cam.cy) / cam.fy, 1.f);

  uint2 range = ranges[blockIdx.y * tiles_x + blockIdx.x];
  int todo = (int)(range.y - range.x);

  float T = 1.f, cr = 0.f, cg = 0.f, cb = 0.f, dz = 0.f;
  float nx = 0.f, ny = 0.f, nz = 0.f, zmed = 0.f;
  bool done = !inside;
  const float rho_max = opt.max_sigma > 0.f ? opt.max_sigma * opt.max_sigma : INFINITY;
  const float log_alpha_min = logf(opt.alpha_min);
  const float blob_k = 2.f / (opt.lowpass_scale * opt.lowpass_scale);

  for (int base = 0; base < todo; base += kBlock) {
    if (__syncthreads_count(done) == kBlock) break;
    int k = base + tid;
    if (k < todo) {
      uint32_t s = vals[range.x + k];
      if (GS3D) {  // no plane record
        s_rec[4 * tid] = rec.rec[4 * s];
        s_rec[4 * tid + 1] = rec.rec[4 * s + 1];
        s_rec[4 * tid + 3] = rec.rec[4 * s + 3];
      } else {
        for (int r = 0; r < 4; ++r) s_rec[4 * tid + r] = rec.rec[4 * s + r];
        if (LOWPASS) s_blob[tid] = rec.blob[s];
      }
      int4 b = rec.box[s];
      unsigned bits = 0;
      for (int w = 0; w < kBlock / 32; ++w) {
        int x0 = ox + (w & 1) * 8, y0 = oy + (w >> 1) * 4;
        if (b.x <= x0 + 7 && b.z >= x0 && b.y <= y0 + 3 && b.w >= y0) bits |= 1u << w;
      }
      s_warps[tid] = (uint8_t)bits;
    }
    __syncthreads();
    int batch = min(kBlock, todo - base);
    int listed = 0;
    if (!__all_sync(~0u, done)) {
      for (int c = 0; c < batch; c += 32) {
        int j = c + lane;
        bool hit = j < batch && ((s_warps[j] >> warp) & 1);
        unsigned m = __ballot_sync(~0u, hit);
        if (hit) s_list[warp][listed + __popc(m & ((1u << lane) - 1))] = (uint8_t)j;
        listed += __popc(m);
      }
      __syncwarp();
    }
    for (int q = 0; q < listed && !done; ++q) {
      int j = s_list[warp][q];
      float4 qu = s_rec[4 * j], qv = s_rec[4 * j + 1], qn = s_rec[4 * j + 2], qc = s_rec[4 * j + 3];
      float rho = INFINITY, tau = 0.f;
      if (GS3D) {  // qu = (centre_px, p.z, -), qv = conic (a, b, c, -)
        float ex = fx_px - qu.x, ey = fy_px - qu.y;
        rho = qv.x * ex * ex + 2.f * qv.y * ex * ey + qv.z * ey * ey;
        tau = qu.z;
      } else if (float den = d.x * qn.x + d.y * qn.y + d.z * qn.z; fabsf(den) >= 1e-12f) {
        tau = qn.w / den;
        if (tau > cam.near_z) {
          float u = tau * (d.x * qu.x + d.y * qu.y + d.z * qu.z) - qu.w;
          float v = tau * (d.x * qv.x + d.y * qv.y + d.z * qv.z) - qv.w;
          rho = u * u + v * v;
        }
      }
      if (LOWPASS && !GS3D) {
        float4 b = s_blob[j];
        float ex = fx_px - b.x, ey = fy_px - b.y;
        float rho_px = blob_k * (ex * ex + ey * ey);
        if (rho_px < rho) {
          rho = rho_px;
          tau = b.z;
        }
      }
      if (!(rho <= rho_max)) continue;
      // qc.w is log(opacity): most pixels a splat is binned to are outside
      // its alpha_min contour, and this rejects them before the exp.
      float log_alpha = qc.w - 0.5f * rho;
      if (!(log_alpha >= log_alpha_min)) continue;
      float alpha = fminf(opt.alpha_max, __expf(log_alpha));
      float t_next = T * (1.f - alpha);
      if (t_next < opt.t_min) {
        done = true;
        continue;
      }
      float w = alpha * T;
      cr += w * qc.x;
      cg += w * qc.y;
      cb += w * qc.z;
      dz += w * tau;
      if (AUX) {
        if (!GS3D) {
          nx += w * qn.x;
          ny += w * qn.y;
          nz += w * qn.z;
        }
        if (T > 0.5f) zmed = tau;
      }
      T = t_next;
    }
  }

  if (!inside) return;
  int hw = cam.height * cam.width, pix = py * cam.width + px;
  float a = 1.f - T;
  float r = cr + T * opt.background[0], g = cg + T * opt.background[1],
        b = cb + T * opt.background[2];
  out.rgb[pix] = r;
  out.rgb[hw + pix] = g;
  out.rgb[2 * hw + pix] = b;
  out.alpha[pix] = a;
  out.depth[pix] = a > 0.f ? dz / a : 0.f;
  if (AUX) {
    out.normal[pix] = nx;
    out.normal[hw + pix] = ny;
    out.normal[2 * hw + pix] = nz;
    out.median_depth[pix] = zmed;
  }
  if (out.rgb8) {
    // Truncation, matching torch's .mul(255).byte() the Python path used.
    uint8_t* o8 = out.rgb8 + 3 * pix;
    o8[0] = (uint8_t)(fminf(fmaxf(r, 0.f), 1.f) * 255.f);
    o8[1] = (uint8_t)(fminf(fmaxf(g, 0.f), 1.f) * 255.f);
    o8[2] = (uint8_t)(fminf(fmaxf(b, 0.f), 1.f) * 255.f);
  }
}

template <bool AUX, bool LOWPASS, bool GS3D>
void launch(const SplatRecords& rec, const uint32_t* vals, const uint2* ranges,
            const SurfelCamera& cam, const SurfelOptions& opt, const SurfelOutputs& out,
            int tiles_x, int tiles_y, cudaStream_t stream) {
  raster_kernel<AUX, LOWPASS, GS3D><<<dim3(tiles_x, tiles_y), dim3(kTile, kTile), 0, stream>>>(
      rec, vals, ranges, cam, opt, out, tiles_x);
}

}  // namespace

cudaError_t launch_raster(const SplatRecords& rec, const uint32_t* vals, const uint2* ranges,
                          const SurfelCamera& cam, const SurfelOptions& opt,
                          const SurfelOutputs& out, int tiles_x, int tiles_y, bool gs3d,
                          cudaStream_t stream) {
  // 3D Gaussians apply their dilation in preprocess: no LOWPASS variant.
  if (gs3d) {
    if (opt.aux) launch<true, false, true>(rec, vals, ranges, cam, opt, out, tiles_x, tiles_y, stream);
    else launch<false, false, true>(rec, vals, ranges, cam, opt, out, tiles_x, tiles_y, stream);
  } else if (opt.aux) {
    if (opt.lowpass) launch<true, true, false>(rec, vals, ranges, cam, opt, out, tiles_x, tiles_y, stream);
    else launch<true, false, false>(rec, vals, ranges, cam, opt, out, tiles_x, tiles_y, stream);
  } else {
    if (opt.lowpass) launch<false, true, false>(rec, vals, ranges, cam, opt, out, tiles_x, tiles_y, stream);
    else launch<false, false, false>(rec, vals, ranges, cam, opt, out, tiles_x, tiles_y, stream);
  }
  return cudaGetLastError();
}

}  // namespace surfel_raster
