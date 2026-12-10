// SPDX-License-Identifier: Apache-2.0
//
// Render-only 2D Gaussian surfel rasterizer. No torch dependency: callers
// pass device pointers, a CUDA stream and a scratch allocator, so the same
// core serves the Python binding and C++ users (e.g. Gazebo plugins).
// The math is documented in docs/rasterizer.md.
#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

namespace surfel_raster {

enum class DType : int { F32 = 0, F16 = 1 };

// Surfel: 2D Gaussian discs (2DGS), 2 log scales per row, ray-disc
// intersection. Gaussian3D: 3D Gaussians (3DGS), 3 log scales per row,
// EWA splatting (projected covariance).
enum class Primitive : int { Surfel = 0, Gaussian3D = 1 };

// Attributes are [rows, ...] arrays. Without `index` the n = rows splats are
// rendered in order; with it, splat i is row index[i] (a culled subset of
// a larger model, read in place instead of gathered into a copy first).
// `range_offsets`/`range_visible` describe contiguous row ranges (e.g.
// octree leaves) and skip rows in hidden ranges: culling by range with no
// per-frame index at all.
struct SurfelInputs {
  int n = 0;                             // splats to render
  const int32_t* index = nullptr;        // [n] device rows, or null for rows 0..n-1
  long long rows = 0;                    // attribute rows (required with index); index
                                         // entries outside are skipped
  int num_ranges = 0;
  const long long* range_offsets = nullptr;  // [num_ranges+1], ascending, from 0
  const uint8_t* range_visible = nullptr;    // [num_ranges]; null: no range culling
  const void* means = nullptr;           // [rows,3] world
  DType means_dtype = DType::F32;        // float16 positions are read as stored
  const void* quats = nullptr;           // [rows,4] (w,x,y,z), unnormalized
  Primitive primitive = Primitive::Surfel;
  const void* log_scales = nullptr;      // [rows,2] surfels, [rows,3] 3D Gaussians
  const void* opacity_logits = nullptr;  // [rows]
  const void* features_dc = nullptr;     // [rows,3]: SH DC, or final RGB when sh_degree < 0
  const void* features_rest = nullptr;   // [rows,rest_stride,3]; may be null when sh_degree <= 0
  int rest_stride = 0;                   // SH coefficients stored per splat beyond DC
  DType attr_dtype = DType::F32;         // dtype of every attribute except means
  int sh_degree = 0;                     // 0..3, or -1 for precomputed RGB
};

struct SurfelCamera {
  float w2c[12];         // row-major 3x4, x_cam = R x_world + t; OpenCV axes
  float fx, fy, cx, cy;  // pixels; pixel (i,j) centre is (i+0.5, j+0.5)
  int width, height;
  float near_z;          // camera-space z cut
  float campos[3];       // world camera centre, for SH view directions
};

struct SurfelOptions {
  // Surfels: the 2DGS screen-space low-pass blob. 3D Gaussians: the 0.3 px^2
  // dilation of every footprint covariance (standard 3DGS models need it).
  bool lowpass = false;
  // The low-pass blob's radius (3DGS: the dilation's standard deviation) in
  // pixels times this. It has its trained size in the pixels the model was
  // trained at, so a frame rendered at k times that resolution
  // (supersampling) passes k.
  float lowpass_scale = 1.f;
  // 3D Gaussians only: scale opacity by sqrt(det S / det(S + dilation)), as
  // models trained in "antialiased" (Mip-Splatting style) mode expect.
  bool antialiased = false;
  // 3D Gaussians only: > 0 evaluates the projection's Jacobian with x/z,
  // y/z clamped to this times the image's extent from the principal axis.
  // Unclamped, the affine approximation blows large off-axis Gaussians up
  // across the image: 11-12 dB against a trainer's own renders of its
  // models, against 51 dB at 1.3 (best worst view of 1.2/1.3/1.4).
  float jacobian_clamp = 1.3f;
  bool aux = false;          // normal + median depth outputs
  // Draw the in-front part of discs whose cutoff footprint crosses the near
  // plane. Off (the default) culls them: they need a whole-image footprint,
  // which is slow, and the previous renderer never drew them either.
  bool near_crossing = false;
  // Sort pairs on a 32-bit key with a log-depth code (~1e-5 relative depth
  // at 720p) instead of a 40-bit one with float depth bits: about half the
  // sort time, but splats closer in depth than that may swap order (a
  // handful of pixels per frame; see docs/rasterizer.md).
  bool fast_sort = false;
  float alpha_min = 1.f / 255.f;
  float alpha_max = 0.99f;
  float t_min = 1e-4f;
  // > 0: also cut each splat off at this many standard deviations
  // (rho <= max_sigma^2), on top of the alpha_min contour.
  float max_sigma = 0.f;
  float background[3] = {0.f, 0.f, 0.f};
};

struct SurfelOutputs {        // caller-allocated device buffers
  float* rgb = nullptr;           // [3,H,W] planar, background composited
  float* depth = nullptr;         // [H,W] expected z, 0 where alpha == 0
  float* alpha = nullptr;         // [H,W]
  float* normal = nullptr;        // [3,H,W] camera space (0 for 3DGS); required iff aux
  float* median_depth = nullptr;  // [H,W]; required iff aux
  uint8_t* rgb8 = nullptr;        // optional [H,W,3] interleaved
};

// Returns device memory valid until surfel_render returns, or nullptr on
// failure. The caller frees it afterwards (or recycles it, see ScratchArena).
using ScratchAlloc = void* (*)(void* ctx, size_t bytes);

enum Error : long long {
  kErrInvalidArgument = -1,
  kErrCuda = -2,
  kErrOutOfMemory = -3,
  kErrTooManyPairs = -4,
};

// Returns the number of splat-tile pairs rendered (>= 0), or an Error.
// Synchronizes the stream once, to size the pair buffers.
long long surfel_render(const SurfelInputs& in, const SurfelCamera& cam,
                        const SurfelOptions& opt, const SurfelOutputs& out,
                        ScratchAlloc alloc, void* alloc_ctx, cudaStream_t stream);

const char* surfel_error_string(long long code);

}  // namespace surfel_raster
