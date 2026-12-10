// SPDX-License-Identifier: Apache-2.0
//
// Tile coverage shared by the preprocess (count) and binning (emit)
// kernels. Both MUST go through for_each_tile: if they disagreed, the scan
// offsets would not match the pairs written and emit would overrun.
#pragma once

#include "math.cuh"

namespace surfel_raster {

// Analytic bounds are padded so float rounding, here and in the per-pixel
// test, can never put a contributing pixel outside the tiles it was binned
// to. The relative term covers the float footprint math below: the half
// width of a thin ellipse is a square root of a small difference, so its
// error scales with sqrt(eps) times the ellipse's larger axis.
__device__ __forceinline__ float footprint_pad(float extent) { return 0.01f + 1e-3f * extent; }

__device__ __forceinline__ int4 tile_rect(const int4& box) {
  return make_int4(box.x / kTile, box.y / kTile, box.z / kTile, box.w / kTile);
}

template <typename F>
__device__ __forceinline__ void for_each_tile(const int4& rect, F f) {
  for (int ty = rect.y; ty <= rect.w; ++ty)
    for (int tx = rect.x; tx <= rect.z; ++tx) f(tx, ty);
}

__device__ __forceinline__ long long count_tiles(const int4& rect) {
  return (long long)(rect.z - rect.x + 1) * (rect.w - rect.y + 1);
}

// lengths[r] = rows in range r if it is visible, else 0.
cudaError_t launch_visible_lengths(const SurfelInputs& in, long long* lengths, cudaStream_t stream);

// compact_starts: null, or the exclusive scan of the visible range lengths
// ([num_ranges+1]); splat i is then the i-th row of the visible ranges.
cudaError_t launch_preprocess(const SurfelInputs& in, const long long* compact_starts,
                              const SurfelCamera& cam, const SurfelOptions& opt, int tiles_x,
                              int tiles_y, const SplatRecords& out, cudaStream_t stream);

// Pair keys: (tile << depth_bits) | depth code, K = uint64_t (float bits)
// or uint32_t (log code, fast_sort); see binning.cu.
template <typename K>
cudaError_t launch_emit(const SplatRecords& rec, const long long* ends, int n, int tiles_x,
                        int width, int depth_bits, K* keys, uint32_t* vals, cudaStream_t stream);

template <typename K>
cudaError_t launch_ranges(const K* keys, long long num_pairs, int depth_bits, uint2* ranges,
                          cudaStream_t stream);

cudaError_t launch_raster(const SplatRecords& rec, const uint32_t* vals, const uint2* ranges,
                          const SurfelCamera& cam, const SurfelOptions& opt,
                          const SurfelOutputs& out, int tiles_x, int tiles_y, bool gs3d,
                          cudaStream_t stream);

}  // namespace surfel_raster
