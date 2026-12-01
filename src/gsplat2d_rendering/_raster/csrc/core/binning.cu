// SPDX-License-Identifier: Apache-2.0
//
// Splat-tile pair emission and per-tile ranges over the sorted pairs. The
// key is (tile_id << depth_bits) | depth_code, so one radix sort orders
// pairs by tile, then front to back within a tile; equal codes keep splat
// index order (the sort is stable). Two key forms:
//  - 64-bit (default): depth_code = float bits of p.z (positive, 31 bits).
//  - 32-bit (fast_sort): depth_code maps log(p.z) over this frame's
//    on-screen depth range onto the bits left after the tile id: ~1e-5
//    relative depth at 720p (raw float bits in that width would give
//    ~5e-4, their exponent spanning depths no frame uses). Half the bytes
//    and one radix pass fewer.
#include "preprocess.cuh"

namespace surfel_raster {
namespace {

template <typename K>
__global__ void emit_kernel(SplatRecords rec, const long long* ends, int n, int tiles_x, int width,
                            int depth_bits, K* keys, uint32_t* vals) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  long long cnt = rec.count[i];
  if (cnt == 0) return;
  long long k = ends[i] - cnt;
  K code = rec.zkey[i];
  if (sizeof(K) == 4) {
    float lo = logf(__uint_as_float(rec.zrange[0])), hi = logf(__uint_as_float(rec.zrange[1]));
    float levels = (float)((1u << depth_bits) - 1);
    float t = hi > lo ? (logf(__uint_as_float(rec.zkey[i])) - lo) / (hi - lo) : 0.f;
    code = (K)fminf(fmaxf(t * levels, 0.f), levels);
  }
  ExactConic e = load_conic(rec.conic, i);
  for_each_tile(tile_rect(rec.box[i]), e, width, [&](int tx, int ty) {
    keys[k] = ((K)(ty * tiles_x + tx) << depth_bits) | code;
    vals[k] = (uint32_t)i;
    ++k;
  });
}

template <typename K>
__global__ void ranges_kernel(const K* keys, long long num_pairs, int depth_bits, uint2* ranges) {
  long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= num_pairs) return;
  uint32_t tile = (uint32_t)(keys[k] >> depth_bits);
  if (k == 0 || (keys[k - 1] >> depth_bits) != tile) ranges[tile].x = (uint32_t)k;
  if (k == num_pairs - 1 || (keys[k + 1] >> depth_bits) != tile) ranges[tile].y = (uint32_t)(k + 1);
}

}  // namespace

template <typename K>
cudaError_t launch_emit(const SplatRecords& rec, const long long* ends, int n, int tiles_x,
                        int width, int depth_bits, K* keys, uint32_t* vals, cudaStream_t stream) {
  if (n == 0) return cudaSuccess;
  emit_kernel<K><<<(n + 255) / 256, 256, 0, stream>>>(rec, ends, n, tiles_x, width, depth_bits,
                                                      keys, vals);
  return cudaGetLastError();
}

template <typename K>
cudaError_t launch_ranges(const K* keys, long long num_pairs, int depth_bits, uint2* ranges,
                          cudaStream_t stream) {
  if (num_pairs == 0) return cudaSuccess;
  unsigned blocks = (unsigned)((num_pairs + 255) / 256);
  ranges_kernel<K><<<blocks, 256, 0, stream>>>(keys, num_pairs, depth_bits, ranges);
  return cudaGetLastError();
}

template cudaError_t launch_emit<uint32_t>(const SplatRecords&, const long long*, int, int, int,
                                           int, uint32_t*, uint32_t*, cudaStream_t);
template cudaError_t launch_emit<uint64_t>(const SplatRecords&, const long long*, int, int, int,
                                           int, uint64_t*, uint32_t*, cudaStream_t);
template cudaError_t launch_ranges<uint32_t>(const uint32_t*, long long, int, uint2*, cudaStream_t);
template cudaError_t launch_ranges<uint64_t>(const uint64_t*, long long, int, uint2*, cudaStream_t);

}  // namespace surfel_raster
