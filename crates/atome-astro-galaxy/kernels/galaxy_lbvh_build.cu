// SPDX-License-Identifier: MIT
// Self-contained header-free CUDA C++20 kernels: galaxy_lbvh_build.cu.
//   - galaxy_lbvh_morton_codes:  63-bit Morton codes (21 bits/axis).
//   - galaxy_lbvh_karras_ranges: exact Karras (2012) radix tree splits.
//   - galaxy_lbvh_aabb_leaf:     leaf AABB + COM + mass initialization.
//   - galaxy_lbvh_aabb_merge:    level-synchronous bottom-up AABB merge.
// Zero #include, zero atomicAdd, zero atan2, zero powf, zero __ldg on mutable
// read_write arrays; exact 0-ULP match with Rust CPU under --fmad=false
// --ftz=false --prec-div=true --prec-sqrt=true.


// - types section                                                         - //

#ifndef ATOME_ASTRO_CUDA_TYPES_DEFINED
#define ATOME_ASTRO_CUDA_TYPES_DEFINED
namespace atome_astro {

using int8_t   = signed char;
using uint8_t  = unsigned char;
using int16_t  = short;
using uint16_t = unsigned short;
using int32_t  = int;
using uint32_t = unsigned int;
using int64_t  = long long;
using uint64_t = unsigned long long;
using f32      = float;
using f64      = double;

static_assert(sizeof(uint8_t) == 1U && sizeof(uint32_t) == 4U);
static_assert(sizeof(uint64_t) == 8U && sizeof(f64) == 8U);

}  // namespace atome_astro
#endif


// - host shims section                                                    - //

#ifndef __CUDACC__
#ifndef ATOME_ASTRO_CUDA_SHIMS_DEFINED
#define ATOME_ASTRO_CUDA_SHIMS_DEFINED
#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__ static
#define __launch_bounds__(...)
namespace atome_astro_shim {

struct Dim3 {
    unsigned x;
    unsigned y;
    unsigned z;
};

}  // namespace atome_astro_shim
inline thread_local atome_astro_shim::Dim3 threadIdx{0U, 0U, 0U};
inline thread_local atome_astro_shim::Dim3 blockIdx{0U, 0U, 0U};
inline atome_astro_shim::Dim3              blockDim{1U, 1U, 1U};
inline atome_astro_shim::Dim3              gridDim{1U, 1U, 1U};
inline void                                __syncthreads() {}
#endif
#endif


// - math helpers section                                                  - //

#ifndef ATOME_ASTRO_CUDA_MATH_DEFINED
#define ATOME_ASTRO_CUDA_MATH_DEFINED
namespace atome_astro {

template <class T>
[[nodiscard]] __device__ __forceinline__ T ro_load(const T* ptr)
{
#ifdef __CUDACC__
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

[[nodiscard]] __device__ __forceinline__ f64 astro_sqrt(const f64 x)
{
#ifdef __CUDACC__
    return sqrt(x);
#else
    return __builtin_sqrt(x);
#endif
}

}  // namespace atome_astro
#endif


// - morton and karras helper section                                      - //

#ifndef ATOME_ASTRO_CUDA_LBVH_BUILD_MORTON_DEFINED
#define ATOME_ASTRO_CUDA_LBVH_BUILD_MORTON_DEFINED
namespace atome_astro {

/// Expands a 21-bit integer to 63 bits with 2 zero-bit gaps between bits.
[[nodiscard]] __device__ __forceinline__ uint64_t lbvh_expand21(
    const uint32_t v)
{
    uint64_t r = static_cast<uint64_t>(v) & 0x1FFFFFULL;
    r = (r | (r << 32)) & 0x001F00000000FFFFULL;
    r = (r | (r << 16)) & 0x001F0000FF0000FFULL;
    r = (r | (r << 8))  & 0x100F00F00F00F00FULL;
    r = (r | (r << 4))  & 0x10C30C30C30C30C3ULL;
    r = (r | (r << 2))  & 0x1249249249249249ULL;
    return r;
}

/// Computes the 63-bit Morton code for quantized 3D coordinates.
[[nodiscard]] __device__ __forceinline__ uint64_t lbvh_morton_code_3d(
    const uint32_t ix, const uint32_t iy, const uint32_t iz)
{
    return (lbvh_expand21(ix) << 2) | (lbvh_expand21(iy) << 1)
           | lbvh_expand21(iz);
}

/// Quantizes a world coordinate into [0, 2^21 - 1] via clamping.
[[nodiscard]] __device__ __forceinline__ uint32_t lbvh_quantize(
    const f64 val, const f64 min, const f64 scale)
{
    if (!(val == val) || scale <= 0.0) {
        return 0U;
    }
    const f64 scaled = (val - min) * scale;
    if (scaled <= 0.0) {
        return 0U;
    }
    const f64 max_f = 2097151.0;  // 2^21 - 1
    if (scaled >= max_f) {
        return 2097151U;
    }
    return static_cast<uint32_t>(scaled);
}

/// Count leading zero bits of a 64-bit value (returns 64 for 0).
[[nodiscard]] __device__ __forceinline__ int32_t lbvh_clz64(const uint64_t x)
{
    if (x == 0ULL) {
        return 64;
    }
#ifdef __CUDACC__
    return __clzll(static_cast<long long>(x));
#else
    return __builtin_clzll(x);
#endif
}

/// Count leading zero bits of a 32-bit value (returns 32 for 0).
[[nodiscard]] __device__ __forceinline__ int32_t lbvh_clz32(const uint32_t x)
{
    if (x == 0U) {
        return 32;
    }
#ifdef __CUDACC__
    return __clz(static_cast<int>(x));
#else
    return __builtin_clz(x);
#endif
}

/// Longest common prefix length with preloaded c_i and index tie-break.
[[nodiscard]] __device__ __forceinline__ int32_t lbvh_delta_ci(
    const uint64_t* codes,
    const uint32_t  n,
    const uint64_t  c_i,
    const int32_t   i,
    const int32_t   j)
{
    if (j < 0 || static_cast<uint32_t>(j) >= n) {
        return -1;
    }
    const uint64_t c_j = ro_load(codes + j);
    if (c_i != c_j) {
        return lbvh_clz64(c_i ^ c_j);
    }
    const uint32_t idx_xor =
        static_cast<uint32_t>(i) ^ static_cast<uint32_t>(j);
    return 64 + lbvh_clz32(idx_xor);
}

/// Longest common prefix length between sorted keys i and j with index tie.
[[nodiscard]] __device__ __forceinline__ int32_t lbvh_delta(
    const uint64_t* codes,
    const uint32_t  n,
    const int32_t   i,
    const int32_t   j)
{
    if (j < 0 || static_cast<uint32_t>(j) >= n) {
        return -1;
    }
    return lbvh_delta_ci(codes, n, ro_load(codes + i), i, j);
}

}  // namespace atome_astro
#endif


// - kernels section                                                       - //

/*@
  context_everywhere n > 0 && blockDim.x == 256;
  requires \pointer(pos_x, n, read) && \pointer(pos_y, n, read)
        && \pointer(pos_z, n, read) && \pointer(codes, n, write);
  ensures each thread i < n computes the 63-bit Morton code for particle i
          with disjoint writes and zero races;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void galaxy_lbvh_morton_codes(
    const atome_astro::f64* __restrict__ pos_x,
    const atome_astro::f64* __restrict__ pos_y,
    const atome_astro::f64* __restrict__ pos_z,
    atome_astro::uint64_t* __restrict__ codes,
    const atome_astro::f64      min_x,
    const atome_astro::f64      min_y,
    const atome_astro::f64      min_z,
    const atome_astro::f64      scale,
    const atome_astro::uint32_t n)
{
    const atome_astro::uint32_t i = blockIdx.x * 256U + threadIdx.x;
    if (i >= n) {
        return;
    }
    const atome_astro::f64 x = atome_astro::ro_load(pos_x + i);
    const atome_astro::f64 y = atome_astro::ro_load(pos_y + i);
    const atome_astro::f64 z = atome_astro::ro_load(pos_z + i);
    const atome_astro::uint32_t ix =
        atome_astro::lbvh_quantize(x, min_x, scale);
    const atome_astro::uint32_t iy =
        atome_astro::lbvh_quantize(y, min_y, scale);
    const atome_astro::uint32_t iz =
        atome_astro::lbvh_quantize(z, min_z, scale);
    codes[i] = atome_astro::lbvh_morton_code_3d(ix, iy, iz);
}

/*@
  context_everywhere n > 1 && blockDim.x == 256;
  requires \pointer(sorted_codes, n, read)
        && \pointer(left, n - 1, write) && \pointer(right, n - 1, write);
  ensures each internal node i < n - 1 computes exact Karras (2012) child
          indices (internal in [0, n-1), leaves in [n-1, 2*n-1)) with disjoint
          writes and zero races;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void galaxy_lbvh_karras_ranges(
    const atome_astro::uint64_t* __restrict__ sorted_codes,
    atome_astro::uint32_t* __restrict__ left,
    atome_astro::uint32_t* __restrict__ right,
    const atome_astro::uint32_t n)
{
    const atome_astro::uint32_t i = blockIdx.x * 256U + threadIdx.x;
    if (i >= n - 1U) {
        return;
    }
    using atome_astro::int32_t;
    using atome_astro::uint32_t;

    const int32_t ii = static_cast<int32_t>(i);
    const atome_astro::uint64_t c_i = atome_astro::ro_load(sorted_codes + i);
    const int32_t d_pos =
        atome_astro::lbvh_delta_ci(sorted_codes, n, c_i, ii, ii + 1);
    const int32_t d_neg =
        atome_astro::lbvh_delta_ci(sorted_codes, n, c_i, ii, ii - 1);
    const int32_t dir = (d_pos > d_neg) ? 1 : -1;
    const int32_t d_min = (dir > 0) ? d_neg : d_pos;

    int32_t l_max = 2;
    while (atome_astro::lbvh_delta_ci(
               sorted_codes, n, c_i, ii, ii + l_max * dir)
           > d_min) {
        l_max *= 2;
    }
    int32_t l = 0;
    for (int32_t t = l_max / 2; t >= 1; t /= 2) {
        const bool ext = atome_astro::lbvh_delta_ci(
                             sorted_codes, n, c_i, ii, ii + (l + t) * dir)
                         > d_min;
        l += ext ? t : 0;
    }
    const int32_t j = ii + l * dir;
    const int32_t first = (ii < j) ? ii : j;
    const int32_t last = (ii < j) ? j : ii;
    const atome_astro::uint64_t c_first =
        atome_astro::ro_load(sorted_codes + first);
    const int32_t d_node =
        atome_astro::lbvh_delta_ci(sorted_codes, n, c_first, first, last);
    int32_t s = 0;
    int32_t step = last - first;
    do {
        step = (step + 1) / 2;
        const bool ok = (first + s + step < last)
                        && (atome_astro::lbvh_delta_ci(
                                sorted_codes, n, c_first, first,
                                first + s + step)
                            > d_node);
        s += ok ? step : 0;
    } while (step > 1);
    const uint32_t split = static_cast<uint32_t>(first + s);
    const uint32_t u_first = static_cast<uint32_t>(first);
    const uint32_t u_last = static_cast<uint32_t>(last);
    left[i] = (split == u_first) ? ((n - 1U) + split) : split;
    right[i] =
        (split + 1U == u_last) ? ((n - 1U) + split + 1U) : (split + 1U);
}

/*@
  context_everywhere n > 0 && blockDim.x == 256;
  requires \pointer(pos_x, n, read) && \pointer(pos_y, n, read)
        && \pointer(pos_z, n, read) && \pointer(mass, n, read)
        && \pointer(sorted_indices, n, read)
        && \pointer(aabb_min_x, 2 * n - 1, write)
        && \pointer(aabb_min_y, 2 * n - 1, write)
        && \pointer(aabb_min_z, 2 * n - 1, write)
        && \pointer(aabb_max_x, 2 * n - 1, write)
        && \pointer(aabb_max_y, 2 * n - 1, write)
        && \pointer(aabb_max_z, 2 * n - 1, write)
        && \pointer(com_x, 2 * n - 1, write)
        && \pointer(com_y, 2 * n - 1, write)
        && \pointer(com_z, 2 * n - 1, write)
        && \pointer(node_mass, 2 * n - 1, write);
  ensures each leaf slot (n - 1) + i stores particle sorted_indices[i] with
          disjoint writes and zero races;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void galaxy_lbvh_aabb_leaf(
    const atome_astro::f64* __restrict__ pos_x,
    const atome_astro::f64* __restrict__ pos_y,
    const atome_astro::f64* __restrict__ pos_z,
    const atome_astro::f64* __restrict__ mass,
    const atome_astro::uint32_t* __restrict__ sorted_indices,
    atome_astro::f64* __restrict__ aabb_min_x,
    atome_astro::f64* __restrict__ aabb_min_y,
    atome_astro::f64* __restrict__ aabb_min_z,
    atome_astro::f64* __restrict__ aabb_max_x,
    atome_astro::f64* __restrict__ aabb_max_y,
    atome_astro::f64* __restrict__ aabb_max_z,
    atome_astro::f64* __restrict__ com_x,
    atome_astro::f64* __restrict__ com_y,
    atome_astro::f64* __restrict__ com_z,
    atome_astro::f64* __restrict__ node_mass,
    const atome_astro::uint32_t n)
{
    const atome_astro::uint32_t i = blockIdx.x * 256U + threadIdx.x;
    if (i >= n) {
        return;
    }
    const atome_astro::uint32_t p = atome_astro::ro_load(sorted_indices + i);
    const atome_astro::f64 x = atome_astro::ro_load(pos_x + p);
    const atome_astro::f64 y = atome_astro::ro_load(pos_y + p);
    const atome_astro::f64 z = atome_astro::ro_load(pos_z + p);
    const atome_astro::f64 m = atome_astro::ro_load(mass + p);
    const atome_astro::uint32_t node = (n - 1U) + i;
    aabb_min_x[node] = x;
    aabb_min_y[node] = y;
    aabb_min_z[node] = z;
    aabb_max_x[node] = x;
    aabb_max_y[node] = y;
    aabb_max_z[node] = z;
    com_x[node] = x;
    com_y[node] = y;
    com_z[node] = z;
    node_mass[node] = m;
}

/*@
  context_everywhere n > 1 && level_count > 0 && blockDim.x == 256;
  requires \pointer(left, n - 1, read) && \pointer(right, n - 1, read)
        && \pointer(level_nodes, level_count, read)
        && \pointer(aabb_min_x, 2 * n - 1, read_write)
        && \pointer(aabb_min_y, 2 * n - 1, read_write)
        && \pointer(aabb_min_z, 2 * n - 1, read_write)
        && \pointer(aabb_max_x, 2 * n - 1, read_write)
        && \pointer(aabb_max_y, 2 * n - 1, read_write)
        && \pointer(aabb_max_z, 2 * n - 1, read_write)
        && \pointer(com_x, 2 * n - 1, read_write)
        && \pointer(com_y, 2 * n - 1, read_write)
        && \pointer(com_z, 2 * n - 1, read_write)
        && \pointer(node_mass, 2 * n - 1, read_write);
  ensures each thread tid < level_count merges distinct internal node
          i = level_nodes[tid] from already-completed children with disjoint
          writes, zero mutable __ldg, and zero races;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void galaxy_lbvh_aabb_merge(
    const atome_astro::uint32_t* __restrict__ left,
    const atome_astro::uint32_t* __restrict__ right,
    atome_astro::f64* __restrict__ aabb_min_x,
    atome_astro::f64* __restrict__ aabb_min_y,
    atome_astro::f64* __restrict__ aabb_min_z,
    atome_astro::f64* __restrict__ aabb_max_x,
    atome_astro::f64* __restrict__ aabb_max_y,
    atome_astro::f64* __restrict__ aabb_max_z,
    atome_astro::f64* __restrict__ com_x,
    atome_astro::f64* __restrict__ com_y,
    atome_astro::f64* __restrict__ com_z,
    atome_astro::f64* __restrict__ node_mass,
    const atome_astro::uint32_t* __restrict__ level_nodes,
    const atome_astro::uint32_t level_count,
    const atome_astro::uint32_t n)
{
    const atome_astro::uint32_t tid = blockIdx.x * 256U + threadIdx.x;
    if (tid >= level_count) {
        return;
    }
    (void)n;
    const atome_astro::uint32_t i = atome_astro::ro_load(level_nodes + tid);
    const atome_astro::uint32_t l = atome_astro::ro_load(left + i);
    const atome_astro::uint32_t r = atome_astro::ro_load(right + i);

    const atome_astro::f64 lmin_x = aabb_min_x[l];
    const atome_astro::f64 rmin_x = aabb_min_x[r];
    const atome_astro::f64 lmax_x = aabb_max_x[l];
    const atome_astro::f64 rmax_x = aabb_max_x[r];
    const atome_astro::f64 lmin_y = aabb_min_y[l];
    const atome_astro::f64 rmin_y = aabb_min_y[r];
    const atome_astro::f64 lmax_y = aabb_max_y[l];
    const atome_astro::f64 rmax_y = aabb_max_y[r];
    const atome_astro::f64 lmin_z = aabb_min_z[l];
    const atome_astro::f64 rmin_z = aabb_min_z[r];
    const atome_astro::f64 lmax_z = aabb_max_z[l];
    const atome_astro::f64 rmax_z = aabb_max_z[r];
    const atome_astro::f64 lm = node_mass[l];
    const atome_astro::f64 rm = node_mass[r];
    const atome_astro::f64 lcx = com_x[l];
    const atome_astro::f64 rcx = com_x[r];
    const atome_astro::f64 lcy = com_y[l];
    const atome_astro::f64 rcy = com_y[r];
    const atome_astro::f64 lcz = com_z[l];
    const atome_astro::f64 rcz = com_z[r];

    aabb_min_x[i] = (lmin_x < rmin_x) ? lmin_x : rmin_x;
    aabb_min_y[i] = (lmin_y < rmin_y) ? lmin_y : rmin_y;
    aabb_min_z[i] = (lmin_z < rmin_z) ? lmin_z : rmin_z;
    aabb_max_x[i] = (lmax_x > rmax_x) ? lmax_x : rmax_x;
    aabb_max_y[i] = (lmax_y > rmax_y) ? lmax_y : rmax_y;
    aabb_max_z[i] = (lmax_z > rmax_z) ? lmax_z : rmax_z;
    const atome_astro::f64 m = lm + rm;
    node_mass[i] = m;
    const atome_astro::f64 inv_m = (m > 0.0) ? (1.0 / m) : 0.0;
    com_x[i] = (lm * lcx + rm * rcx) * inv_m;
    com_y[i] = (lm * lcy + rm * rcy) * inv_m;
    com_z[i] = (lm * lcz + rm * rcz) * inv_m;
}

// - gpu-resident bbox, 4-bit lsd radix sort, skip links, depth merge     - //

/*@
  context_everywhere n > 0 && blockDim.x == 256;
  requires \pointer(pos_x, n, read) && \pointer(pos_y, n, read)
        && \pointer(pos_z, n, read)
        && \pointer(blk_bounds, 6*gridDim.x, write);
  ensures each block writes disjoint 6-f64 min/max bounds with zero atomics;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void galaxy_lbvh_bbox_block(
    const atome_astro::f64* __restrict__ pos_x,
    const atome_astro::f64* __restrict__ pos_y,
    const atome_astro::f64* __restrict__ pos_z,
    atome_astro::f64* __restrict__ blk_bounds,
    const atome_astro::uint32_t n)
{
    using atome_astro::f64;
    using atome_astro::uint32_t;
    __shared__ f64 s_minx[256];
    __shared__ f64 s_miny[256];
    __shared__ f64 s_minz[256];
    __shared__ f64 s_maxx[256];
    __shared__ f64 s_maxy[256];
    __shared__ f64 s_maxz[256];

    const uint32_t tid = threadIdx.x;
    const uint32_t gid = blockIdx.x * 256U + tid;
    const uint32_t stride = gridDim.x * 256U;
#ifdef __CUDACC__
    f64 lx = 1.0e300, ly = 1.0e300, lz = 1.0e300;
    f64 hx = -1.0e300, hy = -1.0e300, hz = -1.0e300;
    for (uint32_t i = gid; i < n; i += stride) {
        const f64 x = atome_astro::ro_load(pos_x + i);
        const f64 y = atome_astro::ro_load(pos_y + i);
        const f64 z = atome_astro::ro_load(pos_z + i);
        if (x < lx) { lx = x; } if (x > hx) { hx = x; }
        if (y < ly) { ly = y; } if (y > hy) { hy = y; }
        if (z < lz) { lz = z; } if (z > hz) { hz = z; }
    }
    s_minx[tid] = lx; s_miny[tid] = ly; s_minz[tid] = lz;
    s_maxx[tid] = hx; s_maxy[tid] = hy; s_maxz[tid] = hz;
    __syncthreads();
    for (uint32_t s = 128U; s > 0U; s >>= 1U) {
        if (tid < s) {
            if (s_minx[tid + s] < s_minx[tid]) { s_minx[tid] = s_minx[tid+s]; }
            if (s_miny[tid + s] < s_miny[tid]) { s_miny[tid] = s_miny[tid+s]; }
            if (s_minz[tid + s] < s_minz[tid]) { s_minz[tid] = s_minz[tid+s]; }
            if (s_maxx[tid + s] > s_maxx[tid]) { s_maxx[tid] = s_maxx[tid+s]; }
            if (s_maxy[tid + s] > s_maxy[tid]) { s_maxy[tid] = s_maxy[tid+s]; }
            if (s_maxz[tid + s] > s_maxz[tid]) { s_maxz[tid] = s_maxz[tid+s]; }
        }
        __syncthreads();
    }
    if (tid == 0U) {
        const uint32_t o = blockIdx.x * 6U;
        blk_bounds[o] = s_minx[0]; blk_bounds[o + 1U] = s_miny[0];
        blk_bounds[o + 2U] = s_minz[0]; blk_bounds[o + 3U] = s_maxx[0];
        blk_bounds[o + 4U] = s_maxy[0]; blk_bounds[o + 5U] = s_maxz[0];
    }
#else
    (void)s_minx; (void)s_miny; (void)s_minz;
    (void)s_maxx; (void)s_maxy; (void)s_maxz; (void)gid;
    if (tid != 0U) { return; }
    f64 lx = 1.0e300, ly = 1.0e300, lz = 1.0e300;
    f64 hx = -1.0e300, hy = -1.0e300, hz = -1.0e300;
    for (uint32_t i = blockIdx.x * 256U; i < n; i += stride) {
        for (uint32_t k = 0U; k < 256U && i + k < n; ++k) {
            const f64 x = pos_x[i + k], y = pos_y[i + k], z = pos_z[i + k];
            if (x < lx) { lx = x; } if (x > hx) { hx = x; }
            if (y < ly) { ly = y; } if (y > hy) { hy = y; }
            if (z < lz) { lz = z; } if (z > hz) { hz = z; }
        }
    }
    const uint32_t o = blockIdx.x * 6U;
    blk_bounds[o] = lx; blk_bounds[o + 1U] = ly; blk_bounds[o + 2U] = lz;
    blk_bounds[o + 3U] = hx; blk_bounds[o + 4U] = hy; blk_bounds[o + 5U] = hz;
#endif
}

/*@
  context_everywhere n_blocks > 0 && gridDim.x == 1 && blockDim.x == 256;
  requires \pointer(blk_bounds, 6*n_blocks, read)
        && \pointer(out_bbox, 8, write);
  ensures writes [minx, miny, minz, maxx, maxy, maxz, span, scale] to out_bbox;
@*/
extern "C" __global__ __launch_bounds__(256, 1) void galaxy_lbvh_bbox_finalize(
    const atome_astro::f64* __restrict__ blk_bounds,
    atome_astro::f64* __restrict__ out_bbox,
    const atome_astro::uint32_t n_blocks)
{
    using atome_astro::f64;
    using atome_astro::uint32_t;
    __shared__ f64 s_minx[256];
    __shared__ f64 s_miny[256];
    __shared__ f64 s_minz[256];
    __shared__ f64 s_maxx[256];
    __shared__ f64 s_maxy[256];
    __shared__ f64 s_maxz[256];
    const uint32_t tid = threadIdx.x;
    if (tid >= 256U) {
        return;
    }
#ifdef __CUDACC__
    f64 lx = 1.0e300, ly = 1.0e300, lz = 1.0e300;
    f64 hx = -1.0e300, hy = -1.0e300, hz = -1.0e300;
    for (uint32_t i = tid; i < n_blocks; i += 256U) {
        const uint32_t o = i * 6U;
        const f64 x0 = atome_astro::ro_load(blk_bounds + o);
        const f64 y0 = atome_astro::ro_load(blk_bounds + o + 1U);
        const f64 z0 = atome_astro::ro_load(blk_bounds + o + 2U);
        const f64 x1 = atome_astro::ro_load(blk_bounds + o + 3U);
        const f64 y1 = atome_astro::ro_load(blk_bounds + o + 4U);
        const f64 z1 = atome_astro::ro_load(blk_bounds + o + 5U);
        if (x0 < lx) { lx = x0; } if (x1 > hx) { hx = x1; }
        if (y0 < ly) { ly = y0; } if (y1 > hy) { hy = y1; }
        if (z0 < lz) { lz = z0; } if (z1 > hz) { hz = z1; }
    }
    s_minx[tid] = lx; s_miny[tid] = ly; s_minz[tid] = lz;
    s_maxx[tid] = hx; s_maxy[tid] = hy; s_maxz[tid] = hz;
    __syncthreads();
    for (uint32_t s = 128U; s > 0U; s >>= 1U) {
        if (tid < s) {
            if (s_minx[tid + s] < s_minx[tid]) { s_minx[tid] = s_minx[tid+s]; }
            if (s_miny[tid + s] < s_miny[tid]) { s_miny[tid] = s_miny[tid+s]; }
            if (s_minz[tid + s] < s_minz[tid]) { s_minz[tid] = s_minz[tid+s]; }
            if (s_maxx[tid + s] > s_maxx[tid]) { s_maxx[tid] = s_maxx[tid+s]; }
            if (s_maxy[tid + s] > s_maxy[tid]) { s_maxy[tid] = s_maxy[tid+s]; }
            if (s_maxz[tid + s] > s_maxz[tid]) { s_maxz[tid] = s_maxz[tid+s]; }
        }
        __syncthreads();
    }
    if (tid == 0U) {
        const f64 sx = s_maxx[0] - s_minx[0];
        const f64 sy = s_maxy[0] - s_miny[0];
        const f64 sz = s_maxz[0] - s_minz[0];
        const f64 sxy = (sx > sy) ? sx : sy;
        const f64 s0 = (sxy > sz) ? sxy : sz;
        const f64 span = (s0 > 1.0e-12) ? s0 : 1.0e-12;
        out_bbox[0] = s_minx[0]; out_bbox[1] = s_miny[0];
        out_bbox[2] = s_minz[0]; out_bbox[3] = s_maxx[0];
        out_bbox[4] = s_maxy[0]; out_bbox[5] = s_maxz[0];
        out_bbox[6] = span;
        out_bbox[7] = 2097151.0 / span;
    }
#else
    (void)s_minx; (void)s_miny; (void)s_minz;
    (void)s_maxx; (void)s_maxy; (void)s_maxz;
    if (tid != 0U) { return; }
    f64 b[6] = {1.0e300, 1.0e300, 1.0e300, -1.0e300, -1.0e300, -1.0e300};
    for (uint32_t i = 0U; i < n_blocks; ++i) {
        const uint32_t o = i * 6U;
        for (uint32_t k = 0U; k < 3U; ++k) {
            if (blk_bounds[o + k] < b[k]) { b[k] = blk_bounds[o + k]; }
            if (blk_bounds[o + 3U + k] > b[3U + k]) {
                b[3U + k] = blk_bounds[o + 3U + k];
            }
        }
    }
    const f64 sx = b[3] - b[0], sy = b[4] - b[1], sz = b[5] - b[2];
    const f64 sxy = (sx > sy) ? sx : sy;
    const f64 s0 = (sxy > sz) ? sxy : sz;
    const f64 span = (s0 > 1.0e-12) ? s0 : 1.0e-12;
    for (uint32_t k = 0U; k < 6U; ++k) { out_bbox[k] = b[k]; }
    out_bbox[6] = span; out_bbox[7] = 2097151.0 / span;
#endif
}

/*@
  context_everywhere n > 0 && blockDim.x == 256;
  requires \pointer(pos_x, n, read) && \pointer(bbox, 8, read)
        && \pointer(codes, n, write) && \pointer(indices, n, write);
  ensures writes Morton code and identity index for each particle i < n;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void galaxy_lbvh_morton_init(
    const atome_astro::f64* __restrict__ pos_x,
    const atome_astro::f64* __restrict__ pos_y,
    const atome_astro::f64* __restrict__ pos_z,
    const atome_astro::f64* __restrict__ bbox,
    atome_astro::uint64_t* __restrict__ codes,
    atome_astro::uint32_t* __restrict__ indices,
    const atome_astro::uint32_t n)
{
    const atome_astro::uint32_t i = blockIdx.x * 256U + threadIdx.x;
    if (i >= n) {
        return;
    }
    const atome_astro::f64 mx = atome_astro::ro_load(bbox + 0);
    const atome_astro::f64 my = atome_astro::ro_load(bbox + 1);
    const atome_astro::f64 mz = atome_astro::ro_load(bbox + 2);
    const atome_astro::f64 sc = atome_astro::ro_load(bbox + 7);
    const atome_astro::uint32_t ix = atome_astro::lbvh_quantize(
        atome_astro::ro_load(pos_x + i), mx, sc);
    const atome_astro::uint32_t iy = atome_astro::lbvh_quantize(
        atome_astro::ro_load(pos_y + i), my, sc);
    const atome_astro::uint32_t iz = atome_astro::lbvh_quantize(
        atome_astro::ro_load(pos_z + i), mz, sc);
    codes[i] = atome_astro::lbvh_morton_code_3d(ix, iy, iz);
    indices[i] = i;
}

/*@
  context_everywhere n > 0 && n_blocks > 0 && blockDim.x == 256;
  requires \pointer(keys_in, n, read)
        && \pointer(block_counts, 16 * n_blocks, write);
  ensures each block writes 16 disjoint bucket counts with zero atomics;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void galaxy_radix_hist(
    const atome_astro::uint64_t* __restrict__ keys_in,
    atome_astro::uint32_t* __restrict__ block_counts,
    const atome_astro::uint32_t shift,
    const atome_astro::uint32_t n,
    const atome_astro::uint32_t n_blocks)
{
    using atome_astro::uint32_t;
    __shared__ uint32_t s_cnt[256];
    const uint32_t tid = threadIdx.x;
    const uint32_t gid = blockIdx.x * 256U + tid;
#ifdef __CUDACC__
    const uint32_t d = (gid < n)
        ? static_cast<uint32_t>((atome_astro::ro_load(keys_in + gid) >> shift)
                                & 0xFULL)
        : 16U;
    for (uint32_t b = 0U; b < 16U; ++b) {
        s_cnt[tid] = (d == b) ? 1U : 0U;
        __syncthreads();
        for (uint32_t s = 128U; s > 0U; s >>= 1U) {
            if (tid < s) {
                s_cnt[tid] += s_cnt[tid + s];
            }
            __syncthreads();
        }
        if (tid == 0U) {
            block_counts[b * n_blocks + blockIdx.x] = s_cnt[0];
        }
        __syncthreads();
    }
#else
    (void)s_cnt; (void)gid;
    if (tid != 0U) { return; }
    uint32_t cnt[16] = {};
    const uint32_t base = blockIdx.x * 256U;
    for (uint32_t k = 0U; k < 256U && base + k < n; ++k) {
        ++cnt[(keys_in[base + k] >> shift) & 0xFULL];
    }
    for (uint32_t b = 0U; b < 16U; ++b) {
        block_counts[b * n_blocks + blockIdx.x] = cnt[b];
    }
#endif
}

/*@
  context_everywhere len > 0 && blockDim.x == 256;
  requires \pointer(vals_in, len, read) && \pointer(vals_out, len, write)
        && \pointer(tile_sums, gridDim.x, write);
  ensures computes exclusive prefix sum per 256-item tile with zero atomics;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void galaxy_radix_scan_tile(
    const atome_astro::uint32_t* __restrict__ vals_in,
    atome_astro::uint32_t* __restrict__ vals_out,
    atome_astro::uint32_t* __restrict__ tile_sums,
    const atome_astro::uint32_t len)
{
    using atome_astro::uint32_t;
    __shared__ uint32_t s_v[256];
    const uint32_t tid = threadIdx.x;
    const uint32_t gid = blockIdx.x * 256U + tid;
#ifdef __CUDACC__
    s_v[tid] = (gid < len) ? atome_astro::ro_load(vals_in + gid) : 0U;
    __syncthreads();
    for (uint32_t s = 1U; s < 256U; s <<= 1U) {
        const uint32_t idx = (tid + 1U) * (s << 1U) - 1U;
        if (idx < 256U) { s_v[idx] += s_v[idx - s]; }
        __syncthreads();
    }
    if (tid == 0U) {
        tile_sums[blockIdx.x] = s_v[255];
        s_v[255] = 0U;
    }
    __syncthreads();
    for (uint32_t s = 128U; s > 0U; s >>= 1U) {
        const uint32_t idx = (tid + 1U) * (s << 1U) - 1U;
        if (idx < 256U) {
            const uint32_t t = s_v[idx - s];
            s_v[idx - s] = s_v[idx];
            s_v[idx] += t;
        }
        __syncthreads();
    }
    if (gid < len) {
        vals_out[gid] = s_v[tid];
    }
#else
    (void)s_v; (void)gid;
    if (tid != 0U) { return; }
    uint32_t acc = 0U;
    const uint32_t base = blockIdx.x * 256U;
    for (uint32_t k = 0U; k < 256U && base + k < len; ++k) {
        vals_out[base + k] = acc;
        acc += vals_in[base + k];
    }
    tile_sums[blockIdx.x] = acc;
#endif
}

/*@
  context_everywhere n_tiles > 0 && gridDim.x == 1 && blockDim.x == 256;
  requires \pointer(tile_sums, n_tiles, read)
        && \pointer(tile_offsets, n_tiles, write);
  ensures writes exclusive prefix sum of tile_sums with zero atomics;
@*/
extern "C" __global__ __launch_bounds__(256, 1) void galaxy_radix_scan_top(
    const atome_astro::uint32_t* __restrict__ tile_sums,
    atome_astro::uint32_t* __restrict__ tile_offsets,
    const atome_astro::uint32_t n_tiles)
{
    using atome_astro::uint32_t;
    __shared__ uint32_t s_v[256];
    const uint32_t tid = threadIdx.x;
#ifdef __CUDACC__
    uint32_t acc = 0U;
    for (uint32_t base = 0U; base < n_tiles; base += 256U) {
        const uint32_t i = base + tid;
        s_v[tid] = (i < n_tiles) ? atome_astro::ro_load(tile_sums + i) : 0U;
        __syncthreads();
        for (uint32_t s = 1U; s < 256U; s <<= 1U) {
            const uint32_t idx = (tid + 1U) * (s << 1U) - 1U;
            if (idx < 256U) { s_v[idx] += s_v[idx - s]; }
            __syncthreads();
        }
        const uint32_t csum = s_v[255];
        __syncthreads();
        if (tid == 0U) { s_v[255] = 0U; }
        __syncthreads();
        for (uint32_t s = 128U; s > 0U; s >>= 1U) {
            const uint32_t idx = (tid + 1U) * (s << 1U) - 1U;
            if (idx < 256U) {
                const uint32_t t = s_v[idx - s];
                s_v[idx - s] = s_v[idx];
                s_v[idx] += t;
            }
            __syncthreads();
        }
        if (i < n_tiles) {
            tile_offsets[i] = acc + s_v[tid];
        }
        acc += csum;
        __syncthreads();
    }
#else
    (void)s_v;
    if (tid != 0U) { return; }
    uint32_t acc = 0U;
    for (uint32_t i = 0U; i < n_tiles; ++i) {
        tile_offsets[i] = acc;
        acc += tile_sums[i];
    }
#endif
}

/*@
  context_everywhere len > 0 && blockDim.x == 256;
  requires \pointer(vals, len, read_write)
        && \pointer(tile_offsets, gridDim.x, read);
  ensures adds tile offset to each element i < len with zero atomics;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void galaxy_radix_add_offsets(
    atome_astro::uint32_t* __restrict__ vals,
    const atome_astro::uint32_t* __restrict__ tile_offsets,
    const atome_astro::uint32_t len)
{
    const atome_astro::uint32_t gid = blockIdx.x * 256U + threadIdx.x;
    if (gid < len) {
        vals[gid] = vals[gid]
                    + atome_astro::ro_load(tile_offsets + blockIdx.x);
    }
}

/*@
  context_everywhere n > 0 && n_blocks > 0 && blockDim.x == 256;
  requires \pointer(keys_in, n, read) && \pointer(vals_in, n, read)
        && \pointer(offsets, 16 * n_blocks, read)
        && \pointer(keys_out, n, write) && \pointer(vals_out, n, write);
  ensures performs stable disjoint scatter per 4-bit radix pass;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void galaxy_radix_scatter(
    const atome_astro::uint64_t* __restrict__ keys_in,
    const atome_astro::uint32_t* __restrict__ vals_in,
    const atome_astro::uint32_t* __restrict__ offsets,
    atome_astro::uint64_t* __restrict__ keys_out,
    atome_astro::uint32_t* __restrict__ vals_out,
    const atome_astro::uint32_t shift,
    const atome_astro::uint32_t n,
    const atome_astro::uint32_t n_blocks)
{
    using atome_astro::uint32_t;
    using atome_astro::uint64_t;
    __shared__ uint32_t s_scan[256];
    const uint32_t tid = threadIdx.x;
    const uint32_t gid = blockIdx.x * 256U + tid;
#ifdef __CUDACC__
    const uint64_t key =
        (gid < n) ? atome_astro::ro_load(keys_in + gid) : 0ULL;
    const uint32_t val = (gid < n) ? atome_astro::ro_load(vals_in + gid) : 0U;
    const uint32_t d =
        (gid < n) ? static_cast<uint32_t>((key >> shift) & 0xFULL) : 16U;
    uint32_t dst = 0U;
    for (uint32_t b = 0U; b < 16U; ++b) {
        s_scan[tid] = (d == b) ? 1U : 0U;
        __syncthreads();
        for (uint32_t s = 1U; s < 256U; s <<= 1U) {
            const uint32_t idx = (tid + 1U) * (s << 1U) - 1U;
            if (idx < 256U) { s_scan[idx] += s_scan[idx - s]; }
            __syncthreads();
        }
        if (tid == 0U) { s_scan[255] = 0U; }
        __syncthreads();
        for (uint32_t s = 128U; s > 0U; s >>= 1U) {
            const uint32_t idx = (tid + 1U) * (s << 1U) - 1U;
            if (idx < 256U) {
                const uint32_t t = s_scan[idx - s];
                s_scan[idx - s] = s_scan[idx];
                s_scan[idx] += t;
            }
            __syncthreads();
        }
        if (d == b) {
            dst = atome_astro::ro_load(offsets + b * n_blocks + blockIdx.x)
                  + s_scan[tid];
        }
        __syncthreads();
    }
    if (gid < n) {
        keys_out[dst] = key;
        vals_out[dst] = val;
    }
#else
    (void)s_scan; (void)gid;
    if (tid != 0U) { return; }
    uint32_t rank[16] = {};
    const uint32_t base = blockIdx.x * 256U;
    for (uint32_t k = 0U; k < 256U && base + k < n; ++k) {
        const uint64_t key = keys_in[base + k];
        const uint32_t val = vals_in[base + k];
        const uint32_t b = static_cast<uint32_t>((key >> shift) & 0xFULL);
        const uint32_t dst = offsets[b * n_blocks + blockIdx.x] + rank[b]++;
        keys_out[dst] = key;
        vals_out[dst] = val;
    }
#endif
}

/*@
  context_everywhere n > 0 && blockDim.x == 256;
  requires \pointer(left, 2*n-1, write) && \pointer(right, 2*n-1, write);
  ensures writes 0xFFFFFFFF leaf sentinels to [n-1, 2n-1) with zero races;
@*/
extern "C" __global__
__launch_bounds__(256, 2) void galaxy_lbvh_init_leaf_links(
    atome_astro::uint32_t* __restrict__ left,
    atome_astro::uint32_t* __restrict__ right,
    const atome_astro::uint32_t n)
{
    const atome_astro::uint32_t i = blockIdx.x * 256U + threadIdx.x;
    if (i >= n) {
        return;
    }
    const atome_astro::uint32_t node = (n - 1U) + i;
    left[node] = 0xFFFFFFFFU;
    right[node] = 0xFFFFFFFFU;
}

/*@
  context_everywhere n > 0 && blockDim.x == 256;
  requires \pointer(left, 2*n-1, read) && \pointer(right, 2*n-1, read)
        && \pointer(parent, 2*n-1, write)
        && \pointer(leaf_start, 2*n-1, write)
        && \pointer(leaf_count, 2*n-1, write);
  ensures initializes parent links and leaf sentinels with zero races;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void galaxy_lbvh_init_parents(
    const atome_astro::uint32_t* __restrict__ left,
    const atome_astro::uint32_t* __restrict__ right,
    atome_astro::uint32_t* __restrict__ parent,
    atome_astro::uint32_t* __restrict__ leaf_start,
    atome_astro::uint32_t* __restrict__ leaf_count,
    const atome_astro::uint32_t n)
{
    using atome_astro::uint32_t;
    const uint32_t i = blockIdx.x * 256U + threadIdx.x;
    const uint32_t n_int = (n > 0U) ? (n - 1U) : 0U;
    if (i == 0U) {
        parent[0] = 0xFFFFFFFFU;
    }
    if (i < n_int) {
        const uint32_t l = atome_astro::ro_load(left + i);
        const uint32_t r = atome_astro::ro_load(right + i);
        parent[l] = i;
        parent[r] = i;
        leaf_start[i] = 0xFFFFFFFFU;
        leaf_count[i] = 0U;
    } else if (i < 2U * n - 1U) {
        leaf_start[i] = i - n_int;
        leaf_count[i] = 1U;
    }
}

/*@
  context_everywhere n > 0 && blockDim.x == 256;
  requires \pointer(left, 2*n-1, read) && \pointer(right, 2*n-1, read)
        && \pointer(parent, 2*n-1, read) && \pointer(skip_out, 2*n-1, write);
  ensures computes stackless DFS-preorder escape links for every node u < 2n-1;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void galaxy_lbvh_compute_skip(
    const atome_astro::uint32_t* __restrict__ left,
    const atome_astro::uint32_t* __restrict__ right,
    const atome_astro::uint32_t* __restrict__ parent,
    atome_astro::uint32_t* __restrict__ skip_out,
    const atome_astro::uint32_t n)
{
    using atome_astro::uint32_t;
    const uint32_t u = blockIdx.x * 256U + threadIdx.x;
    const uint32_t n_nodes = 2U * n - 1U;
    if (u >= n_nodes) {
        return;
    }
    uint32_t cur = u;
    uint32_t sk = 0xFFFFFFFFU;
    for (uint32_t guard = 0U; guard < n_nodes; ++guard) {
        const uint32_t p = atome_astro::ro_load(parent + cur);
        if (p == 0xFFFFFFFFU) {
            break;
        }
        if (cur == atome_astro::ro_load(left + p)) {
            sk = atome_astro::ro_load(right + p);
            break;
        }
        cur = p;
    }
    skip_out[u] = sk;
}

/*@
  context_everywhere n > 1 && blockDim.x == 256;
  requires \pointer(parent, 2*n-1, read) && \pointer(depth_out, n-1, write);
  ensures computes depth of each internal node i < n-1 with zero races;
@*/
extern "C" __global__
__launch_bounds__(256, 2) void galaxy_lbvh_compute_depths(
    const atome_astro::uint32_t* __restrict__ parent,
    atome_astro::uint32_t* __restrict__ depth_out,
    const atome_astro::uint32_t n)
{
    using atome_astro::uint32_t;
    const uint32_t i = blockIdx.x * 256U + threadIdx.x;
    if (i >= n - 1U) {
        return;
    }
    uint32_t d = 0U;
    uint32_t cur = i;
    for (uint32_t guard = 0U; guard < n; ++guard) {
        const uint32_t p = atome_astro::ro_load(parent + cur);
        if (p == 0xFFFFFFFFU) {
            break;
        }
        ++d;
        cur = p;
    }
    depth_out[i] = d;
}

/*@
  context_everywhere n_int > 0 && blockDim.x == 256;
  requires \pointer(depths, n_int, read)
        && \pointer(out_max, gridDim.x, write);
  ensures computes block-wise max depth for level-synchronous GPU merge;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void galaxy_lbvh_max_depth(
    const atome_astro::uint32_t* __restrict__ depths,
    atome_astro::uint32_t* __restrict__ out_max,
    const atome_astro::uint32_t n_int)
{
    using atome_astro::uint32_t;
    __shared__ uint32_t s_m[256];
    const uint32_t tid = threadIdx.x;
    const uint32_t gid = blockIdx.x * 256U + tid;
    const uint32_t stride = gridDim.x * 256U;
#ifdef __CUDACC__
    uint32_t m = 0U;
    for (uint32_t i = gid; i < n_int; i += stride) {
        const uint32_t v = atome_astro::ro_load(depths + i);
        if (v > m) { m = v; }
    }
    s_m[tid] = m;
    __syncthreads();
    for (uint32_t s = 128U; s > 0U; s >>= 1U) {
        if (tid < s && s_m[tid + s] > s_m[tid]) { s_m[tid] = s_m[tid + s]; }
        __syncthreads();
    }
    if (tid == 0U) {
        out_max[blockIdx.x] = s_m[0];
    }
#else
    (void)s_m; (void)gid;
    if (tid != 0U) { return; }
    uint32_t m = 0U;
    for (uint32_t i = blockIdx.x * 256U; i < n_int; i += stride) {
        for (uint32_t k = 0U; k < 256U && i + k < n_int; ++k) {
            if (depths[i + k] > m) { m = depths[i + k]; }
        }
    }
    out_max[blockIdx.x] = m;
#endif
}

/*@
  context_everywhere n > 0 && blockDim.x == 256;
  requires \pointer(pos_x, n, read) && \pointer(kind, n, read)
        && \pointer(p2g, n, read) && \pointer(h_gas, n_gas, read)
        && \pointer(sorted_indices, n, read)
        && \pointer(node_has_gas, 2*n-1, write)
        && \pointer(node_max_h, 2*n-1, write);
  ensures initializes leaves with AABB, COM, mass, has_gas, and max_h;
@*/
extern "C" __global__
__launch_bounds__(256, 2) void galaxy_lbvh_aabb_leaf_full(
    const atome_astro::f64* __restrict__ pos_x,
    const atome_astro::f64* __restrict__ pos_y,
    const atome_astro::f64* __restrict__ pos_z,
    const atome_astro::f64* __restrict__ mass,
    const atome_astro::uint8_t* __restrict__ kind,
    const atome_astro::uint32_t* __restrict__ p2g,
    const atome_astro::f64* __restrict__ h_gas,
    const atome_astro::uint32_t* __restrict__ sorted_indices,
    atome_astro::f64* __restrict__ aabb_min_x,
    atome_astro::f64* __restrict__ aabb_min_y,
    atome_astro::f64* __restrict__ aabb_min_z,
    atome_astro::f64* __restrict__ aabb_max_x,
    atome_astro::f64* __restrict__ aabb_max_y,
    atome_astro::f64* __restrict__ aabb_max_z,
    atome_astro::f64* __restrict__ com_x,
    atome_astro::f64* __restrict__ com_y,
    atome_astro::f64* __restrict__ com_z,
    atome_astro::f64* __restrict__ node_mass,
    atome_astro::uint32_t* __restrict__ node_has_gas,
    atome_astro::f64* __restrict__ node_max_h,
    const atome_astro::uint32_t n_gas,
    const atome_astro::uint32_t n)
{
    using atome_astro::uint32_t;
    const uint32_t i = blockIdx.x * 256U + threadIdx.x;
    if (i >= n) {
        return;
    }
    const uint32_t p = atome_astro::ro_load(sorted_indices + i);
    const atome_astro::f64 x = atome_astro::ro_load(pos_x + p);
    const atome_astro::f64 y = atome_astro::ro_load(pos_y + p);
    const atome_astro::f64 z = atome_astro::ro_load(pos_z + p);
    const atome_astro::f64 m = atome_astro::ro_load(mass + p);
    const uint32_t node = (n - 1U) + i;
    aabb_min_x[node] = x; aabb_min_y[node] = y; aabb_min_z[node] = z;
    aabb_max_x[node] = x; aabb_max_y[node] = y; aabb_max_z[node] = z;
    com_x[node] = x; com_y[node] = y; com_z[node] = z;
    node_mass[node] = m;
    const bool is_g = (atome_astro::ro_load(kind + p) == 3U);
    node_has_gas[node] = is_g ? 1U : 0U;
    const uint32_t gi = atome_astro::ro_load(p2g + p);
    node_max_h[node] = (is_g && gi != 0xFFFFFFFFU && gi < n_gas)
                           ? atome_astro::ro_load(h_gas + gi) : 0.0;
}

/*@
  context_everywhere n > 1 && blockDim.x == 256;
  requires \pointer(left, 2*n-1, read) && \pointer(right, 2*n-1, read)
        && \pointer(depths, n-1, read)
        && \pointer(node_has_gas, 2*n-1, read_write)
        && \pointer(node_max_h, 2*n-1, read_write);
  ensures merges internal nodes at target_depth with zero races;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void galaxy_lbvh_merge_depth(
    const atome_astro::uint32_t* __restrict__ left,
    const atome_astro::uint32_t* __restrict__ right,
    const atome_astro::uint32_t* __restrict__ depths,
    atome_astro::f64* __restrict__ aabb_min_x,
    atome_astro::f64* __restrict__ aabb_min_y,
    atome_astro::f64* __restrict__ aabb_min_z,
    atome_astro::f64* __restrict__ aabb_max_x,
    atome_astro::f64* __restrict__ aabb_max_y,
    atome_astro::f64* __restrict__ aabb_max_z,
    atome_astro::f64* __restrict__ com_x,
    atome_astro::f64* __restrict__ com_y,
    atome_astro::f64* __restrict__ com_z,
    atome_astro::f64* __restrict__ node_mass,
    atome_astro::uint32_t* __restrict__ node_has_gas,
    atome_astro::f64* __restrict__ node_max_h,
    const atome_astro::uint32_t target_depth,
    const atome_astro::uint32_t n)
{
    using atome_astro::f64;
    using atome_astro::uint32_t;
    const uint32_t i = blockIdx.x * 256U + threadIdx.x;
    if (i >= n - 1U || atome_astro::ro_load(depths + i) != target_depth) {
        return;
    }
    const uint32_t l = atome_astro::ro_load(left + i);
    const uint32_t r = atome_astro::ro_load(right + i);
    const f64 lm = node_mass[l], rm = node_mass[r];
    aabb_min_x[i] = (aabb_min_x[l] < aabb_min_x[r])
                        ? aabb_min_x[l] : aabb_min_x[r];
    aabb_min_y[i] = (aabb_min_y[l] < aabb_min_y[r])
                        ? aabb_min_y[l] : aabb_min_y[r];
    aabb_min_z[i] = (aabb_min_z[l] < aabb_min_z[r])
                        ? aabb_min_z[l] : aabb_min_z[r];
    aabb_max_x[i] = (aabb_max_x[l] > aabb_max_x[r])
                        ? aabb_max_x[l] : aabb_max_x[r];
    aabb_max_y[i] = (aabb_max_y[l] > aabb_max_y[r])
                        ? aabb_max_y[l] : aabb_max_y[r];
    aabb_max_z[i] = (aabb_max_z[l] > aabb_max_z[r])
                        ? aabb_max_z[l] : aabb_max_z[r];
    const f64 m = lm + rm;
    node_mass[i] = m;
    const f64 im = (m > 0.0) ? (1.0 / m) : 0.0;
    com_x[i] = (lm * com_x[l] + rm * com_x[r]) * im;
    com_y[i] = (lm * com_y[l] + rm * com_y[r]) * im;
    com_z[i] = (lm * com_z[l] + rm * com_z[r]) * im;
    node_has_gas[i] = node_has_gas[l] | node_has_gas[r];
    node_max_h[i] = (node_max_h[l] > node_max_h[r])
                        ? node_max_h[l] : node_max_h[r];
}

/*@
  context_everywhere n > 0 && blockDim.x == 256;
  requires \pointer(sorted_indices, n, read) && \pointer(p2g, n, read)
        && \pointer(h_gas, n_gas, read) && \pointer(node_max_h, 2*n-1, write);
  ensures updates leaf max_h values on GPU with zero host transfers;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void galaxy_lbvh_h_leaf(
    const atome_astro::uint32_t* __restrict__ sorted_indices,
    const atome_astro::uint32_t* __restrict__ p2g,
    const atome_astro::f64* __restrict__ h_gas,
    atome_astro::f64* __restrict__ node_max_h,
    const atome_astro::uint32_t n_gas,
    const atome_astro::uint32_t n)
{
    using atome_astro::uint32_t;
    const uint32_t i = blockIdx.x * 256U + threadIdx.x;
    if (i >= n) {
        return;
    }
    const uint32_t p = atome_astro::ro_load(sorted_indices + i);
    const uint32_t gi = atome_astro::ro_load(p2g + p);
    node_max_h[(n - 1U) + i] = (gi != 0xFFFFFFFFU && gi < n_gas)
                                   ? atome_astro::ro_load(h_gas + gi) : 0.0;
}

/*@
  context_everywhere n > 1 && blockDim.x == 256;
  requires \pointer(left, 2*n-1, read) && \pointer(right, 2*n-1, read)
        && \pointer(depths, n-1, read)
        && \pointer(node_max_h, 2*n-1, read_write);
  ensures propagates max_h for target_depth internal nodes with zero races;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void galaxy_lbvh_merge_h_depth(
    const atome_astro::uint32_t* __restrict__ left,
    const atome_astro::uint32_t* __restrict__ right,
    const atome_astro::uint32_t* __restrict__ depths,
    atome_astro::f64* __restrict__ node_max_h,
    const atome_astro::uint32_t target_depth,
    const atome_astro::uint32_t n)
{
    using atome_astro::uint32_t;
    const uint32_t i = blockIdx.x * 256U + threadIdx.x;
    if (i >= n - 1U || atome_astro::ro_load(depths + i) != target_depth) {
        return;
    }
    const uint32_t l = atome_astro::ro_load(left + i);
    const uint32_t r = atome_astro::ro_load(right + i);
    node_max_h[i] = (node_max_h[l] > node_max_h[r])
                        ? node_max_h[l] : node_max_h[r];
}

/*@
  context_everywhere n > 0 && blockDim.x == 256;
  requires \pointer(sorted_indices, n, read) && \pointer(p2g, n, read)
        && \pointer(gas_gi_out, n, write) && \pointer(gas_flag_out, n, write);
  ensures emits Morton-aligned gas index and presence flag for compaction;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void galaxy_lbvh_gas_flags(
    const atome_astro::uint32_t* __restrict__ sorted_indices,
    const atome_astro::uint32_t* __restrict__ p2g,
    atome_astro::uint32_t* __restrict__ gas_gi_out,
    atome_astro::uint8_t* __restrict__ gas_flag_out,
    const atome_astro::uint32_t n_gas,
    const atome_astro::uint32_t n)
{
    using atome_astro::uint32_t;
    const uint32_t i = blockIdx.x * 256U + threadIdx.x;
    if (i >= n) {
        return;
    }
    const uint32_t p = atome_astro::ro_load(sorted_indices + i);
    const uint32_t gi = atome_astro::ro_load(p2g + p);
    const bool is_g = (gi != 0xFFFFFFFFU && gi < n_gas);
    gas_gi_out[i] = is_g ? gi : 0U;
    gas_flag_out[i] = is_g ? 1U : 0U;
}

namespace atome_astro {

[[nodiscard]] __device__ __forceinline__ f64 lbvh_rd_f32(
    const uint32_t* ptr, const uint32_t idx)
{
#ifdef __CUDACC__
    return static_cast<f64>(__uint_as_float(ptr[idx]));
#else
    return static_cast<f64>(__builtin_bit_cast(float, ptr[idx]));
#endif
}

__device__ __forceinline__ void lbvh_wr_f32(
    uint32_t* ptr, const uint32_t idx, const f64 val)
{
    const float fv = static_cast<float>(val);
#ifdef __CUDACC__
    ptr[idx] = __float_as_uint(fv);
#else
    ptr[idx] = __builtin_bit_cast(uint32_t, fv);
#endif
}

}  // namespace atome_astro

/*@
  context_everywhere n > 0 && blockDim.x == 256;
  requires \pointer(x_f32, n, read) && \pointer(y_f32, n, read)
        && \pointer(z_f32, n, read) && \pointer(m_f32, n, read)
        && \pointer(sorted_indices, n, read)
        && \pointer(n_min_x, 2*n-1, write) && \pointer(n_max_x, 2*n-1, write)
        && \pointer(n_com_x, 2*n-1, write) && \pointer(n_mass, 2*n-1, write)
        && \pointer(q_xx, 2*n-1, write) && \pointer(q_yy, 2*n-1, write)
        && \pointer(q_xy, 2*n-1, write) && \pointer(q_xz, 2*n-1, write)
        && \pointer(q_yz, 2*n-1, write);
  ensures initializes compact f32 quadrupole leaves with zero Q tensor;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void galaxy_lbvh_quad_leaf_f32(
    const atome_astro::uint32_t* __restrict__ x_f32,
    const atome_astro::uint32_t* __restrict__ y_f32,
    const atome_astro::uint32_t* __restrict__ z_f32,
    const atome_astro::uint32_t* __restrict__ m_f32,
    const atome_astro::uint32_t* __restrict__ sorted_indices,
    atome_astro::uint32_t* __restrict__ n_min_x,
    atome_astro::uint32_t* __restrict__ n_min_y,
    atome_astro::uint32_t* __restrict__ n_min_z,
    atome_astro::uint32_t* __restrict__ n_max_x,
    atome_astro::uint32_t* __restrict__ n_max_y,
    atome_astro::uint32_t* __restrict__ n_max_z,
    atome_astro::uint32_t* __restrict__ n_com_x,
    atome_astro::uint32_t* __restrict__ n_com_y,
    atome_astro::uint32_t* __restrict__ n_com_z,
    atome_astro::uint32_t* __restrict__ n_mass,
    atome_astro::uint32_t* __restrict__ q_xx,
    atome_astro::uint32_t* __restrict__ q_yy,
    atome_astro::uint32_t* __restrict__ q_xy,
    atome_astro::uint32_t* __restrict__ q_xz,
    atome_astro::uint32_t* __restrict__ q_yz,
    const atome_astro::uint32_t n)
{
    using atome_astro::uint32_t;
    const uint32_t i = blockIdx.x * 256U + threadIdx.x;
    if (i >= n) {
        return;
    }
    const uint32_t p = atome_astro::ro_load(sorted_indices + i);
    const uint32_t bx = atome_astro::ro_load(x_f32 + p);
    const uint32_t by = atome_astro::ro_load(y_f32 + p);
    const uint32_t bz = atome_astro::ro_load(z_f32 + p);
    const uint32_t bm = atome_astro::ro_load(m_f32 + p);
    const uint32_t nd = (n - 1U) + i;
    n_min_x[nd] = bx; n_min_y[nd] = by; n_min_z[nd] = bz;
    n_max_x[nd] = bx; n_max_y[nd] = by; n_max_z[nd] = bz;
    n_com_x[nd] = bx; n_com_y[nd] = by; n_com_z[nd] = bz;
    n_mass[nd] = bm;
    q_xx[nd] = 0U; q_yy[nd] = 0U; q_xy[nd] = 0U; q_xz[nd] = 0U; q_yz[nd] = 0U;
}

/*@
  context_everywhere n > 1 && blockDim.x == 256;
  requires \pointer(left, 2*n-1, read) && \pointer(right, 2*n-1, read)
        && \pointer(depths, n-1, read)
        && \pointer(n_min_x, 2*n-1, read_write)
        && \pointer(n_max_x, 2*n-1, read_write)
        && \pointer(n_com_x, 2*n-1, read_write)
        && \pointer(n_mass, 2*n-1, read_write)
        && \pointer(q_xx, 2*n-1, read_write)
        && \pointer(q_yy, 2*n-1, read_write)
        && \pointer(q_xy, 2*n-1, read_write)
        && \pointer(q_xz, 2*n-1, read_write)
        && \pointer(q_yz, 2*n-1, read_write);
  ensures merges f32 AABB/COM/mass and traceless quadrupole tensor by level;
@*/
extern "C" __global__
__launch_bounds__(256, 2) void galaxy_lbvh_quad_merge_depth_f32(
    const atome_astro::uint32_t* __restrict__ left,
    const atome_astro::uint32_t* __restrict__ right,
    const atome_astro::uint32_t* __restrict__ depths,
    atome_astro::uint32_t* __restrict__ n_min_x,
    atome_astro::uint32_t* __restrict__ n_min_y,
    atome_astro::uint32_t* __restrict__ n_min_z,
    atome_astro::uint32_t* __restrict__ n_max_x,
    atome_astro::uint32_t* __restrict__ n_max_y,
    atome_astro::uint32_t* __restrict__ n_max_z,
    atome_astro::uint32_t* __restrict__ n_com_x,
    atome_astro::uint32_t* __restrict__ n_com_y,
    atome_astro::uint32_t* __restrict__ n_com_z,
    atome_astro::uint32_t* __restrict__ n_mass,
    atome_astro::uint32_t* __restrict__ q_xx,
    atome_astro::uint32_t* __restrict__ q_yy,
    atome_astro::uint32_t* __restrict__ q_xy,
    atome_astro::uint32_t* __restrict__ q_xz,
    atome_astro::uint32_t* __restrict__ q_yz,
    const atome_astro::uint32_t target_depth,
    const atome_astro::uint32_t n)
{
    using atome_astro::f64;
    using atome_astro::uint32_t;
    const uint32_t i = blockIdx.x * 256U + threadIdx.x;
    if (i >= n - 1U || atome_astro::ro_load(depths + i) != target_depth) {
        return;
    }
    const uint32_t l = atome_astro::ro_load(left + i);
    const uint32_t r = atome_astro::ro_load(right + i);
    const f64 lminx = atome_astro::lbvh_rd_f32(n_min_x, l);
    const f64 rminx = atome_astro::lbvh_rd_f32(n_min_x, r);
    const f64 lminy = atome_astro::lbvh_rd_f32(n_min_y, l);
    const f64 rminy = atome_astro::lbvh_rd_f32(n_min_y, r);
    const f64 lminz = atome_astro::lbvh_rd_f32(n_min_z, l);
    const f64 rminz = atome_astro::lbvh_rd_f32(n_min_z, r);
    const f64 lmaxx = atome_astro::lbvh_rd_f32(n_max_x, l);
    const f64 rmaxx = atome_astro::lbvh_rd_f32(n_max_x, r);
    const f64 lmaxy = atome_astro::lbvh_rd_f32(n_max_y, l);
    const f64 rmaxy = atome_astro::lbvh_rd_f32(n_max_y, r);
    const f64 lmaxz = atome_astro::lbvh_rd_f32(n_max_z, l);
    const f64 rmaxz = atome_astro::lbvh_rd_f32(n_max_z, r);
    atome_astro::lbvh_wr_f32(n_min_x, i, (lminx < rminx) ? lminx : rminx);
    atome_astro::lbvh_wr_f32(n_min_y, i, (lminy < rminy) ? lminy : rminy);
    atome_astro::lbvh_wr_f32(n_min_z, i, (lminz < rminz) ? lminz : rminz);
    atome_astro::lbvh_wr_f32(n_max_x, i, (lmaxx > rmaxx) ? lmaxx : rmaxx);
    atome_astro::lbvh_wr_f32(n_max_y, i, (lmaxy > rmaxy) ? lmaxy : rmaxy);
    atome_astro::lbvh_wr_f32(n_max_z, i, (lmaxz > rmaxz) ? lmaxz : rmaxz);

    const f64 lm = atome_astro::lbvh_rd_f32(n_mass, l);
    const f64 rm = atome_astro::lbvh_rd_f32(n_mass, r);
    const f64 lcx = atome_astro::lbvh_rd_f32(n_com_x, l);
    const f64 rcx = atome_astro::lbvh_rd_f32(n_com_x, r);
    const f64 lcy = atome_astro::lbvh_rd_f32(n_com_y, l);
    const f64 rcy = atome_astro::lbvh_rd_f32(n_com_y, r);
    const f64 lcz = atome_astro::lbvh_rd_f32(n_com_z, l);
    const f64 rcz = atome_astro::lbvh_rd_f32(n_com_z, r);
    const f64 m = lm + rm;
    const f64 im = (m > 0.0) ? (1.0 / m) : 0.0;
    const f64 cx = (lm * lcx + rm * rcx) * im;
    const f64 cy = (lm * lcy + rm * rcy) * im;
    const f64 cz = (lm * lcz + rm * rcz) * im;
    atome_astro::lbvh_wr_f32(n_mass, i, m);
    atome_astro::lbvh_wr_f32(n_com_x, i, cx);
    atome_astro::lbvh_wr_f32(n_com_y, i, cy);
    atome_astro::lbvh_wr_f32(n_com_z, i, cz);

    const f64 ldx = lcx - cx, ldy = lcy - cy, ldz = lcz - cz;
    const f64 ld2 = ldx * ldx + ldy * ldy + ldz * ldz;
    const f64 rdx = rcx - cx, rdy = rcy - cy, rdz = rcz - cz;
    const f64 rd2 = rdx * rdx + rdy * rdy + rdz * rdz;
    atome_astro::lbvh_wr_f32(
        q_xx, i,
        atome_astro::lbvh_rd_f32(q_xx, l) + lm * (3.0 * ldx * ldx - ld2)
        + atome_astro::lbvh_rd_f32(q_xx, r) + rm * (3.0 * rdx * rdx - rd2));
    atome_astro::lbvh_wr_f32(
        q_yy, i,
        atome_astro::lbvh_rd_f32(q_yy, l) + lm * (3.0 * ldy * ldy - ld2)
        + atome_astro::lbvh_rd_f32(q_yy, r) + rm * (3.0 * rdy * rdy - rd2));
    atome_astro::lbvh_wr_f32(
        q_xy, i,
        atome_astro::lbvh_rd_f32(q_xy, l) + 3.0 * lm * ldx * ldy
        + atome_astro::lbvh_rd_f32(q_xy, r) + 3.0 * rm * rdx * rdy);
    atome_astro::lbvh_wr_f32(
        q_xz, i,
        atome_astro::lbvh_rd_f32(q_xz, l) + 3.0 * lm * ldx * ldz
        + atome_astro::lbvh_rd_f32(q_xz, r) + 3.0 * rm * rdx * rdz);
    atome_astro::lbvh_wr_f32(
        q_yz, i,
        atome_astro::lbvh_rd_f32(q_yz, l) + 3.0 * lm * ldy * ldz
        + atome_astro::lbvh_rd_f32(q_yz, r) + 3.0 * rm * rdy * rdz);
}

/*@
  context_everywhere n > 1 && gridDim.x == 1 && blockDim.x == 256;
  requires \pointer(left, 2*n-1, read) && \pointer(right, 2*n-1, read)
        && \pointer(depths, n-1, read)
        && \pointer(node_has_gas, 2*n-1, read_write)
        && \pointer(node_max_h, 2*n-1, read_write);
  ensures merges upper levels top_depth..=0 in one block with zero atomics;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void galaxy_lbvh_merge_upper(
    const atome_astro::uint32_t* __restrict__ left,
    const atome_astro::uint32_t* __restrict__ right,
    const atome_astro::uint32_t* __restrict__ depths,
    atome_astro::f64* __restrict__ aabb_min_x,
    atome_astro::f64* __restrict__ aabb_min_y,
    atome_astro::f64* __restrict__ aabb_min_z,
    atome_astro::f64* __restrict__ aabb_max_x,
    atome_astro::f64* __restrict__ aabb_max_y,
    atome_astro::f64* __restrict__ aabb_max_z,
    atome_astro::f64* __restrict__ com_x,
    atome_astro::f64* __restrict__ com_y,
    atome_astro::f64* __restrict__ com_z,
    atome_astro::f64* __restrict__ node_mass,
    atome_astro::uint32_t* __restrict__ node_has_gas,
    atome_astro::f64* __restrict__ node_max_h,
    const atome_astro::uint32_t top_depth,
    const atome_astro::uint32_t n)
{
    using atome_astro::f64;
    using atome_astro::uint32_t;
    (void)depths;
    __shared__ uint32_t sh_q[256];
    __shared__ uint32_t sh_off[9];
    const uint32_t n_int = n - 1U;
    const uint32_t td_lim = (top_depth < 7U) ? top_depth : 7U;
    if (threadIdx.x == 0U) {
        sh_q[0] = 0U;
        sh_off[0] = 0U;
        sh_off[1] = 1U;
        uint32_t tail = 1U;
        for (uint32_t d = 0U; d < td_lim; ++d) {
            const uint32_t s0 = sh_off[d];
            const uint32_t s1 = tail;
            for (uint32_t p = s0; p < s1 && tail < 256U; ++p) {
                const uint32_t node = sh_q[p];
                const uint32_t l = atome_astro::ro_load(left + node);
                if (l < n_int && tail < 256U) {
                    sh_q[tail++] = l;
                }
                const uint32_t r = atome_astro::ro_load(right + node);
                if (r < n_int && tail < 256U) {
                    sh_q[tail++] = r;
                }
            }
            sh_off[d + 2U] = tail;
        }
    }
    __syncthreads();
    for (uint32_t dep = td_lim + 1U; dep > 0U; --dep) {
        const uint32_t td = dep - 1U;
        const uint32_t s0 = sh_off[td];
        const uint32_t cnt = sh_off[td + 1U] - s0;
        if (threadIdx.x < cnt) {
            const uint32_t i = sh_q[s0 + threadIdx.x];
            const uint32_t l = atome_astro::ro_load(left + i);
            const uint32_t r = atome_astro::ro_load(right + i);
            const f64 lm = node_mass[l], rm = node_mass[r];
            aabb_min_x[i] = (aabb_min_x[l] < aabb_min_x[r])
                                ? aabb_min_x[l] : aabb_min_x[r];
            aabb_min_y[i] = (aabb_min_y[l] < aabb_min_y[r])
                                ? aabb_min_y[l] : aabb_min_y[r];
            aabb_min_z[i] = (aabb_min_z[l] < aabb_min_z[r])
                                ? aabb_min_z[l] : aabb_min_z[r];
            aabb_max_x[i] = (aabb_max_x[l] > aabb_max_x[r])
                                ? aabb_max_x[l] : aabb_max_x[r];
            aabb_max_y[i] = (aabb_max_y[l] > aabb_max_y[r])
                                ? aabb_max_y[l] : aabb_max_y[r];
            aabb_max_z[i] = (aabb_max_z[l] > aabb_max_z[r])
                                ? aabb_max_z[l] : aabb_max_z[r];
            const f64 m = lm + rm;
            node_mass[i] = m;
            const f64 im = (m > 0.0) ? (1.0 / m) : 0.0;
            com_x[i] = (lm * com_x[l] + rm * com_x[r]) * im;
            com_y[i] = (lm * com_y[l] + rm * com_y[r]) * im;
            com_z[i] = (lm * com_z[l] + rm * com_z[r]) * im;
            node_has_gas[i] = node_has_gas[l] | node_has_gas[r];
            node_max_h[i] = (node_max_h[l] > node_max_h[r])
                                ? node_max_h[l] : node_max_h[r];
        }
        __syncthreads();
    }
}

/*@
  context_everywhere n > 1 && gridDim.x == 1 && blockDim.x == 256;
  requires \pointer(left, 2*n-1, read) && \pointer(right, 2*n-1, read)
        && \pointer(depths, n-1, read)
        && \pointer(node_max_h, 2*n-1, read_write);
  ensures propagates max_h for upper levels top_depth..=0 with zero atomics;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void galaxy_lbvh_merge_h_upper(
    const atome_astro::uint32_t* __restrict__ left,
    const atome_astro::uint32_t* __restrict__ right,
    const atome_astro::uint32_t* __restrict__ depths,
    atome_astro::f64* __restrict__ node_max_h,
    const atome_astro::uint32_t top_depth,
    const atome_astro::uint32_t n)
{
    using atome_astro::uint32_t;
    (void)depths;
    __shared__ uint32_t sh_q[256];
    __shared__ uint32_t sh_off[9];
    const uint32_t n_int = n - 1U;
    const uint32_t td_lim = (top_depth < 7U) ? top_depth : 7U;
    if (threadIdx.x == 0U) {
        sh_q[0] = 0U;
        sh_off[0] = 0U;
        sh_off[1] = 1U;
        uint32_t tail = 1U;
        for (uint32_t d = 0U; d < td_lim; ++d) {
            const uint32_t s0 = sh_off[d];
            const uint32_t s1 = tail;
            for (uint32_t p = s0; p < s1 && tail < 256U; ++p) {
                const uint32_t node = sh_q[p];
                const uint32_t l = atome_astro::ro_load(left + node);
                if (l < n_int && tail < 256U) {
                    sh_q[tail++] = l;
                }
                const uint32_t r = atome_astro::ro_load(right + node);
                if (r < n_int && tail < 256U) {
                    sh_q[tail++] = r;
                }
            }
            sh_off[d + 2U] = tail;
        }
    }
    __syncthreads();
    for (uint32_t dep = td_lim + 1U; dep > 0U; --dep) {
        const uint32_t td = dep - 1U;
        const uint32_t s0 = sh_off[td];
        const uint32_t cnt = sh_off[td + 1U] - s0;
        if (threadIdx.x < cnt) {
            const uint32_t i = sh_q[s0 + threadIdx.x];
            const uint32_t l = atome_astro::ro_load(left + i);
            const uint32_t r = atome_astro::ro_load(right + i);
            node_max_h[i] = (node_max_h[l] > node_max_h[r])
                                ? node_max_h[l] : node_max_h[r];
        }
        __syncthreads();
    }
}

/*@
  context_everywhere n > 1 && gridDim.x == 1 && blockDim.x == 256;
  requires \pointer(left, 2*n-1, read) && \pointer(right, 2*n-1, read)
        && \pointer(depths, n-1, read)
        && \pointer(n_min_x, 2*n-1, read_write)
        && \pointer(n_max_x, 2*n-1, read_write)
        && \pointer(n_com_x, 2*n-1, read_write)
        && \pointer(n_mass, 2*n-1, read_write)
        && \pointer(q_xx, 2*n-1, read_write)
        && \pointer(q_yy, 2*n-1, read_write)
        && \pointer(q_xy, 2*n-1, read_write)
        && \pointer(q_xz, 2*n-1, read_write)
        && \pointer(q_yz, 2*n-1, read_write);
  ensures merges f32 quadrupole upper levels top_depth..=0 with zero atomics;
@*/
extern "C" __global__
__launch_bounds__(256, 2) void galaxy_lbvh_quad_merge_upper_f32(
    const atome_astro::uint32_t* __restrict__ left,
    const atome_astro::uint32_t* __restrict__ right,
    const atome_astro::uint32_t* __restrict__ depths,
    atome_astro::uint32_t* __restrict__ n_min_x,
    atome_astro::uint32_t* __restrict__ n_min_y,
    atome_astro::uint32_t* __restrict__ n_min_z,
    atome_astro::uint32_t* __restrict__ n_max_x,
    atome_astro::uint32_t* __restrict__ n_max_y,
    atome_astro::uint32_t* __restrict__ n_max_z,
    atome_astro::uint32_t* __restrict__ n_com_x,
    atome_astro::uint32_t* __restrict__ n_com_y,
    atome_astro::uint32_t* __restrict__ n_com_z,
    atome_astro::uint32_t* __restrict__ n_mass,
    atome_astro::uint32_t* __restrict__ q_xx,
    atome_astro::uint32_t* __restrict__ q_yy,
    atome_astro::uint32_t* __restrict__ q_xy,
    atome_astro::uint32_t* __restrict__ q_xz,
    atome_astro::uint32_t* __restrict__ q_yz,
    const atome_astro::uint32_t top_depth,
    const atome_astro::uint32_t n)
{
    using atome_astro::f64;
    using atome_astro::uint32_t;
    (void)depths;
    __shared__ uint32_t sh_q[256];
    __shared__ uint32_t sh_off[9];
    const uint32_t n_int = n - 1U;
    const uint32_t td_lim = (top_depth < 7U) ? top_depth : 7U;
    if (threadIdx.x == 0U) {
        sh_q[0] = 0U;
        sh_off[0] = 0U;
        sh_off[1] = 1U;
        uint32_t tail = 1U;
        for (uint32_t d = 0U; d < td_lim; ++d) {
            const uint32_t s0 = sh_off[d];
            const uint32_t s1 = tail;
            for (uint32_t p = s0; p < s1 && tail < 256U; ++p) {
                const uint32_t node = sh_q[p];
                const uint32_t l = atome_astro::ro_load(left + node);
                if (l < n_int && tail < 256U) {
                    sh_q[tail++] = l;
                }
                const uint32_t r = atome_astro::ro_load(right + node);
                if (r < n_int && tail < 256U) {
                    sh_q[tail++] = r;
                }
            }
            sh_off[d + 2U] = tail;
        }
    }
    __syncthreads();
    for (uint32_t dep = td_lim + 1U; dep > 0U; --dep) {
        const uint32_t td = dep - 1U;
        const uint32_t s0 = sh_off[td];
        const uint32_t cnt = sh_off[td + 1U] - s0;
        if (threadIdx.x < cnt) {
            const uint32_t i = sh_q[s0 + threadIdx.x];
            const uint32_t l = atome_astro::ro_load(left + i);
            const uint32_t r = atome_astro::ro_load(right + i);
            const f64 lminx = atome_astro::lbvh_rd_f32(n_min_x, l);
            const f64 rminx = atome_astro::lbvh_rd_f32(n_min_x, r);
            const f64 lminy = atome_astro::lbvh_rd_f32(n_min_y, l);
            const f64 rminy = atome_astro::lbvh_rd_f32(n_min_y, r);
            const f64 lminz = atome_astro::lbvh_rd_f32(n_min_z, l);
            const f64 rminz = atome_astro::lbvh_rd_f32(n_min_z, r);
            const f64 lmaxx = atome_astro::lbvh_rd_f32(n_max_x, l);
            const f64 rmaxx = atome_astro::lbvh_rd_f32(n_max_x, r);
            const f64 lmaxy = atome_astro::lbvh_rd_f32(n_max_y, l);
            const f64 rmaxy = atome_astro::lbvh_rd_f32(n_max_y, r);
            const f64 lmaxz = atome_astro::lbvh_rd_f32(n_max_z, l);
            const f64 rmaxz = atome_astro::lbvh_rd_f32(n_max_z, r);
            atome_astro::lbvh_wr_f32(
                n_min_x, i, (lminx < rminx) ? lminx : rminx);
            atome_astro::lbvh_wr_f32(
                n_min_y, i, (lminy < rminy) ? lminy : rminy);
            atome_astro::lbvh_wr_f32(
                n_min_z, i, (lminz < rminz) ? lminz : rminz);
            atome_astro::lbvh_wr_f32(
                n_max_x, i, (lmaxx > rmaxx) ? lmaxx : rmaxx);
            atome_astro::lbvh_wr_f32(
                n_max_y, i, (lmaxy > rmaxy) ? lmaxy : rmaxy);
            atome_astro::lbvh_wr_f32(
                n_max_z, i, (lmaxz > rmaxz) ? lmaxz : rmaxz);

            const f64 lm = atome_astro::lbvh_rd_f32(n_mass, l);
            const f64 rm = atome_astro::lbvh_rd_f32(n_mass, r);
            const f64 lcx = atome_astro::lbvh_rd_f32(n_com_x, l);
            const f64 rcx = atome_astro::lbvh_rd_f32(n_com_x, r);
            const f64 lcy = atome_astro::lbvh_rd_f32(n_com_y, l);
            const f64 rcy = atome_astro::lbvh_rd_f32(n_com_y, r);
            const f64 lcz = atome_astro::lbvh_rd_f32(n_com_z, l);
            const f64 rcz = atome_astro::lbvh_rd_f32(n_com_z, r);
            const f64 m = lm + rm;
            const f64 im = (m > 0.0) ? (1.0 / m) : 0.0;
            const f64 cx = (lm * lcx + rm * rcx) * im;
            const f64 cy = (lm * lcy + rm * rcy) * im;
            const f64 cz = (lm * lcz + rm * rcz) * im;
            atome_astro::lbvh_wr_f32(n_mass, i, m);
            atome_astro::lbvh_wr_f32(n_com_x, i, cx);
            atome_astro::lbvh_wr_f32(n_com_y, i, cy);
            atome_astro::lbvh_wr_f32(n_com_z, i, cz);

            const f64 ldx = lcx - cx, ldy = lcy - cy, ldz = lcz - cz;
            const f64 ld2 = ldx * ldx + ldy * ldy + ldz * ldz;
            const f64 rdx = rcx - cx, rdy = rcy - cy, rdz = rcz - cz;
            const f64 rd2 = rdx * rdx + rdy * rdy + rdz * rdz;
            atome_astro::lbvh_wr_f32(
                q_xx, i,
                atome_astro::lbvh_rd_f32(q_xx, l)
                + lm * (3.0 * ldx * ldx - ld2)
                + atome_astro::lbvh_rd_f32(q_xx, r)
                + rm * (3.0 * rdx * rdx - rd2));
            atome_astro::lbvh_wr_f32(
                q_yy, i,
                atome_astro::lbvh_rd_f32(q_yy, l)
                + lm * (3.0 * ldy * ldy - ld2)
                + atome_astro::lbvh_rd_f32(q_yy, r)
                + rm * (3.0 * rdy * rdy - rd2));
            atome_astro::lbvh_wr_f32(
                q_xy, i,
                atome_astro::lbvh_rd_f32(q_xy, l) + 3.0 * lm * ldx * ldy
                + atome_astro::lbvh_rd_f32(q_xy, r) + 3.0 * rm * rdx * rdy);
            atome_astro::lbvh_wr_f32(
                q_xz, i,
                atome_astro::lbvh_rd_f32(q_xz, l) + 3.0 * lm * ldx * ldz
                + atome_astro::lbvh_rd_f32(q_xz, r) + 3.0 * rm * rdx * rdz);
            atome_astro::lbvh_wr_f32(
                q_yz, i,
                atome_astro::lbvh_rd_f32(q_yz, l) + 3.0 * lm * ldy * ldz
                + atome_astro::lbvh_rd_f32(q_yz, r) + 3.0 * rm * rdy * rdz);
        }
        __syncthreads();
    }
}
