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
    const uint64_t c_i = ro_load(codes + i);
    const uint64_t c_j = ro_load(codes + j);
    if (c_i != c_j) {
        return lbvh_clz64(c_i ^ c_j);
    }
    const uint32_t idx_xor =
        static_cast<uint32_t>(i) ^ static_cast<uint32_t>(j);
    return 64 + lbvh_clz32(idx_xor);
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
    const int32_t d_pos =
        atome_astro::lbvh_delta(sorted_codes, n, ii, ii + 1);
    const int32_t d_neg =
        atome_astro::lbvh_delta(sorted_codes, n, ii, ii - 1);
    const int32_t dir = (d_pos > d_neg) ? 1 : -1;
    const int32_t d_min = (dir > 0) ? d_neg : d_pos;

    int32_t l_max = 2;
    while (atome_astro::lbvh_delta(sorted_codes, n, ii, ii + l_max * dir)
           > d_min) {
        l_max *= 2;
    }
    int32_t l = 0;
    for (int32_t t = l_max / 2; t >= 1; t /= 2) {
        if (atome_astro::lbvh_delta(
                sorted_codes, n, ii, ii + (l + t) * dir)
            > d_min) {
            l += t;
        }
    }
    const int32_t j = ii + l * dir;
    const int32_t first = (ii < j) ? ii : j;
    const int32_t last = (ii < j) ? j : ii;
    const int32_t d_node =
        atome_astro::lbvh_delta(sorted_codes, n, first, last);
    int32_t s = 0;
    int32_t step = last - first;
    do {
        step = (step + 1) / 2;
        if (first + s + step < last
            && atome_astro::lbvh_delta(
                   sorted_codes, n, first, first + s + step)
                   > d_node) {
            s += step;
        }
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
    const atome_astro::uint32_t i = atome_astro::ro_load(level_nodes + tid);
    if (i >= n - 1U) {
        return;
    }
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
