// SPDX-License-Identifier: MIT
// Self-contained header-free CUDA C++20 kernels: galaxy_tree.cu.
//   - galaxy_tree_accel: Barnes-Hut gravity via stackless DFS-preorder LBVH.
// Zero #include, zero atomicAdd, zero atan2, zero powf; zero local-memory
// stack frames; exact 0-ULP match with Rust CPU under --fmad=false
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

[[nodiscard]] __device__ __forceinline__ f64 astro_exp(const f64 x)
{
#ifdef __CUDACC__
    return exp(x);
#else
    return __builtin_exp(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64 astro_log(const f64 x)
{
#ifdef __CUDACC__
    return log(x);
#else
    return __builtin_log(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64 astro_cbrt(const f64 x)
{
#ifdef __CUDACC__
    return cbrt(x);
#else
    return __builtin_cbrt(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64
astro_bits_to_f64(const uint64_t bits)
{
#ifdef __CUDACC__
    return __longlong_as_double(static_cast<long long>(bits));
#else
    return __builtin_bit_cast(f64, bits);
#endif
}

[[nodiscard]] __device__ __forceinline__ uint64_t
astro_f64_to_bits(const f64 x)
{
#ifdef __CUDACC__
    return static_cast<uint64_t>(__double_as_longlong(x));
#else
    return __builtin_bit_cast(uint64_t, x);
#endif
}

}  // namespace atome_astro
#endif


#ifndef ATOME_ASTRO_CUDA_F32_BITS_DEFINED
#define ATOME_ASTRO_CUDA_F32_BITS_DEFINED
namespace atome_astro {

[[nodiscard]] __device__ __forceinline__ f32
astro_bits_to_f32(const uint32_t bits)
{
#ifdef __CUDACC__
    return __uint_as_float(bits);
#else
    return __builtin_bit_cast(f32, bits);
#endif
}

[[nodiscard]] __device__ __forceinline__ uint32_t
astro_f32_to_bits(const f32 x)
{
#ifdef __CUDACC__
    return __float_as_uint(x);
#else
    return __builtin_bit_cast(uint32_t, x);
#endif
}

}  // namespace atome_astro
#endif

// - constants section                                                     - //

#ifndef ATOME_ASTRO_CUDA_CONSTANTS_DEFINED
#define ATOME_ASTRO_CUDA_CONSTANTS_DEFINED
namespace atome_astro {

inline constexpr uint32_t kEmptyNode = 0xFFFFFFFFU;

}  // namespace atome_astro
#endif


// - kernels section                                                       - //

/*@
  context_everywhere n > 0 && blockDim.x == 256;
  requires \pointer(x, n, read)
        && \pointer(y, n, read)
        && \pointer(z, n, read)
        && \pointer(mass, n, read)
        && \pointer(ax, n, write)
        && \pointer(ay, n, write)
        && \pointer(az, n, write)
        && \pointer(pot, n, write)
        && \pointer(node_left, 2*n-1, read)
        && \pointer(node_skip, 2*n-1, read)
        && \pointer(node_mass, 2*n-1, read)
        && \pointer(node_com_x, 2*n-1, read)
        && \pointer(node_com_y, 2*n-1, read)
        && \pointer(node_com_z, 2*n-1, read)
        && \pointer(node_aabb_min_x, 2*n-1, read)
        && \pointer(node_aabb_min_y, 2*n-1, read)
        && \pointer(node_aabb_min_z, 2*n-1, read)
        && \pointer(node_aabb_max_x, 2*n-1, read)
        && \pointer(node_aabb_max_y, 2*n-1, read)
        && \pointer(node_aabb_max_z, 2*n-1, read)
        && \pointer(node_leaf_start, 2*n-1, read)
        && \pointer(node_leaf_count, 2*n-1, read)
        && \pointer(sorted_indices, n, read);
  ensures each thread i < n traverses the flat preorder LBVH stacklessly via
          node_left / node_skip (strictly increasing cursor) and writes
          disjoint slot i with zero races and zero stack frames;
@*/
extern "C" __global__ __launch_bounds__(256, 1) void galaxy_tree_accel(
    const atome_astro::f64* __restrict__ x,
    const atome_astro::f64* __restrict__ y,
    const atome_astro::f64* __restrict__ z,
    const atome_astro::f64* __restrict__ mass,
    atome_astro::f64* __restrict__ ax,
    atome_astro::f64* __restrict__ ay,
    atome_astro::f64* __restrict__ az,
    atome_astro::f64* __restrict__ pot,
    const atome_astro::uint32_t* __restrict__ node_left,
    const atome_astro::uint32_t* __restrict__ node_skip,
    const atome_astro::f64* __restrict__ node_mass,
    const atome_astro::f64* __restrict__ node_com_x,
    const atome_astro::f64* __restrict__ node_com_y,
    const atome_astro::f64* __restrict__ node_com_z,
    const atome_astro::f64* __restrict__ node_aabb_min_x,
    const atome_astro::f64* __restrict__ node_aabb_min_y,
    const atome_astro::f64* __restrict__ node_aabb_min_z,
    const atome_astro::f64* __restrict__ node_aabb_max_x,
    const atome_astro::f64* __restrict__ node_aabb_max_y,
    const atome_astro::f64* __restrict__ node_aabb_max_z,
    const atome_astro::uint32_t* __restrict__ node_leaf_start,
    const atome_astro::uint32_t* __restrict__ node_leaf_count,
    const atome_astro::uint32_t* __restrict__ sorted_indices,
    const atome_astro::f64      g_const,
    const atome_astro::f64      eps2,
    const atome_astro::f64      theta,
    const atome_astro::uint32_t n)
{
    const atome_astro::uint32_t tid = blockIdx.x * 256U + threadIdx.x;
    if (tid >= n) {
        return;
    }
    const atome_astro::uint32_t i =
        atome_astro::ro_load(sorted_indices + tid);

    const atome_astro::f64 xi = atome_astro::ro_load(x + i);
    const atome_astro::f64 yi = atome_astro::ro_load(y + i);
    const atome_astro::f64 zi = atome_astro::ro_load(z + i);
    const atome_astro::f64 theta2 = theta * theta;
    const bool force_exact = theta <= 0.0;

    atome_astro::f64 axi  = 0.0;
    atome_astro::f64 ayi  = 0.0;
    atome_astro::f64 azi  = 0.0;
    atome_astro::f64 poti = 0.0;

    atome_astro::uint32_t cur = 0U;
    const atome_astro::uint32_t n_nodes = 2U * n - 1U;

    while (cur != atome_astro::kEmptyNode && cur < n_nodes) {
        const atome_astro::uint32_t lc =
            atome_astro::ro_load(node_leaf_count + cur);
        const atome_astro::uint32_t skip =
            atome_astro::ro_load(node_skip + cur);

        if (lc > 0U) {
            const atome_astro::uint32_t start =
                atome_astro::ro_load(node_leaf_start + cur);
            for (atome_astro::uint32_t k = 0U; k < lc; ++k) {
                const atome_astro::uint32_t j =
                    atome_astro::ro_load(sorted_indices + start + k);
                if (j == i) {
                    continue;
                }
                const atome_astro::f64 xj = atome_astro::ro_load(x + j);
                const atome_astro::f64 yj = atome_astro::ro_load(y + j);
                const atome_astro::f64 zj = atome_astro::ro_load(z + j);
                const atome_astro::f64 mj = atome_astro::ro_load(mass + j);
                const atome_astro::f64 dx = xj - xi;
                const atome_astro::f64 dy = yj - yi;
                const atome_astro::f64 dz = zj - zi;
                const atome_astro::f64 r2 =
                    dx * dx + dy * dy + dz * dz + eps2;
                const atome_astro::f64 inv_r =
                    1.0 / atome_astro::astro_sqrt(r2);
                const atome_astro::f64 inv_r3 = inv_r * inv_r * inv_r;
                const atome_astro::f64 gm = g_const * mj;
                const atome_astro::f64 s = gm * inv_r3;
                axi  = axi + s * dx;
                ayi  = ayi + s * dy;
                azi  = azi + s * dz;
                poti = poti - gm * inv_r;
            }
            cur = skip;
            continue;
        }

        const atome_astro::f64 mx = atome_astro::ro_load(node_com_x + cur);
        const atome_astro::f64 my = atome_astro::ro_load(node_com_y + cur);
        const atome_astro::f64 mz = atome_astro::ro_load(node_com_z + cur);
        const atome_astro::f64 m  = atome_astro::ro_load(node_mass + cur);
        const atome_astro::f64 dx = mx - xi;
        const atome_astro::f64 dy = my - yi;
        const atome_astro::f64 dz = mz - zi;
        const atome_astro::f64 dist2 = dx * dx + dy * dy + dz * dz;

        const atome_astro::f64 minx =
            atome_astro::ro_load(node_aabb_min_x + cur);
        const atome_astro::f64 miny =
            atome_astro::ro_load(node_aabb_min_y + cur);
        const atome_astro::f64 minz =
            atome_astro::ro_load(node_aabb_min_z + cur);
        const atome_astro::f64 maxx =
            atome_astro::ro_load(node_aabb_max_x + cur);
        const atome_astro::f64 maxy =
            atome_astro::ro_load(node_aabb_max_y + cur);
        const atome_astro::f64 maxz =
            atome_astro::ro_load(node_aabb_max_z + cur);
        const atome_astro::f64 sx = maxx - minx;
        const atome_astro::f64 sy = maxy - miny;
        const atome_astro::f64 sz = maxz - minz;
        const atome_astro::f64 size =
            (sx > sy) ? ((sx > sz) ? sx : sz) : ((sy > sz) ? sy : sz);
        const atome_astro::f64 size_sq = size * size;

        const bool accept = !force_exact && dist2 > 0.0
                            && size_sq <= theta2 * dist2;

        if (accept) {
            const atome_astro::f64 r2 = dist2 + eps2;
            const atome_astro::f64 inv_r =
                1.0 / atome_astro::astro_sqrt(r2);
            const atome_astro::f64 inv_r3 = inv_r * inv_r * inv_r;
            const atome_astro::f64 gm = g_const * m;
            const atome_astro::f64 s = gm * inv_r3;
            axi  = axi + s * dx;
            ayi  = ayi + s * dy;
            azi  = azi + s * dz;
            poti = poti - gm * inv_r;
            cur  = skip;
        } else {
            cur = atome_astro::ro_load(node_left + cur);
        }
    }

    ax[i]  = axi;
    ay[i]  = ayi;
    az[i]  = azi;
    pot[i] = poti;
}

/*@
  context_everywhere n > 0 && blockDim.x == 256;
  requires \pointer(x_f32, n, read)
        && \pointer(y_f32, n, read)
        && \pointer(z_f32, n, read)
        && \pointer(m_f32, n, read)
        && \pointer(ax, n, write)
        && \pointer(ay, n, write)
        && \pointer(az, n, write)
        && \pointer(pot, n, write)
        && \pointer(node_left, 2*n-1, read)
        && \pointer(node_skip, 2*n-1, read)
        && \pointer(node_leaf_start, 2*n-1, read)
        && \pointer(node_leaf_count, 2*n-1, read)
        && \pointer(sorted_indices, n, read)
        && \pointer(n_min_x, 2*n-1, read)
        && \pointer(n_min_y, 2*n-1, read)
        && \pointer(n_min_z, 2*n-1, read)
        && \pointer(n_max_x, 2*n-1, read)
        && \pointer(n_max_y, 2*n-1, read)
        && \pointer(n_max_z, 2*n-1, read)
        && \pointer(n_com_x, 2*n-1, read)
        && \pointer(n_com_y, 2*n-1, read)
        && \pointer(n_com_z, 2*n-1, read)
        && \pointer(n_mass, 2*n-1, read)
        && \pointer(q_xx, 2*n-1, read)
        && \pointer(q_yy, 2*n-1, read)
        && \pointer(q_xy, 2*n-1, read)
        && \pointer(q_xz, 2*n-1, read)
        && \pointer(q_yz, 2*n-1, read);
  ensures mixed-precision f32-storage/f64-accum quadrupole Barnes-Hut gravity
          writing disjoint slot i with zero races and zero stack frames;
@*/
extern "C" __global__
__launch_bounds__(256, 2) void galaxy_tree_accel_quad_f32(
    const atome_astro::uint32_t* __restrict__ x_f32,
    const atome_astro::uint32_t* __restrict__ y_f32,
    const atome_astro::uint32_t* __restrict__ z_f32,
    const atome_astro::uint32_t* __restrict__ m_f32,
    atome_astro::f64* __restrict__ ax,
    atome_astro::f64* __restrict__ ay,
    atome_astro::f64* __restrict__ az,
    atome_astro::f64* __restrict__ pot,
    const atome_astro::uint32_t* __restrict__ node_left,
    const atome_astro::uint32_t* __restrict__ node_skip,
    const atome_astro::uint32_t* __restrict__ node_leaf_start,
    const atome_astro::uint32_t* __restrict__ node_leaf_count,
    const atome_astro::uint32_t* __restrict__ sorted_indices,
    const atome_astro::uint32_t* __restrict__ n_min_x,
    const atome_astro::uint32_t* __restrict__ n_min_y,
    const atome_astro::uint32_t* __restrict__ n_min_z,
    const atome_astro::uint32_t* __restrict__ n_max_x,
    const atome_astro::uint32_t* __restrict__ n_max_y,
    const atome_astro::uint32_t* __restrict__ n_max_z,
    const atome_astro::uint32_t* __restrict__ n_com_x,
    const atome_astro::uint32_t* __restrict__ n_com_y,
    const atome_astro::uint32_t* __restrict__ n_com_z,
    const atome_astro::uint32_t* __restrict__ n_mass,
    const atome_astro::uint32_t* __restrict__ q_xx,
    const atome_astro::uint32_t* __restrict__ q_yy,
    const atome_astro::uint32_t* __restrict__ q_xy,
    const atome_astro::uint32_t* __restrict__ q_xz,
    const atome_astro::uint32_t* __restrict__ q_yz,
    const atome_astro::f64      g_const,
    const atome_astro::f64      eps2,
    const atome_astro::f64      theta,
    const atome_astro::uint32_t n)
{
    using atome_astro::f64;
    using atome_astro::uint32_t;
    const uint32_t tid = blockIdx.x * 256U + threadIdx.x;
    if (tid >= n) {
        return;
    }
    const uint32_t i = atome_astro::ro_load(sorted_indices + tid);
    const f64 xi = static_cast<f64>(
        atome_astro::astro_bits_to_f32(atome_astro::ro_load(x_f32 + i)));
    const f64 yi = static_cast<f64>(
        atome_astro::astro_bits_to_f32(atome_astro::ro_load(y_f32 + i)));
    const f64 zi = static_cast<f64>(
        atome_astro::astro_bits_to_f32(atome_astro::ro_load(z_f32 + i)));
    const f64 theta2 = theta * theta;
    const bool force_exact = theta <= 0.0;

    f64 axi = 0.0, ayi = 0.0, azi = 0.0, poti = 0.0;
    uint32_t cur = 0U;
    const uint32_t nn = 2U * n - 1U;

    while (cur != atome_astro::kEmptyNode && cur < nn) {
        const uint32_t lc = atome_astro::ro_load(node_leaf_count + cur);
        const uint32_t skip = atome_astro::ro_load(node_skip + cur);
        if (lc > 0U) {
            const uint32_t st = atome_astro::ro_load(node_leaf_start + cur);
            for (uint32_t k = 0U; k < lc; ++k) {
                const uint32_t j =
                    atome_astro::ro_load(sorted_indices + st + k);
                if (j == i) {
                    continue;
                }
                const f64 dx = static_cast<f64>(atome_astro::astro_bits_to_f32(
                    atome_astro::ro_load(x_f32 + j))) - xi;
                const f64 dy = static_cast<f64>(atome_astro::astro_bits_to_f32(
                    atome_astro::ro_load(y_f32 + j))) - yi;
                const f64 dz = static_cast<f64>(atome_astro::astro_bits_to_f32(
                    atome_astro::ro_load(z_f32 + j))) - zi;
                const f64 mj = static_cast<f64>(atome_astro::astro_bits_to_f32(
                    atome_astro::ro_load(m_f32 + j)));
                const f64 r2 = dx * dx + dy * dy + dz * dz + eps2;
                const f64 inv_r = 1.0 / atome_astro::astro_sqrt(r2);
                const f64 inv_r3 = inv_r * inv_r * inv_r;
                const f64 gm = g_const * mj;
                const f64 s = gm * inv_r3;
                axi += s * dx;
                ayi += s * dy;
                azi += s * dz;
                poti -= gm * inv_r;
            }
            cur = skip;
            continue;
        }
        const f64 dx = static_cast<f64>(atome_astro::astro_bits_to_f32(
            atome_astro::ro_load(n_com_x + cur))) - xi;
        const f64 dy = static_cast<f64>(atome_astro::astro_bits_to_f32(
            atome_astro::ro_load(n_com_y + cur))) - yi;
        const f64 dz = static_cast<f64>(atome_astro::astro_bits_to_f32(
            atome_astro::ro_load(n_com_z + cur))) - zi;
        const f64 m = static_cast<f64>(atome_astro::astro_bits_to_f32(
            atome_astro::ro_load(n_mass + cur)));
        const f64 dist2 = dx * dx + dy * dy + dz * dz;
        const f64 sx = static_cast<f64>(atome_astro::astro_bits_to_f32(
            atome_astro::ro_load(n_max_x + cur)))
            - static_cast<f64>(atome_astro::astro_bits_to_f32(
                atome_astro::ro_load(n_min_x + cur)));
        const f64 sy = static_cast<f64>(atome_astro::astro_bits_to_f32(
            atome_astro::ro_load(n_max_y + cur)))
            - static_cast<f64>(atome_astro::astro_bits_to_f32(
                atome_astro::ro_load(n_min_y + cur)));
        const f64 sz = static_cast<f64>(atome_astro::astro_bits_to_f32(
            atome_astro::ro_load(n_max_z + cur)))
            - static_cast<f64>(atome_astro::astro_bits_to_f32(
                atome_astro::ro_load(n_min_z + cur)));
        const f64 size =
            (sx > sy) ? ((sx > sz) ? sx : sz) : ((sy > sz) ? sy : sz);
        const bool accept = !force_exact && dist2 > 0.0
                            && size * size <= theta2 * dist2;
        if (accept) {
            const f64 qxx = static_cast<f64>(atome_astro::astro_bits_to_f32(
                atome_astro::ro_load(q_xx + cur)));
            const f64 qyy = static_cast<f64>(atome_astro::astro_bits_to_f32(
                atome_astro::ro_load(q_yy + cur)));
            const f64 qxy = static_cast<f64>(atome_astro::astro_bits_to_f32(
                atome_astro::ro_load(q_xy + cur)));
            const f64 qxz = static_cast<f64>(atome_astro::astro_bits_to_f32(
                atome_astro::ro_load(q_xz + cur)));
            const f64 qyz = static_cast<f64>(atome_astro::astro_bits_to_f32(
                atome_astro::ro_load(q_yz + cur)));
            const f64 qzz = -(qxx + qyy);
            const f64 qx = qxx * dx + qxy * dy + qxz * dz;
            const f64 qy = qxy * dx + qyy * dy + qyz * dz;
            const f64 qz = qxz * dx + qyz * dy + qzz * dz;
            const f64 sq = dx * qx + dy * qy + dz * qz;
            const f64 r2 = dist2 + eps2;
            const f64 inv_r = 1.0 / atome_astro::astro_sqrt(r2);
            const f64 inv_r2 = inv_r * inv_r;
            const f64 inv_r3 = inv_r2 * inv_r;
            const f64 inv_r5 = inv_r3 * inv_r2;
            const f64 inv_r7 = inv_r5 * inv_r2;
            const f64 s = g_const * (m * inv_r3 + 2.5 * sq * inv_r7);
            const f64 gq5 = g_const * inv_r5;
            axi += s * dx - gq5 * qx;
            ayi += s * dy - gq5 * qy;
            azi += s * dz - gq5 * qz;
            poti -= g_const * (m * inv_r + 0.5 * sq * inv_r5);
            cur = skip;
        } else {
            cur = atome_astro::ro_load(node_left + cur);
        }
    }
    ax[i] = axi;
    ay[i] = ayi;
    az[i] = azi;
    pot[i] = poti;
}
