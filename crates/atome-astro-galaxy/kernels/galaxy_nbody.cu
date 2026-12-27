// SPDX-License-Identifier: MIT
// Self-contained header-free CUDA C++20 kernels: galaxy_nbody.cu.
//   - galaxy_direct_accel: strict ascending j=0..n softened gravity.
//   - galaxy_kick_drift:   KDK first half-kick + position drift.
//   - galaxy_kick_close:   KDK second half-kick + per-particle KE/PE lanes.
// Zero #include, zero atomicAdd, zero atan2, zero powf; exact 0-ULP match
// with Rust CPU under --fmad=false --ftz=false --prec-div=true
// --prec-sqrt=true.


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
        && \pointer(pot, n, write);
  ensures each thread i < n sums softened pairwise interactions in strict
          ascending j = 0..n order and writes disjoint slot i with zero races;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void galaxy_direct_accel(
    const atome_astro::f64* __restrict__ x,
    const atome_astro::f64* __restrict__ y,
    const atome_astro::f64* __restrict__ z,
    const atome_astro::f64* __restrict__ mass,
    atome_astro::f64* __restrict__ ax,
    atome_astro::f64* __restrict__ ay,
    atome_astro::f64* __restrict__ az,
    atome_astro::f64* __restrict__ pot,
    const atome_astro::f64      g_const,
    const atome_astro::f64      eps2,
    const atome_astro::uint32_t n)
{
    const atome_astro::uint32_t tid = threadIdx.x;
    const atome_astro::uint32_t i   = blockIdx.x * 256U + tid;
    const atome_astro::f64      xi  = (i < n) ? atome_astro::ro_load(x + i)
                                              : 0.0;
    const atome_astro::f64      yi  = (i < n) ? atome_astro::ro_load(y + i)
                                              : 0.0;
    const atome_astro::f64      zi  = (i < n) ? atome_astro::ro_load(z + i)
                                              : 0.0;
    atome_astro::f64            axi  = 0.0;
    atome_astro::f64            ayi  = 0.0;
    atome_astro::f64            azi  = 0.0;
    atome_astro::f64            poti = 0.0;

#ifdef __CUDACC__
    __shared__ atome_astro::f64 sx[256];
    __shared__ atome_astro::f64 sy[256];
    __shared__ atome_astro::f64 sz[256];
    __shared__ atome_astro::f64 sm[256];

    for (atome_astro::uint32_t tile = 0U; tile < n; tile += 256U) {
        const atome_astro::uint32_t rem      = n - tile;
        const atome_astro::uint32_t tile_len = (rem < 256U) ? rem : 256U;
        const atome_astro::uint32_t src      = tile + tid;
        if (tid < tile_len) {
            sx[tid] = atome_astro::ro_load(x + src);
            sy[tid] = atome_astro::ro_load(y + src);
            sz[tid] = atome_astro::ro_load(z + src);
            sm[tid] = atome_astro::ro_load(mass + src);
        }
        __syncthreads();

        if (i < n) {
            for (atome_astro::uint32_t k = 0U; k < tile_len; ++k) {
                const atome_astro::uint32_t j = tile + k;
                if (j == i) {
                    continue;
                }
                const atome_astro::f64 dx    = sx[k] - xi;
                const atome_astro::f64 dy    = sy[k] - yi;
                const atome_astro::f64 dz    = sz[k] - zi;
                const atome_astro::f64 r2    = dx * dx + dy * dy + dz * dz
                                               + eps2;
                const atome_astro::f64 inv_r = 1.0 / atome_astro::astro_sqrt(
                                                         r2);
                const atome_astro::f64 inv_r3 = inv_r * inv_r * inv_r;
                const atome_astro::f64 gm     = g_const * sm[k];
                const atome_astro::f64 s      = gm * inv_r3;
                axi                           = axi + s * dx;
                ayi                           = ayi + s * dy;
                azi                           = azi + s * dz;
                poti                          = poti - gm * inv_r;
            }
        }
        __syncthreads();
    }
#else
    if (i < n) {
        for (atome_astro::uint32_t j = 0U; j < n; ++j) {
            if (j == i) {
                continue;
            }
            const atome_astro::f64 dx     = atome_astro::ro_load(x + j) - xi;
            const atome_astro::f64 dy     = atome_astro::ro_load(y + j) - yi;
            const atome_astro::f64 dz     = atome_astro::ro_load(z + j) - zi;
            const atome_astro::f64 r2     = dx * dx + dy * dy + dz * dz + eps2;
            const atome_astro::f64 inv_r  = 1.0 / atome_astro::astro_sqrt(r2);
            const atome_astro::f64 inv_r3 = inv_r * inv_r * inv_r;
            const atome_astro::f64 gm     = g_const * atome_astro::ro_load(
                                                          mass + j);
            const atome_astro::f64 s      = gm * inv_r3;
            axi                           = axi + s * dx;
            ayi                           = ayi + s * dy;
            azi                           = azi + s * dz;
            poti                          = poti - gm * inv_r;
        }
    }
#endif

    if (i < n) {
        ax[i]  = axi;
        ay[i]  = ayi;
        az[i]  = azi;
        pot[i] = poti;
    }
}

/*@
  context_everywhere n > 0 && blockDim.x == 256;
  requires \pointer(x, n, write)
        && \pointer(y, n, write)
        && \pointer(z, n, write)
        && \pointer(vx, n, write)
        && \pointer(vy, n, write)
        && \pointer(vz, n, write)
        && \pointer(ax, n, read)
        && \pointer(ay, n, read)
        && \pointer(az, n, read);
  ensures each thread i < n applies KDK half-kick and drift exclusively to
          particle slot i with zero races;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void galaxy_kick_drift(
    atome_astro::f64* __restrict__ x,
    atome_astro::f64* __restrict__ y,
    atome_astro::f64* __restrict__ z,
    atome_astro::f64* __restrict__ vx,
    atome_astro::f64* __restrict__ vy,
    atome_astro::f64* __restrict__ vz,
    const atome_astro::f64* __restrict__ ax,
    const atome_astro::f64* __restrict__ ay,
    const atome_astro::f64* __restrict__ az,
    const atome_astro::f64      dt,
    const atome_astro::uint32_t n)
{
    const atome_astro::uint32_t i = blockIdx.x * 256U + threadIdx.x;
    if (i >= n) {
        return;
    }

    const atome_astro::f64 half_dt = 0.5 * dt;
    const atome_astro::f64 nvx     = vx[i] + half_dt * atome_astro::ro_load(
                                                           ax + i);
    const atome_astro::f64 nvy     = vy[i] + half_dt * atome_astro::ro_load(
                                                           ay + i);
    const atome_astro::f64 nvz     = vz[i] + half_dt * atome_astro::ro_load(
                                                           az + i);
    x[i]                           = x[i] + dt * nvx;
    y[i]                           = y[i] + dt * nvy;
    z[i]                           = z[i] + dt * nvz;
    vx[i]                          = nvx;
    vy[i]                          = nvy;
    vz[i]                          = nvz;
}

/*@
  context_everywhere n > 0 && blockDim.x == 256;
  requires \pointer(vx, n, write)
        && \pointer(vy, n, write)
        && \pointer(vz, n, write)
        && \pointer(ax, n, read)
        && \pointer(ay, n, read)
        && \pointer(az, n, read)
        && \pointer(mass, n, read)
        && \pointer(pot, n, read)
        && \pointer(ke_lane, n, write)
        && \pointer(pe_lane, n, write);
  ensures each thread i < n applies KDK closing half-kick and writes disjoint
          kinetic/potential energy lanes for slot i with zero races;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void galaxy_kick_close(
    atome_astro::f64* __restrict__ vx,
    atome_astro::f64* __restrict__ vy,
    atome_astro::f64* __restrict__ vz,
    const atome_astro::f64* __restrict__ ax,
    const atome_astro::f64* __restrict__ ay,
    const atome_astro::f64* __restrict__ az,
    const atome_astro::f64* __restrict__ mass,
    const atome_astro::f64* __restrict__ pot,
    atome_astro::f64* __restrict__ ke_lane,
    atome_astro::f64* __restrict__ pe_lane,
    const atome_astro::f64      dt,
    const atome_astro::uint32_t n)
{
    const atome_astro::uint32_t i = blockIdx.x * 256U + threadIdx.x;
    if (i >= n) {
        return;
    }

    const atome_astro::f64 half_dt = 0.5 * dt;
    const atome_astro::f64 nvx     = vx[i] + half_dt * atome_astro::ro_load(
                                                           ax + i);
    const atome_astro::f64 nvy     = vy[i] + half_dt * atome_astro::ro_load(
                                                           ay + i);
    const atome_astro::f64 nvz     = vz[i] + half_dt * atome_astro::ro_load(
                                                           az + i);
    vx[i]                          = nvx;
    vy[i]                          = nvy;
    vz[i]                          = nvz;
    const atome_astro::f64 m       = atome_astro::ro_load(mass + i);
    ke_lane[i]                     = 0.5 * m * (nvx * nvx + nvy * nvy
                                                + nvz * nvz);
    pe_lane[i]                     = 0.5 * m * atome_astro::ro_load(pot + i);
}
