// SPDX-License-Identifier: MIT
// Self-contained header-free CUDA C++20 kernels: stars_rt.cu.
//   - stars_tde_trace:         E1 lensed TDE debris stream + eccentric disk.
//   - stars_pulsar_trace:      E2 GR self-lensed oblate millisecond pulsar.
//   - stars_photosphere_trace: E3 3D stellar photosphere, spots & loops.
//   - stars_supernova_trace:   E4 Type Ia W7 & GW170817 kilonova ejecta.
// Zero #include, zero atomicAdd, zero atan2, zero powf; exact 0-ULP match with
// Rust CPU under --fmad=false --ftz=false --prec-div=true --prec-sqrt=true.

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

#ifndef ATOME_ASTRO_STARS_MATH_DEFINED
#define ATOME_ASTRO_STARS_MATH_DEFINED
namespace atome_astro {

template <class T>
[[nodiscard]] __device__ __forceinline__ T s_ro_load(const T* ptr)
{
#ifdef __CUDACC__
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

[[nodiscard]] __device__ __forceinline__ f64 s_abs(const f64 x)
{
#ifdef __CUDACC__
    return fabs(x);
#else
    return __builtin_fabs(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64 s_sqrt(const f64 x)
{
#ifdef __CUDACC__
    return sqrt(x);
#else
    return __builtin_sqrt(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64 s_exp(const f64 x)
{
#ifdef __CUDACC__
    return exp(x);
#else
    return __builtin_exp(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64 s_log(const f64 x)
{
#ifdef __CUDACC__
    return log(x);
#else
    return __builtin_log(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64 s_sin(const f64 x)
{
#ifdef __CUDACC__
    return sin(x);
#else
    return __builtin_sin(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64 s_cos(const f64 x)
{
#ifdef __CUDACC__
    return cos(x);
#else
    return __builtin_cos(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64 s_acos(const f64 x)
{
#ifdef __CUDACC__
    return acos(x);
#else
    return __builtin_acos(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64 s_max(const f64 a, const f64 b)
{
    return (a > b) ? a : b;
}

[[nodiscard]] __device__ __forceinline__ f64 s_min(const f64 a, const f64 b)
{
    return (a < b) ? a : b;
}

[[nodiscard]] __device__ __forceinline__ f64 s_clamp(
    const f64 x,
    const f64 lo,
    const f64 hi)
{
    return s_min(s_max(x, lo), hi);
}

[[nodiscard]] __device__ __forceinline__ f64 s_dot3(
    const f64 ax,
    const f64 ay,
    const f64 az,
    const f64 bx,
    const f64 by,
    const f64 bz)
{
    return ax * bx + ay * by + az * bz;
}

__device__ __forceinline__ void s_norm3(
    const f64 vx,
    const f64 vy,
    const f64 vz,
    f64& ox,
    f64& oy,
    f64& oz)
{
    const f64 l = s_sqrt(vx * vx + vy * vy + vz * vz);
    if (l > 1.0e-15) {
        ox = vx / l;
        oy = vy / l;
        oz = vz / l;
    } else {
        ox = 0.0;
        oy = 0.0;
        oz = 1.0;
    }
}

__device__ __forceinline__ void s_cross3(
    const f64 ax,
    const f64 ay,
    const f64 az,
    const f64 bx,
    const f64 by,
    const f64 bz,
    f64& ox,
    f64& oy,
    f64& oz)
{
    ox = ay * bz - az * by;
    oy = az * bx - ax * bz;
    oz = ax * by - ay * bx;
}

[[nodiscard]] __device__ __forceinline__ f64 s_hash_u01(uint64_t x)
{
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31U);
    return static_cast<f64>(static_cast<uint32_t>(x >> 40U))
           * (1.0 / 16777216.0);
}

[[nodiscard]] __device__ __forceinline__ f64 s_floor(const f64 x)
{
#ifdef __CUDACC__
    return floor(x);
#else
    return __builtin_floor(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64 s_hash_f64_lat(
    const f64 fx,
    const f64 fy,
    const f64 fz)
{
    const f64 cx = fx + 0.0;
    const f64 cy = fy + 0.0;
    const f64 cz = fz + 0.0;
#ifdef __CUDACC__
    const uint64_t bx = static_cast<uint64_t>(__double_as_longlong(cx));
    const uint64_t by = static_cast<uint64_t>(__double_as_longlong(cy));
    const uint64_t bz = static_cast<uint64_t>(__double_as_longlong(cz));
#else
    uint64_t bx = 0ULL;
    uint64_t by = 0ULL;
    uint64_t bz = 0ULL;
    __builtin_memcpy(&bx, &cx, sizeof(bx));
    __builtin_memcpy(&by, &cy, sizeof(by));
    __builtin_memcpy(&bz, &cz, sizeof(bz));
#endif
    uint64_t h = (bx * 0x9E3779B97F4A7C15ULL)
                 ^ (by * 0xBF58476D1CE4E5B9ULL)
                 ^ (bz * 0x94D049BB133111EBULL);
    h = (h ^ (h >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    h = (h ^ (h >> 27U)) * 0x94D049BB133111EBULL;
    h = h ^ (h >> 31U);
    return static_cast<f64>(static_cast<uint32_t>(h >> 40U))
           * (1.0 / 16777216.0);
}

#ifdef __CUDACC__
[[nodiscard]] __device__ __noinline__ f64
#else
[[nodiscard]] inline f64
#endif
s_vnoise3(
    const f64 x,
    const f64 y,
    const f64 z)
{
    const f64 ix = s_floor(x);
    const f64 iy = s_floor(y);
    const f64 iz = s_floor(z);
    const f32 fx = static_cast<f32>(x - ix);
    const f32 fy = static_cast<f32>(y - iy);
    const f32 fz = static_cast<f32>(z - iz);
    const f32 ux = fx * fx * (3.0f - 2.0f * fx);
    const f32 uy = fy * fy * (3.0f - 2.0f * fy);
    const f32 uz = fz * fz * (3.0f - 2.0f * fz);
    const f64 ix1 = ix + 1.0;
    const f64 iy1 = iy + 1.0;
    const f64 iz1 = iz + 1.0;
    const f32 c000 = static_cast<f32>(s_hash_f64_lat(ix, iy, iz));
    const f32 c100 = static_cast<f32>(s_hash_f64_lat(ix1, iy, iz));
    const f32 c010 = static_cast<f32>(s_hash_f64_lat(ix, iy1, iz));
    const f32 c110 = static_cast<f32>(s_hash_f64_lat(ix1, iy1, iz));
    const f32 c001 = static_cast<f32>(s_hash_f64_lat(ix, iy, iz1));
    const f32 c101 = static_cast<f32>(s_hash_f64_lat(ix1, iy, iz1));
    const f32 c011 = static_cast<f32>(s_hash_f64_lat(ix, iy1, iz1));
    const f32 c111 = static_cast<f32>(s_hash_f64_lat(ix1, iy1, iz1));
    const f32 x00 = c000 + (c100 - c000) * ux;
    const f32 x10 = c010 + (c110 - c010) * ux;
    const f32 x01 = c001 + (c101 - c001) * ux;
    const f32 x11 = c011 + (c111 - c011) * ux;
    const f32 y0 = x00 + (x10 - x00) * uy;
    const f32 y1 = x01 + (x11 - x01) * uy;
    return static_cast<f64>(y0 + (y1 - y0) * uz);
}

#ifdef __CUDACC__
[[nodiscard]] __device__ __noinline__ f64
#else
[[nodiscard]] inline f64
#endif
s_fbm_vnoise3(
    const f64 x,
    const f64 y,
    const f64 z)
{
    const f64 n1 = s_vnoise3(x, y, z);
    const f64 n2 = s_vnoise3(
        x * 2.03 + 7.1, y * 2.03 - 3.7, z * 2.03 + 5.3);
    const f64 n3 = s_vnoise3(
        x * 4.11 - 2.9, y * 4.11 + 8.3, z * 4.11 - 4.7);
    return (0.56 * n1 + 0.30 * n2 + 0.14 * n3) * 2.0 - 1.0;
}

#ifdef __CUDACC__
[[nodiscard]] __device__ __noinline__ f64
#else
[[nodiscard]] inline f64
#endif
s_fbm_vnoise3_fine(
    const f64 x,
    const f64 y,
    const f64 z)
{
    const f64 base = s_fbm_vnoise3(x, y, z);
    const f64 hi = s_fbm_vnoise3(
        x * 7.85 + 11.4, y * 7.85 - 6.8, z * 7.85 + 3.9);
    return (base + 0.24 * hi) / 1.24;
}

[[nodiscard]] __device__ __forceinline__ f64 s_bits_to_f64(
    const uint64_t bits)
{
#ifdef __CUDACC__
    return __longlong_as_double(static_cast<long long>(bits));
#else
    return __builtin_bit_cast(f64, bits);
#endif
}

[[nodiscard]] __device__ __forceinline__ uint64_t s_f64_to_bits(
    const f64 x)
{
#ifdef __CUDACC__
    return static_cast<uint64_t>(__double_as_longlong(x));
#else
    return __builtin_bit_cast(uint64_t, x);
#endif
}

[[nodiscard]] __device__ __forceinline__ uint64_t s_sky_splitmix64(
    uint64_t z)
{
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}

[[nodiscard]] __device__ __forceinline__ f64 s_sky_u01(const uint64_t w)
{
    const uint64_t bits = 0x3FF0000000000000ULL + (w / 4096ULL);
    return s_bits_to_f64(bits) - 1.0;
}

[[nodiscard]] __device__ __forceinline__ f64 s_sky_smoothstep(
    const f64 e0,
    const f64 e1,
    const f64 x)
{
    const f64 t = s_clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

__device__ __forceinline__ void s_sky_noise_cell(
    const f64 v,
    uint32_t& out_idx,
    f64& out_frac)
{
    const f64 t = s_clamp(v + 32768.0, 0.0, 65534.0);
    const f64 fl = s_floor(t);
    const f64 biased = fl + 4503599627370496.0;
    out_idx = static_cast<uint32_t>(s_f64_to_bits(biased) & 0xFFFFULL);
    out_frac = t - fl;
}

[[nodiscard]] __device__ __forceinline__ f64 s_sky_hash_corner(
    const uint32_t ix,
    const uint32_t iy,
    const uint32_t iz,
    const uint64_t seed)
{
    const uint64_t h = (static_cast<uint64_t>(ix) * 0x9E3779B97F4A7C15ULL)
                       ^ (static_cast<uint64_t>(iy) * 0xBF58476D1CE4E5B9ULL)
                       ^ (static_cast<uint64_t>(iz) * 0x94D049BB133111EBULL)
                       ^ seed;
    return s_sky_u01(s_sky_splitmix64(h));
}

[[nodiscard]] __device__ __forceinline__ f64 s_sky_val_noise3(
    const f64 x,
    const f64 y,
    const f64 z,
    const uint64_t seed)
{
    uint32_t ix = 0U, iy = 0U, iz = 0U;
    f64 fx = 0.0, fy = 0.0, fz = 0.0;
    s_sky_noise_cell(x, ix, fx);
    s_sky_noise_cell(y, iy, fy);
    s_sky_noise_cell(z, iz, fz);
    const f64 ux = fx * fx * (3.0 - 2.0 * fx);
    const f64 uy = fy * fy * (3.0 - 2.0 * fy);
    const f64 uz = fz * fz * (3.0 - 2.0 * fz);
    f64 acc_z = 0.0;
    for (uint32_t dz = 0U; dz < 2U; ++dz) {
        const f64 wz = (dz == 0U) ? (1.0 - uz) : uz;
        f64 acc_y = 0.0;
        for (uint32_t dy = 0U; dy < 2U; ++dy) {
            const f64 wy = (dy == 0U) ? (1.0 - uy) : uy;
            const f64 c0 = s_sky_hash_corner(ix, iy + dy, iz + dz, seed);
            const f64 c1 = s_sky_hash_corner(
                ix + 1U, iy + dy, iz + dz, seed);
            acc_y = acc_y + wy * (c0 + (c1 - c0) * ux);
        }
        acc_z = acc_z + wz * acc_y;
    }
    return s_clamp(acc_z, 0.0, 1.0);
}

[[nodiscard]] __device__ __forceinline__ f64 s_sky_fbm3(
    const f64 x,
    const f64 y,
    const f64 z,
    const uint64_t seed,
    const uint32_t octaves)
{
    f64 sum = 0.0, norm = 0.0, amp = 0.5;
    f64 px = x, py = y, pz = z;
    uint64_t s = seed;
    const uint32_t cnt = (octaves < 4U) ? octaves : 4U;
    for (uint32_t i = 0U; i < cnt; ++i) {
        sum = sum + amp * s_sky_val_noise3(px, py, pz, s);
        norm = norm + amp;
        px = px * 2.03 + 17.3;
        py = py * 2.03 - 11.7;
        pz = pz * 2.03 + 23.1;
        s = s + 0x9E3779B97F4A7C15ULL;
        amp = amp * 0.5;
    }
    return (norm > 0.0) ? s_clamp(sum / norm, 0.0, 1.0) : 0.0;
}

__device__ __forceinline__ void s_sky_star_cell(
    const f64 t,
    const uint32_t gn,
    uint32_t& out_idx,
    f64& out_frac)
{
    uint32_t lo = 0U, hi = gn;
    while (lo + 1U < hi) {
        const uint32_t mid = (lo + hi) / 2U;
        if (t >= static_cast<f64>(mid)) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    out_idx = lo;
    out_frac = t - static_cast<f64>(lo);
}

__device__ __forceinline__ void s_sky_cube_proj(
    const f64 du,
    const f64 dv,
    const f64 dw,
    uint64_t& face,
    f64& uf,
    f64& vf)
{
    const f64 au = s_abs(du), av = s_abs(dv), aw = s_abs(dw);
    if (au >= av && au >= aw) {
        const f64 inv = (au > 0.0) ? (1.0 / au) : 0.0;
        if (du >= 0.0) {
            face = 0ULL; uf = dv * inv; vf = dw * inv;
        } else {
            face = 1ULL; uf = (-dv) * inv; vf = dw * inv;
        }
    } else if (av >= aw) {
        const f64 inv = (av > 0.0) ? (1.0 / av) : 0.0;
        if (dv >= 0.0) {
            face = 2ULL; uf = du * inv; vf = dw * inv;
        } else {
            face = 3ULL; uf = (-du) * inv; vf = dw * inv;
        }
    } else {
        const f64 inv = (aw > 0.0) ? (1.0 / aw) : 0.0;
        if (dw >= 0.0) {
            face = 4ULL; uf = du * inv; vf = dv * inv;
        } else {
            face = 5ULL; uf = (-du) * inv; vf = dv * inv;
        }
    }
}

__device__ __forceinline__ void s_sky_cube_unproj(
    const uint64_t face,
    const f64 uf,
    const f64 vf,
    f64& ox,
    f64& oy,
    f64& oz)
{
    f64 x = 0.0, y = 0.0, z = 0.0;
    if (face == 0ULL) {
        x = 1.0; y = uf; z = vf;
    } else if (face == 1ULL) {
        x = -1.0; y = -uf; z = vf;
    } else if (face == 2ULL) {
        x = uf; y = 1.0; z = vf;
    } else if (face == 3ULL) {
        x = -uf; y = -1.0; z = vf;
    } else if (face == 4ULL) {
        x = uf; y = vf; z = 1.0;
    } else {
        x = -uf; y = vf; z = -1.0;
    }
    const f64 inv = 1.0 / s_sqrt(x * x + y * y + z * z);
    ox = x * inv; oy = y * inv; oz = z * inv;
}

__device__ __forceinline__ void s_sky_spectral_rgb(
    const f64 tint,
    f64& tr,
    f64& tg,
    f64& tb)
{
    if (tint < 0.06) {
        tr = 0.66; tg = 0.80; tb = 1.00;
    } else if (tint < 0.20) {
        tr = 0.88; tg = 0.93; tb = 1.00;
    } else if (tint < 0.42) {
        tr = 1.00; tg = 0.97; tb = 0.90;
    } else if (tint < 0.66) {
        tr = 1.00; tg = 0.91; tb = 0.74;
    } else if (tint < 0.86) {
        tr = 1.00; tg = 0.76; tb = 0.48;
    } else {
        tr = 1.00; tg = 0.52; tb = 0.30;
    }
}

__device__ __forceinline__ void s_sky_star_layer(
    const f64 du, const f64 dv, const f64 dw,
    const uint64_t face, const f64 uf, const f64 vf,
    const uint32_t gn, const uint64_t seed, const f64 pth,
    const f64 rc, const f64 cut2, const f64 bb, const f64 bs,
    const uint32_t mpw, const f64 hst, const f64 mgn,
    f64& or_, f64& og_, f64& ob_)
{
    const f64 gnf = static_cast<f64>(gn);
    uint32_t ix0 = 0U, iy0 = 0U;
    f64 fx0 = 0.0, fy0 = 0.0;
    s_sky_star_cell((uf + 1.0) * 0.5 * gnf, gn, ix0, fx0);
    s_sky_star_cell((vf + 1.0) * 0.5 * gnf, gn, iy0, fy0);
    const f64 span = 1.0 - 2.0 * mgn;
    const f64 ic2 = 1.0 / (rc * rc);
    const f64 ih2 = 1.0 / (1.3e-3 * 1.3e-3);
    or_ = 0.0; og_ = 0.0; ob_ = 0.0;
    for (uint32_t oy = 0U; oy < 3U; ++oy) {
        if ((oy == 0U && iy0 == 0U) || (oy == 2U && iy0 + 1U >= gn)) {
            continue;
        }
        const uint32_t iy = iy0 + oy - 1U;
        for (uint32_t ox = 0U; ox < 3U; ++ox) {
            if ((ox == 0U && ix0 == 0U) || (ox == 2U && ix0 + 1U >= gn)) {
                continue;
            }
            const uint32_t ix = ix0 + ox - 1U;
            const uint64_t key = (face << 40U)
                ^ (static_cast<uint64_t>(ix) << 20U)
                ^ static_cast<uint64_t>(iy) ^ seed;
            if (s_sky_u01(s_sky_splitmix64(key)) >= pth) {
                continue;
            }
            const f64 cx = mgn + span * s_sky_u01(
                s_sky_splitmix64(key + 0x9E3779B97F4A7C15ULL));
            const f64 cy = mgn + span * s_sky_u01(
                s_sky_splitmix64(key + 0x3C6EF372FE94F82AULL));
            const f64 su = 2.0 * (static_cast<f64>(ix) + cx) / gnf - 1.0;
            const f64 sv = 2.0 * (static_cast<f64>(iy) + cy) / gnf - 1.0;
            f64 sx = 0.0, sy = 0.0, sz = 0.0;
            s_sky_cube_unproj(face, su, sv, sx, sy, sz);
            const f64 dx = du - sx, dy = dv - sy, dz = dw - sz;
            const f64 ch2 = dx * dx + dy * dy + dz * dz;
            if (ch2 >= cut2) {
                continue;
            }
            const uint64_t h3 = s_sky_splitmix64(
                key + 0xDA866D2B7DE0743FULL);
            const f64 mu = s_sky_u01(h3);
            f64 mpow = 0.0;
            if (mpw == 2U) {
                mpow = mu * mu;
            } else if (mpw == 3U) {
                mpow = mu * mu * mu;
            } else {
                const f64 m2 = mu * mu;
                mpow = m2 * m2;
            }
            const f64 mag = bb + bs * mpow;
            const f64 core = s_exp(-ch2 * ic2);
            const f64 halo = (hst > 0.0) ? (hst * s_exp(-ch2 * ih2)) : 0.0;
            const f64 w = mag * (core + halo);
            f64 tr = 0.0, tg = 0.0, tb = 0.0;
            s_sky_spectral_rgb(s_sky_u01(s_sky_splitmix64(h3)), tr, tg, tb);
            or_ = or_ + w * tr;
            og_ = og_ + w * tg;
            ob_ = ob_ + w * tb;
        }
    }
}

__device__ __forceinline__ void s_sky_galaxy_layer(
    const f64 du, const f64 dv, const f64 dw,
    const uint64_t face, const f64 uf, const f64 vf,
    f64& or_, f64& og_, f64& ob_)
{
    const uint32_t gn = 32U;
    const f64 gnf = 32.0;
    uint32_t ix0 = 0U, iy0 = 0U;
    f64 fx0 = 0.0, fy0 = 0.0;
    s_sky_star_cell((uf + 1.0) * 0.5 * gnf, gn, ix0, fx0);
    s_sky_star_cell((vf + 1.0) * 0.5 * gnf, gn, iy0, fy0);
    const f64 mgn = 0.22;
    const f64 span = 1.0 - 2.0 * mgn;
    const f64 tau = 6.283185307179586476925286766559;
    or_ = 0.0; og_ = 0.0; ob_ = 0.0;
    for (uint32_t oy = 0U; oy < 3U; ++oy) {
        if ((oy == 0U && iy0 == 0U) || (oy == 2U && iy0 + 1U >= gn)) {
            continue;
        }
        const uint32_t iy = iy0 + oy - 1U;
        for (uint32_t ox = 0U; ox < 3U; ++ox) {
            if ((ox == 0U && ix0 == 0U) || (ox == 2U && ix0 + 1U >= gn)) {
                continue;
            }
            const uint32_t ix = ix0 + ox - 1U;
            const uint64_t key = (face << 40U)
                ^ (static_cast<uint64_t>(ix) << 20U)
                ^ static_cast<uint64_t>(iy) ^ 0x47414C4158593031ULL;
            if (s_sky_u01(s_sky_splitmix64(key)) >= 0.055) {
                continue;
            }
            const f64 cx = mgn + span * s_sky_u01(
                s_sky_splitmix64(key + 0x9E3779B97F4A7C15ULL));
            const f64 cy = mgn + span * s_sky_u01(
                s_sky_splitmix64(key + 0x3C6EF372FE94F82AULL));
            const f64 su = 2.0 * (static_cast<f64>(ix) + cx) / gnf - 1.0;
            const f64 sv = 2.0 * (static_cast<f64>(iy) + cy) / gnf - 1.0;
            f64 gx = 0.0, gy = 0.0, gz = 0.0;
            s_sky_cube_unproj(face, su, sv, gx, gy, gz);
            const f64 dx = du - gx, dy = dv - gy, dz = dw - gz;
            if (dx * dx + dy * dy + dz * dz >= 3.7e-5) {
                continue;
            }
            const uint64_t h3 = s_sky_splitmix64(
                key + 0xDA866D2B7DE0743FULL);
            const uint64_t h4 = s_sky_splitmix64(h3);
            const uint64_t h5 = s_sky_splitmix64(h4);
            const f64 rg = 6.5e-4 + 7.0e-4 * s_sky_u01(h3);
            const f64 q = 0.26 + 0.42 * s_sky_u01(h4);
            const f64 ang = tau * s_sky_u01(h5);
            const f64 ca = s_cos(ang), sa = s_sin(ang);
            f64 t1x = 0.0, t1y = 0.0, t1z = 0.0;
            if (s_abs(gy) < 0.9) {
                const f64 inv = 1.0 / s_sqrt(gz * gz + gx * gx);
                t1x = -gz * inv; t1z = gx * inv;
            } else {
                const f64 inv = 1.0 / s_sqrt(gz * gz + gy * gy);
                t1y = gz * inv; t1z = -gy * inv;
            }
            const f64 t2x = gy * t1z - gz * t1y;
            const f64 t2y = gz * t1x - gx * t1z;
            const f64 t2z = gx * t1y - gy * t1x;
            const f64 px = dx * t1x + dy * t1y + dz * t1z;
            const f64 py = dx * t2x + dy * t2y + dz * t2z;
            const f64 rx = px * ca - py * sa;
            const f64 ry = (px * sa + py * ca) / q;
            const f64 re = s_sqrt(rx * rx + ry * ry);
            if (re > 4.5 * rg) {
                continue;
            }
            const f64 nr = re / rg;
            const f64 prof = 0.35 * s_exp(-nr) + 0.65 * s_exp(-3.5 * nr);
            const f64 bru = s_sky_u01(s_sky_splitmix64(h5));
            const f64 mag = (0.16 + 0.24 * bru * bru) * prof;
            const bool el = s_sky_u01(s_sky_splitmix64(h5 + 17ULL)) < 0.55;
            or_ = or_ + mag * (el ? 1.00 : 0.78);
            og_ = og_ + mag * (el ? 0.86 : 0.88);
            ob_ = ob_ + mag * (el ? 0.66 : 1.00);
        }
    }
}

#ifdef __CUDACC__
__device__ __noinline__ void
#else
inline void
#endif
s_astro_sky_rgb(
    const f64 du, const f64 dv, const f64 dw,
    f64& or_, f64& og_, f64& ob_)
{
    const f64 gnx = -0.22000000000000003;
    const f64 gny = 0.8200000000000001;
    const f64 gnz = 0.5283937925449164;
    const f64 gcx = -0.7767958702084138;
    const f64 gcy = 0.18038865550441702;
    const f64 gcz = -0.6033639937819143;
    const f64 glat = du * gnx + dv * gny + dw * gnz;
    const f64 glat2 = glat * glat;
    const f64 mwb = s_exp(-16.0 * glat2);
    const f64 mwc = s_exp(-64.0 * glat2);
    const f64 gdot = s_clamp(du * gcx + dv * gcy + dw * gcz, 0.0, 1.0);
    const f64 bulge = s_exp(-3.2 * (1.0 - gdot));
    const f64 cfbm = s_sky_fbm3(
        du * 3.4, dv * 3.4, dw * 3.4, 0x4D494C4B59574159ULL, 4U);
    const f64 dfbm = s_sky_fbm3(
        du * 7.2 + 0.45 * cfbm, dv * 7.2 - 0.35 * cfbm,
        dw * 7.2 + 0.25 * cfbm, 0x4455535452494654ULL, 4U);
    const f64 dmask = s_sky_smoothstep(0.40, 0.68, dfbm)
                      * s_exp(-80.0 * glat2);
    const f64 dtr = 1.0 - 0.90 * dmask;
    const f64 cld = (0.06 + 1.85 * cfbm * cfbm * cfbm)
                    * (0.42 * mwb + 0.90 * mwc);
    const f64 ww = bulge, cw = 1.0 - 0.55 * bulge;
    const f64 mwr = (0.095 * ww + 0.018 * cw) * cld * dtr
                    * (1.0 + 0.28 * dmask);
    const f64 mwg = (0.068 * ww + 0.032 * cw) * cld * dtr;
    const f64 mwb_c = (0.040 * ww + 0.068 * cw) * cld * dtr
                      * (1.0 - 0.22 * dmask);
    const f64 nfbm = s_sky_fbm3(
        du * 5.6 - 4.1, dv * 5.6 + 2.7, dw * 5.6 - 1.9,
        0x4E4542554C413031ULL, 3U);
    const f64 ha = s_sky_smoothstep(0.66, 0.87, nfbm) * mwb * dtr;
    const f64 o3 = s_sky_smoothstep(0.64, 0.85, 1.0 - nfbm)
                   * s_sky_smoothstep(0.48, 0.82, cfbm) * mwb * dtr;
    or_ = 0.00018 + mwr + 0.052 * ha + 0.010 * o3;
    og_ = 0.00024 + mwg + 0.012 * ha + 0.028 * o3;
    ob_ = 0.00055 + mwb_c + 0.020 * ha + 0.055 * o3;
    uint64_t face = 0ULL;
    f64 uf = 0.0, vf = 0.0;
    s_sky_cube_proj(du, dv, dw, face, uf, vf);
    f64 s0r = 0.0, s0g = 0.0, s0b = 0.0;
    s_sky_star_layer(du, dv, dw, face, uf, vf, 48U,
        0xA5A5123456789ABCULL, 0.085, 2.8e-4, 1.8e-5, 0.95, 5.5,
        4U, 0.055, 0.22, s0r, s0g, s0b);
    f64 s1r = 0.0, s1g = 0.0, s1b = 0.0;
    s_sky_star_layer(du, dv, dw, face, uf, vf, 128U,
        0x5A5AFEDCBA987654ULL, 0.16 + 0.14 * mwb, 1.65e-4, 1.2e-6,
        0.30, 1.65, 3U, 0.0, 0.20, s1r, s1g, s1b);
    f64 s2r = 0.0, s2g = 0.0, s2b = 0.0;
    s_sky_star_layer(du, dv, dw, face, uf, vf, 320U,
        0x3C3C0F0F12345555ULL, 0.14 + 0.46 * mwb, 1.05e-4, 4.5e-7,
        0.14, 0.72, 3U, 0.0, 0.22, s2r, s2g, s2b);
    f64 s3r = 0.0, s3g = 0.0, s3b = 0.0;
    s_sky_star_layer(du, dv, dw, face, uf, vf, 768U,
        0xC3C3F0F08765AAAAULL, 0.08 + 0.62 * mwb, 5.8e-5, 1.4e-7,
        0.07, 0.32, 2U, 0.0, 0.25, s3r, s3g, s3b);
    const f64 d1 = 1.0 - 0.55 * dmask;
    const f64 d2 = 1.0 - 0.78 * dmask;
    const f64 d3 = 1.0 - 0.85 * dmask;
    or_ = or_ + (s0r + d1 * s1r + d2 * s2r + d3 * s3r);
    og_ = og_ + (s0g + d1 * s1g + d2 * s2g + d3 * s3g);
    ob_ = ob_ + (s0b + d1 * s1b + d2 * s2b + d3 * s3b);
    if (dmask < 0.45) {
        f64 gr = 0.0, gg = 0.0, gb = 0.0;
        s_sky_galaxy_layer(du, dv, dw, face, uf, vf, gr, gg, gb);
        const f64 gat = 1.0 - dmask / 0.45;
        or_ = or_ + gat * gr;
        og_ = og_ + gat * gg;
        ob_ = ob_ + gat * gb;
    }
}

[[nodiscard]] __device__ __forceinline__ f64 s_trig_fbm3(
    const f64 x,
    const f64 y,
    const f64 z)
{
    const f64 a = s_sin(x * 1.7 + y * 2.3 - z * 1.9)
                  * s_cos(z * 1.5 - x * 2.1 + y * 0.8);
    const f64 b = s_sin(x * 3.9 - y * 3.1 + z * 4.3)
                  * s_cos(y * 3.7 + z * 2.9 + x * 1.3);
    const f64 c = s_sin(x * 7.8 + y * 8.2 - z * 7.1)
                  * s_cos(z * 8.5 - x * 6.9 - y * 3.2);
    return 0.55 * a + 0.30 * b + 0.15 * c;
}

__device__ __forceinline__ void s_blackbody_tint(
    const f64 temp_k,
    f64& rr,
    f64& gg,
    f64& bb)
{
    const f64 t = s_min(s_max(temp_k, 1200.0), 80000.0) * 0.01;
    if (t <= 66.0) {
        rr = 1.0;
        gg = s_clamp(0.390081578 * s_log(t) - 0.631841444, 0.0, 1.0);
    } else {
        const f64 u = s_max(t - 60.0, 1.0);
        rr = s_clamp(
            1.292936186 * s_exp(s_log(u) * -0.1332047592), 0.0, 1.0);
        gg = s_clamp(
            1.129890861 * s_exp(s_log(u) * -0.0755148492), 0.0, 1.0);
    }
    if (t >= 66.0) {
        bb = 1.0;
    } else if (t <= 19.0) {
        bb = 0.0;
    } else {
        bb = s_clamp(0.543206789 * s_log(t - 10.0) - 1.196254089, 0.0, 1.0);
    }
}

#ifdef __CUDACC__
[[nodiscard]] __device__ __noinline__ f64
#else
[[nodiscard]] inline f64
#endif
s_roman_psf_12(
    const f64 dx,
    const f64 dy,
    const f64 spike_w,
    const f64 inv_decay)
{
    const f64 rc[6] = {
        0.9335804264972017,  0.7771459614569709,
        0.1564344650402309, -0.1564344650402309,
       -0.7771459614569709, -0.9335804264972017
    };
    const f64 rs[6] = {
        0.3583679495453003, 0.6293203910498375,
        0.9876883405951378, 0.9876883405951378,
        0.6293203910498375, 0.3583679495453003
    };
    const f64 inv_w2 = 1.0 / s_max(2.0 * spike_w * spike_w, 1.0e-12);
    f64 sp = 0.0;
    for (int k = 0; k < 6; ++k) {
        const f64 al = s_abs(dx * rc[k] + dy * rs[k]);
        const f64 pp = s_abs(-dx * rs[k] + dy * rc[k]);
        sp += s_exp(-pp * pp * inv_w2) * s_exp(-al * inv_decay);
    }
    return sp;
}

#ifdef __CUDACC__
__device__ __noinline__ void
#else
inline void
#endif
s_sky_and_roman(
    const f64 du,
    const f64 dv,
    const f64 dw,
    const uint32_t px,
    const uint32_t py,
    const uint32_t width,
    const uint32_t height,
    const uint64_t seed,
    f64& or_,
    f64& og_,
    f64& ob_)
{
    (void)seed;
    const f64 wf = static_cast<f64>((width > 1U) ? width : 1U);
    const f64 hf = static_cast<f64>((height > 1U) ? height : 1U);
    const f64 fx = static_cast<f64>(px) + 0.5;
    const f64 fy = static_cast<f64>(py) + 0.5;
    s_astro_sky_rgb(du, dv, dw, or_, og_, ob_);
    const f64 sc = s_clamp(s_exp(s_log(hf / 1080.0) * 0.85), 0.24, 9.5);
    const f64 uvx[2] = {0.11, 0.89};
    const f64 uvy[2] = {0.14, 0.84};
    const f64 pr[2] = {0.86, 1.00};
    const f64 pg[2] = {0.93, 0.92};
    const f64 pb[2] = {1.00, 0.78};
    for (int si = 0; si < 2; ++si) {
        const f64 dx = fx - uvx[si] * wf;
        const f64 dy = fy - uvy[si] * hf;
        const f64 r2 = dx * dx + dy * dy;
        const f64 mag = (si == 0) ? 0.85 : 0.60;
        const f64 cs = (0.52 + 0.25 * mag) * sc;
        const f64 sl = (9.0 + 11.0 * mag) * sc;
        const f64 mr = sl * 2.4;
        if (r2 < mr * mr) {
            const f64 sw = s_max(cs * 0.14, 0.26);
            const f64 i2c = 1.0 / (2.0 * cs * cs);
            const f64 core = s_exp(-r2 * i2c);
            const f64 halo = 0.03 * s_exp(-r2 * i2c * 0.12);
            const f64 sp = s_roman_psf_12(dx, dy, sw, 1.0 / (sl * 0.65));
            const f64 gain = (si == 0) ? 1.0 : 0.62;
            const f64 it = (1.3 + 2.0 * mag) * gain
                           * (core + halo + 0.11 * sp);
            or_ += it * pr[si];
            og_ += it * pg[si];
            ob_ += it * pb[si];
        }
    }
}

__device__ __forceinline__ void s_sample_shell8(
    const f64* __restrict__ tbl,
    const uint32_t n_shells,
    const f64 rn,
    f64 out[7])
{
    for (uint32_t j = 0U; j < 7U; ++j) {
        out[j] = 0.0;
    }
    if (n_shells == 0U) {
        return;
    }
    const uint32_t last = n_shells - 1U;
    const f64 r_first = s_ro_load(tbl);
    const f64 r_last = s_ro_load(tbl + last * 8U);
    if (rn <= r_first || n_shells == 1U) {
        for (uint32_t j = 0U; j < 7U; ++j) {
            out[j] = s_ro_load(tbl + 1U + j);
        }
        return;
    }
    if (rn >= r_last) {
        const uint32_t base = last * 8U;
        for (uint32_t j = 0U; j < 7U; ++j) {
            out[j] = s_ro_load(tbl + base + 1U + j);
        }
        return;
    }
    uint32_t lo_s = 1U;
    uint32_t hi_s = last;
    while (lo_s < hi_s) {
        const uint32_t mid = lo_s + ((hi_s - lo_s) >> 1U);
        if (s_ro_load(tbl + mid * 8U) >= rn) {
            hi_s = mid;
        } else {
            lo_s = mid + 1U;
        }
    }
    const uint32_t hi = hi_s;
    const uint32_t lo = hi - 1U;
    const uint32_t b0 = lo * 8U;
    const uint32_t b1 = hi * 8U;
    const f64 r0 = s_ro_load(tbl + b0);
    const f64 r1 = s_ro_load(tbl + b1);
    const f64 frac = s_clamp((rn - r0) / s_max(r1 - r0, 1.0e-12), 0.0, 1.0);
    for (uint32_t j = 0U; j < 7U; ++j) {
        const f64 v0 = s_ro_load(tbl + b0 + 1U + j);
        const f64 v1 = s_ro_load(tbl + b1 + 1U + j);
        out[j] = v0 + frac * (v1 - v0);
    }
}

__device__ __forceinline__ void s_sample_tde_voxel(
    const f64* __restrict__ field,
    const uint32_t gn,
    const f64 bx,
    const f64 by,
    const f64 bz,
    const f64 idx_,
    const f64 idy,
    const f64 idz,
    const f64 px,
    const f64 py,
    const f64 pz,
    f64 out[4])
{
    for (uint32_t c = 0U; c < 4U; ++c) {
        out[c] = 0.0;
    }
    if (gn < 2U || idx_ <= 0.0 || idy <= 0.0 || idz <= 0.0) {
        return;
    }
    const f64 max_f = static_cast<f64>(gn - 1U);
    const f64 gx = (px - bx) * idx_;
    const f64 gy = (py - by) * idy;
    const f64 gz = (pz - bz) * idz;
    if (gx < 0.0 || gx > max_f || gy < 0.0 || gy > max_f
        || gz < 0.0 || gz > max_f) {
        return;
    }
    const f64 ix0_f = s_clamp(s_floor(gx), 0.0, max_f);
    const f64 iy0_f = s_clamp(s_floor(gy), 0.0, max_f);
    const f64 iz0_f = s_clamp(s_floor(gz), 0.0, max_f);
    const f64 fx = gx - ix0_f;
    const f64 fy = gy - iy0_f;
    const f64 fz = gz - iz0_f;
    const uint32_t ix0 = static_cast<uint32_t>(ix0_f);
    const uint32_t iy0 = static_cast<uint32_t>(iy0_f);
    const uint32_t iz0 = static_cast<uint32_t>(iz0_f);
    const uint32_t ix1 = (ix0 + 1U < gn) ? (ix0 + 1U) : (gn - 1U);
    const uint32_t iy1 = (iy0 + 1U < gn) ? (iy0 + 1U) : (gn - 1U);
    const uint32_t iz1 = (iz0 + 1U < gn) ? (iz0 + 1U) : (gn - 1U);
    for (uint32_t ch = 0U; ch < 4U; ++ch) {
        const uint32_t y0z0 = (iz0 * gn + iy0) * gn;
        const uint32_t y1z0 = (iz0 * gn + iy1) * gn;
        const uint32_t y0z1 = (iz1 * gn + iy0) * gn;
        const uint32_t y1z1 = (iz1 * gn + iy1) * gn;
        const f64 c000 = s_ro_load(field + (y0z0 + ix0) * 4U + ch);
        const f64 c100 = s_ro_load(field + (y0z0 + ix1) * 4U + ch);
        const f64 c010 = s_ro_load(field + (y1z0 + ix0) * 4U + ch);
        const f64 c110 = s_ro_load(field + (y1z0 + ix1) * 4U + ch);
        const f64 c001 = s_ro_load(field + (y0z1 + ix0) * 4U + ch);
        const f64 c101 = s_ro_load(field + (y0z1 + ix1) * 4U + ch);
        const f64 c011 = s_ro_load(field + (y1z1 + ix0) * 4U + ch);
        const f64 c111 = s_ro_load(field + (y1z1 + ix1) * 4U + ch);
        const f64 c00 = c000 + fx * (c100 - c000);
        const f64 c10 = c010 + fx * (c110 - c010);
        const f64 c01 = c001 + fx * (c101 - c001);
        const f64 c11 = c011 + fx * (c111 - c011);
        const f64 c0 = c00 + fy * (c10 - c00);
        const f64 c1 = c01 + fy * (c11 - c01);
        out[ch] = c0 + fz * (c1 - c0);
    }
}

}  // namespace atome_astro
#endif


// - E1: TDE kernel section                                                - //

/*@
  context_everywhere width > 0 && height > 0 && tile_rows > 0
                  && blockDim.x == 256;
  requires \pointer(u_f64, 24, read)
        && \pointer(field_f64, 4 * field_n * field_n * field_n, read)
        && \pointer(out_r, width * tile_rows, write)
        && \pointer(out_g, width * tile_rows, write)
        && \pointer(out_b, width * tile_rows, write);
  ensures writes disjoint pixel RGB for E1 lensed TDE stream;
@*/
extern "C" __global__
__launch_bounds__(256, 2) void stars_tde_trace(
    const atome_astro::f64* __restrict__ u_f64,
    const atome_astro::f64* __restrict__ field_f64,
    atome_astro::f64* __restrict__ out_r,
    atome_astro::f64* __restrict__ out_g,
    atome_astro::f64* __restrict__ out_b,
    const atome_astro::uint32_t width,
    const atome_astro::uint32_t height,
    const atome_astro::uint32_t row_start,
    const atome_astro::uint32_t tile_rows,
    const atome_astro::uint32_t field_n,
    const atome_astro::uint64_t seed)
{
    using namespace atome_astro;
    __shared__ f64 sh_kx[72];
    __shared__ f64 sh_ky[72];
    __shared__ f64 sh_kz[72];
    __shared__ f64 sh_inv_ws2[72];
    __shared__ f64 sh_cut_r2[72];
    __shared__ f64 sh_ht[72];
    __shared__ f64 sh_bb[6];
    const f64 spin = s_ro_load(u_f64 + 13);
    const f64 beta = s_ro_load(u_f64 + 14);
    const f64 inv_d0 = s_ro_load(u_f64 + 21);
    const bool use_tde_knots = (field_n < 2U || inv_d0 <= 0.0);
    const f64 pi = 3.14159265358979323846;
    if (use_tde_knots) {
        if (threadIdx.x < 72U) {
            const uint32_t kn = threadIdx.x;
            const f64 s = -0.35 + 2.55 * (static_cast<f64>(kn) / 71.0);
            const f64 ps = -1.65 + s * 2.15
                           + 0.14 * spin * (1.0 / (1.0 + s * s));
            f64 rn = 0.0;
            if (s < 0.85) {
                const f64 t = (s + 0.35) / 1.2;
                rn = 2.5 + 3.2 * (1.0 - s_sin(t * pi) * 0.55);
            } else {
                const f64 t = s - 0.85;
                rn = 5.1 + 7.2 * t + 2.1 * t * t;
            }
            const f64 zn = 0.35 * s_sin(ps * 1.1) * s_max(s + 0.2, 0.0);
            const f64 ws = (0.28 + 0.22 * s_max(s + 0.35, 0.0))
                           * (1.0 + 0.06 * beta);
            const f64 ws2 = ws * ws;
            sh_kx[kn] = rn * s_cos(ps);
            sh_ky[kn] = rn * s_sin(ps);
            sh_kz[kn] = zn;
            sh_inv_ws2[kn] = 1.0 / ws2;
            sh_cut_r2[kn] = ws2 * 8.0;
            sh_ht[kn] = s_exp(-0.56 * s_max(s + 0.35, 0.0));
        }
        __syncthreads();
        if (threadIdx.x == 0U) {
            f64 x0 = 1.0e30, y0 = 1.0e30, z0 = 1.0e30;
            f64 x1 = -1.0e30, y1 = -1.0e30, z1 = -1.0e30;
            for (uint32_t kn = 0U; kn < 72U; ++kn) {
                const f64 cr = s_sqrt(sh_cut_r2[kn]);
                x0 = s_min(x0, sh_kx[kn] - cr);
                y0 = s_min(y0, sh_ky[kn] - cr);
                z0 = s_min(z0, sh_kz[kn] - cr);
                x1 = s_max(x1, sh_kx[kn] + cr);
                y1 = s_max(y1, sh_ky[kn] + cr);
                z1 = s_max(z1, sh_kz[kn] + cr);
            }
            sh_bb[0] = x0; sh_bb[1] = y0; sh_bb[2] = z0;
            sh_bb[3] = x1; sh_bb[4] = y1; sh_bb[5] = z1;
        }
        __syncthreads();
    }
    const uint32_t idx = blockIdx.x * 256U + threadIdx.x;
    const uint32_t n_px = width * tile_rows;
    if (idx >= n_px || width == 0U || height == 0U || tile_rows == 0U) {
        return;
    }
    const uint32_t py = row_start + (idx / width);
    const uint32_t px = idx % width;
    if (py >= height) {
        return;
    }
    const f64 wf = static_cast<f64>(width);
    const f64 hf = static_cast<f64>(height);
    const f64 aspect = wf / hf;
    const f64 ndc_x = (2.0 * (static_cast<f64>(px) + 0.5) / wf - 1.0)
                      * aspect;
    const f64 ndc_y = 1.0 - 2.0 * (static_cast<f64>(py) + 0.5) / hf;
    const f64 fov_h = s_ro_load(u_f64 + 15);
    f64 x = s_ro_load(u_f64 + 0);
    f64 y = s_ro_load(u_f64 + 1);
    f64 z = s_ro_load(u_f64 + 2);
    const f64 rdx = s_ro_load(u_f64 + 3)
                    + ndc_x * fov_h * s_ro_load(u_f64 + 6)
                    + ndc_y * fov_h * s_ro_load(u_f64 + 9);
    const f64 rdy = s_ro_load(u_f64 + 4)
                    + ndc_x * fov_h * s_ro_load(u_f64 + 7)
                    + ndc_y * fov_h * s_ro_load(u_f64 + 10);
    const f64 rdz = s_ro_load(u_f64 + 5)
                    + ndc_x * fov_h * s_ro_load(u_f64 + 8)
                    + ndc_y * fov_h * s_ro_load(u_f64 + 11);
    const f64 dl = s_max(
        s_sqrt(rdx * rdx + rdy * rdy + rdz * rdz), 1.0e-12);
    f64 vx = rdx / dl, vy = rdy / dl, vz = rdz / dl;
    const f64 r_s = s_ro_load(u_f64 + 12);
    const f64 phase = s_ro_load(u_f64 + 16);
    const f64 phi_d = 0.35 + phase * 0.2;
    const f64 c_phid = s_cos(phi_d);
    const f64 s_phid = s_sin(phi_d);
    const f64 hx = y * vz - z * vy;
    const f64 hy = z * vx - x * vz;
    const f64 hz = x * vy - y * vx;
    const f64 h2 = hx * hx + hy * hy + hz * hz;

    f64 er = 0.0, eg = 0.0, eb = 0.0;
    bool captured = false;
    for (uint32_t st = 0U; st < 280U; ++st) {
        const f64 r2 = x * x + y * y + z * z;
        const f64 r = s_sqrt(r2);
        if (r <= r_s * 1.02) {
            captured = true;
            break;
        }
        if (r > 42.0) {
            break;
        }
        const f64 ds = s_min(s_max(0.048 * r, 0.055), 0.32);
        const f64 ir5 = 1.0 / s_max(r2 * r2 * r, 1.0e-12);
        const f64 ax = -1.5 * r_s * h2 * x * ir5;
        const f64 ay = -1.5 * r_s * h2 * y * ir5;
        const f64 az = -1.5 * r_s * h2 * z * ir5;
        const f64 nx = x + ds * vx + 0.5 * ds * ds * ax;
        const f64 ny = y + ds * vy + 0.5 * ds * ds * ay;
        const f64 nz = z + ds * vz + 0.5 * ds * ds * az;
        const f64 nvx = vx + ds * ax;
        const f64 nvy = vy + ds * ay;
        const f64 nvz = vz + ds * az;
        const f64 xm = 0.5 * (x + nx);
        const f64 ym = 0.5 * (y + ny);
        const f64 zm = 0.5 * (z + nz);
        const f64 rm = s_max(s_sqrt(xm * xm + ym * ym + zm * zm), r_s);
        if (!use_tde_knots) {
            f64 smp[4] = {0.0, 0.0, 0.0, 0.0};
            s_sample_tde_voxel(
                field_f64, field_n,
                s_ro_load(u_f64 + 18), s_ro_load(u_f64 + 19),
                s_ro_load(u_f64 + 20), inv_d0,
                s_ro_load(u_f64 + 22), s_ro_load(u_f64 + 23),
                xm, ym, zm, smp);
            const f64 rho_n = s_clamp(
                smp[0] * s_ro_load(u_f64 + 17), 0.0, 2.0);
            if (rho_n > 1.0e-4) {
                const f64 b_dot = s_clamp(
                    smp[2] * vx + smp[3] * vy, -0.55, 0.55);
                const f64 dp = s_clamp(1.0 / (1.0 - b_dot), 0.45, 2.8);
                const f64 t_sph = s_clamp(smp[1] * dp, 2000.0, 38000.0);
                f64 tr = 0.0, tg = 0.0, tb = 0.0;
                s_blackbody_tint(t_sph, tr, tg, tb);
                const f64 turb = s_clamp(
                    0.70 + 0.60 * s_fbm_vnoise3(
                        xm * 1.45, ym * 1.45, zm * 1.45),
                    0.15, 1.8);
                const f64 em = 0.24 * rho_n * (dp * dp) * turb * ds;
                er += em * tr;
                eg += em * tg;
                eb += em * tb;
            }
        } else {
            const f64 rc = s_sqrt(xm * xm + ym * ym);
            if (rc > r_s * 1.35 && rc < 11.5 && s_abs(zm) < 2.4) {
                const f64 cd = (xm * c_phid + ym * s_phid)
                               / s_max(rc, 1.0e-6);
                const f64 dr = s_abs((rc * (1.0 + 0.42 * cd) - 4.1) / 2.3);
                const f64 hs = 0.22 + 0.08 * rc;
                const f64 vt = s_exp(-(zm * zm) / (2.0 * hs * hs));
                const f64 sw = 0.62
                    + 0.38 * s_sin(
                        rc * 1.9 + xm * 0.7 - ym * 0.6 - phase * 2.0)
                    + 0.22 * s_fbm_vnoise3(xm * 1.45, ym * 1.45, zm * 1.45);
                const f64 de = 0.34 * s_exp(-dr * dr) * vt * s_max(sw, 0.08);
                const f64 bo = s_min(0.48 * s_sqrt(r_s / rm), 0.62);
                const f64 mu = -((-ym / s_max(rc, 1.0e-6)) * vx
                                 + (xm / s_max(rc, 1.0e-6)) * vy);
                const f64 dp = s_clamp(1.0 / (1.0 - bo * mu), 0.45, 2.8);
                const f64 td = s_clamp(
                    4200.0 + 14500.0 * s_sqrt(r_s / rm) * dp,
                    2000.0, 35000.0);
                f64 tr = 0.0, tg = 0.0, tb = 0.0;
                s_blackbody_tint(td, tr, tg, tb);
                const f64 bs = dp * dp * 0.55;
                er += de * bs * tr * ds;
                eg += de * bs * tg * ds;
                eb += de * bs * tb * ds;
            }
            if (xm >= sh_bb[0] && xm <= sh_bb[3]
                && ym >= sh_bb[1] && ym <= sh_bb[4]
                && zm >= sh_bb[2] && zm <= sh_bb[5]) {
                for (uint32_t kn = 0U; kn < 72U; ++kn) {
                    const f64 ddx = xm - sh_kx[kn];
                    const f64 ddy = ym - sh_ky[kn];
                    const f64 ddz = zm - sh_kz[kn];
                    const f64 d2 = ddx * ddx + ddy * ddy + ddz * ddz;
                    if (d2 < sh_cut_r2[kn]) {
                        const f64 co = s_exp(-d2 * sh_inv_ws2[kn]);
                        const f64 tb = s_max(0.78
                            + 0.22 * s_sin(xm * 2.3 - ym * 1.9 + zm * 2.7)
                            + 0.28 * s_fbm_vnoise3(
                                xm * 1.45, ym * 1.45, zm * 1.45),
                            0.15);
                        const f64 ht = sh_ht[kn];
                        const f64 em = (0.052 + 0.105 * ht) * co * tb * ds;
                        er += em * (0.98 + 0.42 * (1.0 - ht));
                        eg += em * (0.56 + 0.52 * ht);
                        eb += em * (0.24 + 0.92 * ht);
                    }
                }
            }
        }
        if (rm > r_s * 1.3 && rm < r_s * 2.2) {
            const f64 dp = (rm - r_s * 1.5) / (r_s * 0.18);
            const f64 pg = 0.14 * s_exp(-dp * dp) * ds;
            er += pg * 1.15;
            eg += pg * 0.78;
            eb += pg * 0.48;
        }
        x = nx; y = ny; z = nz;
        vx = nvx; vy = nvy; vz = nvz;
    }
    f64 or_ = 0.0, og_ = 0.0, ob_ = 0.0;
    if (!captured) {
        const f64 dle = s_max(
            s_sqrt(vx * vx + vy * vy + vz * vz), 1.0e-12);
        s_sky_and_roman(vx / dle, vy / dle, vz / dle,
            px, py, width, height, seed, or_, og_, ob_);
        const f64 psf_s = s_max(hf / 1080.0, 0.5);
        const f64 sp = s_roman_psf_12(
            static_cast<f64>(px) - wf * 0.5,
            static_cast<f64>(py) - hf * 0.5,
            1.15 * psf_s, 0.016 / psf_s);
        or_ += 0.015 * sp;
        og_ += 0.013 * sp;
        ob_ += 0.010 * sp;
    }
    out_r[idx] = or_ + er;
    out_g[idx] = og_ + eg;
    out_b[idx] = ob_ + eb;
}


// - E2: self-lensed pulsar kernel section                                 - //

/*@
  context_everywhere width > 0 && height > 0 && tile_rows > 0
                  && blockDim.x == 256;
  requires \pointer(u_f64, 24, read)
        && \pointer(field_f64, 1, read)
        && \pointer(out_r, width * tile_rows, write)
        && \pointer(out_g, width * tile_rows, write)
        && \pointer(out_b, width * tile_rows, write);
  ensures writes disjoint pixel RGB for E2 self-lensed pulsar;
@*/
extern "C" __global__
__launch_bounds__(256, 1) void stars_pulsar_trace(
    const atome_astro::f64* __restrict__ u_f64,
    const atome_astro::f64* __restrict__ field_f64,
    atome_astro::f64* __restrict__ out_r,
    atome_astro::f64* __restrict__ out_g,
    atome_astro::f64* __restrict__ out_b,
    const atome_astro::uint32_t width,
    const atome_astro::uint32_t height,
    const atome_astro::uint32_t row_start,
    const atome_astro::uint32_t tile_rows,
    const atome_astro::uint32_t field_n,
    const atome_astro::uint64_t seed)
{
    using namespace atome_astro;
    (void)field_f64;
    (void)field_n;
    const uint32_t idx = blockIdx.x * 256U + threadIdx.x;
    const uint32_t n_px = width * tile_rows;
    if (idx >= n_px || width == 0U || height == 0U || tile_rows == 0U) {
        return;
    }
    const uint32_t py = row_start + (idx / width);
    const uint32_t px = idx % width;
    if (py >= height) {
        return;
    }
    const f64 wf = static_cast<f64>(width);
    const f64 hf = static_cast<f64>(height);
    const f64 aspect = wf / hf;
    const f64 ndc_x = (2.0 * (static_cast<f64>(px) + 0.5) / wf - 1.0)
                      * aspect;
    const f64 ndc_y = 1.0 - 2.0 * (static_cast<f64>(py) + 0.5) / hf;
    const f64 fov_h = s_ro_load(u_f64 + 19);
    f64 x = s_ro_load(u_f64 + 0);
    f64 y = s_ro_load(u_f64 + 1);
    f64 z = s_ro_load(u_f64 + 2);
    const f64 rdx = s_ro_load(u_f64 + 3)
                    + ndc_x * fov_h * s_ro_load(u_f64 + 6)
                    + ndc_y * fov_h * s_ro_load(u_f64 + 9);
    const f64 rdy = s_ro_load(u_f64 + 4)
                    + ndc_x * fov_h * s_ro_load(u_f64 + 7)
                    + ndc_y * fov_h * s_ro_load(u_f64 + 10);
    const f64 rdz = s_ro_load(u_f64 + 5)
                    + ndc_x * fov_h * s_ro_load(u_f64 + 8)
                    + ndc_y * fov_h * s_ro_load(u_f64 + 11);
    const f64 dl = s_max(
        s_sqrt(rdx * rdx + rdy * rdy + rdz * rdz), 1.0e-12);
    f64 vx = rdx / dl, vy = rdy / dl, vz = rdz / dl;
    const f64 r_eq = s_ro_load(u_f64 + 12);
    const f64 r_pol = s_ro_load(u_f64 + 13);
    const f64 beta_eq = s_ro_load(u_f64 + 14);
    const f64 mx = s_ro_load(u_f64 + 15);
    const f64 my = s_ro_load(u_f64 + 16);
    const f64 mz = s_ro_load(u_f64 + 17);
    const f64 cap_half = s_ro_load(u_f64 + 18);
    const f64 ire2 = 1.0 / (r_eq * r_eq);
    const f64 irp2 = 1.0 / (r_pol * r_pol);
    const f64 hx = y * vz - z * vy;
    const f64 hy = z * vx - x * vz;
    const f64 hz = x * vy - y * vx;
    const f64 h2 = hx * hx + hy * hy + hz * hz;

    const f64 rfx = (s_abs(mz) < 0.9) ? 0.0 : 1.0;
    const f64 rfz = (s_abs(mz) < 0.9) ? 1.0 : 0.0;
    f64 e1x = 0.0, e1y = 0.0, e1z = 0.0;
    f64 e2x = 0.0, e2y = 0.0, e2z = 0.0;
    s_cross3(mx, my, mz, rfx, 0.0, rfz, e1x, e1y, e1z);
    s_norm3(e1x, e1y, e1z, e1x, e1y, e1z);
    s_cross3(mx, my, mz, e1x, e1y, e1z, e2x, e2y, e2z);

    f64 br = 0.0, bg = 0.0, bb = 0.0;
    bool hit = false;
    f64 hpx = 0.0, hpy = 0.0, hpz = 0.0;
    f64 hdx = vx, hdy = vy, hdz = vz;
    const f64 r_esc = r_eq * 10.5;
    for (uint32_t st = 0U; st < 300U; ++st) {
        const f64 r2 = x * x + y * y + z * z;
        const f64 r = s_sqrt(r2);
        if (r <= 1.02 || r > r_esc) {
            break;
        }
        const f64 ds = s_min(s_max(0.034 * r, 0.025), 0.36);
        const f64 i1 = 1.0 / (r2 * r2 * r);
        const f64 ax1 = -1.5 * h2 * x * i1;
        const f64 ay1 = -1.5 * h2 * y * i1;
        const f64 az1 = -1.5 * h2 * z * i1;
        const f64 x2 = x + 0.5 * ds * vx;
        const f64 y2 = y + 0.5 * ds * vy;
        const f64 z2 = z + 0.5 * ds * vz;
        const f64 r22 = x2 * x2 + y2 * y2 + z2 * z2;
        const f64 i2 = 1.0 / s_max(r22 * r22 * s_sqrt(r22), 1.0e-12);
        const f64 ax2 = -1.5 * h2 * x2 * i2;
        const f64 ay2 = -1.5 * h2 * y2 * i2;
        const f64 az2 = -1.5 * h2 * z2 * i2;
        const f64 x3 = x + 0.5 * ds * (vx + 0.5 * ds * ax1);
        const f64 y3 = y + 0.5 * ds * (vy + 0.5 * ds * ay1);
        const f64 z3 = z + 0.5 * ds * (vz + 0.5 * ds * az1);
        const f64 r23 = x3 * x3 + y3 * y3 + z3 * z3;
        const f64 i3 = 1.0 / s_max(r23 * r23 * s_sqrt(r23), 1.0e-12);
        const f64 ax3 = -1.5 * h2 * x3 * i3;
        const f64 ay3 = -1.5 * h2 * y3 * i3;
        const f64 az3 = -1.5 * h2 * z3 * i3;
        const f64 x4 = x + ds * (vx + 0.5 * ds * ax2);
        const f64 y4 = y + ds * (vy + 0.5 * ds * ay2);
        const f64 z4 = z + ds * (vz + 0.5 * ds * az2);
        const f64 r24 = x4 * x4 + y4 * y4 + z4 * z4;
        const f64 i4 = 1.0 / s_max(r24 * r24 * s_sqrt(r24), 1.0e-12);
        const f64 ax4 = -1.5 * h2 * x4 * i4;
        const f64 ay4 = -1.5 * h2 * y4 * i4;
        const f64 az4 = -1.5 * h2 * z4 * i4;
        const f64 nx = x + ds * vx + (ds * ds / 6.0) * (ax1 + ax2 + ax3);
        const f64 ny = y + ds * vy + (ds * ds / 6.0) * (ay1 + ay2 + ay3);
        const f64 nz = z + ds * vz + (ds * ds / 6.0) * (az1 + az2 + az3);
        const f64 nvx = vx + (ds / 6.0) * (ax1 + 2.0 * ax2 + 2.0 * ax3 + ax4);
        const f64 nvy = vy + (ds / 6.0) * (ay1 + 2.0 * ay2 + 2.0 * ay3 + ay4);
        const f64 nvz = vz + (ds / 6.0) * (az1 + 2.0 * az2 + 2.0 * az3 + az4);
        const f64 xm = 0.5 * (x + nx);
        const f64 ym = 0.5 * (y + ny);
        const f64 zm = 0.5 * (z + nz);
        const f64 rm = s_max(s_sqrt(xm * xm + ym * ym + zm * zm), r_eq);
        const f64 zmg = xm * mx + ym * my + zm * mz;
        const f64 pxm = xm - zmg * mx;
        const f64 pym = ym - zmg * my;
        const f64 pzm = zm - zmg * mz;
        const f64 rpp = s_sqrt(pxm * pxm + pym * pym + pzm * pzm);
        const f64 azm = s_abs(zmg);
        if (azm > r_eq * 0.72 && rm < r_eq * 5.6) {
            const f64 wb = r_eq
                * (0.095 + 0.105 * s_max((azm - r_eq * 0.72) / r_eq, 0.0));
            const f64 q = rpp / wb;
            if (q < 3.8) {
                const f64 em = 0.62 * s_exp(-q * q * 1.95)
                    * s_exp(-(azm - r_eq * 0.8) / (r_eq * 2.05)) * ds;
                br += em * 0.34;
                bg += em * 0.72;
                bb += em * 1.65;
            }
        }
        if (rm > r_eq * 1.02 && rm < r_eq * 3.9) {
            const f64 ct = s_clamp(zmg / rm, -1.0, 1.0);
            const f64 s2 = s_max(1.0 - ct * ct, 1.0e-5);
            const f64 ra = rm / s2;
            if (ra > r_eq * 1.7 && ra < r_eq * 3.9) {
                const f64 p1 = pxm * e1x + pym * e1y + pzm * e1z;
                const f64 p2 = pxm * e2x + pym * e2y + pzm * e2z;
                const f64 pl = s_max(rpp, 1.0e-8);
                const f64 cp = p1 / pl, sp = p2 / pl;
                const f64 c2 = cp * cp - sp * sp, s2p = 2.0 * cp * sp;
                const f64 c4 = c2 * c2 - s2p * s2p, s4p = 2.0 * c2 * s2p;
                const f64 c8 = c4 * c4 - s4p * s4p;
                const f64 rib = s_max(0.5 * (1.0 + c8), 0.0);
                const f64 r2b = rib * rib;
                const f64 r6 = r2b * r2b;
                const f64 sw1 = s_abs((ra - r_eq * 2.55) / (r_eq * 0.21));
                const f64 sw2 = s_abs((ra - r_eq * 3.35) / (r_eq * 0.19));
                const f64 sh = s_exp(-sw1 * sw1) + 0.65 * s_exp(-sw2 * sw2);
                const f64 em = 0.14 * r6 * sh * ds;
                br += em * 0.24;
                bg += em * 0.66;
                bb += em * 1.48;
            }
        }
        if (rm > r_eq * 0.98 && rm < r_eq * 2.1) {
            const f64 hc = (rm - r_eq) / (r_eq * 0.24);
            const f64 gl = 0.042 * s_exp(-hc * hc) * ds;
            br += gl * 0.28;
            bg += gl * 0.56;
            bb += gl * 1.15;
        }
        const f64 sn = (nx * nx + ny * ny) * ire2 + nz * nz * irp2;
        if (sn <= 1.0) {
            const f64 spv = (x * x + y * y) * ire2 + z * z * irp2;
            const f64 fr = s_clamp((spv - 1.0) / s_max(spv - sn, 1.0e-12),
                                   0.0, 1.0);
            hpx = x + fr * (nx - x);
            hpy = y + fr * (ny - y);
            hpz = z + fr * (nz - z);
            const f64 dln = s_max(
                s_sqrt(nvx * nvx + nvy * nvy + nvz * nvz), 1.0e-12);
            hdx = nvx / dln; hdy = nvy / dln; hdz = nvz / dln;
            hit = true;
            break;
        }
        x = nx; y = ny; z = nz;
        vx = nvx; vy = nvy; vz = nvz;
    }
    f64 or_ = 0.0, og_ = 0.0, ob_ = 0.0;
    if (hit) {
        f64 nx = 0.0, ny = 0.0, nz = 0.0;
        s_norm3(hpx * ire2, hpy * ire2, hpz * irp2, nx, ny, nz);
        const f64 ca = s_clamp(-s_dot3(nx, ny, nz, hdx, hdy, hdz), 0.0, 1.0);
        const f64 rh = s_max(
            s_sqrt(hpx * hpx + hpy * hpy + hpz * hpz), 1.05);
        const f64 zgr = s_sqrt(s_max(1.0 - 1.0 / rh, 0.05));
        const f64 vxs = -(beta_eq / r_eq) * hpy;
        const f64 vys = (beta_eq / r_eq) * hpx;
        const f64 muv = -(vxs * hdx + vys * hdy);
        const f64 b2 = s_min(vxs * vxs + vys * vys, 0.85);
        const f64 gam = 1.0 / s_sqrt(1.0 - b2);
        const f64 del = s_clamp(zgr / (gam * (1.0 - muv)), 0.1, 3.5);
        const f64 bst = s_min(del * del * del, 8.0);
        f64 pnx = 0.0, pny = 0.0, pnz = 0.0;
        s_norm3(hpx, hpy, hpz, pnx, pny, pnz);
        const f64 dm = s_clamp(
            s_abs(s_dot3(pnx, pny, pnz, mx, my, mz)), 0.0, 1.0);
        const f64 tm = s_acos(dm);
        const f64 cap = s_exp(-((tm / cap_half) * (tm / cap_half)) * 1.45);
        const f64 aurn = 0.78 + 0.28 * s_fbm_vnoise3(
            pnx * 18.0, pny * 18.0, pnz * 18.0);
        const f64 r_a = (tm - cap_half * 0.92) / 0.085;
        const f64 rng = s_exp(-(r_a * r_a)) * aurn;
        const f64 crst = s_fbm_vnoise3_fine(
            pnx * 6.5, pny * 6.5, pnz * 6.5);
        const f64 gtx = s_clamp(0.76 + 0.28 * crst, 0.35, 1.35);
        const f64 cr = 0.38 * (0.36 + 0.64 * s_sqrt(ca)) * gtx;
        const f64 sp = 4.6 * cap + 1.8 * rng;
        const f64 r0 = cr * 0.85 + sp * 0.42;
        const f64 g0 = cr * 0.62 + sp * 0.78;
        const f64 b0 = cr * 0.48 + sp * 1.35;
        f64 tr = 0.0, tg = 0.0, tb = 0.0;
        s_blackbody_tint(12000.0 * del, tr, tg, tb);
        or_ = (r0 * 0.72 + r0 * tr * 0.28) * bst * 0.55;
        og_ = (g0 * 0.72 + g0 * tg * 0.28) * bst * 0.55;
        ob_ = (b0 * 0.72 + b0 * tb * 0.28) * bst * 0.55;
    } else {
        const f64 dle = s_max(
            s_sqrt(vx * vx + vy * vy + vz * vz), 1.0e-12);
        s_sky_and_roman(vx / dle, vy / dle, vz / dle,
            px, py, width, height, seed, or_, og_, ob_);
        if (br + bg + bb > 0.0) {
            const f64 sp = s_roman_psf_12(
                static_cast<f64>(px) - wf * 0.5,
                static_cast<f64>(py) - hf * 0.5,
                1.1, 0.015);
            or_ += 0.025 * sp;
            og_ += 0.040 * sp;
            ob_ += 0.070 * sp;
        }
    }
    out_r[idx] = or_ + br;
    out_g[idx] = og_ + bg;
    out_b[idx] = ob_ + bb;
}


// - E3: 3D photosphere and corona kernel section                          - //

/*@
  context_everywhere width > 0 && height > 0 && tile_rows > 0
                  && blockDim.x == 256;
  requires \pointer(u_f64, 24, read)
        && \pointer(field_f64, 8 * field_n, read)
        && \pointer(out_r, width * tile_rows, write)
        && \pointer(out_g, width * tile_rows, write)
        && \pointer(out_b, width * tile_rows, write);
  ensures writes disjoint pixel RGB for E3 star photosphere and corona;
@*/
extern "C" __global__
__launch_bounds__(256, 1) void stars_photosphere_trace(
    const atome_astro::f64* __restrict__ u_f64,
    const atome_astro::f64* __restrict__ field_f64,
    atome_astro::f64* __restrict__ out_r,
    atome_astro::f64* __restrict__ out_g,
    atome_astro::f64* __restrict__ out_b,
    const atome_astro::uint32_t width,
    const atome_astro::uint32_t height,
    const atome_astro::uint32_t row_start,
    const atome_astro::uint32_t tile_rows,
    const atome_astro::uint32_t field_n,
    const atome_astro::uint64_t seed)
{
    using namespace atome_astro;
    __shared__ f64 sh_gpx[48];
    __shared__ f64 sh_gpy[48];
    __shared__ f64 sh_gpz[48];
    __shared__ f64 sh_gkx[48];
    __shared__ f64 sh_gky[48];
    __shared__ f64 sh_gkz[48];
    __shared__ f64 sh_grk[48];
    __shared__ f64 sh_gkw2[48];
    __shared__ f64 sh_gtln[48];
    __shared__ f64 sh_gtnt[48];
    const f64 wnd = s_ro_load(u_f64 + 20);
    const f64 tau = 6.28318530717958647692;
    if (wnd > 1.10) {
        if (threadIdx.x < 48U) {
            const atome_astro::uint64_t k =
                static_cast<atome_astro::uint64_t>(threadIdx.x);
            const atome_astro::uint64_t hk = seed
                ^ (k * 0x9E3779B97F4A7C15ULL) ^ 0x12400001ULL;
            const f64 zu = 2.0 * s_hash_u01(hk ^ 0x1111ULL) - 1.0;
            const f64 pu = tau * s_hash_u01(hk ^ 0x2222ULL);
            const f64 sx = s_sqrt(s_max(1.0 - zu * zu, 0.0));
            const f64 kx = sx * s_cos(pu);
            const f64 ky = sx * s_sin(pu);
            const f64 kz = zu;
            const f64 rk = 0.55 + 1.60 * s_hash_u01(hk ^ 0x3333ULL);
            const f64 kw = 0.009 + 0.009 * s_hash_u01(hk ^ 0x4444ULL);
            sh_gkx[threadIdx.x] = kx;
            sh_gky[threadIdx.x] = ky;
            sh_gkz[threadIdx.x] = kz;
            sh_grk[threadIdx.x] = rk;
            sh_gpx[threadIdx.x] = kx * rk;
            sh_gpy[threadIdx.x] = ky * rk;
            sh_gpz[threadIdx.x] = kz * rk;
            sh_gkw2[threadIdx.x] = kw * kw;
            sh_gtln[threadIdx.x] = 0.18 + 0.22 * s_hash_u01(hk ^ 0x6666ULL);
            sh_gtnt[threadIdx.x] = s_hash_u01(hk ^ 0x5555ULL);
        }
        __syncthreads();
    }
    const uint32_t idx = blockIdx.x * 256U + threadIdx.x;
    const uint32_t n_px = width * tile_rows;
    if (idx >= n_px || width == 0U || height == 0U || tile_rows == 0U) {
        return;
    }
    const uint32_t py = row_start + (idx / width);
    const uint32_t px = idx % width;
    if (py >= height) {
        return;
    }
    const f64 wf = static_cast<f64>(width);
    const f64 hf = static_cast<f64>(height);
    const f64 aspect = wf / hf;
    const f64 ndc_x = (2.0 * (static_cast<f64>(px) + 0.5) / wf - 1.0)
                      * aspect;
    const f64 ndc_y = 1.0 - 2.0 * (static_cast<f64>(py) + 0.5) / hf;
    const f64 fov_h = 0.48;
    const f64 ox = s_ro_load(u_f64 + 0);
    const f64 oy = s_ro_load(u_f64 + 1);
    const f64 oz = s_ro_load(u_f64 + 2);
    const f64 rdx = s_ro_load(u_f64 + 3)
                    + ndc_x * fov_h * s_ro_load(u_f64 + 6)
                    + ndc_y * fov_h * s_ro_load(u_f64 + 9);
    const f64 rdy = s_ro_load(u_f64 + 4)
                    + ndc_x * fov_h * s_ro_load(u_f64 + 7)
                    + ndc_y * fov_h * s_ro_load(u_f64 + 10);
    const f64 rdz = s_ro_load(u_f64 + 5)
                    + ndc_x * fov_h * s_ro_load(u_f64 + 8)
                    + ndc_y * fov_h * s_ro_load(u_f64 + 11);
    const f64 dl = s_max(
        s_sqrt(rdx * rdx + rdy * rdy + rdz * rdz), 1.0e-12);
    const f64 dx = rdx / dl, dy = rdy / dl, dz = rdz / dl;
    const f64 rs = s_ro_load(u_f64 + 12);
    const f64 br0 = s_ro_load(u_f64 + 14);
    const f64 bg0 = s_ro_load(u_f64 + 15);
    const f64 bb0 = s_ro_load(u_f64 + 16);
    const f64 gsc = s_ro_load(u_f64 + 17);
    const f64 sam = s_ro_load(u_f64 + 18);
    const f64 lam = s_ro_load(u_f64 + 19);
    const f64 ulr = s_ro_load(u_f64 + 21);
    const f64 ulb = s_ro_load(u_f64 + 22);
    const f64 ph = s_ro_load(u_f64 + 23);

    const f64 b = s_dot3(ox, oy, oz, dx, dy, dz);
    const f64 c = s_dot3(ox, oy, oz, ox, oy, oz) - rs * rs;
    const f64 disc = b * b - c;
    const f64 rca = s_sqrt(s_max(s_dot3(ox, oy, oz, ox, oy, oz) - b * b,
                                 0.0));
    if (wnd > 1.10) {
        f64 or_ = 0.0, og_ = 0.0, ob_ = 0.0;
        s_sky_and_roman(dx, dy, dz, px, py, width, height, seed,
            or_, og_, ob_);
        const f64 rbd = 2.45;
        const f64 cn = s_dot3(ox, oy, oz, ox, oy, oz) - rbd * rbd;
        const f64 dn = b * b - cn;
        const f64 rwr = 0.14;
        if (dn > 0.0) {
            const f64 sd = s_sqrt(dn);
            const f64 t0 = s_max(-b - sd, 0.0);
            const f64 t1 = s_max(-b + sd, t0);
            const f64 dt = (t1 - t0) / 96.0;
            f64 tr = 1.0, tg = 1.0, tb = 1.0;
            f64 ar = 0.0, ag = 0.0, ab = 0.0;
            for (uint32_t s = 0U; s < 96U; ++s) {
                const f64 t = t0 + (static_cast<f64>(s) + 0.5) * dt;
                const f64 pwx = ox + t * dx;
                const f64 pwy = oy + t * dy;
                const f64 pwz = oz + t * dz;
                const f64 rw = s_max(
                    s_sqrt(pwx * pwx + pwy * pwy + pwz * pwz), 1.0e-5);
                if (rw > rbd) {
                    continue;
                }
                const f64 evr = s_clamp(1.0 - rw / rbd, 0.0, 1.0);
                const f64 env = evr * evr * evr;
                const f64 nco = s_fbm_vnoise3(
                    pwx * 0.95, pwy * 0.95, pwz * 0.95);
                const f64 nmd = s_fbm_vnoise3(
                    pwx * 2.15 + 1.1 + nco * 0.95,
                    pwy * 2.15 - 0.8 - nco * 0.80,
                    pwz * 2.15 + 1.7 + nco * 0.70);
                const f64 fa = s_fbm_vnoise3(
                    pwx * 2.35 + 0.5 * nco,
                    pwy * 2.35 - 0.4 * nco,
                    pwz * 2.35 + 0.3 * nco);
                const f64 fbv = s_fbm_vnoise3(
                    pwx * 2.85 + 3.7 - 0.4 * nmd,
                    pwy * 2.85 - 2.3 + 0.5 * nmd,
                    pwz * 2.85 + 1.5 + 0.3 * nmd);
                const f64 fcv = s_fbm_vnoise3(
                    pwx * 5.40 - 2.9 + 0.5 * nmd,
                    pwy * 5.40 + 4.3 - 0.4 * nmd,
                    pwz * 5.40 - 1.4 + 0.4 * nmd);
                const f64 qa1 = fa / 0.038;
                const f64 qb1 = fbv / 0.046;
                const f64 qa2 = fa / 0.034;
                const f64 qc2 = fcv / 0.048;
                const f64 wb1 = s_exp(-(qa1 * qa1)) * s_exp(-(qb1 * qb1));
                const f64 wb2 = s_exp(-(qa2 * qa2)) * s_exp(-(qc2 * qc2));
                const f64 rcv = 0.48 + 0.12 * nco;
                const f64 rlb = 1.68 + 0.55 * nco + 0.22 * nmd;
                const f64 cmk = (rw > rcv)
                    ? s_clamp((rw - rcv) / 0.20, 0.0, 1.0)
                    : 0.0;
                const f64 drm = (rw - (rcv + 0.14)) / 0.055;
                const f64 irm = s_exp(-(drm * drm)) * (0.06 + 1.45 * wb1);
                f64 lnv = 0.0;
                if (rw < rlb) {
                    const f64 lru = s_clamp(
                        1.0 - rw / s_max(rlb, 0.2), 0.0, 1.0);
                    lnv = lru * lru * cmk * env;
                }
                const f64 rps = s_clamp(
                    s_sin(rw * 8.4 + nco * 1.35 + ph * 0.4) * 0.5 + 0.5,
                    0.0, 1.0);
                const f64 r2r = rps * rps;
                const f64 rpl = r2r * r2r * r2r * lnv * (0.25 + 0.75 * wb2);
                const f64 dst = s_max(nmd * 2.0 + 0.25, 0.0) * lnv * wb1;
                const f64 crm = (wb1 * 1.25 + wb2 * 0.70) * lnv;
                const f64 gld = (wb2 * 1.20 + rpl * 1.95) * lnv;
                const f64 lav = (wb1 * 0.85 * s_max(0.5 - nco, 0.0)) * lnv;
                f64 kap_mul = 1.0;
                f64 em_mul = 1.0;
                if (field_n >= 2U) {
                    f64 sh_w[7] = {0.0};
                    s_sample_shell8(
                        field_f64, field_n, 1.0 + rw / rbd * 1.6, sh_w);
                    kap_mul = s_clamp(sh_w[2], 0.4, 1.8);
                    em_mul = s_clamp(0.55 + 0.45 * sh_w[0], 0.35, 1.6);
                }
                const f64 kwr = 0.0;
                const f64 kds = 3.6 * dst * kap_mul;
                const f64 erv = (19.6 * crm * 2.25 + 16.7 * gld * 2.15
                                 + 13.8 * lav * 0.72 + 6.5 * irm * 1.85)
                                * em_mul;
                const f64 egv = (19.6 * crm * 0.28 + 16.7 * gld * 1.06
                                 + 13.8 * lav * 0.58 + 6.5 * irm * 1.15)
                                * em_mul;
                const f64 ebv = (19.6 * crm * 0.72 + 16.7 * gld * 0.26
                                 + 13.8 * lav * 2.15 + 6.5 * irm * 1.55)
                                * em_mul;
                ar += tr * erv * dt;
                ag += tg * egv * dt;
                ab += tb * ebv * dt;
                tr *= s_exp(-(kwr + kds * 0.55) * dt);
                tg *= s_exp(-(kwr + kds * 0.95) * dt);
                tb *= s_exp(-(kwr + kds * 1.45) * dt);
            }
            or_ = or_ * tr + ar;
            og_ = og_ * tg + ag;
            ob_ = ob_ * tb + ab;
        }
        if (rca <= 2.55) {
            for (uint32_t k = 0U; k < 48U; ++k) {
                const f64 pxk = sh_gpx[k];
                const f64 pyk = sh_gpy[k];
                const f64 pzk = sh_gpz[k];
                const f64 tp = (pxk - ox) * dx + (pyk - oy) * dy
                               + (pzk - oz) * dz;
                if (tp > 0.0) {
                    const f64 kx = sh_gkx[k];
                    const f64 ky = sh_gky[k];
                    const f64 kz = sh_gkz[k];
                    const f64 rk = sh_grk[k];
                    const f64 cx = ox + tp * dx;
                    const f64 cy = oy + tp * dy;
                    const f64 cz = oz + tp * dz;
                    const f64 d2 = (cx - pxk) * (cx - pxk)
                                   + (cy - pyk) * (cy - pyk)
                                   + (cz - pzk) * (cz - pzk);
                    const f64 glb = s_exp(-d2 / sh_gkw2[k]);
                    const f64 sal = cx * kx + cy * ky + cz * kz;
                    const f64 tln = sh_gtln[k];
                    f64 tl = 0.0;
                    if (sal > rk && sal < rk + tln) {
                        const f64 wx = cx - sal * kx;
                        const f64 wy = cy - sal * ky;
                        const f64 wz = cz - sal * kz;
                        const f64 ut = (sal - rk) / tln;
                        const f64 tw = 0.005 + 0.008 * ut;
                        const f64 tf = s_max(1.0 - ut, 0.0);
                        tl = s_exp(
                            -(wx * wx + wy * wy + wz * wz) / (tw * tw))
                            * tf * tf;
                    }
                    const f64 tnt = sh_gtnt[k];
                    const f64 br = 2.60 * glb + 1.15 * tl;
                    or_ += br * (1.85 - 0.90 * tnt);
                    og_ += br * (0.48 + 0.65 * tnt);
                    ob_ += br * (0.58 + 1.15 * tnt);
                }
            }
        }
        const f64 cd = s_exp(-(rca * rca) / (rwr * rwr * 0.22));
        const f64 cgl = s_exp(-(rca * rca) / 0.0085);
        or_ += 8.5 * cd * 1.2 + 2.2 * cgl * 0.75;
        og_ += 8.5 * cd * 1.5 + 2.2 * cgl * 1.05;
        ob_ += 8.5 * cd * 2.2 + 2.2 * cgl * 1.65;
        const f64 sp = s_roman_psf_12(
            static_cast<f64>(px) - wf * 0.5,
            static_cast<f64>(py) - hf * 0.5,
            s_max(hf / 1080.0, 0.45) * 0.85,
            0.0075 / s_max(hf / 540.0, 0.6));
        const f64 dxc = (static_cast<f64>(px) - wf * 0.5) / hf;
        const f64 dyc = (static_cast<f64>(py) - hf * 0.5) / hf;
        const f64 fd = s_clamp(
            1.0 - s_sqrt(dxc * dxc + dyc * dyc) / 0.56, 0.0, 1.0);
        const f64 fd3 = fd * fd * fd;
        out_r[idx] = or_ + 1.15 * fd3 * sp * 0.88;
        out_g[idx] = og_ + 1.15 * fd3 * sp * 0.96;
        out_b[idx] = ob_ + 1.15 * fd3 * sp * 1.25;
        return;
    }
    f64 or_ = 0.0, og_ = 0.0, ob_ = 0.0;
    if (disc >= 0.0 && -b - s_sqrt(disc) > 0.0) {
        const f64 th = -b - s_sqrt(disc);
        f64 nx = 0.0, ny = 0.0, nz = 0.0;
        s_norm3(ox + th * dx, oy + th * dy, oz + th * dz, nx, ny, nz);
        const f64 mu = s_clamp(-s_dot3(nx, ny, nz, dx, dy, dz), 0.0, 1.0);
        f64 t_limb = 1.0;
        if (field_n >= 2U) {
            f64 sh_p[7] = {0.0};
            s_sample_shell8(
                field_f64, field_n, 1.0 - 0.14 * (1.0 - mu), sh_p);
            t_limb = s_clamp(
                sh_p[1] / s_max(s_ro_load(u_f64 + 13), 100.0), 0.55, 1.45);
        }
        const f64 lr = s_max((1.0 - ulr * (1.0 - mu)) * t_limb, 0.10);
        const f64 lg = s_max(
            (1.0 - 0.5 * (ulr + ulb) * (1.0 - mu)) * t_limb, 0.08);
        const f64 lb = s_max((1.0 - ulb * (1.0 - mu)) * t_limb, 0.06);
        const f64 wrp = s_fbm_vnoise3(
            nx * gsc * 0.45 + ph * 0.3, ny * gsc * 0.45, nz * gsc * 0.45);
        const f64 p1 = s_fbm_vnoise3(
            nx * gsc * 0.72 + wrp * 1.35 + ph * 0.25,
            ny * gsc * 0.72 - wrp * 1.10,
            nz * gsc * 0.72 + wrp * 0.85);
        const f64 p2 = s_fbm_vnoise3_fine(
            nx * gsc * 1.65 - 1.3 + wrp * 0.8,
            ny * gsc * 1.65 + 0.7,
            nz * gsc * 1.65 + wrp * 0.6);
        const f64 p3 = s_fbm_vnoise3(
            nx * gsc * 6.4 - 4.2,
            ny * gsc * 6.4 + 2.9,
            nz * gsc * 6.4 - 1.7);
        const f64 ln_ = s_max(1.0 - s_abs(p2), 0.0);
        const f64 cl = ln_ * ln_;
        const f64 gr = s_clamp(
            0.48 + 0.34 * p1 + 0.44 * cl + 0.16 * p3, 0.18, 1.56);
        const f64 fac = s_max(p1 - 0.18, 0.0) * 1.65 * (1.0 - mu * 0.62);
        f64 sm = 1.0;
        if (sam > 0.01) {
            const f64 pfib = 0.72 + 0.28 * s_fbm_vnoise3(
                nx * 38.0, ny * 38.0, nz * 38.0);
            const f64 sx[3] = {0.86, 0.82, 0.74};
            const f64 sy[3] = {0.22, -0.34, 0.52};
            const f64 sz[3] = {0.36, -0.28, -0.24};
            const f64 sr[3] = {0.16, 0.12, 0.10};
            for (int k = 0; k < 3; ++k) {
                const f64 d2 = (nx - sx[k]) * (nx - sx[k])
                               + (ny - sy[k]) * (ny - sy[k])
                               + (nz - sz[k]) * (nz - sz[k]);
                const f64 w2 = sr[k] * sr[k];
                const f64 dip = s_exp(-d2 / (w2 * 0.55)) * pfib;
                const f64 umb = s_exp(-d2 / (w2 * 0.14));
                sm *= s_clamp(1.0 - sam * (0.72 * dip + 0.58 * umb),
                              0.12, 1.0);
            }
        }
        const f64 crb = br0 * br0 * 0.35 + br0 * 0.65;
        const f64 cgb = bg0 * bg0 * 0.35 + bg0 * 0.65;
        const f64 cbb = bb0 * bb0 * 0.35 + bb0 * 0.65;
        const f64 it = 2.05 * (gr + 0.42 * fac) * sm;
        const f64 rim = (1.0 - mu) * (1.0 - mu) * (1.0 - mu) * 0.52 * lam;
        or_ = it * lr * crb + rim * (0.95 * crb + 0.12);
        og_ = it * lg * cgb + rim * (0.72 * cgb + 0.05);
        ob_ = it * lb * cbb + rim * (0.72 * cbb + 0.02);
    } else {
        s_sky_and_roman(dx, dy, dz, px, py, width, height, seed,
            or_, og_, ob_);
    }

    if (rca < 2.65 * rs) {
        const f64 t_lim = (disc >= 0.0 && -b - s_sqrt(disc) > 0.0)
            ? (-b - s_sqrt(disc))
            : s_max(-b + 2.2 * rs, 0.0);
        const f64 t0 = s_max(-b - 2.2 * rs, 0.0);
        if (t_lim > t0) {
            const f64 dt = (t_lim - t0) / 72.0;
            f64 cr = 0.0, cg = 0.0, cb = 0.0;
            const f64 ax[3] = {0.02, -0.04, 0.08};
            const f64 ay[3] = {0.92, -0.84, -0.28};
            const f64 az[3] = {0.39, -0.54, 0.95};
            const f64 ah[3] = {0.24, 0.19, 0.15};
            for (uint32_t s = 0U; s < 72U; ++s) {
                const f64 t = t0 + (static_cast<f64>(s) + 0.5) * dt;
                const f64 pw_x = ox + t * dx;
                const f64 pw_y = oy + t * dy;
                const f64 pw_z = oz + t * dz;
                const f64 rw = s_sqrt(
                    pw_x * pw_x + pw_y * pw_y + pw_z * pw_z);
                if (rw <= rs * 0.995 || rw > 2.6 * rs) {
                    continue;
                }
                const f64 alt = rw - rs;
                const f64 nw_x = pw_x / rw;
                const f64 nw_y = pw_y / rw;
                const f64 nw_z = pw_z / rw;
                const f64 evr = s_clamp(
                    (2.45 * rs - rw) / (1.45 * rs), 0.0, 1.0);
                const f64 env = evr * evr * evr;
                const f64 sn = s_clamp(
                    0.55 + 0.55 * s_fbm_vnoise3(
                        nw_x * 4.2, nw_y * 4.2, nw_z * 4.2 + 0.4),
                    0.08, 1.35);
                f64 c_mul = 1.0;
                if (field_n >= 2U) {
                    f64 sh_c[7] = {0.0};
                    s_sample_shell8(field_f64, field_n, rw / rs, sh_c);
                    c_mul = s_clamp(0.45 + 0.55 * sh_c[0], 0.25, 1.8);
                }
                const f64 ec = 0.28 * wnd
                    * s_exp(-alt / (0.24 + 0.18 * wnd))
                    * sn * env * c_mul * dt;
                cr += ec * (0.85 * br0 + 0.15);
                cg += ec * (0.85 * bg0 + 0.12);
                cb += ec * (0.85 * bb0 + 0.10);
                if (alt < 0.52 && lam > 0.1) {
                    for (int k = 0; k < 3; ++k) {
                        const f64 da = (nw_x - ax[k]) * (nw_x - ax[k])
                                       + (nw_y - ay[k]) * (nw_y - ay[k])
                                       + (nw_z - az[k]) * (nw_z - az[k]);
                        const f64 ha = s_max(
                            ah[k] * (1.0 - s_min(da / 0.12, 1.0)), 0.0);
                        const f64 dh = s_abs(alt - ha);
                        if (da < 0.12 && dh < 0.034) {
                            const f64 wp = s_clamp(
                                0.45 + 0.75 * s_fbm_vnoise3(
                                    nw_x * 24.0, nw_y * 24.0, nw_z * 24.0),
                                0.0, 1.2);
                            const f64 lp = 1.45 * lam
                                * s_exp(-(dh * dh) / 0.00018) * wp * dt;
                            cr += lp * (1.15 * br0 + 0.14);
                            cg += lp * (0.76 * bg0 + 0.04);
                            cb += lp * (0.72 * bb0 + 0.02);
                        }
                    }
                }
            }
            or_ += cr;
            og_ += cg;
            ob_ += cb;
        }
    }
    if (wnd > 0.7 && disc < 0.0) {
        const f64 psf_s = s_max(hf / 1080.0, 0.5);
        const f64 sp = s_roman_psf_12(
            static_cast<f64>(px) - wf * 0.5,
            static_cast<f64>(py) - hf * 0.5,
            1.1 * psf_s, 0.011 / psf_s);
        const f64 gn = 0.032 * (wnd - 0.6);
        or_ += gn * sp * br0;
        og_ += gn * sp * bg0;
        ob_ += gn * sp * bb0;
    }
    out_r[idx] = or_;
    out_g[idx] = og_;
    out_b[idx] = ob_;
}


// - E4: supernova and kilonova kernel section                             - //

/*@
  context_everywhere width > 0 && height > 0 && tile_rows > 0
                  && blockDim.x == 256;
  requires \pointer(u_f64, 24, read)
        && \pointer(field_f64, 8 * field_n, read)
        && \pointer(out_r, width * tile_rows, write)
        && \pointer(out_g, width * tile_rows, write)
        && \pointer(out_b, width * tile_rows, write);
  ensures writes disjoint pixel RGB for E4 supernova/kilonova ejecta;
@*/
extern "C" __global__
__launch_bounds__(256, 2) void stars_supernova_trace(
    const atome_astro::f64* __restrict__ u_f64,
    const atome_astro::f64* __restrict__ field_f64,
    atome_astro::f64* __restrict__ out_r,
    atome_astro::f64* __restrict__ out_g,
    atome_astro::f64* __restrict__ out_b,
    const atome_astro::uint32_t width,
    const atome_astro::uint32_t height,
    const atome_astro::uint32_t row_start,
    const atome_astro::uint32_t tile_rows,
    const atome_astro::uint32_t field_n,
    const atome_astro::uint64_t seed)
{
    using namespace atome_astro;
    __shared__ f64 sh_skx[36];
    __shared__ f64 sh_sky[36];
    __shared__ f64 sh_skz[36];
    __shared__ f64 sh_srk[36];
    __shared__ f64 sh_spx[36];
    __shared__ f64 sh_spy[36];
    __shared__ f64 sh_spz[36];
    __shared__ f64 sh_skw2[36];
    __shared__ f64 sh_sht[36];
    const f64 sn_mode = s_ro_load(u_f64 + 12);
    const f64 r_ej = s_ro_load(u_f64 + 14);
    const f64 tau = 6.28318530717958647692;
    if (sn_mode < 0.5) {
        if (threadIdx.x < 36U) {
            const atome_astro::uint64_t k =
                static_cast<atome_astro::uint64_t>(threadIdx.x);
            const atome_astro::uint64_t hk = seed
                ^ (k * 0x9E3779B97F4A7C15ULL) ^ 0x51A70001ULL;
            const f64 zu = 2.0 * s_hash_u01(hk ^ 0x1111ULL) - 1.0;
            const f64 pu = tau * s_hash_u01(hk ^ 0x2222ULL);
            const f64 sx = s_sqrt(s_max(1.0 - zu * zu, 0.0));
            const f64 kx = sx * s_cos(pu);
            const f64 ky = sx * s_sin(pu);
            const f64 kz = zu;
            const f64 rk = r_ej * (0.32 + 0.96 * s_hash_u01(hk ^ 0x3333ULL));
            const f64 kw = 0.018 + 0.018 * s_hash_u01(hk ^ 0x4444ULL);
            sh_skx[threadIdx.x] = kx;
            sh_sky[threadIdx.x] = ky;
            sh_skz[threadIdx.x] = kz;
            sh_srk[threadIdx.x] = rk;
            sh_spx[threadIdx.x] = kx * rk;
            sh_spy[threadIdx.x] = ky * rk;
            sh_spz[threadIdx.x] = kz * rk;
            sh_skw2[threadIdx.x] = kw * kw;
            sh_sht[threadIdx.x] = s_hash_u01(hk ^ 0x5555ULL);
        }
        __syncthreads();
    }
    const uint32_t idx = blockIdx.x * 256U + threadIdx.x;
    const uint32_t n_px = width * tile_rows;
    if (idx >= n_px || width == 0U || height == 0U || tile_rows == 0U) {
        return;
    }
    const uint32_t py = row_start + (idx / width);
    const uint32_t px = idx % width;
    if (py >= height) {
        return;
    }
    const f64 wf = static_cast<f64>(width);
    const f64 hf = static_cast<f64>(height);
    const f64 aspect = wf / hf;
    const f64 ndc_x = (2.0 * (static_cast<f64>(px) + 0.5) / wf - 1.0)
                      * aspect;
    const f64 ndc_y = 1.0 - 2.0 * (static_cast<f64>(py) + 0.5) / hf;
    const f64 fov_h = s_ro_load(u_f64 + 15);
    const f64 ox = s_ro_load(u_f64 + 0);
    const f64 oy = s_ro_load(u_f64 + 1);
    const f64 oz = s_ro_load(u_f64 + 2);
    const f64 rdx = s_ro_load(u_f64 + 3)
                    + ndc_x * fov_h * s_ro_load(u_f64 + 6)
                    + ndc_y * fov_h * s_ro_load(u_f64 + 9);
    const f64 rdy = s_ro_load(u_f64 + 4)
                    + ndc_x * fov_h * s_ro_load(u_f64 + 7)
                    + ndc_y * fov_h * s_ro_load(u_f64 + 10);
    const f64 rdz = s_ro_load(u_f64 + 5)
                    + ndc_x * fov_h * s_ro_load(u_f64 + 8)
                    + ndc_y * fov_h * s_ro_load(u_f64 + 11);
    const f64 dl = s_max(
        s_sqrt(rdx * rdx + rdy * rdy + rdz * rdz), 1.0e-12);
    const f64 dx = rdx / dl, dy = rdy / dl, dz = rdz / dl;
    const f64 r_bd = r_ej * 1.62;
    const f64 b = s_dot3(ox, oy, oz, dx, dy, dz);
    const f64 c = s_dot3(ox, oy, oz, ox, oy, oz) - r_bd * r_bd;
    const f64 disc = b * b - c;
    const f64 rca = s_sqrt(s_max(
        s_dot3(ox, oy, oz, ox, oy, oz) - b * b, 0.0));
    f64 or_ = 0.0, og_ = 0.0, ob_ = 0.0;
    s_sky_and_roman(dx, dy, dz, px, py, width, height, seed, or_, og_, ob_);
    if (disc > 0.0) {
        const f64 sd = s_sqrt(disc);
        const f64 t0 = s_max(-b - sd, 0.0);
        const f64 t1 = s_max(-b + sd, t0);
        const uint32_t n_steps = (sn_mode < 0.5) ? 192U : 128U;
        const f64 dt = (t1 - t0) / static_cast<f64>(n_steps);
        f64 tr = 1.0, tg = 1.0, tb = 1.0;
        f64 ar = 0.0, ag = 0.0, ab = 0.0;
        for (uint32_t s = 0U; s < n_steps; ++s) {
            const f64 t = t0 + (static_cast<f64>(s) + 0.5) * dt;
            const f64 pw_x = ox + t * dx;
            const f64 pw_y = oy + t * dy;
            const f64 pw_z = oz + t * dz;
            const f64 r = s_max(
                s_sqrt(pw_x * pw_x + pw_y * pw_y + pw_z * pw_z), 1.0e-5);
            const f64 rn = r / r_ej;
            if (rn > 1.56) {
                continue;
            }
            const f64 evr = s_clamp(1.0 - rn / 1.56, 0.0, 1.0);
            const f64 env = evr * evr * evr;
            const f64 nxd = pw_x / r;
            const f64 nyd = pw_y / r;
            const f64 nzd = pw_z / r;

            const f64 nco = s_fbm_vnoise3(
                pw_x * 0.85, pw_y * 0.85, pw_z * 0.85);
            const f64 nmd = s_fbm_vnoise3(
                pw_x * 1.95 + 1.3 + nco * 1.15,
                pw_y * 1.95 - 0.7 - nco * 0.90,
                pw_z * 1.95 + 2.1 + nco * 0.75);
            const f64 nfn = s_fbm_vnoise3(
                pw_x * 4.4 - 2.4 + nmd * 0.85,
                pw_y * 4.4 + 1.9 + nmd * 0.70,
                pw_z * 4.4 - 0.8 - nmd * 0.65);
            const f64 r1b = s_clamp(
                (1.0 - s_abs(nmd * 2.15)) - 0.36, 0.0, 1.0) / 0.64;
            const f64 rd1 = r1b * r1b;
            const f64 r2b = s_clamp(
                (1.0 - s_abs(nfn * 2.15)) - 0.42, 0.0, 1.0) / 0.58;
            const f64 rd2 = r2b * r2b;
            const f64 af = s_fbm_vnoise3(nxd * 5.8, nyd * 5.8, nzd * 5.8);
            const f64 fb = s_clamp((af * 1.85 + 0.5) - 0.46, 0.0, 1.0) / 0.54;
            const f64 fg3 = fb * fb;

            f64 er_v = 0.0, eg_v = 0.0, eb_v = 0.0;
            f64 kr = 0.0, kg = 0.0, kb = 0.0;
            if (sn_mode > 1.5) {
                const f64 rlb = 0.90 + 0.28 * nco + 0.14 * nmd;
                const f64 uchm = s_abs(
                    0.58 * nxd + 0.74 * nyd + 0.34 * nzd);
                const f64 copn = s_max(1.0 - uchm * uchm, 0.0);
                const f64 chmw = 0.12 + 0.88 * copn * copn;
                const f64 dsi = (rn - 0.68 * rlb) / 0.052;
                const f64 dso = (rn - 0.96 * rlb) / 0.044;
                const f64 sin_ = s_exp(-(dsi * dsi)) * env * chmw;
                const f64 sou = s_exp(-(dso * dso)) * env * chmw;
                f64 icv = 0.0;
                if (rn < 0.62 * rlb) {
                    const f64 cw = s_clamp(
                        1.0 - rn / s_max(0.62 * rlb, 0.1), 0.0, 1.0);
                    icv = cw * cw;
                }
                f64 wb1 = 0.0, wb2 = 0.0;
                if (sin_ > 1.0e-7 || sou > 1.0e-7) {
                    const f64 fa = s_fbm_vnoise3(
                        pw_x * 2.35 + 0.45 * nco,
                        pw_y * 2.35 - 0.50 * nco,
                        pw_z * 2.35 + 0.35 * nco);
                    const f64 fbv = s_fbm_vnoise3(
                        pw_x * 2.75 + 4.1 - 0.40 * nmd,
                        pw_y * 2.75 - 2.7 + 0.45 * nmd,
                        pw_z * 2.75 + 1.9 + 0.30 * nmd);
                    const f64 fcv = s_fbm_vnoise3(
                        pw_x * 5.20 - 3.3 + 0.45 * nmd,
                        pw_y * 5.20 + 5.2 - 0.40 * nmd,
                        pw_z * 5.20 - 1.7 + 0.45 * nmd);
                    const f64 qa1 = fa / 0.026;
                    const f64 qb1 = fbv / 0.034;
                    const f64 qa2 = fa / 0.022;
                    const f64 qc2 = fcv / 0.038;
                    wb1 = s_exp(-(qa1 * qa1)) * s_exp(-(qb1 * qb1));
                    wb2 = s_exp(-(qa2 * qa2)) * s_exp(-(qc2 * qc2));
                }
                const f64 zp = (0.82 * nzd - 0.48 * nxd + 0.31 * nyd) * rn;
                const f64 dpt = (rn - 0.24) / 0.015;
                const f64 zpt = zp / 0.009;
                const f64 ptr = s_exp(-(dpt * dpt)) * s_exp(-(zpt * zpt));
                const f64 rjp = s_sqrt(s_max(rn * rn - zp * zp, 0.0));
                const f64 jw = rjp / (0.009 + 0.030 * s_abs(zp));
                const f64 pjt = s_exp(-(jw * jw))
                                * s_exp(-s_abs(zp) * 3.2) * icv;
                const f64 da_ = (rn - 1.08 * rlb) / 0.0075;
                const f64 agt = (nmd > 0.05) ? 1.0 : 0.0;
                const f64 sar = s_exp(-(da_ * da_)) * env * agt * chmw;
                const f64 ored = (wb1 * 1.45 + wb2 * 0.95) * sou;
                const f64 ogld = (wb2 * 1.55 + wb1 * 0.55 * fg3) * sou;
                const f64 io3 = (wb1 * 1.05 + wb2 * 0.85) * sin_;
                const f64 iar = (wb2 * 0.90 * fg3) * sin_;
                const f64 pwn = 0.012 * icv
                                * (0.35 + 0.65 * s_max(nco, 0.0)) * env;
                const f64 psum = pwn + 4.80 * ptr + 4.20 * pjt;
                const f64 kfl = 1.6 * ored + 1.2 * ogld + 0.8 * io3;
                er_v = 44.0 * ored * 2.30 + 38.0 * ogld * 2.05
                       + 30.0 * io3 * 0.08 + 22.0 * iar * 0.16
                       + psum * 0.24 + 18.0 * sar * 0.16;
                eg_v = 44.0 * ored * 0.18 + 38.0 * ogld * 1.06
                       + 30.0 * io3 * 1.75 + 22.0 * iar * 1.85
                       + psum * 0.85 + 18.0 * sar * 0.95;
                eb_v = 44.0 * ored * 0.06 + 38.0 * ogld * 0.12
                       + 30.0 * io3 * 2.25 + 22.0 * iar * 1.15
                       + psum * 2.15 + 18.0 * sar * 2.30;
                kr = kfl * 0.55;
                kg = kfl * 0.90;
                kb = kfl * 1.25;
            } else if (sn_mode >= 0.5) {
                const f64 rco = 0.30 + 0.025 * nco;
                const f64 dco = rn / (rco * 0.88);
                const f64 csf = s_exp(-(dco * dco));
                const f64 ctx = 0.75 + 0.55 * rd1 + 0.40 * rd2;

                const f64 rxy = s_max(s_sqrt(pw_x * pw_x + pw_y * pw_y),
                                      1.0e-5);
                const f64 cp = pw_x / rxy;
                const f64 sp = pw_y / rxy;
                const f64 c2p = cp * cp - sp * sp;
                const f64 s2p = 2.0 * cp * sp;
                const f64 asm_ = 0.16 * (cp * 0.82 + sp * 0.57)
                                 + 0.09 * (c2p * 0.65 - s2p * 0.76);
                const f64 zw = pw_z / r_ej
                               - 0.075 * (sp * 0.88 - cp * 0.47);
                const f64 eqb = s_exp(-(zw * zw) / (0.011 + 0.010 * rn));
                const f64 rbt = 0.68 + asm_ + 0.065 * nco;
                const f64 dbt = (rn - rbt) / 0.18;
                const f64 bnv = s_exp(-(dbt * dbt)) * eqb * env;
                const f64 bfl = (rd1 * 1.15 + rd2 * 1.55) * bnv;
                const f64 bab = bnv * (0.28 + 2.15 * rd1 + 1.45 * rd2);

                const f64 ct = s_abs(pw_z / r);
                const f64 pol = s_clamp(ct * ct, 0.0, 1.0);
                const f64 plc = pol * pol;
                const f64 stk = s_fbm_vnoise3(
                    nxd * 7.2, nyd * 7.2, nzd * 2.0);
                const f64 sb = s_clamp(
                    (1.0 - s_abs(stk * 2.15)) - 0.34, 0.0, 1.0) / 0.66;
                const f64 srb = sb * sb;
                const f64 wdr = s_exp(-s_max(rn - 0.28, 0.0) * 1.55) * env;
                const f64 wdo = (rn > rco * 0.88)
                    ? (plc * wdr * (0.35 * fg3 + 1.25 * srb))
                    : 0.0;
                const f64 jdm = r_ej * (0.055
                                + 0.085 * s_abs(pw_z / r_ej));
                const f64 jw = rxy / jdm;
                const f64 jr = s_exp(-(jw * jw));
                const f64 jsp = (rn > rco && rn < 1.26)
                    ? (jr * s_exp(-(rn - 0.26) * 1.25)
                       * (0.40 + 1.15 * rd2) * env)
                    : 0.0;

                const f64 cm = s_clamp((rco + 0.06 - rn) / 0.18, 0.0, 1.0);
                const f64 kco = 5.5 * cm * cm * cm;
                const f64 kla = 5.4 * bab;
                er_v = csf * ctx * 1.85 + 9.40 * bfl * 1.58
                       + 2.85 * wdo * 0.12 + 3.60 * jsp * 0.42;
                eg_v = csf * ctx * 2.15 + 9.40 * bfl * 0.20
                       + 2.85 * wdo * 0.72 + 3.60 * jsp * 1.12;
                eb_v = csf * ctx * 2.85 + 9.40 * bfl * 0.18
                       + 2.85 * wdo * 1.85 + 3.60 * jsp * 1.95;
                kr = kco + kla * 0.55;
                kg = kco + kla * 1.25;
                kb = kco + kla * 2.40;
            } else {
                const f64 dfk = rn / 0.12;
                const f64 kco = 2.2 * s_exp(-(dfk * dfk));
                const f64 dfl = rn / 0.10;
                const f64 fls = s_exp(-(dfl * dfl));
                const f64 dhl = rn / 0.24;
                const f64 hlo = s_exp(-(dhl * dhl));

                f64 rvl = 0.0;
                if (rn >= 0.04 && rn <= 1.48) {
                    const f64 a1 = s_fbm_vnoise3(
                        nxd * 3.8 + rn * 0.45,
                        nyd * 3.8 - rn * 0.35,
                        nzd * 3.8 + 1.2);
                    const f64 a2 = s_fbm_vnoise3(
                        nxd * 4.2 - 2.1 - rn * 0.30,
                        nyd * 4.2 + 1.7 + rn * 0.40,
                        nzd * 4.2 - 0.9);
                    const f64 q1 = a1 / 0.064;
                    const f64 q2 = a2 / 0.074;
                    const f64 rcr = s_exp(-(q1 * q1)) * s_exp(-(q2 * q2));
                    const f64 rch = 0.72 + 0.76
                                    * s_clamp(0.5 + nco, 0.0, 1.0);
                    const f64 rin = s_clamp((rn - 0.04) / 0.18, 0.0, 1.0);
                    const f64 ur = s_clamp(rn / rch, 0.0, 1.0);
                    const f64 fr = s_max(1.0 - ur, 0.0);
                    rvl = rcr * (rin * rin * fr * fr) * (0.60 + 1.20 * rd2);
                }
                const f64 cl_ = s_clamp(rn / 1.10, 0.0, 1.0);

                const f64 zt = (0.78 * nzd + 0.52 * nxd - 0.34 * nyd) * rn;
                const f64 drg = (rn - (0.64 + 0.10 * nco)) / 0.018;
                const f64 zrg = zt / 0.016;
                const f64 rng = s_exp(-(drg * drg)) * s_exp(-(zrg * zrg))
                                * (0.28 + 1.95 * rd2) * env;

                er_v = fls * 9.5 * 1.9 + hlo * 1.1 * 0.85
                       + rvl * 30.0 * (0.78 + 1.50 * cl_)
                       + rng * 13.5 * (0.65 + 1.15 * rd1);
                eg_v = fls * 9.5 * 2.3 + hlo * 1.1 * 1.15
                       + rvl * 30.0 * (1.28 - 0.88 * cl_)
                       + rng * 13.5 * 1.28;
                eb_v = fls * 9.5 * 3.1 + hlo * 1.1 * 1.75
                       + rvl * 30.0 * (1.88 - 1.65 * cl_)
                       + rng * 13.5 * 1.60;
                kr = kco + rvl * 1.2;
                kg = kco + rvl * 1.6;
                kb = kco + rvl * 2.1;
            }
            f64 em_mul = 1.0;
            f64 kap_mul = 1.0;
            if (field_n >= 2U) {
                f64 sh_s[7] = {0.0};
                s_sample_shell8(field_f64, field_n, rn, sh_s);
                em_mul = s_clamp(sh_s[0] * sh_s[3], 0.25, 2.5);
                kap_mul = s_clamp(
                    sh_s[2] * (0.75 + 0.45 * sh_s[4]), 0.35, 2.2);
            }
            ar += tr * (er_v * em_mul) * dt;
            ag += tg * (eg_v * em_mul) * dt;
            ab += tb * (eb_v * em_mul) * dt;
            tr *= s_exp(-(kr * kap_mul) * dt);
            tg *= s_exp(-(kg * kap_mul) * dt);
            tb *= s_exp(-(kb * kap_mul) * dt);
        }
        or_ = or_ * tr + ar;
        og_ = og_ * tg + ag;
        ob_ = ob_ * tb + ab;
    }

    if (sn_mode < 0.5 && rca <= r_ej * 1.75) {
        for (uint32_t k = 0U; k < 36U; ++k) {
            const f64 pxk = sh_spx[k];
            const f64 pyk = sh_spy[k];
            const f64 pzk = sh_spz[k];
            const f64 tp = (pxk - ox) * dx + (pyk - oy) * dy
                           + (pzk - oz) * dz;
            if (tp > 0.0) {
                const f64 kx = sh_skx[k];
                const f64 ky = sh_sky[k];
                const f64 kz = sh_skz[k];
                const f64 rk = sh_srk[k];
                const f64 cx = ox + tp * dx;
                const f64 cy = oy + tp * dy;
                const f64 cz = oz + tp * dz;
                const f64 d2 = (cx - pxk) * (cx - pxk)
                               + (cy - pyk) * (cy - pyk)
                               + (cz - pzk) * (cz - pzk);
                const f64 knt = s_exp(-d2 / sh_skw2[k]);
                const f64 sal = cx * kx + cy * ky + cz * kz;
                f64 wk = 0.0;
                if (sal > 0.18 * r_ej && sal < rk) {
                    const f64 wx = cx - sal * kx;
                    const f64 wy = cy - sal * ky;
                    const f64 wz = cz - sal * kz;
                    const f64 ww = 0.008 + 0.012 * (sal / rk);
                    const f64 tf = s_clamp(sal / rk, 0.0, 1.0);
                    wk = s_exp(-(wx * wx + wy * wy + wz * wz) / (ww * ww))
                         * tf * tf;
                }
                const f64 ht = sh_sht[k];
                const f64 br = 2.40 * knt + 1.15 * wk;
                or_ += br * (1.25 + 0.55 * (1.0 - ht));
                og_ += br * (0.72 + 0.55 * ht);
                ob_ += br * (0.28 + 1.05 * ht);
            }
        }
    } else if (sn_mode > 1.5) {
        if (rca <= r_ej * 1.75) {
            for (atome_astro::uint64_t k = 0ULL; k < 40ULL; ++k) {
                const atome_astro::uint64_t hk = seed
                    ^ (k * 0xBF58476D1CE4E5B9ULL) ^ 0xCA5A0002ULL;
                const f64 zu = 2.0 * s_hash_u01(hk ^ 0x1111ULL) - 1.0;
                const f64 pu = tau * s_hash_u01(hk ^ 0x2222ULL);
                const f64 sx = s_sqrt(s_max(1.0 - zu * zu, 0.0));
                const f64 kx = sx * s_cos(pu);
                const f64 ky = sx * s_sin(pu);
                const f64 kz = zu;
                const f64 ln = 0.88 + 0.32 * s_fbm_vnoise3(
                    kx * 2.1, ky * 2.1, kz * 2.1);
                const f64 rk = r_ej * ln
                               * (0.82 + 0.42 * s_hash_u01(hk ^ 0x3333ULL));
                const f64 pxk = kx * rk, pyk = ky * rk, pzk = kz * rk;
                const f64 tp = (pxk - ox) * dx + (pyk - oy) * dy
                               + (pzk - oz) * dz;
                if (tp > 0.0) {
                    const f64 cx = ox + tp * dx;
                    const f64 cy = oy + tp * dy;
                    const f64 cz = oz + tp * dz;
                    const f64 d2 = (cx - pxk) * (cx - pxk)
                                   + (cy - pyk) * (cy - pyk)
                                   + (cz - pzk) * (cz - pzk);
                    const f64 kw = 0.014 + 0.014 * s_hash_u01(hk ^ 0x4444ULL);
                    const f64 knt = s_exp(-d2 / (kw * kw));
                    const f64 el = s_hash_u01(hk ^ 0x5555ULL);
                    if (el < 0.36) {
                        or_ += knt * 2.35;
                        og_ += knt * 0.32;
                        ob_ += knt * 0.14;
                    } else if (el < 0.72) {
                        or_ += knt * 2.15;
                        og_ += knt * 1.18;
                        ob_ += knt * 0.22;
                    } else {
                        or_ += knt * 0.16;
                        og_ += knt * 1.80;
                        ob_ += knt * 2.20;
                    }
                }
            }
        }
        const f64 nsc = s_exp(-(rca * rca) / 0.00065);
        const f64 nsh = s_exp(-(rca * rca) / 0.0055);
        or_ += 24.0 * nsc * 0.92 + 3.2 * nsh * 0.35;
        og_ += 24.0 * nsc * 1.00 + 3.2 * nsh * 0.82;
        ob_ += 24.0 * nsc * 1.38 + 3.2 * nsh * 1.55;
        const f64 sp = s_roman_psf_12(
            static_cast<f64>(px) - wf * 0.5,
            static_cast<f64>(py) - hf * 0.5,
            s_max(hf / 1080.0, 0.45) * 0.55,
            0.014 / s_max(hf / 540.0, 0.6));
        const f64 dxc = (static_cast<f64>(px) - wf * 0.5) / hf;
        const f64 dyc = (static_cast<f64>(py) - hf * 0.5) / hf;
        const f64 rc = s_sqrt(dxc * dxc + dyc * dyc);
        const f64 fd = s_clamp(1.0 - rc / 0.24, 0.0, 1.0);
        const f64 fd3 = fd * fd * fd;
        or_ += 0.95 * fd3 * sp * 0.85;
        og_ += 0.95 * fd3 * sp * 0.96;
        ob_ += 0.95 * fd3 * sp * 1.28;
    }
    out_r[idx] = or_;
    out_g[idx] = og_;
    out_b[idx] = ob_;
}
