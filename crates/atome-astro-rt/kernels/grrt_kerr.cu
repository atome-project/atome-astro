// SPDX-License-Identifier: MIT
// Self-contained header-free CUDA C++20 kernels: grrt_kerr.cu.
//   - grrt_kerr_init_rays:        on-GPU SplitMix64 Kerr-Schild ray init.
//   - grrt_kerr_step:             batched Hamiltonian RK4 + Woodcock step
//                                 with unclamped Planck spectral radiance.
//   - grrt_kerr_accumulate_chunk: ascending per-pixel chunk reduction.
// Zero #include, zero atomicAdd; exact 0-ULP match with Rust CPU under
// --fmad=false --ftz=false --prec-div=true --prec-sqrt=true.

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

[[nodiscard]] __device__ __forceinline__ bool astro_isfinite(const f64 x)
{
#ifdef __CUDACC__
    return isfinite(x);
#else
    return __builtin_isfinite(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64 astro_fabs(const f64 x)
{
#ifdef __CUDACC__
    return fabs(x);
#else
    return __builtin_fabs(x);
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

[[nodiscard]] __device__ __forceinline__ f64 astro_log(const f64 x)
{
#ifdef __CUDACC__
    return log(x);
#else
    return __builtin_log(x);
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

[[nodiscard]] __device__ __forceinline__ f64 astro_sin(const f64 x)
{
#ifdef __CUDACC__
    return sin(x);
#else
    return __builtin_sin(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64 astro_cos(const f64 x)
{
#ifdef __CUDACC__
    return cos(x);
#else
    return __builtin_cos(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64 astro_floor(const f64 x)
{
#ifdef __CUDACC__
    return floor(x);
#else
    return __builtin_floor(x);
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

[[nodiscard]] __device__ __forceinline__ f64
astro_clamp(const f64 x, const f64 lo, const f64 hi)
{
    if (x < lo) {
        return lo;
    }
    if (x > hi) {
        return hi;
    }
    return x;
}

}  // namespace atome_astro
#endif


// - constants section                                                     - //

#ifndef ATOME_ASTRO_CUDA_CONSTANTS_DEFINED
#define ATOME_ASTRO_CUDA_CONSTANTS_DEFINED
namespace atome_astro {

inline constexpr uint32_t k_ok                   = 0U;
inline constexpr uint32_t k_err_rng_exhausted    = 1U;
inline constexpr uint32_t k_err_majorant         = 2U;
inline constexpr uint32_t k_err_bad_flag         = 3U;
inline constexpr uint32_t k_err_overflow         = 4U;
inline constexpr uint32_t k_err_nonfinite_input  = 5U;
inline constexpr uint32_t k_err_nonfinite_output = 6U;
inline constexpr uint32_t k_err_empty_reduction  = 7U;

inline constexpr uint64_t k_golden       = 0x9E3779B97F4A7C15ULL;
inline constexpr uint64_t k_mix1         = 0xBF58476D1CE4E5B9ULL;
inline constexpr uint64_t k_mix2         = 0x94D049BB133111EBULL;
inline constexpr uint64_t k_f64_one_bits = 0x3FF0000000000000ULL;

inline constexpr f64 k_tau             = 6.283185307179586476925286766559;
inline constexpr f64 k_nt_peak         = 0.0566527654;
inline constexpr f64 k_majorant_safety = 1.000001;
inline constexpr f64 k_majorant_floor  = 1.0e-4;

}  // namespace atome_astro
#endif


// - device physics helpers section                                        - //

namespace atome_astro {

[[nodiscard]] __device__ __forceinline__ f64
astro_rng_next_f64(const uint64_t origin,
                   uint64_t&      counter,
                   const uint64_t limit,
                   uint32_t&      err)
{
    if (counter >= limit) {
        err = k_err_rng_exhausted;
        return 0.0;
    }
    const uint64_t next_c = counter + 1ULL;
    const uint64_t state  = origin + next_c * k_golden;
    uint64_t       z      = state;
    z                     = (z ^ (z >> 30U)) * k_mix1;
    z                     = (z ^ (z >> 27U)) * k_mix2;
    const uint64_t word   = z ^ (z >> 31U);
    counter               = next_c;
    const uint64_t bits   = k_f64_one_bits + (word / 4096ULL);
    return astro_bits_to_f64(bits) - 1.0;
}

__device__ __forceinline__ void
astro_normalize_dir(f64& u, f64& v, f64& w)
{
    const f64 n2 = u * u + v * v + w * w;
    if (astro_f64_to_bits(n2) == k_f64_one_bits) {
        return;
    }
    const f64 norm = astro_sqrt(n2);
    u              = u / norm;
    v              = v / norm;
    w              = w / norm;
}

[[nodiscard]] __device__ __forceinline__ uint64_t
astro_star_splitmix64(uint64_t z)
{
    z = (z ^ (z >> 30U)) * k_mix1;
    z = (z ^ (z >> 27U)) * k_mix2;
    return z ^ (z >> 31U);
}

[[nodiscard]] __device__ __forceinline__ f64
astro_star_u01(const uint64_t word)
{
    const uint64_t bits = k_f64_one_bits + (word / 4096ULL);
    return astro_bits_to_f64(bits) - 1.0;
}

[[nodiscard]] __device__ __forceinline__ f64
astro_smoothstep(const f64 edge0, const f64 edge1, const f64 x)
{
    const f64 t = astro_clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

__device__ __forceinline__ void
astro_noise_cell_coord(const f64 v, uint32_t& out_idx, f64& out_frac)
{
    const f64      t      = astro_clamp(v + 32768.0, 0.0, 65534.0);
    const f64      fl     = astro_floor(t);
    const f64      biased = fl + 4503599627370496.0;
    const uint64_t bits   = astro_f64_to_bits(biased);
    out_idx               = static_cast<uint32_t>(bits & 0xFFFFULL);
    out_frac              = t - fl;
}

[[nodiscard]] __device__ __forceinline__ f64
astro_hash_corner_3d(const uint32_t ix,
                     const uint32_t iy,
                     const uint32_t iz,
                     const uint64_t seed)
{
    const uint64_t h = (static_cast<uint64_t>(ix) * k_golden)
                       ^ (static_cast<uint64_t>(iy) * k_mix1)
                       ^ (static_cast<uint64_t>(iz) * k_mix2)
                       ^ seed;
    return astro_star_u01(astro_star_splitmix64(h));
}

[[nodiscard]] __device__ __forceinline__ f64
astro_value_noise_3d(const f64      x,
                     const f64      y,
                     const f64      z,
                     const uint64_t seed)
{
    uint32_t ix = 0U, iy = 0U, iz = 0U;
    f64      fx = 0.0, fy = 0.0, fz = 0.0;
    astro_noise_cell_coord(x, ix, fx);
    astro_noise_cell_coord(y, iy, fy);
    astro_noise_cell_coord(z, iz, fz);
    const f64 ux = fx * fx * (3.0 - 2.0 * fx);
    const f64 uy = fy * fy * (3.0 - 2.0 * fy);
    const f64 uz = fz * fz * (3.0 - 2.0 * fz);

    f64 acc_z = 0.0;
    for (uint32_t dz = 0U; dz < 2U; ++dz) {
        const f64 wz    = (dz == 0U) ? (1.0 - uz) : uz;
        f64       acc_y = 0.0;
        for (uint32_t dy = 0U; dy < 2U; ++dy) {
            const f64 wy = (dy == 0U) ? (1.0 - uy) : uy;
            const f64 c0 = astro_hash_corner_3d(ix, iy + dy, iz + dz, seed);
            const f64 c1 = astro_hash_corner_3d(ix + 1U, iy + dy, iz + dz,
                                                seed);
            const f64 lx = c0 + (c1 - c0) * ux;
            acc_y        = acc_y + wy * lx;
        }
        acc_z = acc_z + wz * acc_y;
    }
    return astro_clamp(acc_z, 0.0, 1.0);
}

[[nodiscard]] __device__ __forceinline__ f64
astro_fbm_3d(const f64      x,
             const f64      y,
             const f64      z,
             const uint64_t seed,
             const uint32_t octaves)
{
    f64            sum   = 0.0;
    f64            norm  = 0.0;
    f64            amp   = 0.5;
    f64            px    = x;
    f64            py    = y;
    f64            pz    = z;
    uint64_t       s     = seed;
    const uint32_t count = (octaves < 4U) ? octaves : 4U;
    for (uint32_t i = 0U; i < count; ++i) {
        sum  = sum + amp * astro_value_noise_3d(px, py, pz, s);
        norm = norm + amp;
        px   = px * 2.03 + 17.3;
        py   = py * 2.03 - 11.7;
        pz   = pz * 2.03 + 23.1;
        s    = s + k_golden;
        amp  = amp * 0.5;
    }
    return (norm > 0.0) ? astro_clamp(sum / norm, 0.0, 1.0) : 0.0;
}

__device__ __forceinline__ void
astro_disk_texture(const f64 px,
                   const f64 pz,
                   const f64 rho,
                   const f64 r_s,
                   const f64 phase_shift,
                   f64&      out_density,
                   f64&      out_emit,
                   f64&      out_fbm)
{
    const f64 r_rs  = rho / r_s;
    const f64 twist = 13.5 / astro_sqrt(r_rs) + phase_shift;
    const f64 ct    = astro_cos(twist);
    const f64 st    = astro_sin(twist);
    const f64 c1    = px / rho;
    const f64 s1    = pz / rho;
    const f64 rx    = c1 * ct - s1 * st;
    const f64 rz    = s1 * ct + c1 * st;

    const f64 n1 = astro_value_noise_3d(rx * 2.2, rz * 2.2, r_rs * 1.15,
                                        0xD15C0001ULL);
    const f64 n2 = astro_value_noise_3d(rx * 4.8 + 3.7, rz * 4.8 - 2.1,
                                        r_rs * 2.65, 0xD15C0002ULL);
    const f64 n3 = astro_value_noise_3d(rx * 10.5 - 5.3, rz * 10.5 + 4.9,
                                        r_rs * 5.80, 0xD15C0003ULL);
    const f64 n4 = astro_value_noise_3d(rx * 22.0 + 9.1, rz * 22.0 - 7.4,
                                        r_rs * 12.2, 0xD15C0004ULL);
    const f64 fbm   = 0.46 * n1 + 0.28 * n2 + 0.17 * n3 + 0.09 * n4;
    const f64 ridge = 1.0 - astro_fabs(2.0 * n2 - 1.0);
    out_density = astro_clamp(0.65 + 0.22 * fbm + 0.13 * fbm * ridge,
                              0.65, 1.0);
    const f64 fbm_c  = fbm * fbm;
    const f64 lane   = astro_clamp((n1 - 0.32) / 0.42, 0.0, 1.0);
    const f64 lane_s = lane * lane * (3.0 - 2.0 * lane);
    out_emit = (0.08 + 1.45 * fbm_c + 0.95 * ridge * fbm)
               * (0.28 + 0.95 * lane_s);
    out_fbm  = fbm;
}

__device__ __forceinline__ void
astro_star_cell_coord(const f64      t,
                      const uint32_t grid_n,
                      uint32_t&      out_idx,
                      f64&           out_frac)
{
    uint32_t lo = 0U;
    uint32_t hi = grid_n;
    while (lo + 1U < hi) {
        const uint32_t mid = (lo + hi) / 2U;
        if (t >= static_cast<f64>(mid)) {
            lo = mid;
        }
        else {
            hi = mid;
        }
    }
    out_idx  = lo;
    out_frac = t - static_cast<f64>(lo);
}

__device__ __forceinline__ void
astro_cubemap_project(const f64 du,
                      const f64 dv,
                      const f64 dw,
                      uint64_t& out_face,
                      f64&      out_u,
                      f64&      out_v)
{
    const f64 au = astro_fabs(du);
    const f64 av = astro_fabs(dv);
    const f64 aw = astro_fabs(dw);
    if (au >= av && au >= aw) {
        const f64 inv = (au > 0.0) ? (1.0 / au) : 0.0;
        if (du >= 0.0) {
            out_face = 0ULL;
            out_u    = dv * inv;
            out_v    = dw * inv;
        }
        else {
            out_face = 1ULL;
            out_u    = (-dv) * inv;
            out_v    = dw * inv;
        }
    }
    else if (av >= aw) {
        const f64 inv = (av > 0.0) ? (1.0 / av) : 0.0;
        if (dv >= 0.0) {
            out_face = 2ULL;
            out_u    = du * inv;
            out_v    = dw * inv;
        }
        else {
            out_face = 3ULL;
            out_u    = (-du) * inv;
            out_v    = dw * inv;
        }
    }
    else {
        const f64 inv = (aw > 0.0) ? (1.0 / aw) : 0.0;
        if (dw >= 0.0) {
            out_face = 4ULL;
            out_u    = du * inv;
            out_v    = dv * inv;
        }
        else {
            out_face = 5ULL;
            out_u    = (-du) * inv;
            out_v    = dv * inv;
        }
    }
}

__device__ __forceinline__ void
astro_cubemap_unproject(const uint64_t face,
                        const f64      u_f,
                        const f64      v_f,
                        f64&           out_x,
                        f64&           out_y,
                        f64&           out_z)
{
    f64 x = 0.0, y = 0.0, z = 0.0;
    if (face == 0ULL) {
        x = 1.0;
        y = u_f;
        z = v_f;
    } else if (face == 1ULL) {
        x = -1.0;
        y = -u_f;
        z = v_f;
    } else if (face == 2ULL) {
        x = u_f;
        y = 1.0;
        z = v_f;
    } else if (face == 3ULL) {
        x = -u_f;
        y = -1.0;
        z = v_f;
    } else if (face == 4ULL) {
        x = u_f;
        y = v_f;
        z = 1.0;
    } else {
        x = -u_f;
        y = v_f;
        z = -1.0;
    }
    const f64 inv = 1.0 / astro_sqrt(x * x + y * y + z * z);
    out_x         = x * inv;
    out_y         = y * inv;
    out_z         = z * inv;
}

__device__ __forceinline__ void
astro_star_spectral_rgb(const f64 tint, f64& tr, f64& tg, f64& tb)
{
    if (tint < 0.06) {
        tr = 0.66;
        tg = 0.80;
        tb = 1.00;
    } else if (tint < 0.20) {
        tr = 0.88;
        tg = 0.93;
        tb = 1.00;
    } else if (tint < 0.42) {
        tr = 1.00;
        tg = 0.97;
        tb = 0.90;
    } else if (tint < 0.66) {
        tr = 1.00;
        tg = 0.91;
        tb = 0.74;
    } else if (tint < 0.86) {
        tr = 1.00;
        tg = 0.76;
        tb = 0.48;
    } else {
        tr = 1.00;
        tg = 0.52;
        tb = 0.30;
    }
}

__device__ __forceinline__ void
astro_cubemap_star_layer(const f64      du,
                         const f64      dv,
                         const f64      dw,
                         const uint64_t face,
                         const f64      u_f,
                         const f64      v_f,
                         const uint32_t grid_n,
                         const uint64_t seed,
                         const f64      prob_thresh,
                         const f64      r_core,
                         const f64      cutoff_ch2,
                         const f64      bright_base,
                         const f64      bright_span,
                         const uint32_t mag_power,
                         const f64      halo_strength,
                         const f64      margin,
                         f64&           out_r,
                         f64&           out_g,
                         f64&           out_b)
{
    const f64 gn_f = static_cast<f64>(grid_n);
    const f64 fu   = (u_f + 1.0) * 0.5 * gn_f;
    const f64 fv   = (v_f + 1.0) * 0.5 * gn_f;
    uint32_t  ix0  = 0U;
    uint32_t  iy0  = 0U;
    f64       fx0  = 0.0;
    f64       fy0  = 0.0;
    astro_star_cell_coord(fu, grid_n, ix0, fx0);
    astro_star_cell_coord(fv, grid_n, iy0, fy0);
    const f64 span   = 1.0 - 2.0 * margin;
    const f64 inv_c2 = 1.0 / (r_core * r_core);
    const f64 inv_h2 = 1.0 / (1.3e-3 * 1.3e-3);
    out_r            = 0.0;
    out_g            = 0.0;
    out_b            = 0.0;

    for (uint32_t oy = 0U; oy < 3U; ++oy) {
        if ((oy == 0U && iy0 == 0U) || (oy == 2U && iy0 + 1U >= grid_n)) {
            continue;
        }
        const uint32_t iy = iy0 + oy - 1U;
        for (uint32_t ox = 0U; ox < 3U; ++ox) {
            if ((ox == 0U && ix0 == 0U)
                || (ox == 2U && ix0 + 1U >= grid_n)) {
                continue;
            }
            const uint32_t ix = ix0 + ox - 1U;
            const uint64_t key =
                (face << 40U) ^ (static_cast<uint64_t>(ix) << 20U) ^
                static_cast<uint64_t>(iy) ^ seed;
            const uint64_t h0 = astro_star_splitmix64(key);
            if (astro_star_u01(h0) >= prob_thresh) {
                continue;
            }
            const uint64_t h1 = astro_star_splitmix64(key + k_golden);
            const uint64_t h2 = astro_star_splitmix64(
                key + 0x3C6EF372FE94F82AULL);
            const f64 cx = margin + span * astro_star_u01(h1);
            const f64 cy = margin + span * astro_star_u01(h2);
            const f64 su = 2.0 * (static_cast<f64>(ix) + cx) / gn_f - 1.0;
            const f64 sv = 2.0 * (static_cast<f64>(iy) + cy) / gn_f - 1.0;
            f64       sx = 0.0, sy = 0.0, sz = 0.0;
            astro_cubemap_unproject(face, su, sv, sx, sy, sz);
            const f64 dx  = du - sx;
            const f64 dy  = dv - sy;
            const f64 dz  = dw - sz;
            const f64 ch2 = dx * dx + dy * dy + dz * dz;
            if (ch2 >= cutoff_ch2) {
                continue;
            }
            const uint64_t h3 = astro_star_splitmix64(
                key + 0xDA866D2B7DE0743FULL);
            const f64 mu   = astro_star_u01(h3);
            f64       mpow = 0.0;
            if (mag_power == 2U) {
                mpow = mu * mu;
            } else if (mag_power == 3U) {
                mpow = mu * mu * mu;
            } else {
                const f64 m2 = mu * mu;
                mpow         = m2 * m2;
            }
            const f64 mag  = bright_base + bright_span * mpow;
            const f64 core = astro_exp(-ch2 * inv_c2);
            const f64 halo = (halo_strength > 0.0)
                                 ? (halo_strength * astro_exp(-ch2 * inv_h2))
                                 : 0.0;
            const f64 w    = mag * (core + halo);
            const f64 tint = astro_star_u01(astro_star_splitmix64(h3));
            f64       tr = 0.0, tg = 0.0, tb = 0.0;
            astro_star_spectral_rgb(tint, tr, tg, tb);
            out_r = out_r + w * tr;
            out_g = out_g + w * tg;
            out_b = out_b + w * tb;
        }
    }
}

__device__ __forceinline__ void
astro_cubemap_galaxy_layer(const f64      du,
                           const f64      dv,
                           const f64      dw,
                           const uint64_t face,
                           const f64      u_f,
                           const f64      v_f,
                           f64&           out_r,
                           f64&           out_g,
                           f64&           out_b)
{
    const uint32_t grid_n = 32U;
    const f64      gn_f   = static_cast<f64>(grid_n);
    const f64      fu     = (u_f + 1.0) * 0.5 * gn_f;
    const f64      fv     = (v_f + 1.0) * 0.5 * gn_f;
    uint32_t       ix0    = 0U;
    uint32_t       iy0    = 0U;
    f64            fx0    = 0.0;
    f64            fy0    = 0.0;
    astro_star_cell_coord(fu, grid_n, ix0, fx0);
    astro_star_cell_coord(fv, grid_n, iy0, fy0);
    const uint64_t seed   = 0x47414C4158593031ULL;
    const f64      margin = 0.22;
    const f64      span   = 1.0 - 2.0 * margin;
    out_r                 = 0.0;
    out_g                 = 0.0;
    out_b                 = 0.0;

    for (uint32_t oy = 0U; oy < 3U; ++oy) {
        if ((oy == 0U && iy0 == 0U) || (oy == 2U && iy0 + 1U >= grid_n)) {
            continue;
        }
        const uint32_t iy = iy0 + oy - 1U;
        for (uint32_t ox = 0U; ox < 3U; ++ox) {
            if ((ox == 0U && ix0 == 0U)
                || (ox == 2U && ix0 + 1U >= grid_n)) {
                continue;
            }
            const uint32_t ix = ix0 + ox - 1U;
            const uint64_t key =
                (face << 40U) ^ (static_cast<uint64_t>(ix) << 20U) ^
                static_cast<uint64_t>(iy) ^ seed;
            const uint64_t h0 = astro_star_splitmix64(key);
            if (astro_star_u01(h0) >= 0.055) {
                continue;
            }
            const uint64_t h1 = astro_star_splitmix64(key + k_golden);
            const uint64_t h2 = astro_star_splitmix64(
                key + 0x3C6EF372FE94F82AULL);
            const f64 cx = margin + span * astro_star_u01(h1);
            const f64 cy = margin + span * astro_star_u01(h2);
            const f64 su = 2.0 * (static_cast<f64>(ix) + cx) / gn_f - 1.0;
            const f64 sv = 2.0 * (static_cast<f64>(iy) + cy) / gn_f - 1.0;
            f64       gx = 0.0, gy = 0.0, gz = 0.0;
            astro_cubemap_unproject(face, su, sv, gx, gy, gz);
            const f64 dx  = du - gx;
            const f64 dy  = dv - gy;
            const f64 dz  = dw - gz;
            const f64 ch2 = dx * dx + dy * dy + dz * dz;
            if (ch2 >= 3.7e-5) {
                continue;
            }

            const uint64_t h3 = astro_star_splitmix64(
                key + 0xDA866D2B7DE0743FULL);
            const uint64_t h4    = astro_star_splitmix64(h3);
            const uint64_t h5    = astro_star_splitmix64(h4);
            const f64      r_gal = 6.5e-4 + 7.0e-4 * astro_star_u01(h3);
            const f64      q     = 0.26 + 0.42 * astro_star_u01(h4);
            const f64      ang   = k_tau * astro_star_u01(h5);
            const f64      ca    = astro_cos(ang);
            const f64      sa    = astro_sin(ang);

            f64 t1x = 0.0, t1y = 0.0, t1z = 0.0;
            if (astro_fabs(gy) < 0.9) {
                const f64 bx  = -gz;
                const f64 bz  = gx;
                const f64 inv = 1.0 / astro_sqrt(bx * bx + bz * bz);
                t1x           = bx * inv;
                t1y           = 0.0;
                t1z           = bz * inv;
            } else {
                const f64 by  = gz;
                const f64 bz  = -gy;
                const f64 inv = 1.0 / astro_sqrt(by * by + bz * bz);
                t1x           = 0.0;
                t1y           = by * inv;
                t1z           = bz * inv;
            }
            const f64 t2x   = gy * t1z - gz * t1y;
            const f64 t2y   = gz * t1x - gx * t1z;
            const f64 t2z   = gx * t1y - gy * t1x;
            const f64 px    = dx * t1x + dy * t1y + dz * t1z;
            const f64 py    = dx * t2x + dy * t2y + dz * t2z;
            const f64 rx    = px * ca - py * sa;
            const f64 ry    = (px * sa + py * ca) / q;
            const f64 r_ell = astro_sqrt(rx * rx + ry * ry);
            if (r_ell > 4.5 * r_gal) {
                continue;
            }
            const f64 nr   = r_ell / r_gal;
            const f64 prof = 0.35 * astro_exp(-nr)
                             + 0.65 * astro_exp(-3.5 * nr);
            const f64 br_u = astro_star_u01(astro_star_splitmix64(h5));
            const f64 mag  = (0.16 + 0.24 * br_u * br_u) * prof;
            const bool is_el =
                astro_star_u01(astro_star_splitmix64(h5 + 17ULL)) < 0.55;
            const f64 cr = is_el ? 1.00 : 0.78;
            const f64 cg = is_el ? 0.86 : 0.88;
            const f64 cb = is_el ? 0.66 : 1.00;
            out_r        = out_r + mag * cr;
            out_g        = out_g + mag * cg;
            out_b        = out_b + mag * cb;
        }
    }
}

#ifdef __CUDACC__
__device__ __noinline__ void
#else
inline void
#endif
astro_sky_rgb(const f64 du,
              const f64 dv,
              const f64 dw,
              f64&      out_r,
              f64&      out_g,
              f64&      out_b)
{
    const f64 gn_x = -0.22000000000000003;
    const f64 gn_y = 0.8200000000000001;
    const f64 gn_z = 0.5283937925449164;
    const f64 gc_x = -0.7767958702084138;
    const f64 gc_y = 0.18038865550441702;
    const f64 gc_z = -0.6033639937819143;

    const f64 glat     = du * gn_x + dv * gn_y + dw * gn_z;
    const f64 glat2    = glat * glat;
    const f64 mw_broad = astro_exp(-16.0 * glat2);
    const f64 mw_core  = astro_exp(-64.0 * glat2);
    const f64 g_dot    = astro_clamp(du * gc_x + dv * gc_y + dw * gc_z,
                                     0.0, 1.0);
    const f64 bulge    = astro_exp(-3.2 * (1.0 - g_dot));

    const f64 c_fbm = astro_fbm_3d(du * 3.4, dv * 3.4, dw * 3.4,
                                   0x4D494C4B59574159ULL, 4U);
    const f64 d_fbm = astro_fbm_3d(du * 7.2 + 0.45 * c_fbm,
                                   dv * 7.2 - 0.35 * c_fbm,
                                   dw * 7.2 + 0.25 * c_fbm,
                                   0x4455535452494654ULL, 4U);
    const f64 dust_mask = astro_smoothstep(0.40, 0.68, d_fbm)
                          * astro_exp(-80.0 * glat2);
    const f64 dust_trans = 1.0 - 0.90 * dust_mask;

    const f64 c_clump = c_fbm * c_fbm * c_fbm;
    const f64 cloud   = (0.06 + 1.85 * c_clump)
                        * (0.42 * mw_broad + 0.90 * mw_core);
    const f64 warm_w  = bulge;
    const f64 cool_w  = 1.0 - 0.55 * bulge;
    const f64 mw_r    = (0.095 * warm_w + 0.018 * cool_w)
                        * cloud * dust_trans * (1.0 + 0.28 * dust_mask);
    const f64 mw_g    = (0.068 * warm_w + 0.032 * cool_w)
                        * cloud * dust_trans;
    const f64 mw_b    = (0.040 * warm_w + 0.068 * cool_w)
                        * cloud * dust_trans * (1.0 - 0.22 * dust_mask);

    const f64 n_fbm = astro_fbm_3d(du * 5.6 - 4.1, dv * 5.6 + 2.7,
                                   dw * 5.6 - 1.9, 0x4E4542554C413031ULL,
                                   3U);
    const f64 h_alpha = astro_smoothstep(0.66, 0.87, n_fbm) * mw_broad
                        * dust_trans;
    const f64 o_iii = astro_smoothstep(0.64, 0.85, 1.0 - n_fbm)
                      * astro_smoothstep(0.48, 0.82, c_fbm) * mw_broad
                      * dust_trans;

    out_r = 0.00018 + mw_r + 0.052 * h_alpha + 0.010 * o_iii;
    out_g = 0.00024 + mw_g + 0.012 * h_alpha + 0.028 * o_iii;
    out_b = 0.00055 + mw_b + 0.020 * h_alpha + 0.055 * o_iii;

    uint64_t face = 0ULL;
    f64      u_f  = 0.0;
    f64      v_f  = 0.0;
    astro_cubemap_project(du, dv, dw, face, u_f, v_f);

    f64 s0r = 0.0, s0g = 0.0, s0b = 0.0;
    astro_cubemap_star_layer(du, dv, dw, face, u_f, v_f, 48U,
                             0xA5A5123456789ABCULL, 0.085, 2.8e-4, 1.8e-5,
                             0.95, 5.5, 4U, 0.055, 0.22, s0r, s0g, s0b);
    f64 s1r = 0.0, s1g = 0.0, s1b = 0.0;
    astro_cubemap_star_layer(du, dv, dw, face, u_f, v_f, 128U,
                             0x5A5AFEDCBA987654ULL, 0.16 + 0.14 * mw_broad,
                             1.65e-4, 1.2e-6, 0.30, 1.65, 3U, 0.0, 0.20,
                             s1r, s1g, s1b);
    f64 s2r = 0.0, s2g = 0.0, s2b = 0.0;
    astro_cubemap_star_layer(du, dv, dw, face, u_f, v_f, 320U,
                             0x3C3C0F0F12345555ULL, 0.14 + 0.46 * mw_broad,
                             1.05e-4, 4.5e-7, 0.14, 0.72, 3U, 0.0, 0.22,
                             s2r, s2g, s2b);
    f64 s3r = 0.0, s3g = 0.0, s3b = 0.0;
    astro_cubemap_star_layer(du, dv, dw, face, u_f, v_f, 768U,
                             0xC3C3F0F08765AAAAULL, 0.08 + 0.62 * mw_broad,
                             5.8e-5, 1.4e-7, 0.07, 0.32, 2U, 0.0, 0.25,
                             s3r, s3g, s3b);
    const f64 d1 = 1.0 - 0.55 * dust_mask;
    const f64 d2 = 1.0 - 0.78 * dust_mask;
    const f64 d3 = 1.0 - 0.85 * dust_mask;
    out_r        = out_r + (s0r + d1 * s1r + d2 * s2r + d3 * s3r);
    out_g        = out_g + (s0g + d1 * s1g + d2 * s2g + d3 * s3g);
    out_b        = out_b + (s0b + d1 * s1b + d2 * s2b + d3 * s3b);

    if (dust_mask < 0.45) {
        f64 gr = 0.0, gg = 0.0, gb = 0.0;
        astro_cubemap_galaxy_layer(du, dv, dw, face, u_f, v_f, gr, gg, gb);
        const f64 g_att = 1.0 - dust_mask / 0.45;
        out_r           = out_r + g_att * gr;
        out_g           = out_g + g_att * gg;
        out_b           = out_b + g_att * gb;
    }
}

[[nodiscard]] __device__ __forceinline__ f64
astro_planck_channel(const f64 c_k, const f64 ref_k, const f64 temp_k)
{
    if (!astro_isfinite(temp_k) || temp_k <= 50.0) {
        return 0.0;
    }
    const f64 x = c_k / temp_k;
    if (x > 500.0) {
        return 0.0;
    }
    if (x < 1.0e-4) {
        return ref_k / (x * (1.0 + 0.5 * x));
    }
    return ref_k / (astro_exp(x) - 1.0);
}

__device__ __forceinline__ void
astro_planck_blackbody_rgb(const f64 temp_k, f64& br, f64& bg, f64& bb)
{
    br = astro_planck_channel(22135.028876923076, 39.011682720672, temp_k);
    bg = astro_planck_channel(26644.016240740741, 83.831706765989, temp_k);
    bb = astro_planck_channel(31972.819488888887, 205.191066901270, temp_k);
}

__device__ __forceinline__ void
astro_sample_hg(f64&      du,
                f64&      dv,
                f64&      dw,
                const f64 g,
                const f64 xi1,
                const f64 xi2)
{
    f64 cos_theta = 0.0;
    if (astro_fabs(g) < 1.0e-6) {
        cos_theta = 1.0 - 2.0 * xi1;
    } else {
        const f64 g2  = g * g;
        const f64 sq  = (1.0 - g2) / (1.0 - g + 2.0 * g * xi1);
        const f64 raw = (1.0 + g2 - sq * sq) / (2.0 * g);
        cos_theta     = astro_clamp(raw, -1.0, 1.0);
    }
    const f64 sin2      = 1.0 - cos_theta * cos_theta;
    const f64 sin_theta = (sin2 > 0.0) ? astro_sqrt(sin2) : 0.0;
    const f64 phi       = k_tau * xi2;
    const f64 cos_phi   = astro_cos(phi);
    const f64 sin_phi   = astro_sin(phi);

    f64 nu = 0.0;
    f64 nv = 0.0;
    f64 nw = 0.0;
    if (astro_fabs(dw) > 0.999999) {
        const f64 sign_w = (dw >= 0.0) ? 1.0 : -1.0;
        nu               = sin_theta * cos_phi;
        nv               = sin_theta * sin_phi;
        nw               = sign_w * cos_theta;
    } else {
        const f64 s_xy2 = 1.0 - dw * dw;
        const f64 s_xy  = astro_sqrt(s_xy2);
        const f64 inv_s = 1.0 / s_xy;
        const f64 a     = sin_theta * cos_phi;
        const f64 b     = sin_theta * sin_phi;
        nu              = du * cos_theta + (du * dw * a - dv * b) * inv_s;
        nv              = dv * cos_theta + (dv * dw * a + du * b) * inv_s;
        nw              = dw * cos_theta - s_xy * a;
    }
    astro_normalize_dir(nu, nv, nw);
    du = nu;
    dv = nv;
    dw = nw;
}


// - kerr hamiltonian physics section                                      - //

inline constexpr f64 k_ks_eps = 1.0e-12;

struct KerrSceneParams {
    f64 mass;
    f64 spin;
    f64 r_outer;
    f64 rho_in;
    f64 rho_out;
    f64 disk_sigma0;
    f64 corona_sigma0;
    f64 albedo;
    f64 hg_asymmetry;
    f64 t_peak_k;
    f64 r_cam;
    f64 disk_time;
};

__device__ __forceinline__ void
kerr_fields(const f64 x,
            const f64 y,
            const f64 z,
            const f64 mass,
            const f64 a,
            f64&      out_r,
            f64&      out_h,
            f64&      out_lx,
            f64&      out_ly,
            f64&      out_lz)
{
    const f64 a2       = a * a;
    const f64 r2_shift = x * x + y * y + z * z - a2;
    const f64 disc_raw = astro_sqrt(r2_shift * r2_shift + 4.0 * a2 * y * y);
    const f64 disc     = (disc_raw > k_ks_eps) ? disc_raw : k_ks_eps;
    const f64 r2_raw   = 0.5 * (r2_shift + disc);
    const f64 r2       = (r2_raw > k_ks_eps) ? r2_raw : k_ks_eps;
    const f64 r        = astro_sqrt(r2);
    const f64 inv_den  = 1.0 / (r2 + a2);
    out_r              = r;
    out_lx             = (r * x + a * z) * inv_den;
    out_ly             = y / r;
    out_lz             = (r * z - a * x) * inv_den;
    out_h              = mass * r2 * r / (r2 * r2 + a2 * y * y);
}

__device__ __forceinline__ void
kerr_init_null_momentum(const f64 px,
                        const f64 py,
                        const f64 pz,
                        const f64 dx,
                        const f64 dy,
                        const f64 dz,
                        const f64 mass,
                        const f64 a,
                        f64&      out_mx,
                        f64&      out_my,
                        f64&      out_mz)
{
    f64 r = 0.0, h = 0.0, lx = 0.0, ly = 0.0, lz = 0.0;
    kerr_fields(px, py, pz, mass, a, r, h, lx, ly, lz);
    const f64 kx      = -dx;
    const f64 ky      = -dy;
    const f64 kz      = -dz;
    const f64 lk      = lx * kx + ly * ky + lz * kz;
    const f64 ca      = -1.0 + 2.0 * h;
    const f64 cb      = -4.0 * h * lk;
    const f64 cc      = (kx * kx + ky * ky + kz * kz) + 2.0 * h * lk * lk;
    const f64 d_arg   = cb * cb - 4.0 * ca * cc;
    const f64 disc    = astro_sqrt((d_arg > 0.0) ? d_arg : 0.0);
    const f64 qnan    = astro_bits_to_f64(0x7FF8000000000000ULL);
    f64       kt      = qnan;
    if (astro_fabs(ca) >= 1.0e-12) {
        kt = (-cb - disc) / (2.0 * ca);
    } else if (cb < -1.0e-12) {
        kt = -cc / cb;
    }
    const f64 l_dot_k = -kt + lk;
    const f64 pt      = -kt - 2.0 * h * l_dot_k;
    const f64 mx      = kx + 2.0 * h * l_dot_k * lx;
    const f64 my      = ky + 2.0 * h * l_dot_k * ly;
    const f64 mz      = kz + 2.0 * h * l_dot_k * lz;
    const f64 neg_pt  = -pt;
    if (!astro_isfinite(neg_pt) || astro_fabs(neg_pt) < 1.0e-12) {
        out_mx = qnan;
        out_my = qnan;
        out_mz = qnan;
        return;
    }
    const f64 inv_e = 1.0 / neg_pt;
    out_mx          = mx * inv_e;
    out_my          = my * inv_e;
    out_mz          = mz * inv_e;
}

[[nodiscard]] __device__ __forceinline__ f64
kerr_hamiltonian(const f64 x,
                 const f64 y,
                 const f64 z,
                 const f64 px,
                 const f64 py,
                 const f64 pz,
                 const f64 mass,
                 const f64 a)
{
    f64 r = 0.0, h = 0.0, lx = 0.0, ly = 0.0, lz = 0.0;
    kerr_fields(x, y, z, mass, a, r, h, lx, ly, lz);
    const f64 lp = -1.0 + lx * px + ly * py + lz * pz;
    return 0.5 * (-1.0 + px * px + py * py + pz * pz
                  - 2.0 * h * lp * lp);
}

__device__ __forceinline__ void
kerr_derivs(const f64 x,
            const f64 y,
            const f64 z,
            const f64 px,
            const f64 py,
            const f64 pz,
            const f64 mass,
            const f64 a,
            f64&      out_vx,
            f64&      out_vy,
            f64&      out_vz,
            f64&      out_fx,
            f64&      out_fy,
            f64&      out_fz)
{
    const f64 a2       = a * a;
    const f64 r2_shift = x * x + y * y + z * z - a2;
    const f64 disc_raw = astro_sqrt(r2_shift * r2_shift + 4.0 * a2 * y * y);
    const f64 disc     = (disc_raw > k_ks_eps) ? disc_raw : k_ks_eps;
    const f64 r2_raw   = 0.5 * (r2_shift + disc);
    const f64 r2       = (r2_raw > k_ks_eps) ? r2_raw : k_ks_eps;
    const f64 r        = astro_sqrt(r2);
    const f64 den_r    = r2 + a2;
    const f64 inv_dr   = 1.0 / den_r;
    const f64 lx       = (r * x + a * z) * inv_dr;
    const f64 ly       = y / r;
    const f64 lz       = (r * z - a * x) * inv_dr;
    const f64 denom_h  = r2 * r2 + a2 * y * y;
    const f64 inv_dh   = 1.0 / denom_h;
    const f64 h        = mass * r2 * r * inv_dh;

    const f64 inv_disc = 1.0 / disc;
    const f64 dr_dx    = r * x * inv_disc;
    const f64 dr_dy    = den_r * y / (r * disc);
    const f64 dr_dz    = r * z * inv_disc;

    const f64 dh_dr = mass * r2 * (3.0 * a2 * y * y - r2 * r2)
                      * inv_dh * inv_dh;
    const f64 dh_dx = dh_dr * dr_dx;
    const f64 dh_dy = dh_dr * dr_dy
                      - 2.0 * mass * r2 * r * a2 * y * inv_dh * inv_dh;
    const f64 dh_dz = dh_dr * dr_dz;

    const f64 dlx_dr  = (x - 2.0 * r * lx) * inv_dr;
    const f64 dly_dr  = -ly / r;
    const f64 dlz_dr  = (z - 2.0 * r * lz) * inv_dr;
    const f64 p_dl_dr = px * dlx_dr + py * dly_dr + pz * dlz_dr;
    const f64 p_dl_dx = p_dl_dr * dr_dx + (px * r - pz * a) * inv_dr;
    const f64 p_dl_dy = p_dl_dr * dr_dy + py / r;
    const f64 p_dl_dz = p_dl_dr * dr_dz + (px * a + pz * r) * inv_dr;

    const f64 lp = -1.0 + lx * px + ly * py + lz * pz;
    out_vx       = -(px - 2.0 * h * lp * lx);
    out_vy       = -(py - 2.0 * h * lp * ly);
    out_vz       = -(pz - 2.0 * h * lp * lz);
    out_fx       = -(lp * lp * dh_dx + 2.0 * h * lp * p_dl_dx);
    out_fy       = -(lp * lp * dh_dy + 2.0 * h * lp * p_dl_dy);
    out_fz       = -(lp * lp * dh_dz + 2.0 * h * lp * p_dl_dz);
}

__device__ __forceinline__ void
kerr_rk4_step(const f64 x,
              const f64 y,
              const f64 z,
              const f64 px,
              const f64 py,
              const f64 pz,
              const f64 mass,
              const f64 a,
              const f64 ds,
              f64&      nx,
              f64&      ny,
              f64&      nz,
              f64&      npx,
              f64&      npy,
              f64&      npz)
{
    f64 vx = 0.0, vy = 0.0, vz = 0.0, fx = 0.0, fy = 0.0, fz = 0.0;
    f64 avx = 0.0, avy = 0.0, avz = 0.0, afx = 0.0, afy = 0.0, afz = 0.0;
    const f64 h = 0.5 * ds;
#ifdef __CUDACC__
#pragma unroll 1
#endif
    for (uint32_t st = 0U; st < 4U; ++st) {
        const f64 fac = (st == 0U) ? 0.0 : ((st < 3U) ? h : ds);
        kerr_derivs(x + fac * vx, y + fac * vy, z + fac * vz,
                    px + fac * fx, py + fac * fy, pz + fac * fz,
                    mass, a, vx, vy, vz, fx, fy, fz);
        if (st == 0U) {
            avx = vx; avy = vy; avz = vz;
            afx = fx; afy = fy; afz = fz;
        } else if (st < 3U) {
            avx = avx + 2.0 * vx;
            avy = avy + 2.0 * vy;
            avz = avz + 2.0 * vz;
            afx = afx + 2.0 * fx;
            afy = afy + 2.0 * fy;
            afz = afz + 2.0 * fz;
        } else {
            avx = avx + vx;
            avy = avy + vy;
            avz = avz + vz;
            afx = afx + fx;
            afy = afy + fy;
            afz = afz + fz;
        }
    }
    const f64 s6 = ds / 6.0;
    nx           = x + s6 * avx;
    ny           = y + s6 * avy;
    nz           = z + s6 * avz;
    npx          = px + s6 * afx;
    npy          = py + s6 * afy;
    npz          = pz + s6 * afz;
}

[[nodiscard]] __device__ __forceinline__ f64
kerr_dt_ks(const f64 x,
           const f64 y,
           const f64 z,
           const f64 px,
           const f64 py,
           const f64 pz,
           const f64 mass,
           const f64 a)
{
    f64 r = 0.0, h = 0.0, lx = 0.0, ly = 0.0, lz = 0.0;
    kerr_fields(x, y, z, mass, a, r, h, lx, ly, lz);
    const f64 lp = -1.0 + lx * px + ly * py + lz * pz;
    return -(-1.0 + 2.0 * h * lp);
}

__device__ __forceinline__ void
kerr_rk4_step_with_time(const f64 x,
                        const f64 y,
                        const f64 z,
                        const f64 px,
                        const f64 py,
                        const f64 pz,
                        const f64 mass,
                        const f64 a,
                        const f64 ds,
                        f64&      nx,
                        f64&      ny,
                        f64&      nz,
                        f64&      npx,
                        f64&      npy,
                        f64&      npz,
                        f64&      dt_out)
{
    f64 vx = 0.0, vy = 0.0, vz = 0.0, fx = 0.0, fy = 0.0, fz = 0.0;
    f64 avx = 0.0, avy = 0.0, avz = 0.0, afx = 0.0, afy = 0.0, afz = 0.0;
    f64 at = 0.0;
    const f64 h = 0.5 * ds;
#ifdef __CUDACC__
#pragma unroll 1
#endif
    for (uint32_t st = 0U; st < 4U; ++st) {
        const f64 fac = (st == 0U) ? 0.0 : ((st < 3U) ? h : ds);
        const f64 qx = x + fac * vx;
        const f64 qy = y + fac * vy;
        const f64 qz = z + fac * vz;
        const f64 qpx = px + fac * fx;
        const f64 qpy = py + fac * fy;
        const f64 qpz = pz + fac * fz;
        kerr_derivs(qx, qy, qz, qpx, qpy, qpz, mass, a,
                    vx, vy, vz, fx, fy, fz);
        const f64 kt = kerr_dt_ks(qx, qy, qz, qpx, qpy, qpz, mass, a);
        if (st == 0U) {
            avx = vx; avy = vy; avz = vz;
            afx = fx; afy = fy; afz = fz;
            at = kt;
        } else if (st < 3U) {
            avx = avx + 2.0 * vx;
            avy = avy + 2.0 * vy;
            avz = avz + 2.0 * vz;
            afx = afx + 2.0 * fx;
            afy = afy + 2.0 * fy;
            afz = afz + 2.0 * fz;
            at = at + 2.0 * kt;
        } else {
            avx = avx + vx;
            avy = avy + vy;
            avz = avz + vz;
            afx = afx + fx;
            afy = afy + fy;
            afz = afz + fz;
            at = at + kt;
        }
    }
    const f64 s6 = ds / 6.0;
    nx           = x + s6 * avx;
    ny           = y + s6 * avy;
    nz           = z + s6 * avz;
    npx          = px + s6 * afx;
    npy          = py + s6 * afy;
    npz          = pz + s6 * afz;
    dt_out       = s6 * at;
}

[[nodiscard]] __device__ __forceinline__ f64
kerr_adaptive_substep(const f64 r_ks, const f64 r_plus, const f64 mass)
{
    const f64 raw = 0.035 * (r_ks - r_plus);
    const f64 lo  = 0.008 * mass;
    const f64 hi  = 0.75 * mass;
    if (raw < lo) {
        return lo;
    }
    if (raw > hi) {
        return hi;
    }
    return raw;
}

[[nodiscard]] __device__ __forceinline__ f64
kerr_redshift_factor(const f64 x,
                     const f64 y,
                     const f64 z,
                     const f64 px,
                     const f64 pz,
                     const f64 mass,
                     const f64 a,
                     const f64 r_cam)
{
    f64 r = 0.0, h = 0.0, lx = 0.0, ly = 0.0, lz = 0.0;
    kerr_fields(x, y, z, mass, a, r, h, lx, ly, lz);
    const f64 sqrt_m  = astro_sqrt(mass);
    const f64 omega   = sqrt_m / (r * astro_sqrt(r) + a * sqrt_m);
    const f64 vx      = omega * z;
    const f64 vz      = -omega * x;
    const f64 l_dot_v = -1.0 + lx * vx + lz * vz;
    const f64 g_uu    = -1.0 + vx * vx + vz * vz + 2.0 * h * l_dot_v * l_dot_v;
    if (g_uu >= -1.0e-6) {
        return 0.05;
    }
    const f64 u_t     = 1.0 / astro_sqrt(-g_uu);
    const f64 e_emit  = u_t * (1.0 - vx * px - vz * pz);
    const f64 obs_rad = (r_cam > 2.05 * mass) ? r_cam : (2.05 * mass);
    const f64 e_obs   = 1.0 / astro_sqrt(1.0 - 2.0 * mass / obs_rad);
    if (e_emit > 1.0e-4) {
        const f64 g = e_obs / e_emit;
        return (g < 0.01) ? 0.01 : g;
    }
    return 0.01;
}

__device__ __forceinline__ void
kerr_extinction_components(const f64              px,
                           const f64              py,
                           const f64              pz,
                           const KerrSceneParams& sc,
                           f64&                   out_disk,
                           f64&                   out_corona,
                           f64&                   out_emit_tex,
                           f64&                   out_fbm)
{
    const f64 r_s    = 2.0 * sc.mass;
    const f64 rho2   = px * px + pz * pz;
    const f64 rho    = astro_sqrt(rho2);
    const f64 r_eucl = astro_sqrt(rho2 + py * py);
    out_disk         = 0.0;
    out_emit_tex     = 0.0;
    out_fbm          = 0.0;
    if (rho > sc.rho_in && rho < sc.rho_out && rho2 > 0.0) {
        const f64 h         = 0.010 * rho + 0.009 * r_s;
        const f64 v_ratio   = py / h;
        const f64 v_prof    = astro_exp(-0.5 * v_ratio * v_ratio);
        const f64 t_in      = astro_clamp((rho - sc.rho_in) / (0.65 * r_s),
                                          0.0, 1.0);
        const f64 s_in      = t_in * t_in * (3.0 - 2.0 * t_in);
        const f64 t_out     = astro_clamp((sc.rho_out - rho) / (2.0 * r_s),
                                          0.0, 1.0);
        const f64 s_out     = t_out * t_out * (3.0 - 2.0 * t_out);
        const f64 inv_rho   = sc.rho_in / rho;
        const f64 inv_rho_s = astro_sqrt(inv_rho);
        const f64 r_decay   = inv_rho_s * astro_sqrt(inv_rho_s);
        f64       d_tex     = 0.0;
        f64       phase     = 0.0;
        if (sc.disk_time != 0.0) {
            const f64 sqrt_m = astro_sqrt(sc.mass);
            const f64 omega  = sqrt_m / (rho * astro_sqrt(rho)
                                         + (sc.spin * sc.mass) * sqrt_m);
            phase            = omega * sc.disk_time;
        }
        astro_disk_texture(px, pz, rho, r_s, phase, d_tex,
                           out_emit_tex, out_fbm);
        out_disk = sc.disk_sigma0 * s_in * s_out * r_decay * v_prof * d_tex;
    }
    out_corona = 0.0;
    if (r_eucl > 1.05 * sc.mass && r_eucl < 6.0 * sc.mass) {
        const f64 rc  = r_eucl / (2.5 * sc.mass);
        const f64 rc2 = rc * rc;
        out_corona    = sc.corona_sigma0 / (1.0 + rc2 * rc2);
    }
}

[[nodiscard]] __device__ __forceinline__ f64
kerr_segment_majorant(const f64              px,
                      const f64              py,
                      const f64              pz,
                      const f64              seg_len,
                      const KerrSceneParams& sc)
{
    const f64 r_s       = 2.0 * sc.mass;
    const f64 rho2      = px * px + pz * pz;
    const f64 rho       = astro_sqrt(rho2);
    const f64 r_eucl    = astro_sqrt(rho2 + py * py);
    const f64 r_min_raw = r_eucl - seg_len;
    const f64 c_in      = 1.05 * sc.mass;
    const f64 r_min     = (r_min_raw > c_in) ? r_min_raw : c_in;
    f64       maj_cor   = 0.0;
    if (r_min < 6.0 * sc.mass) {
        const f64 rc  = r_min / (2.5 * sc.mass);
        const f64 rc2 = rc * rc;
        maj_cor       = sc.corona_sigma0 / (1.0 + rc2 * rc2);
    }
    const f64 rho_lo   = (rho > seg_len) ? (rho - seg_len) : 0.0;
    const f64 rho_hi   = rho + seg_len;
    f64       maj_disk = 0.0;
    if (!(rho_hi <= sc.rho_in || rho_lo >= sc.rho_out)) {
        const f64 rho_eff     = (rho_lo > sc.rho_in) ? rho_lo : sc.rho_in;
        const f64 inv_rho     = sc.rho_in / rho_eff;
        const f64 inv_rho_s   = astro_sqrt(inv_rho);
        const f64 r_decay_max = inv_rho_s * astro_sqrt(inv_rho_s);
        const f64 rho_cap     = (rho_hi < sc.rho_out) ? rho_hi : sc.rho_out;
        const f64 h_max       = 0.010 * rho_cap + 0.009 * r_s;
        const f64 abs_y       = astro_fabs(py);
        const f64 y_min       = (abs_y > seg_len) ? (abs_y - seg_len) : 0.0;
        const f64 v_ratio     = y_min / h_max;
        const f64 v_max       = astro_exp(-0.5 * v_ratio * v_ratio);
        maj_disk              = sc.disk_sigma0 * r_decay_max * v_max;
    }
    const f64 raw = (maj_disk + maj_cor) * k_majorant_safety;
    return (raw > k_majorant_floor) ? raw : k_majorant_floor;
}

__device__ __forceinline__ void
kerr_local_emission(const f64              px,
                    const f64              py,
                    const f64              pz,
                    const f64              mx,
                    const f64              mz,
                    const KerrSceneParams& sc,
                    const f64              sigma_disk,
                    const f64              sigma_corona,
                    const f64              emit_tex,
                    const f64              fbm,
                    f64&                   out_r,
                    f64&                   out_g,
                    f64&                   out_b)
{
    const f64 sigma_tot = sigma_disk + sigma_corona;
    if (sigma_tot <= 0.0) {
        out_r = 0.0;
        out_g = 0.0;
        out_b = 0.0;
        return;
    }
    const f64 disk_frac   = sigma_disk / sigma_tot;
    const f64 corona_frac = sigma_corona / sigma_tot;
    const f64 r_s         = 2.0 * sc.mass;
    const f64 rho         = astro_sqrt(px * px + pz * pz);
    f64       dr = 0.0, dg = 0.0, db = 0.0;
    if (disk_frac > 0.0 && rho > sc.rho_in) {
        const f64 x_r      = rho / sc.rho_in;
        const f64 f_nt_raw = (1.0 - astro_sqrt(1.0 / x_r)) / (x_r * x_r * x_r);
        const f64 f_nt     = (f_nt_raw > 0.0) ? f_nt_raw : 0.0;
        const f64 t_norm   = astro_sqrt(
            astro_sqrt(astro_clamp(f_nt / k_nt_peak, 0.0, 1.0)));
        const f64 a      = sc.spin * sc.mass;
        const f64 g      = kerr_redshift_factor(px, py, pz, mx, mz, sc.mass,
                                                a, sc.r_cam);
        const f64 t_emit = sc.t_peak_k * (0.20 + 0.80 * t_norm)
                           * (0.76 + 0.34 * fbm);
        const f64 t_obs  = t_emit * g;
        f64       br = 0.0, bg = 0.0, bb = 0.0;
        astro_planck_blackbody_rgb(t_obs, br, bg, bb);
        const f64 t_in  = astro_clamp((rho - sc.rho_in) / (0.65 * r_s),
                                      0.0, 1.0);
        const f64 s_in  = t_in * t_in * (3.0 - 2.0 * t_in);
        const f64 t_out = astro_clamp((sc.rho_out - rho) / (2.0 * r_s),
                                      0.0, 1.0);
        const f64 s_out = t_out * t_out * (3.0 - 2.0 * t_out);
        const f64 scale = 0.72 * emit_tex * (s_in * s_out);
        dr              = scale * br;
        dg              = scale * bg;
        db              = scale * bb;
    }
    out_r = disk_frac * dr + corona_frac * 0.18;
    out_g = disk_frac * dg + corona_frac * 0.16;
    out_b = disk_frac * db + corona_frac * 0.12;
}

}  // namespace atome_astro


// - kernels section                                                       - //

/*@
  context_everywhere width > 0 && height > 0 && tile_height > 0
                  && row_start + tile_height <= height && chunk_spp > 0
                  && blockDim.x == 256;
  requires \pointer(pos_x, width * tile_height * chunk_spp, write)
        && \pointer(active_ids, width * tile_height * chunk_spp, write)
        && \pointer(ray_err, width * tile_height * chunk_spp, write);
  ensures each thread gid initializes strictly disjoint ray slot gid with
          deterministic SplitMix64 stream and exact Kerr-Schild null p_mu;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void grrt_kerr_init_rays(
    const atome_astro::uint32_t width,
    const atome_astro::uint32_t height,
    const atome_astro::uint32_t row_start,
    const atome_astro::uint32_t tile_height,
    const atome_astro::uint32_t total_spp,
    const atome_astro::uint32_t sample_offset,
    const atome_astro::uint32_t chunk_spp,
    const atome_astro::uint64_t seed,
    const atome_astro::uint64_t frame_index,
    const atome_astro::uint64_t rng_stride,
    const atome_astro::f64      mass,
    const atome_astro::f64      spin,
    const atome_astro::f64      eye_x,
    const atome_astro::f64      eye_y,
    const atome_astro::f64      eye_z,
    const atome_astro::f64      fwd_u,
    const atome_astro::f64      fwd_v,
    const atome_astro::f64      fwd_w,
    const atome_astro::f64      right_u,
    const atome_astro::f64      right_v,
    const atome_astro::f64      right_w,
    const atome_astro::f64      up_u,
    const atome_astro::f64      up_v,
    const atome_astro::f64      up_w,
    const atome_astro::f64      half_w,
    const atome_astro::f64      half_h,
    atome_astro::f64* __restrict__ pos_x,
    atome_astro::f64* __restrict__ pos_y,
    atome_astro::f64* __restrict__ pos_z,
    atome_astro::f64* __restrict__ mom_x,
    atome_astro::f64* __restrict__ mom_y,
    atome_astro::f64* __restrict__ mom_z,
    atome_astro::f64* __restrict__ th_r,
    atome_astro::f64* __restrict__ th_g,
    atome_astro::f64* __restrict__ th_b,
    atome_astro::f64* __restrict__ rad_r,
    atome_astro::f64* __restrict__ rad_g,
    atome_astro::f64* __restrict__ rad_b,
    atome_astro::uint64_t* __restrict__ rng_origin,
    atome_astro::uint64_t* __restrict__ rng_counter,
    atome_astro::uint32_t* __restrict__ active_ids,
    atome_astro::uint32_t* __restrict__ ray_err)
{
    const atome_astro::uint64_t full_pixels =
        static_cast<atome_astro::uint64_t>(width)
        * static_cast<atome_astro::uint64_t>(height);
    const atome_astro::uint64_t tile_pixels =
        static_cast<atome_astro::uint64_t>(width)
        * static_cast<atome_astro::uint64_t>(tile_height);
    const atome_astro::uint64_t chunk_rays =
        tile_pixels * static_cast<atome_astro::uint64_t>(chunk_spp);
    const atome_astro::uint64_t gid =
        static_cast<atome_astro::uint64_t>(blockIdx.x) * 256ULL
        + static_cast<atome_astro::uint64_t>(threadIdx.x);
    if (gid >= chunk_rays) {
        return;
    }

    const atome_astro::uint64_t p_local = gid / chunk_spp;
    const atome_astro::uint64_t s_local = gid % chunk_spp;
    const atome_astro::uint64_t px      = p_local % width;
    const atome_astro::uint64_t py =
        static_cast<atome_astro::uint64_t>(row_start) + (p_local / width);
    const atome_astro::uint64_t p_global =
        py * static_cast<atome_astro::uint64_t>(width) + px;
    const atome_astro::uint64_t hist =
        p_global * static_cast<atome_astro::uint64_t>(total_spp)
        + static_cast<atome_astro::uint64_t>(sample_offset) + s_local;
    const atome_astro::uint64_t total_rays =
        full_pixels * static_cast<atome_astro::uint64_t>(total_spp);
    const atome_astro::uint64_t base =
        (frame_index * total_rays + hist) * rng_stride;
    const atome_astro::uint64_t origin = seed + base * atome_astro::k_golden;
    atome_astro::uint64_t       cnt    = 0ULL;
    atome_astro::uint32_t       err    = atome_astro::k_ok;

    const atome_astro::f64 jx = atome_astro::astro_rng_next_f64(
        origin, cnt, rng_stride, err);
    const atome_astro::f64 jy = atome_astro::astro_rng_next_f64(
        origin, cnt, rng_stride, err);
    const atome_astro::f64 w_f   = static_cast<atome_astro::f64>(width);
    const atome_astro::f64 h_f   = static_cast<atome_astro::f64>(height);
    const atome_astro::f64 ndc_x =
        (2.0 * (static_cast<atome_astro::f64>(px) + jx) / w_f) - 1.0;
    const atome_astro::f64 ndc_y =
        1.0 - (2.0 * (static_cast<atome_astro::f64>(py) + jy) / h_f);
    atome_astro::f64 dx = fwd_u + right_u * (ndc_x * half_w)
                          + up_u * (ndc_y * half_h);
    atome_astro::f64 dy = fwd_v + right_v * (ndc_x * half_w)
                          + up_v * (ndc_y * half_h);
    atome_astro::f64 dz = fwd_w + right_w * (ndc_x * half_w)
                          + up_w * (ndc_y * half_h);
    atome_astro::astro_normalize_dir(dx, dy, dz);
    atome_astro::f64 mx = 0.0, my = 0.0, mz = 0.0;
    atome_astro::kerr_init_null_momentum(eye_x, eye_y, eye_z, dx, dy, dz,
                                         mass, spin * mass, mx, my, mz);

    const atome_astro::uint32_t idx = static_cast<atome_astro::uint32_t>(gid);
    pos_x[idx]                      = eye_x;
    pos_y[idx]                      = eye_y;
    pos_z[idx]                      = eye_z;
    mom_x[idx]                      = mx;
    mom_y[idx]                      = my;
    mom_z[idx]                      = mz;
    th_r[idx]                       = 1.0;
    th_g[idx]                       = 1.0;
    th_b[idx]                       = 1.0;
    rad_r[idx]                      = 0.0;
    rad_g[idx]                      = 0.0;
    rad_b[idx]                      = 0.0;
    rng_origin[idx]                 = origin;
    rng_counter[idx]                = cnt;
    active_ids[idx]                 = idx;
    ray_err[idx]                    = err;
}

#ifdef __CUDACC__
__device__ __noinline__ void
#else
static inline void
#endif
kerr_rk4_step_noinline(const atome_astro::f64 x,
                       const atome_astro::f64 y,
                       const atome_astro::f64 z,
                       const atome_astro::f64 px,
                       const atome_astro::f64 py,
                       const atome_astro::f64 pz,
                       const atome_astro::f64 mass,
                       const atome_astro::f64 a,
                       const atome_astro::f64 ds,
                       atome_astro::f64&      nx,
                       atome_astro::f64&      ny,
                       atome_astro::f64&      nz,
                       atome_astro::f64&      npx,
                       atome_astro::f64&      npy,
                       atome_astro::f64&      npz)
{
    atome_astro::kerr_rk4_step(x, y, z, px, py, pz, mass, a, ds,
                               nx, ny, nz, npx, npy, npz);
}

#ifdef __CUDACC__
__device__ __noinline__ atome_astro::KerrSceneParams
#else
static inline atome_astro::KerrSceneParams
#endif
kerr_load_scene(const atome_astro::f64* __restrict__ scene_f64)
{
    return atome_astro::KerrSceneParams{
        atome_astro::ro_load(scene_f64 + 0),
        atome_astro::ro_load(scene_f64 + 1),
        atome_astro::ro_load(scene_f64 + 2),
        atome_astro::ro_load(scene_f64 + 3),
        atome_astro::ro_load(scene_f64 + 4),
        atome_astro::ro_load(scene_f64 + 5),
        atome_astro::ro_load(scene_f64 + 6),
        atome_astro::ro_load(scene_f64 + 7),
        atome_astro::ro_load(scene_f64 + 8),
        atome_astro::ro_load(scene_f64 + 9),
        atome_astro::ro_load(scene_f64 + 10),
        atome_astro::ro_load(scene_f64 + 11)};
}

#ifdef __CUDACC__
__device__ __noinline__ atome_astro::f64
#else
static inline atome_astro::f64
#endif
kerr_seg_maj_noinline(const atome_astro::f64 px,
                      const atome_astro::f64 py,
                      const atome_astro::f64 pz,
                      const atome_astro::f64 seg_len,
                      const atome_astro::f64* __restrict__ scene_f64)
{
    const atome_astro::KerrSceneParams sc = kerr_load_scene(scene_f64);
    return atome_astro::kerr_segment_majorant(px, py, pz, seg_len, sc);
}

#ifdef __CUDACC__
__device__ __noinline__ void
#else
static inline void
#endif
kerr_ext_eval_noinline(const atome_astro::f64 px,
                       const atome_astro::f64 py,
                       const atome_astro::f64 pz,
                       const atome_astro::f64* __restrict__ scene_f64,
                       atome_astro::f64&      out_disk,
                       atome_astro::f64&      out_corona,
                       atome_astro::f64&      out_emit_tex,
                       atome_astro::f64&      out_fbm)
{
    const atome_astro::KerrSceneParams sc = kerr_load_scene(scene_f64);
    atome_astro::kerr_extinction_components(px, py, pz, sc, out_disk,
                                            out_corona, out_emit_tex, out_fbm);
}

#ifdef __CUDACC__
__device__ __noinline__ atome_astro::uint8_t
#else
static inline atome_astro::uint8_t
#endif
kerr_real_collision_noinline(
    const atome_astro::uint32_t idx,
    const atome_astro::f64      px,
    const atome_astro::f64      py,
    const atome_astro::f64      pz,
    atome_astro::f64&           mx,
    atome_astro::f64&           my,
    atome_astro::f64&           mz,
    atome_astro::f64* __restrict__ th_r,
    atome_astro::f64* __restrict__ th_g,
    atome_astro::f64* __restrict__ th_b,
    atome_astro::f64* __restrict__ rad_r,
    atome_astro::f64* __restrict__ rad_g,
    atome_astro::f64* __restrict__ rad_b,
    const atome_astro::uint64_t origin,
    atome_astro::uint64_t&      cnt,
    const atome_astro::uint64_t rng_limit,
    atome_astro::uint32_t&      err,
    const atome_astro::f64* __restrict__ scene_f64,
    const atome_astro::f64      sd,
    const atome_astro::f64      scc,
    const atome_astro::f64      em_t,
    const atome_astro::f64      fbm_v)
{
    const atome_astro::KerrSceneParams sc = kerr_load_scene(scene_f64);
    const atome_astro::f64 a = sc.spin * sc.mass;
    atome_astro::f64 tr = th_r[idx];
    atome_astro::f64 tg = th_g[idx];
    atome_astro::f64 tb = th_b[idx];
    atome_astro::f64 rr = rad_r[idx];
    atome_astro::f64 rg = rad_g[idx];
    atome_astro::f64 rb = rad_b[idx];
    atome_astro::f64 er = 0.0, eg = 0.0, eb = 0.0;
    atome_astro::kerr_local_emission(px, py, pz, mx, mz, sc, sd, scc,
                                     em_t, fbm_v, er, eg, eb);
    const atome_astro::f64 em_w = 1.0 - sc.albedo;
    rr = rr + tr * em_w * er;
    rg = rg + tg * em_w * eg;
    rb = rb + tb * em_w * eb;
    tr = tr * sc.albedo;
    tg = tg * sc.albedo;
    tb = tb * sc.albedo;
    th_r[idx]  = tr;
    th_g[idx]  = tg;
    th_b[idx]  = tb;
    rad_r[idx] = rr;
    rad_g[idx] = rg;
    rad_b[idx] = rb;
    const atome_astro::f64 xi1 =
        atome_astro::astro_rng_next_f64(origin, cnt, rng_limit, err);
    const atome_astro::f64 xi2 =
        atome_astro::astro_rng_next_f64(origin, cnt, rng_limit, err);
    if (err != atome_astro::k_ok) {
        return 0U;
    }
    atome_astro::f64 vx = 0.0, vy = 0.0, vz = 0.0;
    atome_astro::f64 fx = 0.0, fy = 0.0, fz = 0.0;
    atome_astro::kerr_derivs(px, py, pz, mx, my, mz, sc.mass, a,
                             vx, vy, vz, fx, fy, fz);
    atome_astro::astro_normalize_dir(vx, vy, vz);
    atome_astro::astro_sample_hg(vx, vy, vz, sc.hg_asymmetry, xi1, xi2);
    atome_astro::kerr_init_null_momentum(px, py, pz, vx, vy, vz, sc.mass, a,
                                         mx, my, mz);
    if (!atome_astro::astro_isfinite(mx)
        || !atome_astro::astro_isfinite(my)
        || !atome_astro::astro_isfinite(mz)) {
        return 0U;
    }
    atome_astro::f64 mth = (tr > tg) ? tr : tg;
    mth = (tb > mth) ? tb : mth;
    return (mth < 1.0e-3) ? 0U : 1U;
}

/*@
  context_everywhere n_active > 0 && blockDim.x == 256;
  requires \pointer(active_ids, n_active, read)
        && \pointer(keep_flags, n_active, write)
        && \pointer(escaped_flags, chunk_rays, write)
        && \pointer(scene_f64, 12, read);
  ensures each thread gid updates strictly unique compacted ray slot
          idx = active_ids[gid] with zero races;
@*/
extern "C" __global__ __launch_bounds__(256, 1) void grrt_kerr_step(
    const atome_astro::uint32_t* __restrict__ active_ids,
    atome_astro::f64* __restrict__ pos_x,
    atome_astro::f64* __restrict__ pos_y,
    atome_astro::f64* __restrict__ pos_z,
    atome_astro::f64* __restrict__ mom_x,
    atome_astro::f64* __restrict__ mom_y,
    atome_astro::f64* __restrict__ mom_z,
    atome_astro::f64* __restrict__ th_r,
    atome_astro::f64* __restrict__ th_g,
    atome_astro::f64* __restrict__ th_b,
    atome_astro::f64* __restrict__ rad_r,
    atome_astro::f64* __restrict__ rad_g,
    atome_astro::f64* __restrict__ rad_b,
    const atome_astro::uint64_t* __restrict__ rng_origin,
    atome_astro::uint64_t* __restrict__ rng_counter,
    const atome_astro::uint64_t               rng_limit,
    atome_astro::uint8_t* __restrict__ keep_flags,
    atome_astro::uint8_t* __restrict__ escaped_flags,
    atome_astro::uint32_t* __restrict__ ray_err,
    const atome_astro::f64* __restrict__ scene_f64,
    const atome_astro::uint32_t               steps_per_launch,
    const atome_astro::uint32_t               n_active)
{
    const atome_astro::uint32_t gid = blockIdx.x * 256U + threadIdx.x;
    if (gid >= n_active) {
        return;
    }
    const atome_astro::f64 mass    = atome_astro::ro_load(scene_f64 + 0);
    const atome_astro::f64 a       = atome_astro::ro_load(scene_f64 + 1)
                                     * mass;
    const atome_astro::f64 r_outer = atome_astro::ro_load(scene_f64 + 2);
    const atome_astro::f64 d_hor   = mass * mass - a * a;
    const atome_astro::f64 r_plus  = mass + atome_astro::astro_sqrt(
                                                (d_hor > 0.0) ? d_hor : 0.0);
    const atome_astro::uint32_t idx    = atome_astro::ro_load(active_ids
                                                              + gid);
    atome_astro::f64            px     = pos_x[idx];
    atome_astro::f64            py     = pos_y[idx];
    atome_astro::f64            pz     = pos_z[idx];
    atome_astro::f64            mx     = mom_x[idx];
    atome_astro::f64            my     = mom_y[idx];
    atome_astro::f64            mz     = mom_z[idx];
    const atome_astro::uint64_t origin = atome_astro::ro_load(rng_origin
                                                              + idx);
    atome_astro::uint64_t       cnt    = rng_counter[idx];
    atome_astro::uint32_t       err    = ray_err[idx];
    atome_astro::uint8_t        alive   = (err == atome_astro::k_ok) ? 1U : 0U;
    atome_astro::uint8_t        escaped = 0U;

    for (atome_astro::uint32_t sub = 0U;
         sub < steps_per_launch && alive == 1U && err == atome_astro::k_ok;
         ++sub) {
        if (!atome_astro::astro_isfinite(px)
            || !atome_astro::astro_isfinite(py)
            || !atome_astro::astro_isfinite(pz)
            || !atome_astro::astro_isfinite(mx)
            || !atome_astro::astro_isfinite(my)
            || !atome_astro::astro_isfinite(mz)) {
            alive = 0U;
            break;
        }
        atome_astro::f64 r_ks = 0.0, kh = 0.0, lx = 0.0, ly = 0.0, lz = 0.0;
        atome_astro::kerr_fields(px, py, pz, mass, a, r_ks, kh, lx, ly, lz);
        if (r_ks <= r_plus * 1.02) {
            alive = 0U;
        } else if (r_ks >= r_outer) {
            escaped = 1U;
            alive   = 0U;
        } else {
            const atome_astro::f64 ds = atome_astro::kerr_adaptive_substep(
                r_ks, r_plus, mass);
            atome_astro::f64 nx = 0.0, ny = 0.0, nz = 0.0;
            atome_astro::f64 nmx = 0.0, nmy = 0.0, nmz = 0.0;
            kerr_rk4_step_noinline(px, py, pz, mx, my, mz, mass, a, ds,
                                   nx, ny, nz, nmx, nmy, nmz);
            const atome_astro::f64 cx    = nx - px;
            const atome_astro::f64 cy    = ny - py;
            const atome_astro::f64 cz    = nz - pz;
            const atome_astro::f64 chord = atome_astro::astro_sqrt(
                cx * cx + cy * cy + cz * cz);
            if (chord <= 1.0e-12) {
                px = nx;
                py = ny;
                pz = nz;
                mx = nmx;
                my = nmy;
                mz = nmz;
            } else {
                const atome_astro::f64 sigma_maj =
                    kerr_seg_maj_noinline(px, py, pz, chord, scene_f64);
                const atome_astro::f64 draw = atome_astro::astro_rng_next_f64(
                    origin, cnt, rng_limit, err);
                if (err != atome_astro::k_ok) {
                    alive = 0U;
                } else {
                    const atome_astro::f64 dist =
                        -atome_astro::astro_log(1.0 - draw) / sigma_maj;
                    if (chord <= dist) {
                        px = nx;
                        py = ny;
                        pz = nz;
                        mx = nmx;
                        my = nmy;
                        mz = nmz;
                    } else {
                        const atome_astro::f64 frac = dist / chord;
                        const atome_astro::f64 cand_x = px + frac * cx;
                        const atome_astro::f64 cand_y = py + frac * cy;
                        const atome_astro::f64 cand_z = pz + frac * cz;
                        atome_astro::f64 sd = 0.0, scc = 0.0;
                        atome_astro::f64 em_t = 0.0, fbm_v = 0.0;
                        kerr_ext_eval_noinline(cand_x, cand_y, cand_z,
                                               scene_f64, sd, scc, em_t,
                                               fbm_v);
                        const atome_astro::f64 sig_t = sd + scc;
                        if (!atome_astro::astro_isfinite(sig_t) || sig_t < 0.0
                            || sig_t > sigma_maj) {
                            err   = atome_astro::k_err_majorant;
                            alive = 0U;
                        } else {
                            const atome_astro::f64 u_acc =
                                atome_astro::astro_rng_next_f64(
                                    origin, cnt, rng_limit, err);
                            if (err != atome_astro::k_ok) {
                                alive = 0U;
                            } else {
                                atome_astro::f64 tx = 0.0, ty = 0.0, tz = 0.0;
                                atome_astro::f64 cmx = 0.0, cmy = 0.0;
                                atome_astro::f64 cmz = 0.0;
                                kerr_rk4_step_noinline(
                                    px, py, pz, mx, my, mz, mass, a, ds * frac,
                                    tx, ty, tz, cmx, cmy, cmz);
                                px = cand_x;
                                py = cand_y;
                                pz = cand_z;
                                mx = cmx;
                                my = cmy;
                                mz = cmz;
                                if (u_acc < sig_t / sigma_maj) {
                                    alive = kerr_real_collision_noinline(
                                        idx, px, py, pz, mx, my, mz,
                                        th_r, th_g, th_b, rad_r, rad_g, rad_b,
                                        origin, cnt, rng_limit, err,
                                        scene_f64, sd, scc, em_t, fbm_v);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    pos_x[idx]       = px;
    pos_y[idx]       = py;
    pos_z[idx]       = pz;
    mom_x[idx]       = mx;
    mom_y[idx]       = my;
    mom_z[idx]       = mz;
    rng_counter[idx] = cnt;
    if (err != atome_astro::k_ok) {
        ray_err[idx] = err;
    }
    if (escaped == 1U) {
        escaped_flags[idx] = 1U;
    }
    keep_flags[gid] = alive;
}

/*@
  context_everywhere chunk_rays > 0 && blockDim.x == 256;
  requires \pointer(escaped_flags, chunk_rays, read)
        && \pointer(pos_x, chunk_rays, read)
        && \pointer(rad_r, chunk_rays, read_write);
  ensures each thread idx shades strictly disjoint escaped ray slot idx;
@*/
extern "C" __global__ __launch_bounds__(256, 1) void grrt_kerr_shade_escaped(
    const atome_astro::uint8_t* __restrict__ escaped_flags,
    const atome_astro::f64* __restrict__ pos_x,
    const atome_astro::f64* __restrict__ pos_y,
    const atome_astro::f64* __restrict__ pos_z,
    const atome_astro::f64* __restrict__ mom_x,
    const atome_astro::f64* __restrict__ mom_y,
    const atome_astro::f64* __restrict__ mom_z,
    const atome_astro::f64* __restrict__ th_r,
    const atome_astro::f64* __restrict__ th_g,
    const atome_astro::f64* __restrict__ th_b,
    atome_astro::f64* __restrict__ rad_r,
    atome_astro::f64* __restrict__ rad_g,
    atome_astro::f64* __restrict__ rad_b,
    const atome_astro::f64      mass,
    const atome_astro::f64      spin,
    const atome_astro::uint32_t chunk_rays)
{
    const atome_astro::uint32_t idx = blockIdx.x * 256U + threadIdx.x;
    if (idx >= chunk_rays) {
        return;
    }
    if (atome_astro::ro_load(escaped_flags + idx) != 1U) {
        return;
    }
    const atome_astro::f64 px = atome_astro::ro_load(pos_x + idx);
    const atome_astro::f64 py = atome_astro::ro_load(pos_y + idx);
    const atome_astro::f64 pz = atome_astro::ro_load(pos_z + idx);
    const atome_astro::f64 mx = atome_astro::ro_load(mom_x + idx);
    const atome_astro::f64 my = atome_astro::ro_load(mom_y + idx);
    const atome_astro::f64 mz = atome_astro::ro_load(mom_z + idx);
    atome_astro::f64 vx = 0.0, vy = 0.0, vz = 0.0;
    atome_astro::f64 fx = 0.0, fy = 0.0, fz = 0.0;
    atome_astro::kerr_derivs(px, py, pz, mx, my, mz, mass, spin * mass,
                             vx, vy, vz, fx, fy, fz);
    atome_astro::astro_normalize_dir(vx, vy, vz);
    atome_astro::f64 sr = 0.0, sg = 0.0, sb = 0.0;
    atome_astro::astro_sky_rgb(vx, vy, vz, sr, sg, sb);
    rad_r[idx] = rad_r[idx] + atome_astro::ro_load(th_r + idx) * sr;
    rad_g[idx] = rad_g[idx] + atome_astro::ro_load(th_g + idx) * sg;
    rad_b[idx] = rad_b[idx] + atome_astro::ro_load(th_b + idx) * sb;
}

/*@
  context_everywhere n_pixels > 0 && chunk_spp > 0 && blockDim.x == 256;
  requires \pointer(rad_r, n_pixels * chunk_spp, read)
        && \pointer(rad_g, n_pixels * chunk_spp, read)
        && \pointer(rad_b, n_pixels * chunk_spp, read)
        && \pointer(accum_r, n_pixels, write)
        && \pointer(accum_g, n_pixels, write)
        && \pointer(accum_b, n_pixels, write);
  ensures each thread p sums samples [0, chunk_spp) in ascending order and
          accumulates strictly disjoint pixel slot p with zero races;
@*/
extern "C" __global__ __launch_bounds__(256,2) void grrt_kerr_accumulate_chunk(
    const atome_astro::f64* __restrict__ rad_r,
    const atome_astro::f64* __restrict__ rad_g,
    const atome_astro::f64* __restrict__ rad_b,
    atome_astro::f64* __restrict__ accum_r,
    atome_astro::f64* __restrict__ accum_g,
    atome_astro::f64* __restrict__ accum_b,
    const atome_astro::uint32_t n_pixels,
    const atome_astro::uint32_t chunk_spp)
{
    const atome_astro::uint32_t p = blockIdx.x * 256U + threadIdx.x;
    if (p >= n_pixels) {
        return;
    }
    const atome_astro::uint64_t base = static_cast<atome_astro::uint64_t>(p)
                                       * static_cast<atome_astro::uint64_t>(
                                           chunk_spp);
    atome_astro::f64 sr = 0.0, sg = 0.0, sb = 0.0;
    for (atome_astro::uint32_t s = 0U; s < chunk_spp; ++s) {
        const atome_astro::uint64_t idx = base + s;
        sr = sr + atome_astro::ro_load(rad_r + idx);
        sg = sg + atome_astro::ro_load(rad_g + idx);
        sb = sb + atome_astro::ro_load(rad_b + idx);
    }
    accum_r[p] = accum_r[p] + sr;
    accum_g[p] = accum_g[p] + sg;
    accum_b[p] = accum_b[p] + sb;
}

// - slow-light/flare and grmhd trace kernels section                      - //

namespace atome_astro {

[[nodiscard]] __device__ __forceinline__ f64 kerr_poly_atan_unit(const f64 z)
{
    f64 x = z;
    f64 sc = 1.0;
    for (uint32_t i = 0U; i < 4U; ++i) {
        x = x / (1.0 + astro_sqrt(1.0 + x * x));
        sc = sc * 2.0;
    }
    const f64 x2 = x * x;
    const f64 p = 1.0 + x2 * (-1.0 / 3.0 + x2 * (1.0 / 5.0
        + x2 * (-1.0 / 7.0 + x2 * (1.0 / 9.0
        + x2 * (-1.0 / 11.0 + x2 * (1.0 / 13.0))))));
    return sc * x * p;
}

[[nodiscard]] __device__ __forceinline__ f64
kerr_poly_atan2(const f64 y, const f64 x)
{
    const f64 ax = astro_fabs(x);
    const f64 ay = astro_fabs(y);
    if (ax == 0.0 && ay == 0.0) {
        return 0.0;
    }
    const f64 hpi = 1.57079632679489661923;
    const f64 pi  = 3.14159265358979323846;
    const f64 a = (ay <= ax) ? kerr_poly_atan_unit(ay / ax)
                             : (hpi - kerr_poly_atan_unit(ax / ay));
    const f64 s = (x >= 0.0) ? a : (pi - a);
    return (y >= 0.0) ? s : -s;
}

[[nodiscard]] __device__ __forceinline__ uint32_t
kerr_floor_idx(const f64 x, const uint32_t max_i)
{
    uint32_t lo = 0U;
    uint32_t hi = max_i;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) + 1U) / 2U;
        if (x >= static_cast<f64>(mid)) {
            lo = mid;
        } else {
            hi = mid - 1U;
        }
    }
    return lo;
}

__device__ __forceinline__ void
kerr_flare_emit(const f64 px, const f64 py, const f64 pz,
                const f64 mx, const f64 mz, const f64 t_emit,
                const f64 mass, const f64 a, const f64 r_cam,
                const f64 fl_r, const f64 fl_phi, const f64 fl_w,
                const f64 fl_tk,
                f64& er, f64& eg, f64& eb, f64& prof)
{
    const f64 rho = astro_sqrt(px * px + pz * pz);
    if (astro_fabs(py) > 15.0 * fl_w
        || astro_fabs(rho - fl_r) > 30.0 * fl_w) {
        er = 0.0; eg = 0.0; eb = 0.0; prof = 0.0;
        return;
    }
    const f64 sqrt_m = astro_sqrt(mass);
    const f64 om = sqrt_m / (fl_r * astro_sqrt(fl_r) + a * sqrt_m);
    const f64 phi = fl_phi - om * t_emit;
    const f64 cphi = astro_cos(phi);
    const f64 sphi = astro_sin(phi);
    const f64 dx = px - fl_r * cphi;
    const f64 dy = py;
    const f64 dz = pz - fl_r * sphi;
    const f64 dr = dx * cphi + dz * sphi;
    const f64 dt = -dx * sphi + dz * cphi;
    const f64 qr = dr / fl_w;
    const f64 qy = dy / (0.85 * fl_w);
    const f64 qt = dt / (1.8 * fl_w);
    const f64 q2 = qr * qr + qy * qy + qt * qt;
    if (q2 > 140.0) {
        er = 0.0; eg = 0.0; eb = 0.0; prof = 0.0;
        return;
    }
    const f64 g_core = astro_exp(-0.5 * q2);
    const f64 g_halo = astro_exp(-0.5 * q2 / 4.84);
    prof = g_core + 0.22 * g_halo;
    const f64 g_raw = kerr_redshift_factor(px, py, pz, mx, mz, mass, a, r_cam);
    const f64 g = (astro_isfinite(g_raw) && g_raw > 0.0)
                      ? astro_clamp(g_raw, 0.15, 2.5) : 1.0;
    f64 br = 0.0, bg = 0.0, bb = 0.0;
    astro_planck_blackbody_rgb(fl_tk * g, br, bg, bb);
    const f64 j_em = 1.65 * prof * g;
    er = j_em * br; eg = j_em * bg; eb = j_em * bb;
}

__device__ __forceinline__ void
kerr_grmhd_sample_trilinear(const f64* __restrict__ rho_grid,
                            const f64* __restrict__ u_grid,
                            const f64* __restrict__ sig_grid,
                            const uint32_t nr,
                            const uint32_t nt,
                            const uint32_t np,
                            const f64 r_in,
                            const f64 r_out,
                            const f64 px,
                            const f64 py,
                            const f64 pz,
                            const f64 rr_e,
                            f64& out_rho,
                            f64& out_u,
                            f64& out_sig)
{
    const f64 pi  = 3.14159265358979323846;
    const f64 r_d = (rr_e > 1.0e-12) ? rr_e : 1.0e-12;
    const f64 ct  = astro_clamp(py / r_d, -1.0, 1.0);
    const f64 st2 = 1.0 - ct * ct;
    const f64 st  = astro_sqrt((st2 > 0.0) ? st2 : 0.0);
    const f64 th  = kerr_poly_atan2(st, ct);
    f64 ph        = kerr_poly_atan2(px, pz);
    if (ph < 0.0) { ph += k_tau; }

    const f64 nr_f = static_cast<f64>(nr);
    const f64 nt_f = static_cast<f64>(nt);
    const f64 np_f = static_cast<f64>(np);
    const uint32_t nr_m = nr - 1U;
    const uint32_t nt_m = nt - 1U;
    const uint32_t np_m = np - 1U;

    const f64 fr = astro_clamp((rr_e - r_in) / (r_out - r_in) * nr_f - 0.5,
                               0.0, static_cast<f64>(nr_m));
    const uint32_t ir0 = kerr_floor_idx(fr, nr_m);
    const uint32_t ir1 = (ir0 < nr_m) ? (ir0 + 1U) : nr_m;
    const f64 wr = astro_clamp(fr - static_cast<f64>(ir0), 0.0, 1.0);

    const f64 ft = astro_clamp((th / pi) * nt_f - 0.5,
                               0.0, static_cast<f64>(nt_m));
    const uint32_t it0 = kerr_floor_idx(ft, nt_m);
    const uint32_t it1 = (it0 < nt_m) ? (it0 + 1U) : nt_m;
    const f64 wt = astro_clamp(ft - static_cast<f64>(it0), 0.0, 1.0);

    f64 fp = (ph / k_tau) * np_f - 0.5;
    if (fp < 0.0) { fp += np_f; }
    if (fp >= np_f) { fp -= np_f; }
    const uint32_t ip0 = kerr_floor_idx(fp, np_m);
    const uint32_t ip1 = (ip0 + 1U < np) ? (ip0 + 1U) : 0U;
    const f64 wp = astro_clamp(fp - static_cast<f64>(ip0), 0.0, 1.0);

    f64 ar = 0.0, au = 0.0, asig = 0.0;
#ifdef __CUDACC__
#pragma unroll 1
#endif
    for (uint32_t kp = 0U; kp < 2U; ++kp) {
        const uint32_t ip = (kp == 0U) ? ip0 : ip1;
        const f64 w_p = (kp == 0U) ? (1.0 - wp) : wp;
        for (uint32_t kt = 0U; kt < 2U; ++kt) {
            const uint32_t it = (kt == 0U) ? it0 : it1;
            const f64 w_pt = w_p * ((kt == 0U) ? (1.0 - wt) : wt);
            for (uint32_t kr = 0U; kr < 2U; ++kr) {
                const uint32_t ir = (kr == 0U) ? ir0 : ir1;
                const f64 w_c = w_pt * ((kr == 0U) ? (1.0 - wr) : wr);
                const uint32_t fl = ir + nr * (it + nt * ip);
                ar   += w_c * ro_load(rho_grid + fl);
                au   += w_c * ro_load(u_grid + fl);
                asig += w_c * ro_load(sig_grid + fl);
            }
        }
    }
    out_rho = ar;
    out_u   = au;
    out_sig = asig;
}

}  // namespace atome_astro

/*@
  context_everywhere width > 0 && height > 0 && tile_height > 0
                  && chunk_spp > 0 && blockDim.x == 256;
  requires \pointer(rad_r, width * tile_height * chunk_spp, write)
        && \pointer(rad_g, width * tile_height * chunk_spp, write)
        && \pointer(rad_b, width * tile_height * chunk_spp, write)
        && \pointer(ray_err, width * tile_height * chunk_spp, write);
  ensures each thread gid integrates retarded slow-light/flare geodesic and
          writes strictly disjoint slot gid with zero races;
@*/
extern "C" __global__ __launch_bounds__(256, 1) void grrt_kerr_slowlight_trace(
    const atome_astro::uint32_t width,
    const atome_astro::uint32_t height,
    const atome_astro::uint32_t row_start,
    const atome_astro::uint32_t tile_height,
    const atome_astro::uint32_t total_spp,
    const atome_astro::uint32_t sample_offset,
    const atome_astro::uint32_t chunk_spp,
    const atome_astro::uint64_t seed,
    const atome_astro::uint64_t frame_index,
    const atome_astro::uint64_t rng_stride,
    const atome_astro::uint32_t max_steps,
    const atome_astro::f64* __restrict__ params_f64,
    const atome_astro::uint32_t slow_light,
    const atome_astro::uint32_t flare,
    atome_astro::f64* __restrict__ rad_r,
    atome_astro::f64* __restrict__ rad_g,
    atome_astro::f64* __restrict__ rad_b,
    atome_astro::uint32_t* __restrict__ ray_err)
{
    const atome_astro::uint64_t tile_px =
        static_cast<atome_astro::uint64_t>(width) * tile_height;
    const atome_astro::uint64_t chunk_rays = tile_px * chunk_spp;
    const atome_astro::uint64_t gid =
        static_cast<atome_astro::uint64_t>(blockIdx.x) * 256ULL
        + static_cast<atome_astro::uint64_t>(threadIdx.x);
    if (gid >= chunk_rays) {
        return;
    }
    const atome_astro::f64 mass   = atome_astro::ro_load(params_f64 + 0);
    const atome_astro::f64 spin   = atome_astro::ro_load(params_f64 + 1);
    const atome_astro::f64 eye_x  = atome_astro::ro_load(params_f64 + 2);
    const atome_astro::f64 eye_y  = atome_astro::ro_load(params_f64 + 3);
    const atome_astro::f64 eye_z  = atome_astro::ro_load(params_f64 + 4);
    const atome_astro::f64 fwd_u  = atome_astro::ro_load(params_f64 + 5);
    const atome_astro::f64 fwd_v  = atome_astro::ro_load(params_f64 + 6);
    const atome_astro::f64 fwd_w  = atome_astro::ro_load(params_f64 + 7);
    const atome_astro::f64 rgt_u  = atome_astro::ro_load(params_f64 + 8);
    const atome_astro::f64 rgt_v  = atome_astro::ro_load(params_f64 + 9);
    const atome_astro::f64 rgt_w  = atome_astro::ro_load(params_f64 + 10);
    const atome_astro::f64 up_u   = atome_astro::ro_load(params_f64 + 11);
    const atome_astro::f64 up_v   = atome_astro::ro_load(params_f64 + 12);
    const atome_astro::f64 up_w   = atome_astro::ro_load(params_f64 + 13);
    const atome_astro::f64 half_w = atome_astro::ro_load(params_f64 + 14);
    const atome_astro::f64 half_h = atome_astro::ro_load(params_f64 + 15);
    const atome_astro::f64 r_out  = atome_astro::ro_load(params_f64 + 16);
    const atome_astro::f64 r_in   = atome_astro::ro_load(params_f64 + 17);
    const atome_astro::f64 d_out  = atome_astro::ro_load(params_f64 + 18);
    const atome_astro::f64 d_sig  = atome_astro::ro_load(params_f64 + 19);
    const atome_astro::f64 c_sig  = atome_astro::ro_load(params_f64 + 20);
    const atome_astro::f64 alb    = atome_astro::ro_load(params_f64 + 21);
    const atome_astro::f64 hg_g   = atome_astro::ro_load(params_f64 + 22);
    const atome_astro::f64 t_pk   = atome_astro::ro_load(params_f64 + 23);
    const atome_astro::f64 r_cam  = atome_astro::ro_load(params_f64 + 24);
    const atome_astro::f64 d_time = atome_astro::ro_load(params_f64 + 25);
    const atome_astro::f64 fl_r   = atome_astro::ro_load(params_f64 + 26);
    const atome_astro::f64 fl_phi = atome_astro::ro_load(params_f64 + 27);
    const atome_astro::f64 fl_w   = atome_astro::ro_load(params_f64 + 28);
    const atome_astro::f64 fl_tk  = atome_astro::ro_load(params_f64 + 29);

    const atome_astro::uint64_t full_px =
        static_cast<atome_astro::uint64_t>(width) * height;
    const atome_astro::uint64_t p_loc = gid / chunk_spp;
    const atome_astro::uint64_t s_loc = gid % chunk_spp;
    const atome_astro::uint64_t p_x = p_loc % width;
    const atome_astro::uint64_t p_y =
        static_cast<atome_astro::uint64_t>(row_start) + (p_loc / width);
    const atome_astro::uint64_t hist =
        (p_y * width + p_x) * total_spp + sample_offset + s_loc;
    const atome_astro::uint64_t base =
        (frame_index * full_px * total_spp + hist) * rng_stride;
    const atome_astro::uint64_t origin = seed + base * atome_astro::k_golden;
    atome_astro::uint64_t cnt = 0ULL;
    atome_astro::uint32_t err = atome_astro::k_ok;

    const atome_astro::f64 jx =
        atome_astro::astro_rng_next_f64(origin, cnt, rng_stride, err);
    const atome_astro::f64 jy =
        atome_astro::astro_rng_next_f64(origin, cnt, rng_stride, err);
    const atome_astro::f64 ndc_x =
        (2.0 * (static_cast<atome_astro::f64>(p_x) + jx) / width) - 1.0;
    const atome_astro::f64 ndc_y =
        1.0 - (2.0 * (static_cast<atome_astro::f64>(p_y) + jy) / height);
    atome_astro::f64 dx = fwd_u + rgt_u * (ndc_x * half_w)
                          + up_u * (ndc_y * half_h);
    atome_astro::f64 dy = fwd_v + rgt_v * (ndc_x * half_w)
                          + up_v * (ndc_y * half_h);
    atome_astro::f64 dz = fwd_w + rgt_w * (ndc_x * half_w)
                          + up_w * (ndc_y * half_h);
    atome_astro::astro_normalize_dir(dx, dy, dz);

    const atome_astro::f64 a = spin * mass;
    const atome_astro::f64 dh0 = mass * mass - a * a;
    const atome_astro::f64 r_plus =
        mass + atome_astro::astro_sqrt((dh0 > 0.0) ? dh0 : 0.0);
    atome_astro::f64 px = eye_x, py = eye_y, pz = eye_z;
    atome_astro::f64 mx = 0.0, my = 0.0, mz = 0.0;
    atome_astro::kerr_init_null_momentum(px, py, pz, dx, dy, dz, mass, a,
                                         mx, my, mz);
    atome_astro::f64 t_ks = 0.0;
    atome_astro::f64 tr = 1.0, tg = 1.0, tb = 1.0;
    atome_astro::f64 rr = 0.0, rg = 0.0, rb = 0.0;

    for (atome_astro::uint32_t st = 0U;
         st < max_steps && err == atome_astro::k_ok; ++st) {
        if (!atome_astro::astro_isfinite(px)
            || !atome_astro::astro_isfinite(py)
            || !atome_astro::astro_isfinite(pz)
            || !atome_astro::astro_isfinite(mx)
            || !atome_astro::astro_isfinite(my)
            || !atome_astro::astro_isfinite(mz)
            || !atome_astro::astro_isfinite(t_ks)) {
            break;
        }
        atome_astro::f64 r_ks = 0.0, kh = 0.0, lx = 0.0, ly = 0.0, lz = 0.0;
        atome_astro::kerr_fields(px, py, pz, mass, a, r_ks, kh, lx, ly, lz);
        if (r_ks <= r_plus * 1.02) {
            break;
        }
        if (r_ks >= r_out) {
            atome_astro::f64 vx = 0.0, vy = 0.0, vz = 0.0;
            atome_astro::f64 fx = 0.0, fy = 0.0, fz = 0.0;
            atome_astro::kerr_derivs(px, py, pz, mx, my, mz, mass, a,
                                     vx, vy, vz, fx, fy, fz);
            atome_astro::astro_normalize_dir(vx, vy, vz);
            atome_astro::f64 sr = 0.0, sg = 0.0, sb = 0.0;
            atome_astro::astro_sky_rgb(vx, vy, vz, sr, sg, sb);
            rr += tr * sr; rg += tg * sg; rb += tb * sb;
            break;
        }
        const atome_astro::f64 ds =
            atome_astro::kerr_adaptive_substep(r_ks, r_plus, mass);
        atome_astro::f64 nx = 0.0, ny = 0.0, nz = 0.0;
        atome_astro::f64 nmx = 0.0, nmy = 0.0, nmz = 0.0, dt_ks = 0.0;
        atome_astro::kerr_rk4_step_with_time(px, py, pz, mx, my, mz, mass, a,
                                             ds, nx, ny, nz, nmx, nmy, nmz,
                                             dt_ks);
        const atome_astro::f64 cx = nx - px, cy = ny - py, cz = nz - pz;
        const atome_astro::f64 chord =
            atome_astro::astro_sqrt(cx * cx + cy * cy + cz * cz);
        if (chord <= 1.0e-12) {
            px = nx; py = ny; pz = nz;
            mx = nmx; my = nmy; mz = nmz;
            t_ks += dt_ks;
            continue;
        }
        const atome_astro::KerrSceneParams sc{
            mass, spin, r_out, r_in, d_out, d_sig, c_sig, alb, hg_g, t_pk,
            r_cam, d_time};
        const atome_astro::f64 sm =
            atome_astro::kerr_segment_majorant(px, py, pz, chord, sc);
        const atome_astro::f64 draw =
            atome_astro::astro_rng_next_f64(origin, cnt, rng_stride, err);
        if (err != atome_astro::k_ok) { break; }
        const atome_astro::f64 dist =
            -atome_astro::astro_log(1.0 - draw) / sm;
        if (chord <= dist) {
            if (flare != 0U) {
                const atome_astro::f64 t_m = t_ks + 0.5 * dt_ks;
                const atome_astro::f64 t_ef =
                    (slow_light != 0U) ? (d_time - t_m) : d_time;
                atome_astro::f64 fer = 0.0, feg = 0.0, feb = 0.0, fp = 0.0;
                atome_astro::kerr_flare_emit(
                    px + 0.5 * cx, py + 0.5 * cy, pz + 0.5 * cz, mx, mz, t_ef,
                    mass, a, r_cam, fl_r, fl_phi, fl_w, fl_tk,
                    fer, feg, feb, fp);
                rr += tr * fer * chord;
                rg += tg * feg * chord;
                rb += tb * feb * chord;
            }
            px = nx; py = ny; pz = nz;
            mx = nmx; my = nmy; mz = nmz;
            t_ks += dt_ks;
            continue;
        }
        const atome_astro::f64 frac = dist / chord;
        if (flare != 0U) {
            const atome_astro::f64 hf = 0.5 * frac;
            const atome_astro::f64 t_m = t_ks + hf * dt_ks;
            const atome_astro::f64 t_ef =
                (slow_light != 0U) ? (d_time - t_m) : d_time;
            atome_astro::f64 fer = 0.0, feg = 0.0, feb = 0.0, fp = 0.0;
            atome_astro::kerr_flare_emit(
                px + hf * cx, py + hf * cy, pz + hf * cz, mx, mz, t_ef,
                mass, a, r_cam, fl_r, fl_phi, fl_w, fl_tk,
                fer, feg, feb, fp);
            rr += tr * fer * dist;
            rg += tg * feg * dist;
            rb += tb * feb * dist;
        }
        const atome_astro::f64 cxp = px + frac * cx;
        const atome_astro::f64 cyp = py + frac * cy;
        const atome_astro::f64 czp = pz + frac * cz;
        const atome_astro::f64 t_c = t_ks + frac * dt_ks;
        const atome_astro::f64 t_em = (slow_light != 0U) ? (d_time - t_c)
                                                         : d_time;
        const atome_astro::KerrSceneParams sc_em{
            mass, spin, r_out, r_in, d_out, d_sig, c_sig, alb, hg_g, t_pk,
            r_cam, t_em};
        atome_astro::f64 sd = 0.0, scc = 0.0, em_t = 0.0, fbm_v = 0.0;
        atome_astro::kerr_extinction_components(cxp, cyp, czp, sc_em, sd, scc,
                                                em_t, fbm_v);
        const atome_astro::f64 sig_t = sd + scc;
        if (!atome_astro::astro_isfinite(sig_t) || sig_t < 0.0
            || sig_t > sm) {
            err = atome_astro::k_err_majorant;
            break;
        }
        const atome_astro::f64 u_acc =
            atome_astro::astro_rng_next_f64(origin, cnt, rng_stride, err);
        if (err != atome_astro::k_ok) { break; }
        atome_astro::f64 tx = 0.0, ty = 0.0, tz = 0.0;
        atome_astro::f64 cmx = 0.0, cmy = 0.0, cmz = 0.0;
        atome_astro::kerr_rk4_step(px, py, pz, mx, my, mz, mass, a, ds * frac,
                                   tx, ty, tz, cmx, cmy, cmz);
        px = cxp; py = cyp; pz = czp;
        mx = cmx; my = cmy; mz = cmz;
        t_ks = t_c;
        if (u_acc < sig_t / sm) {
            atome_astro::f64 er = 0.0, eg = 0.0, eb = 0.0;
            atome_astro::kerr_local_emission(px, py, pz, mx, mz, sc_em, sd,
                                             scc, em_t, fbm_v, er, eg, eb);
            const atome_astro::f64 em_w = 1.0 - alb;
            rr += tr * em_w * er;
            rg += tg * em_w * eg;
            rb += tb * em_w * eb;
            tr *= alb; tg *= alb; tb *= alb;
            const atome_astro::f64 xi1 =
                atome_astro::astro_rng_next_f64(origin, cnt, rng_stride, err);
            const atome_astro::f64 xi2 =
                atome_astro::astro_rng_next_f64(origin, cnt, rng_stride, err);
            if (err != atome_astro::k_ok) { break; }
            atome_astro::f64 vx = 0.0, vy = 0.0, vz = 0.0;
            atome_astro::f64 fx = 0.0, fy = 0.0, fz = 0.0;
            atome_astro::kerr_derivs(px, py, pz, mx, my, mz, mass, a,
                                     vx, vy, vz, fx, fy, fz);
            atome_astro::astro_normalize_dir(vx, vy, vz);
            atome_astro::astro_sample_hg(vx, vy, vz, hg_g, xi1, xi2);
            atome_astro::kerr_init_null_momentum(px, py, pz, vx, vy, vz,
                                                 mass, a, mx, my, mz);
            if (!atome_astro::astro_isfinite(mx)
                || !atome_astro::astro_isfinite(my)
                || !atome_astro::astro_isfinite(mz)
                || (flare != 0U
                    && atome_astro::astro_fabs(atome_astro::kerr_hamiltonian(
                           px, py, pz, mx, my, mz, mass, a))
                           > 1.0e-2)) {
                break;
            }
            const atome_astro::f64 m0 = (tr > tg) ? tr : tg;
            if (((tb > m0) ? tb : m0) < 1.0e-3) {
                break;
            }
        }
    }
    const atome_astro::uint32_t idx = static_cast<atome_astro::uint32_t>(gid);
    rad_r[idx] = rr; rad_g[idx] = rg; rad_b[idx] = rb;
    ray_err[idx] = err;
}

/*@
  context_everywhere width > 0 && height > 0 && blockDim.x == 256;
  requires \pointer(rho_grid, nr * nt * np, read)
        && \pointer(u_grid, nr * nt * np, read)
        && \pointer(sig_grid, nr * nt * np, read)
        && \pointer(out_r, width * height, write)
        && \pointer(out_g, width * height, write)
        && \pointer(out_b, width * height, write)
        && \pointer(out_abs, width * height, write);
  ensures each thread idx traces disjoint pixel idx through 3D GRMHD grid;
@*/
extern "C" __global__ __launch_bounds__(256, 1) void grrt_kerr_grmhd_trace(
    const atome_astro::f64* __restrict__ rho_grid,
    const atome_astro::f64* __restrict__ u_grid,
    const atome_astro::f64* __restrict__ sig_grid,
    const atome_astro::f64* __restrict__ cam_f64,
    const atome_astro::uint32_t nr,
    const atome_astro::uint32_t nt,
    const atome_astro::uint32_t np,
    const atome_astro::uint32_t width,
    const atome_astro::uint32_t height,
    const atome_astro::uint32_t spp,
    const atome_astro::uint32_t max_steps,
    const atome_astro::uint64_t seed,
    atome_astro::f64* __restrict__ out_r,
    atome_astro::f64* __restrict__ out_g,
    atome_astro::f64* __restrict__ out_b,
    atome_astro::uint64_t* __restrict__ out_abs)
{
    const atome_astro::uint32_t idx = blockIdx.x * 256U + threadIdx.x;
    const atome_astro::uint32_t n_px = width * height;
    if (idx >= n_px || nr == 0U || nt == 0U || np == 0U) {
        return;
    }
    const atome_astro::uint32_t p_x = idx % width;
    const atome_astro::uint32_t p_y = idx / width;
    const atome_astro::f64 eye_x  = atome_astro::ro_load(cam_f64 + 0);
    const atome_astro::f64 eye_y  = atome_astro::ro_load(cam_f64 + 1);
    const atome_astro::f64 eye_z  = atome_astro::ro_load(cam_f64 + 2);
    const atome_astro::f64 fwd_u  = atome_astro::ro_load(cam_f64 + 3);
    const atome_astro::f64 fwd_v  = atome_astro::ro_load(cam_f64 + 4);
    const atome_astro::f64 fwd_w  = atome_astro::ro_load(cam_f64 + 5);
    const atome_astro::f64 rgt_u  = atome_astro::ro_load(cam_f64 + 6);
    const atome_astro::f64 rgt_v  = atome_astro::ro_load(cam_f64 + 7);
    const atome_astro::f64 rgt_w  = atome_astro::ro_load(cam_f64 + 8);
    const atome_astro::f64 up_u   = atome_astro::ro_load(cam_f64 + 9);
    const atome_astro::f64 up_v   = atome_astro::ro_load(cam_f64 + 10);
    const atome_astro::f64 up_w   = atome_astro::ro_load(cam_f64 + 11);
    const atome_astro::f64 half_w = atome_astro::ro_load(cam_f64 + 12);
    const atome_astro::f64 half_h = atome_astro::ro_load(cam_f64 + 13);
    const atome_astro::f64 r_in   = atome_astro::ro_load(cam_f64 + 14);
    const atome_astro::f64 r_out  = atome_astro::ro_load(cam_f64 + 15);
    const atome_astro::f64 spin   = atome_astro::ro_load(cam_f64 + 16);
    const atome_astro::f64 r_cam =
        atome_astro::astro_sqrt(eye_x * eye_x + eye_y * eye_y + eye_z * eye_z);
    const atome_astro::f64 a = spin;
    const atome_astro::f64 dh0 = 1.0 - a * a;
    const atome_astro::f64 r_plus =
        1.0 + atome_astro::astro_sqrt((dh0 > 0.0) ? dh0 : 0.0);

    atome_astro::uint64_t rng = seed
        ^ (static_cast<atome_astro::uint64_t>(p_y) * atome_astro::k_golden)
        ^ static_cast<atome_astro::uint64_t>(p_x);
    atome_astro::f64 acc_r = 0.0, acc_g = 0.0, acc_b = 0.0;
    atome_astro::uint64_t absorbed = 0ULL;
    const atome_astro::uint32_t s_cnt = (spp > 0U) ? spp : 1U;
    for (atome_astro::uint32_t s = 0U; s < s_cnt; ++s) {
        rng = rng + atome_astro::k_golden;
        const atome_astro::f64 jx = atome_astro::astro_star_u01(
            atome_astro::astro_star_splitmix64(rng));
        rng = rng + atome_astro::k_golden;
        const atome_astro::f64 jy = atome_astro::astro_star_u01(
            atome_astro::astro_star_splitmix64(rng));
        const atome_astro::f64 ndc_x =
            (2.0 * (static_cast<atome_astro::f64>(p_x) + jx) / width) - 1.0;
        const atome_astro::f64 ndc_y =
            1.0 - (2.0 * (static_cast<atome_astro::f64>(p_y) + jy) / height);
        atome_astro::f64 dx = fwd_u + rgt_u * (ndc_x * half_w)
                              + up_u * (ndc_y * half_h);
        atome_astro::f64 dy = fwd_v + rgt_v * (ndc_x * half_w)
                              + up_v * (ndc_y * half_h);
        atome_astro::f64 dz = fwd_w + rgt_w * (ndc_x * half_w)
                              + up_w * (ndc_y * half_h);
        atome_astro::astro_normalize_dir(dx, dy, dz);
        atome_astro::f64 px = eye_x, py = eye_y, pz = eye_z;
        atome_astro::f64 mx = 0.0, my = 0.0, mz = 0.0;
        atome_astro::kerr_init_null_momentum(px, py, pz, dx, dy, dz, 1.0, a,
                                             mx, my, mz);
        atome_astro::f64 tr = 1.0, rr = 0.0, rg = 0.0, rb = 0.0;
        bool hit_h = false;
        for (atome_astro::uint32_t st = 0U; st < max_steps; ++st) {
            if (!atome_astro::astro_isfinite(px)
                || !atome_astro::astro_isfinite(py)
                || !atome_astro::astro_isfinite(pz)
                || !atome_astro::astro_isfinite(mx)
                || !atome_astro::astro_isfinite(my)
                || !atome_astro::astro_isfinite(mz)) {
                hit_h = true;
                break;
            }
            atome_astro::f64 r_ks = 0.0, kh = 0.0;
            atome_astro::f64 lx = 0.0, ly = 0.0, lz = 0.0;
            atome_astro::kerr_fields(px, py, pz, 1.0, a, r_ks, kh, lx, ly, lz);
            if (r_ks <= r_plus * 1.03) {
                hit_h = true;
                ++absorbed;
                break;
            }
            if (r_ks >= 60.0) {
                break;
            }
            const atome_astro::f64 ds =
                atome_astro::kerr_adaptive_substep(r_ks, r_plus, 1.0);
            atome_astro::f64 nx = 0.0, ny = 0.0, nz = 0.0;
            atome_astro::f64 nmx = 0.0, nmy = 0.0, nmz = 0.0;
            atome_astro::kerr_rk4_step(px, py, pz, mx, my, mz, 1.0, a, ds,
                                       nx, ny, nz, nmx, nmy, nmz);
            const atome_astro::f64 rr_e =
                atome_astro::astro_sqrt(px * px + py * py + pz * pz);
            if (rr_e >= r_in && rr_e <= r_out) {
                atome_astro::f64 rh = 0.0, ui = 0.0, sig_t = 0.0;
                atome_astro::kerr_grmhd_sample_trilinear(
                    rho_grid, u_grid, sig_grid, nr, nt, np, r_in, r_out,
                    px, py, pz, rr_e, rh, ui, sig_t);
                if (rh > 1.0e-7 || sig_t > 1.0e-7) {
                    const atome_astro::f64 alpha_eff = 0.12 * sig_t;
                    const atome_astro::f64 g_raw =
                        atome_astro::kerr_redshift_factor(
                            px, py, pz, mx, mz, 1.0, a, r_cam);
                    const atome_astro::f64 g =
                        (atome_astro::astro_isfinite(g_raw) && g_raw > 0.0)
                            ? atome_astro::astro_clamp(g_raw, 0.15, 2.4)
                            : 1.0;
                    const atome_astro::f64 u_ov_r = ui / (rh + 1.0e-4);
                    const atome_astro::f64 t_emit = atome_astro::astro_clamp(
                        2000.0 + 13000.0 * u_ov_r, 1200.0, 22000.0);
                    const atome_astro::f64 t_obs = atome_astro::astro_clamp(
                        t_emit * g, 800.0, 32000.0);
                    atome_astro::f64 br = 0.0, bg = 0.0, bb = 0.0;
                    atome_astro::astro_planck_blackbody_rgb(t_obs, br, bg, bb);
                    const atome_astro::f64 j_syn =
                        0.0065 * rh * (0.20 + 1.6 * u_ov_r) * g * g;
                    const atome_astro::f64 dtau = alpha_eff * ds;
                    const atome_astro::f64 att = atome_astro::astro_exp(-dtau);
                    const atome_astro::f64 sw =
                        (dtau > 1.0e-5) ? ((1.0 - att) / alpha_eff)
                                        : (ds * (1.0 - 0.5 * dtau));
                    const atome_astro::f64 em = j_syn * sw;
                    rr += tr * em * br; rg += tr * em * bg; rb += tr * em * bb;
                    tr *= att;
                    if (tr < 1.0e-3) {
                        break;
                    }
                }
            }
            px = nx; py = ny; pz = nz;
            mx = nmx; my = nmy; mz = nmz;
        }
        if (!hit_h) {
            atome_astro::f64 vx = 0.0, vy = 0.0, vz = 0.0;
            atome_astro::f64 fx = 0.0, fy = 0.0, fz = 0.0;
            atome_astro::kerr_derivs(px, py, pz, mx, my, mz, 1.0, a,
                                     vx, vy, vz, fx, fy, fz);
            atome_astro::astro_normalize_dir(vx, vy, vz);
            atome_astro::f64 sr = 0.0, sg = 0.0, sb = 0.0;
            atome_astro::astro_sky_rgb(vx, vy, vz, sr, sg, sb);
            rr += tr * sr; rg += tr * sg; rb += tr * sb;
        }
        acc_r += rr; acc_g += rg; acc_b += rb;
    }
    const atome_astro::f64 inv = 1.0 / static_cast<atome_astro::f64>(s_cnt);
    out_r[idx] = acc_r * inv;
    out_g[idx] = acc_g * inv;
    out_b[idx] = acc_b * inv;
    out_abs[idx] = absorbed;
}
