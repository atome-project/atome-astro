// SPDX-License-Identifier: MIT
// Self-contained header-free CUDA C++20 kernels: grrt_kerr_pol.cu.
//   - grrt_kerr_pol_step: covariant Landi Degl'Innocenti 4-Stokes transfer
//     (exact 0-ULP match with pol.rs; full alpha_{I,Q,U,V} & rho_{Q,U,V};
//     handles optically thin alpha_i == 0 and rho_Q: U<->V).
//   - grrt_kerr_pol_transport: exact contraction-first Kerr-Schild parallel
//     transport df^mu/dlambda = -Gamma^mu_{ab} k^a f^b (zero 40-elem table).
// Zero #include, zero atomicAdd, zero atan2, zero powf, zero __ldg on mutable
// read_write arrays.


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

[[nodiscard]] __device__ __forceinline__ f64 astro_expm1(const f64 x)
{
#ifdef __CUDACC__
    return expm1(x);
#else
    return __builtin_expm1(x);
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

[[nodiscard]] __device__ __forceinline__ f64 astro_sin(const f64 x)
{
#ifdef __CUDACC__
    return sin(x);
#else
    return __builtin_sin(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64 astro_ceil(const f64 x)
{
#ifdef __CUDACC__
    return ceil(x);
#else
    return __builtin_ceil(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64 astro_abs(const f64 x)
{
    return (x < 0.0) ? -x : x;
}

}  // namespace atome_astro
#endif

namespace atome_astro {

__device__ __forceinline__ void
pol_apply_k(const f64 s0, const f64 s1, const f64 s2, const f64 s3,
            const f64 ai, const f64 aq, const f64 au, const f64 av,
            const f64 rq, const f64 ru, const f64 rv,
            f64& k0, f64& k1, f64& k2, f64& k3)
{
    k0 = ai * s0 + aq * s1 + au * s2 + av * s3;
    k1 = aq * s0 + ai * s1 + rv * s2 - ru * s3;
    k2 = au * s0 - rv * s1 + ai * s2 + rq * s3;
    k3 = av * s0 + ru * s1 - rq * s2 + ai * s3;
}

}  // namespace atome_astro


// - kernel 1: 4-stokes landi degl'innocenti transfer                      - //

/*@
  context_everywhere n_rays > 0 && blockDim.x == 256;
  requires \pointer(stokes_i, n_rays, read_write)
        && \pointer(stokes_q, n_rays, read_write)
        && \pointer(stokes_u, n_rays, read_write)
        && \pointer(stokes_v, n_rays, read_write)
        && \pointer(j_i, n_rays, read) && \pointer(j_q, n_rays, read)
        && \pointer(j_u, n_rays, read) && \pointer(j_v, n_rays, read)
        && \pointer(alpha_i, n_rays, read) && \pointer(alpha_q, n_rays, read)
        && \pointer(alpha_u, n_rays, read) && \pointer(alpha_v, n_rays, read)
        && \pointer(rho_q, n_rays, read) && \pointer(rho_u, n_rays, read)
        && \pointer(rho_v, n_rays, read);
  ensures each thread i < n_rays updates disjoint slot i with zero races;
@*/
extern "C" __global__ __launch_bounds__(256, 1) void grrt_kerr_pol_step(
    atome_astro::f64* __restrict__ stokes_i,
    atome_astro::f64* __restrict__ stokes_q,
    atome_astro::f64* __restrict__ stokes_u,
    atome_astro::f64* __restrict__ stokes_v,
    const atome_astro::f64* __restrict__ j_i,
    const atome_astro::f64* __restrict__ j_q,
    const atome_astro::f64* __restrict__ j_u,
    const atome_astro::f64* __restrict__ j_v,
    const atome_astro::f64* __restrict__ alpha_i,
    const atome_astro::f64* __restrict__ alpha_q,
    const atome_astro::f64* __restrict__ alpha_u,
    const atome_astro::f64* __restrict__ alpha_v,
    const atome_astro::f64* __restrict__ rho_q,
    const atome_astro::f64* __restrict__ rho_u,
    const atome_astro::f64* __restrict__ rho_v,
    const atome_astro::f64      ds,
    const atome_astro::uint32_t n_rays)
{
    const atome_astro::uint32_t i = blockIdx.x * 256U + threadIdx.x;
    if (i >= n_rays) {
        return;
    }

    atome_astro::f64 out0 = stokes_i[i];
    atome_astro::f64 out1 = stokes_q[i];
    atome_astro::f64 out2 = stokes_u[i];
    atome_astro::f64 out3 = stokes_v[i];

    const atome_astro::f64 ji = atome_astro::ro_load(j_i + i);
    const atome_astro::f64 jq = atome_astro::ro_load(j_q + i);
    const atome_astro::f64 ju = atome_astro::ro_load(j_u + i);
    const atome_astro::f64 jv = atome_astro::ro_load(j_v + i);
    const atome_astro::f64 ai = atome_astro::ro_load(alpha_i + i);
    const atome_astro::f64 aq = atome_astro::ro_load(alpha_q + i);
    const atome_astro::f64 au = atome_astro::ro_load(alpha_u + i);
    const atome_astro::f64 av = atome_astro::ro_load(alpha_v + i);
    const atome_astro::f64 rq = atome_astro::ro_load(rho_q + i);
    const atome_astro::f64 ru = atome_astro::ro_load(rho_u + i);
    const atome_astro::f64 rv = atome_astro::ro_load(rho_v + i);

    const bool has_dich = (aq != 0.0) || (au != 0.0) || (av != 0.0);
    const bool has_conv = (rq != 0.0) || (ru != 0.0);

    if (!has_dich && !has_conv) {
        const atome_astro::f64 tau = ai * ds;
        const atome_astro::f64 att = atome_astro::astro_exp(-tau);
        atome_astro::f64 om = ds;
        atome_astro::f64 s0 = ji, s1 = jq, s2 = ju, s3 = jv;
        if (atome_astro::astro_abs(tau) >= 1.0e-7) {
            om = -atome_astro::astro_expm1(-tau);
            s0 = ji / ai;
            s1 = jq / ai;
            s2 = ju / ai;
            s3 = jv / ai;
        }
        out0 = out0 * att + s0 * om;
        out1 = out1 * att + s1 * om;
        out2 = out2 * att + s2 * om;
        out3 = out3 * att + s3 * om;
        if (rv != 0.0) {
            const atome_astro::f64 ang = rv * ds;
            const atome_astro::f64 sr = atome_astro::astro_sin(ang);
            const atome_astro::f64 cr = atome_astro::astro_cos(ang);
            const atome_astro::f64 nq = out1 * cr - out2 * sr;
            const atome_astro::f64 nu = out1 * sr + out2 * cr;
            out1 = nq;
            out2 = nu;
        }
    } else {
        const atome_astro::f64 kn =
            atome_astro::astro_abs(ai) + atome_astro::astro_abs(aq)
            + atome_astro::astro_abs(au) + atome_astro::astro_abs(av)
            + atome_astro::astro_abs(rq) + atome_astro::astro_abs(ru)
            + atome_astro::astro_abs(rv);
        const atome_astro::f64 raw_s =
            atome_astro::astro_ceil(kn * atome_astro::astro_abs(ds) * 4.0);
        atome_astro::uint32_t n_sub = 1U;
        if (raw_s >= 64.0) {
            n_sub = 64U;
        } else if (raw_s > 1.0) {
            while (static_cast<atome_astro::f64>(n_sub) < raw_s
                   && n_sub < 64U) {
                ++n_sub;
            }
        }
        const atome_astro::f64 h = ds / static_cast<atome_astro::f64>(n_sub);
        const atome_astro::f64 hh = 0.5 * h;
        const atome_astro::f64 h6 = h / 6.0;
        for (atome_astro::uint32_t st = 0U; st < n_sub; ++st) {
            atome_astro::f64 a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
            atome_astro::pol_apply_k(
                out0, out1, out2, out3, ai, aq, au, av, rq, ru, rv,
                a0, a1, a2, a3);
            const atome_astro::f64 k10 = ji - a0, k11 = jq - a1;
            const atome_astro::f64 k12 = ju - a2, k13 = jv - a3;
            atome_astro::pol_apply_k(
                out0 + hh * k10, out1 + hh * k11,
                out2 + hh * k12, out3 + hh * k13,
                ai, aq, au, av, rq, ru, rv, a0, a1, a2, a3);
            const atome_astro::f64 k20 = ji - a0, k21 = jq - a1;
            const atome_astro::f64 k22 = ju - a2, k23 = jv - a3;
            atome_astro::pol_apply_k(
                out0 + hh * k20, out1 + hh * k21,
                out2 + hh * k22, out3 + hh * k23,
                ai, aq, au, av, rq, ru, rv, a0, a1, a2, a3);
            const atome_astro::f64 k30 = ji - a0, k31 = jq - a1;
            const atome_astro::f64 k32 = ju - a2, k33 = jv - a3;
            atome_astro::pol_apply_k(
                out0 + h * k30, out1 + h * k31,
                out2 + h * k32, out3 + h * k33,
                ai, aq, au, av, rq, ru, rv, a0, a1, a2, a3);
            const atome_astro::f64 k40 = ji - a0, k41 = jq - a1;
            const atome_astro::f64 k42 = ju - a2, k43 = jv - a3;
            out0 = out0 + h6 * (k10 + 2.0 * k20 + 2.0 * k30 + k40);
            out1 = out1 + h6 * (k11 + 2.0 * k21 + 2.0 * k31 + k41);
            out2 = out2 + h6 * (k12 + 2.0 * k22 + 2.0 * k32 + k42);
            out3 = out3 + h6 * (k13 + 2.0 * k23 + 2.0 * k33 + k43);
        }
    }

    if (out0 <= 0.0) {
        stokes_i[i] = 0.0;
        stokes_q[i] = 0.0;
        stokes_u[i] = 0.0;
        stokes_v[i] = 0.0;
        return;
    }
    const atome_astro::f64 pol =
        atome_astro::astro_sqrt(out1 * out1 + out2 * out2 + out3 * out3);
    if (pol > out0) {
        const atome_astro::f64 sc = out0 / pol;
        out1 = out1 * sc;
        out2 = out2 * sc;
        out3 = out3 * sc;
    }
    stokes_i[i] = out0;
    stokes_q[i] = out1;
    stokes_u[i] = out2;
    stokes_v[i] = out3;
}


// - kernel 2: exact kerr-schild parallel transport                        - //

/*@
  context_everywhere n_rays > 0 && blockDim.x == 256;
  requires \pointer(f_t, n_rays, read_write)
        && \pointer(f_x, n_rays, read_write)
        && \pointer(f_y, n_rays, read_write)
        && \pointer(f_z, n_rays, read_write)
        && \pointer(k_t, n_rays, read) && \pointer(k_x, n_rays, read)
        && \pointer(k_y, n_rays, read) && \pointer(k_z, n_rays, read)
        && \pointer(pos_x, n_rays, read) && \pointer(pos_y, n_rays, read)
        && \pointer(pos_z, n_rays, read);
  ensures each thread i < n_rays transports disjoint slot i via exact
          contraction-first Kerr-Schild Christoffel symbols with zero races;
@*/
extern "C" __global__ __launch_bounds__(256, 1) void grrt_kerr_pol_transport(
    atome_astro::f64* __restrict__ f_t,
    atome_astro::f64* __restrict__ f_x,
    atome_astro::f64* __restrict__ f_y,
    atome_astro::f64* __restrict__ f_z,
    const atome_astro::f64* __restrict__ k_t,
    const atome_astro::f64* __restrict__ k_x,
    const atome_astro::f64* __restrict__ k_y,
    const atome_astro::f64* __restrict__ k_z,
    const atome_astro::f64* __restrict__ pos_x,
    const atome_astro::f64* __restrict__ pos_y,
    const atome_astro::f64* __restrict__ pos_z,
    const atome_astro::f64      mass,
    const atome_astro::f64      spin,
    const atome_astro::f64      dlambda,
    const atome_astro::uint32_t n_rays)
{
    const atome_astro::uint32_t i = blockIdx.x * 256U + threadIdx.x;
    if (i >= n_rays) {
        return;
    }

    const atome_astro::f64 x = atome_astro::ro_load(pos_x + i);
    const atome_astro::f64 y = atome_astro::ro_load(pos_y + i);
    const atome_astro::f64 z = atome_astro::ro_load(pos_z + i);
    const atome_astro::f64 k[4] = {
        atome_astro::ro_load(k_t + i),
        atome_astro::ro_load(k_x + i),
        atome_astro::ro_load(k_y + i),
        atome_astro::ro_load(k_z + i),
    };
    const atome_astro::f64 f[4] = {f_t[i], f_x[i], f_y[i], f_z[i]};

    const atome_astro::f64 a = spin * mass;
    const atome_astro::f64 a2 = a * a;
    const atome_astro::f64 r2s = x * x + y * y + z * z - a2;
    const atome_astro::f64 dr_raw =
        atome_astro::astro_sqrt(r2s * r2s + 4.0 * a2 * y * y);
    const atome_astro::f64 disc = (dr_raw > 1.0e-12) ? dr_raw : 1.0e-12;
    const atome_astro::f64 r2_raw = 0.5 * (r2s + disc);
    const atome_astro::f64 r2 = (r2_raw > 1.0e-12) ? r2_raw : 1.0e-12;
    const atome_astro::f64 r = atome_astro::astro_sqrt(r2);
    const atome_astro::f64 den_r = r2 + a2;
    const atome_astro::f64 inv_dr = 1.0 / den_r;
    const atome_astro::f64 lx = (r * x + a * z) * inv_dr;
    const atome_astro::f64 ly = y / r;
    const atome_astro::f64 lz = (r * z - a * x) * inv_dr;
    const atome_astro::f64 denom_h = r2 * r2 + a2 * y * y;
    const atome_astro::f64 inv_dh = 1.0 / denom_h;
    const atome_astro::f64 h = mass * r2 * r * inv_dh;

    const atome_astro::f64 inv_disc = 1.0 / disc;
    const atome_astro::f64 dr_d[3] = {
        r * x * inv_disc,
        den_r * y / (r * disc),
        r * z * inv_disc,
    };
    const atome_astro::f64 dh_dr =
        mass * r2 * (3.0 * a2 * y * y - r2 * r2) * inv_dh * inv_dh;
    const atome_astro::f64 dh[3] = {
        dh_dr * dr_d[0],
        dh_dr * dr_d[1] - 2.0 * mass * r2 * r * a2 * y * inv_dh * inv_dh,
        dh_dr * dr_d[2],
    };
    const atome_astro::f64 dl_dr[3] = {
        (x - 2.0 * r * lx) * inv_dr,
        -ly / r,
        (z - 2.0 * r * lz) * inv_dr,
    };
    const atome_astro::f64 dl[3][3] = {
        {dl_dr[0] * dr_d[0] + r * inv_dr, dl_dr[1] * dr_d[0],
         dl_dr[2] * dr_d[0] - a * inv_dr},
        {dl_dr[0] * dr_d[1], dl_dr[1] * dr_d[1] + 1.0 / r,
         dl_dr[2] * dr_d[1]},
        {dl_dr[0] * dr_d[2] + a * inv_dr, dl_dr[1] * dr_d[2],
         dl_dr[2] * dr_d[2] + r * inv_dr},
    };
    const atome_astro::f64 l_up[4] = {1.0, lx, ly, lz};
    const atome_astro::f64 l_lo[4] = {-1.0, lx, ly, lz};
    const atome_astro::f64 lk =
        l_lo[0] * k[0] + l_lo[1] * k[1] + l_lo[2] * k[2] + l_lo[3] * k[3];
    const atome_astro::f64 lf =
        l_lo[0] * f[0] + l_lo[1] * f[1] + l_lo[2] * f[2] + l_lo[3] * f[3];

    atome_astro::f64 k_dh = 0.0, f_dh = 0.0;
    atome_astro::f64 k_dl[4] = {0.0, 0.0, 0.0, 0.0};
    atome_astro::f64 f_dl[4] = {0.0, 0.0, 0.0, 0.0};
#ifdef __CUDACC__
#pragma unroll
#endif
    for (int d = 0; d < 3; ++d) {
        k_dh = k_dh + k[d + 1] * dh[d];
        f_dh = f_dh + f[d + 1] * dh[d];
#ifdef __CUDACC__
#pragma unroll
#endif
        for (int j = 0; j < 3; ++j) {
            k_dl[j + 1] = k_dl[j + 1] + k[d + 1] * dl[d][j];
            f_dl[j + 1] = f_dl[j + 1] + f[d + 1] * dl[d][j];
        }
    }
    const atome_astro::f64 k_dl_f =
        k_dl[1] * f[1] + k_dl[2] * f[2] + k_dl[3] * f[3];
    const atome_astro::f64 f_dl_k =
        f_dl[1] * k[1] + f_dl[2] * k[2] + f_dl[3] * k[3];

    atome_astro::f64 gl[4] = {0.0, 0.0, 0.0, 0.0};
#ifdef __CUDACC__
#pragma unroll
#endif
    for (int mu = 0; mu < 4; ++mu) {
        const atome_astro::f64 t1 = 2.0 * k_dh * l_lo[mu] * lf
                                    + 2.0 * h * k_dl[mu] * lf
                                    + 2.0 * h * l_lo[mu] * k_dl_f;
        const atome_astro::f64 t2 = 2.0 * f_dh * l_lo[mu] * lk
                                    + 2.0 * h * f_dl[mu] * lk
                                    + 2.0 * h * l_lo[mu] * f_dl_k;
        atome_astro::f64 t3 = 0.0;
        if (mu > 0) {
            const int d = mu - 1;
            const atome_astro::f64 dl_k =
                dl[d][0] * k[1] + dl[d][1] * k[2] + dl[d][2] * k[3];
            const atome_astro::f64 dl_f =
                dl[d][0] * f[1] + dl[d][1] * f[2] + dl[d][2] * f[3];
            t3 = 2.0 * dh[d] * lk * lf + 2.0 * h * (dl_k * lf + lk * dl_f);
        }
        gl[mu] = 0.5 * (t1 + t2 - t3);
    }
    const atome_astro::f64 lg =
        l_up[0] * gl[0] + l_up[1] * gl[1] + l_up[2] * gl[2] + l_up[3] * gl[3];
    const atome_astro::f64 df0 = -(-gl[0] - 2.0 * h * l_up[0] * lg);
    const atome_astro::f64 df1 = -(gl[1] - 2.0 * h * l_up[1] * lg);
    const atome_astro::f64 df2 = -(gl[2] - 2.0 * h * l_up[2] * lg);
    const atome_astro::f64 df3 = -(gl[3] - 2.0 * h * l_up[3] * lg);

    f_t[i] = f[0] + dlambda * df0;
    f_x[i] = f[1] + dlambda * df1;
    f_y[i] = f[2] + dlambda * df2;
    f_z[i] = f[3] + dlambda * df3;
}

// - kernel 3: full-pixel 4-stokes polarized kerr grrt trace               - //

namespace atome_astro {

[[nodiscard]] __device__ __forceinline__ f64 pol_cbrt(const f64 x)
{
#ifdef __CUDACC__
    return cbrt(x);
#else
    return __builtin_cbrt(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64 pol_log1p(const f64 x)
{
#ifdef __CUDACC__
    return log1p(x);
#else
    return __builtin_log1p(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64
pol_clamp(const f64 x, const f64 lo, const f64 hi)
{
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

__device__ __forceinline__ void
pol_ks_rhs(const f64 px, const f64 py, const f64 pz,
           const f64 k0, const f64 k1, const f64 k2, const f64 k3,
           const f64 f0, const f64 f1, const f64 f2, const f64 f3,
           const f64 a,
           f64& dk0, f64& dk1, f64& dk2, f64& dk3,
           f64& df0, f64& df1, f64& df2, f64& df3,
           f64& r_out)
{
    const f64 a2 = a * a;
    const f64 r2s = px * px + py * py + pz * pz - a2;
    const f64 dr_r = astro_sqrt(r2s * r2s + 4.0 * a2 * py * py);
    const f64 disc = (dr_r > 1.0e-12) ? dr_r : 1.0e-12;
    const f64 r2_r = 0.5 * (r2s + disc);
    const f64 r2 = (r2_r > 1.0e-12) ? r2_r : 1.0e-12;
    const f64 r = astro_sqrt(r2);
    r_out = r;
    const f64 dr = r2 + a2;
    const f64 inv_dr = 1.0 / dr;
    const f64 lx = (r * px + a * pz) * inv_dr;
    const f64 ly = py / r;
    const f64 lz = (r * pz - a * px) * inv_dr;
    const f64 denom_h = r2 * r2 + a2 * py * py;
    const f64 inv_dh = 1.0 / denom_h;
    const f64 h = r2 * r * inv_dh;
    const f64 inv_d = 1.0 / disc;
    const f64 drd[3] = {r * px * inv_d, dr * py / (r * disc), r * pz * inv_d};
    const f64 dh_dr = r2 * (3.0 * a2 * py * py - r2 * r2) * inv_dh * inv_dh;
    const f64 dh[3] = {
        dh_dr * drd[0],
        dh_dr * drd[1] - 2.0 * r2 * r * a2 * py * inv_dh * inv_dh,
        dh_dr * drd[2]};
    const f64 dld[3] = {(px - 2.0 * r * lx) * inv_dr, -ly / r,
                        (pz - 2.0 * r * lz) * inv_dr};
    const f64 dl[3][3] = {
        {dld[0] * drd[0] + r * inv_dr, dld[1] * drd[0],
         dld[2] * drd[0] - a * inv_dr},
        {dld[0] * drd[1], dld[1] * drd[1] + 1.0 / r, dld[2] * drd[1]},
        {dld[0] * drd[2] + a * inv_dr, dld[1] * drd[2],
         dld[2] * drd[2] + r * inv_dr}};
    const f64 l_up[4] = {1.0, lx, ly, lz};
    const f64 l_lo[4] = {-1.0, lx, ly, lz};
    const f64 kv[4] = {k0, k1, k2, k3};
    const f64 fv[4] = {f0, f1, f2, f3};
    const f64 lk = -k0 + lx * k1 + ly * k2 + lz * k3;
    const f64 lf = -f0 + lx * f1 + ly * f2 + lz * f3;
    f64 kdh = 0.0, fdh = 0.0;
    f64 kdl[4] = {0.0, 0.0, 0.0, 0.0};
    f64 fdl[4] = {0.0, 0.0, 0.0, 0.0};
    for (int d = 0; d < 3; ++d) {
        kdh += kv[d + 1] * dh[d];
        fdh += fv[d + 1] * dh[d];
        for (int j = 0; j < 3; ++j) {
            kdl[j + 1] += kv[d + 1] * dl[d][j];
            fdl[j + 1] += fv[d + 1] * dl[d][j];
        }
    }
    const f64 kdlk = kdl[1] * k1 + kdl[2] * k2 + kdl[3] * k3;
    const f64 kdlf = kdl[1] * f1 + kdl[2] * f2 + kdl[3] * f3;
    const f64 fdlk = fdl[1] * k1 + fdl[2] * k2 + fdl[3] * k3;
    f64 gk[4] = {0.0, 0.0, 0.0, 0.0};
    f64 gf[4] = {0.0, 0.0, 0.0, 0.0};
    for (int mu = 0; mu < 4; ++mu) {
        f64 t3k = 0.0, t3f = 0.0;
        if (mu > 0) {
            const int d = mu - 1;
            const f64 dlk = dl[d][0] * k1 + dl[d][1] * k2 + dl[d][2] * k3;
            const f64 dlf = dl[d][0] * f1 + dl[d][1] * f2 + dl[d][2] * f3;
            t3k = 2.0 * dh[d] * lk * lk + 4.0 * h * dlk * lk;
            t3f = 2.0 * dh[d] * lk * lf + 2.0 * h * (dlk * lf + lk * dlf);
        }
        const f64 tk = 2.0 * kdh * l_lo[mu] * lk + 2.0 * h * kdl[mu] * lk
                       + 2.0 * h * l_lo[mu] * kdlk;
        gk[mu] = 0.5 * (2.0 * tk - t3k);
        const f64 t1f = 2.0 * kdh * l_lo[mu] * lf + 2.0 * h * kdl[mu] * lf
                        + 2.0 * h * l_lo[mu] * kdlf;
        const f64 t2f = 2.0 * fdh * l_lo[mu] * lk + 2.0 * h * fdl[mu] * lk
                        + 2.0 * h * l_lo[mu] * fdlk;
        gf[mu] = 0.5 * (t1f + t2f - t3f);
    }
    const f64 lgk = gk[0] + lx * gk[1] + ly * gk[2] + lz * gk[3];
    const f64 lgf = gf[0] + lx * gf[1] + ly * gf[2] + lz * gf[3];
    dk0 = -(-gk[0] - 2.0 * h * l_up[0] * lgk);
    dk1 = -(gk[1] - 2.0 * h * l_up[1] * lgk);
    dk2 = -(gk[2] - 2.0 * h * l_up[2] * lgk);
    dk3 = -(gk[3] - 2.0 * h * l_up[3] * lgk);
    df0 = -(-gf[0] - 2.0 * h * l_up[0] * lgf);
    df1 = -(gf[1] - 2.0 * h * l_up[1] * lgf);
    df2 = -(gf[2] - 2.0 * h * l_up[2] * lgf);
    df3 = -(gf[3] - 2.0 * h * l_up[3] * lgf);
}

__device__ __forceinline__ void
pol_apply_transfer_one(f64& o0, f64& o1, f64& o2, f64& o3,
                       const f64 ji, const f64 jq, const f64 ju, const f64 jv,
                       const f64 ai, const f64 aq, const f64 au, const f64 av,
                       const f64 rq, const f64 rv, const f64 ds)
{
    const f64 kn = astro_abs(ai) + astro_abs(aq) + astro_abs(au)
                   + astro_abs(av) + astro_abs(rq) + astro_abs(rv);
    const f64 raw_s = astro_ceil(kn * astro_abs(ds) * 4.0);
    uint32_t n_sub = 1U;
    if (raw_s >= 64.0) {
        n_sub = 64U;
    } else if (raw_s > 1.0) {
        while (static_cast<f64>(n_sub) < raw_s && n_sub < 64U) {
            ++n_sub;
        }
    }
    const f64 h = ds / static_cast<f64>(n_sub);
    const f64 hh = 0.5 * h;
    const f64 h6 = h / 6.0;
    for (uint32_t st = 0U; st < n_sub; ++st) {
        f64 a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
        pol_apply_k(o0, o1, o2, o3, ai, aq, au, av, rq, 0.0, rv,
                    a0, a1, a2, a3);
        const f64 k10 = ji - a0, k11 = jq - a1, k12 = ju - a2, k13 = jv - a3;
        pol_apply_k(o0 + hh * k10, o1 + hh * k11, o2 + hh * k12, o3 + hh * k13,
                    ai, aq, au, av, rq, 0.0, rv, a0, a1, a2, a3);
        const f64 k20 = ji - a0, k21 = jq - a1, k22 = ju - a2, k23 = jv - a3;
        pol_apply_k(o0 + hh * k20, o1 + hh * k21, o2 + hh * k22, o3 + hh * k23,
                    ai, aq, au, av, rq, 0.0, rv, a0, a1, a2, a3);
        const f64 k30 = ji - a0, k31 = jq - a1, k32 = ju - a2, k33 = jv - a3;
        pol_apply_k(o0 + h * k30, o1 + h * k31, o2 + h * k32, o3 + h * k33,
                    ai, aq, au, av, rq, 0.0, rv, a0, a1, a2, a3);
        const f64 k40 = ji - a0, k41 = jq - a1, k42 = ju - a2, k43 = jv - a3;
        o0 += h6 * (k10 + 2.0 * k20 + 2.0 * k30 + k40);
        o1 += h6 * (k11 + 2.0 * k21 + 2.0 * k31 + k41);
        o2 += h6 * (k12 + 2.0 * k22 + 2.0 * k32 + k42);
        o3 += h6 * (k13 + 2.0 * k23 + 2.0 * k33 + k43);
    }
    if (o0 <= 0.0) {
        o0 = 0.0; o1 = 0.0; o2 = 0.0; o3 = 0.0;
        return;
    }
    const f64 p = astro_sqrt(o1 * o1 + o2 * o2 + o3 * o3);
    if (p > o0) {
        const f64 sc = o0 / p;
        o1 *= sc; o2 *= sc; o3 *= sc;
    }
}

}  // namespace atome_astro

/*@
  context_everywhere width > 0 && height > 0 && blockDim.x == 256;
  requires \pointer(cam_f64, 16, read)
        && \pointer(out_i, width * height, write)
        && \pointer(out_q, width * height, write)
        && \pointer(out_u, width * height, write)
        && \pointer(out_v, width * height, write);
  ensures each thread idx < width * height traces disjoint Stokes pixel idx;
@*/
extern "C" __global__ __launch_bounds__(256, 1) void grrt_kerr_pol_trace(
    const atome_astro::f64* __restrict__ cam_f64,
    const atome_astro::uint32_t width,
    const atome_astro::uint32_t height,
    const atome_astro::uint32_t max_steps,
    const atome_astro::f64      spin,
    const atome_astro::f64      freq_ghz,
    atome_astro::f64* __restrict__ out_i,
    atome_astro::f64* __restrict__ out_q,
    atome_astro::f64* __restrict__ out_u,
    atome_astro::f64* __restrict__ out_v)
{
    const atome_astro::uint32_t idx = blockIdx.x * 256U + threadIdx.x;
    const atome_astro::uint32_t n_px = width * height;
    if (idx >= n_px) {
        return;
    }
    const atome_astro::f64 ex = atome_astro::ro_load(cam_f64 + 0);
    const atome_astro::f64 ey = atome_astro::ro_load(cam_f64 + 1);
    const atome_astro::f64 ez = atome_astro::ro_load(cam_f64 + 2);
    const atome_astro::f64 fx = atome_astro::ro_load(cam_f64 + 3);
    const atome_astro::f64 fy = atome_astro::ro_load(cam_f64 + 4);
    const atome_astro::f64 fz = atome_astro::ro_load(cam_f64 + 5);
    const atome_astro::f64 rx = atome_astro::ro_load(cam_f64 + 6);
    const atome_astro::f64 ry = atome_astro::ro_load(cam_f64 + 7);
    const atome_astro::f64 rz = atome_astro::ro_load(cam_f64 + 8);
    const atome_astro::f64 ux = atome_astro::ro_load(cam_f64 + 9);
    const atome_astro::f64 uy = atome_astro::ro_load(cam_f64 + 10);
    const atome_astro::f64 uz = atome_astro::ro_load(cam_f64 + 11);
    const atome_astro::f64 hw = atome_astro::ro_load(cam_f64 + 12);
    const atome_astro::f64 hh = atome_astro::ro_load(cam_f64 + 13);
    const atome_astro::f64 r_isco = atome_astro::ro_load(cam_f64 + 14);
    const atome_astro::f64 r_plus = atome_astro::ro_load(cam_f64 + 15);

    const atome_astro::uint32_t p_x = idx % width;
    const atome_astro::uint32_t p_y = idx / width;
    const atome_astro::f64 ndc_x =
        (2.0 * (static_cast<atome_astro::f64>(p_x) + 0.5) / width) - 1.0;
    const atome_astro::f64 ndc_y =
        1.0 - (2.0 * (static_cast<atome_astro::f64>(p_y) + 0.5) / height);
    atome_astro::f64 dx = fx + rx * (ndc_x * hw) + ux * (ndc_y * hh);
    atome_astro::f64 dy = fy + ry * (ndc_x * hw) + uy * (ndc_y * hh);
    atome_astro::f64 dz = fz + rz * (ndc_x * hw) + uz * (ndc_y * hh);
    const atome_astro::f64 dln =
        atome_astro::astro_sqrt(dx * dx + dy * dy + dz * dz);
    if (dln <= 1.0e-12) {
        out_i[idx] = 0.0; out_q[idx] = 0.0; out_u[idx] = 0.0; out_v[idx] = 0.0;
        return;
    }
    dx /= dln; dy /= dln; dz /= dln;

    const atome_astro::f64 a = spin;
    const atome_astro::f64 a2 = a * a;
    atome_astro::f64 px = ex, py = ey, pz = ez;
    const atome_astro::f64 r2s = px * px + py * py + pz * pz - a2;
    const atome_astro::f64 d0 =
        atome_astro::astro_sqrt(r2s * r2s + 4.0 * a2 * py * py);
    const atome_astro::f64 r20 = 0.5 * (r2s + ((d0 > 1.0e-12) ? d0 : 1.0e-12));
    const atome_astro::f64 r0 =
        atome_astro::astro_sqrt((r20 > 1.0e-12) ? r20 : 1.0e-12);
    const atome_astro::f64 inv0 = 1.0 / (r0 * r0 + a2);
    const atome_astro::f64 lx0 = (r0 * px + a * pz) * inv0;
    const atome_astro::f64 ly0 = py / r0;
    const atome_astro::f64 lz0 = (r0 * pz - a * px) * inv0;
    const atome_astro::f64 h0 =
        r0 * r0 * r0 / (r0 * r0 * r0 * r0 + a2 * py * py);
    const atome_astro::f64 lk0 = lx0 * (-dx) + ly0 * (-dy) + lz0 * (-dz);
    const atome_astro::f64 ca = -1.0 + 2.0 * h0;
    const atome_astro::f64 cb = -4.0 * h0 * lk0;
    const atome_astro::f64 cc = (dx * dx + dy * dy + dz * dz)
                                + 2.0 * h0 * lk0 * lk0;
    const atome_astro::f64 da = cb * cb - 4.0 * ca * cc;
    const atome_astro::f64 kt0 =
        (-cb - atome_astro::astro_sqrt((da > 0.0) ? da : 0.0)) / (2.0 * ca);
    const atome_astro::f64 ldk = -kt0 + lk0;
    const atome_astro::f64 pt0 = -kt0 - 2.0 * h0 * ldk;
    const atome_astro::f64 ie = 1.0 / (-pt0);
    const atome_astro::f64 pc1 = (-dx + 2.0 * h0 * ldk * lx0) * ie;
    const atome_astro::f64 pc2 = (-dy + 2.0 * h0 * ldk * ly0) * ie;
    const atome_astro::f64 pc3 = (-dz + 2.0 * h0 * ldk * lz0) * ie;
    const atome_astro::f64 lp0 = -1.0 + lx0 * pc1 + ly0 * pc2 + lz0 * pc3;
    atome_astro::f64 k0 = 1.0 - 2.0 * h0 * lp0;
    atome_astro::f64 k1 = pc1 - 2.0 * h0 * lx0 * lp0;
    atome_astro::f64 k2 = pc2 - 2.0 * h0 * ly0 * lp0;
    atome_astro::f64 k3 = pc3 - 2.0 * h0 * lz0 * lp0;
    atome_astro::f64 f0 = 0.0, f1 = rx, f2 = ry, f3 = rz;
    atome_astro::f64 si = 0.0, sq = 0.0, su = 0.0, sv = 0.0;

    const atome_astro::f64 c_cgs = 2.99792458e10;
    const atome_astro::f64 e_cgs = 4.803204712570263e-10;
    const atome_astro::f64 m_cgs = 9.109383701528208e-28;
    const atome_astro::f64 kb = 1.380649e-16;
    const atome_astro::f64 hpl = 6.62607015e-27;
    const atome_astro::f64 pi = 3.14159265358979323846;
    const atome_astro::f64 freq_hz = freq_ghz * 1.0e9;

    for (atome_astro::uint32_t st = 0U; st < max_steps; ++st) {
        const atome_astro::f64 rs = px * px + py * py + pz * pz - a2;
        const atome_astro::f64 dc =
            atome_astro::astro_sqrt(rs * rs + 4.0 * a2 * py * py);
        const atome_astro::f64 r2v =
            0.5 * (rs + ((dc > 1.0e-12) ? dc : 1.0e-12));
        const atome_astro::f64 r_cur =
            atome_astro::astro_sqrt((r2v > 1.0e-12) ? r2v : 1.0e-12);
        if (r_cur <= r_plus * 1.04 || r_cur >= 60.0) {
            break;
        }
        const atome_astro::f64 ds =
            atome_astro::pol_clamp(0.035 * (r_cur - r_plus), 0.008, 0.75);
        const atome_astro::f64 rho =
            atome_astro::astro_sqrt(px * px + pz * pz);
        if (rho > r_isco && rho < 18.0 && atome_astro::astro_abs(py) < 1.2) {
            const atome_astro::f64 yp =
                atome_astro::astro_exp(-0.5 * (py / 0.35) * (py / 0.35));
            const atome_astro::f64 rr_s =
                atome_astro::astro_sqrt(r_isco / rho);
            const atome_astro::f64 n_e = 1.0e5 * rr_s * yp;
            const atome_astro::f64 t_e = 4.0e10 * rr_s;
            const atome_astro::f64 bm = 20.0 * (r_isco / rho);
            const atome_astro::f64 ri = (rho > 1.0e-12) ? (1.0 / rho) : 1.0e12;
            const atome_astro::f64 sp = px * ri, cp = pz * ri;
            const atome_astro::f64 bx = cp - 0.35 * sp;
            const atome_astro::f64 bz = -sp - 0.35 * cp;
            const atome_astro::f64 kl0 =
                atome_astro::astro_sqrt(k1 * k1 + k2 * k2 + k3 * k3);
            const atome_astro::f64 bl0 =
                atome_astro::astro_sqrt(bx * bx + bz * bz);
            const atome_astro::f64 kl = (kl0 > 1.0e-12) ? kl0 : 1.0e-12;
            const atome_astro::f64 bl = (bl0 > 1.0e-12) ? bl0 : 1.0e-12;
            const atome_astro::f64 ctb = atome_astro::pol_clamp(
                (bx * k1 + bz * k3) / (bl * kl), -1.0, 1.0);
            const atome_astro::f64 s2 = 1.0 - ctb * ctb;
            const atome_astro::f64 stb =
                atome_astro::astro_sqrt((s2 > 0.0) ? s2 : 0.0);
            const atome_astro::f64 sa = (stb > 1.0e-8) ? stb : 1.0e-8;
            const atome_astro::f64 th_e =
                (t_e * (kb / (m_cgs * c_cgs * c_cgs)) > 1.0e-4)
                    ? (t_e * (kb / (m_cgs * c_cgs * c_cgs))) : 1.0e-4;
            const atome_astro::f64 nu_c =
                e_cgs * bm * sa / (2.0 * pi * m_cgs * c_cgs);
            const atome_astro::f64 nu_s = 1.5 * th_e * th_e * nu_c;
            const atome_astro::f64 xv =
                freq_hz / ((nu_s > 1.0e-30) ? nu_s : 1.0e-30);
            const atome_astro::f64 x13 = atome_astro::pol_cbrt(xv);
            const atome_astro::f64 x23 = x13 * x13;
            const atome_astro::f64 pref =
                (n_e * e_cgs * e_cgs * freq_hz)
                / (2.0 * 1.4142135623730951 * c_cgs * 2.0 * th_e * th_e);
            const atome_astro::f64 fit =
                1.0 / atome_astro::astro_sqrt(xv) + 0.405 * (1.0 / x13);
            const atome_astro::f64 ji =
                ((fit > 0.0) ? pref * fit * x23 * atome_astro::astro_exp(-x13)
                             : 0.0);
            const atome_astro::f64 pl =
                atome_astro::pol_clamp(0.72 * (x23 / (x23 + 0.65)), 0.0, 0.72);
            const atome_astro::f64 pc =
                atome_astro::pol_clamp(0.04 * ctb / (1.0 + x13), -0.2, 0.2);
            const atome_astro::f64 jq = ji * pl * sa;
            const atome_astro::f64 jv = ji * pc;
            const atome_astro::f64 hk = (hpl * freq_hz) / (kb * t_e);
            const atome_astro::f64 bnu =
                (hk < 1.0e-6)
                    ? (2.0 * freq_hz * freq_hz * m_cgs * th_e)
                    : ((2.0 * hpl * freq_hz * freq_hz * freq_hz)
                       / (c_cgs * c_cgs
                          * ((atome_astro::astro_expm1(hk) > 1.0e-30)
                                 ? atome_astro::astro_expm1(hk)
                                 : 1.0e-30)));
            const atome_astro::f64 ib = (bnu > 0.0) ? (1.0 / bnu) : 0.0;
            const atome_astro::f64 rsv =
                atome_astro::pol_log1p(0.5 * th_e) / (1.0 + 2.0 * th_e * th_e);
            const atome_astro::f64 e3 = e_cgs * e_cgs * e_cgs;
            const atome_astro::f64 rv =
                (n_e * e3 * bm * ctb)
                / (pi * m_cgs * m_cgs * c_cgs * c_cgs * freq_hz * freq_hz)
                * ((rsv > 1.0e-6) ? rsv : 1.0e-6);
            const atome_astro::f64 rq =
                (n_e * e3 * e_cgs * bm * bm * sa * sa)
                / (4.0 * pi * pi * m_cgs * m_cgs * m_cgs
                   * c_cgs * c_cgs * c_cgs * freq_hz * freq_hz * freq_hz)
                * (th_e / (1.0 + th_e));
            const atome_astro::f64 csr = f1 * bx + f3 * bz;
            const atome_astro::f64 snr = f1 * bz - f3 * bx;
            const atome_astro::f64 rn2 = csr * csr + snr * snr;
            const atome_astro::f64 sr = (rn2 > 1.0e-30)
                                            ? (2.0 * snr * csr / rn2) : 0.0;
            const atome_astro::f64 cr =
                (rn2 > 1.0e-30) ? ((csr * csr - snr * snr) / rn2) : 1.0;
            atome_astro::pol_apply_transfer_one(
                si, sq, su, sv,
                ji * 1.0e16, jq * cr * 1.0e16, jq * sr * 1.0e16, jv * 1.0e16,
                ji * ib * 1.0e14, jq * ib * cr * 1.0e14,
                jq * ib * sr * 1.0e14, jv * ib * 1.0e14,
                rq * 1.0e14, rv * 1.0e14, ds);
        }
        const atome_astro::f64 hds = -0.5 * ds;
        const atome_astro::f64 nds = -ds;
        atome_astro::f64 sk0 = 0.0, sk1 = 0.0, sk2 = 0.0, sk3 = 0.0;
        atome_astro::f64 sf0 = 0.0, sf1 = 0.0, sf2 = 0.0, sf3 = 0.0;
        atome_astro::f64 ap1 = 0.0, ap2 = 0.0, ap3 = 0.0;
        atome_astro::f64 ak0 = 0.0, ak1 = 0.0, ak2 = 0.0, ak3 = 0.0;
        atome_astro::f64 af0 = 0.0, af1 = 0.0, af2 = 0.0, af3 = 0.0;
        atome_astro::f64 dx1 = 0.0, dx2 = 0.0, dx3 = 0.0;
        atome_astro::f64 r_tmp = 0.0;
#ifdef __CUDACC__
#pragma unroll 1
#endif
        for (atome_astro::uint32_t rk = 0U; rk < 4U; ++rk) {
            const atome_astro::f64 fac = (rk == 0U) ? 0.0
                                       : ((rk < 3U) ? hds : nds);
            const atome_astro::f64 ck0 = k0 + fac * sk0;
            const atome_astro::f64 ck1 = k1 + fac * sk1;
            const atome_astro::f64 ck2 = k2 + fac * sk2;
            const atome_astro::f64 ck3 = k3 + fac * sk3;
            const atome_astro::f64 cf0 = f0 + fac * sf0;
            const atome_astro::f64 cf1 = f1 + fac * sf1;
            const atome_astro::f64 cf2 = f2 + fac * sf2;
            const atome_astro::f64 cf3 = f3 + fac * sf3;
            const atome_astro::f64 cp1 = px + fac * dx1;
            const atome_astro::f64 cp2 = py + fac * dx2;
            const atome_astro::f64 cp3 = pz + fac * dx3;
            dx1 = ck1; dx2 = ck2; dx3 = ck3;
            atome_astro::pol_ks_rhs(
                cp1, cp2, cp3, ck0, ck1, ck2, ck3, cf0, cf1, cf2, cf3,
                a, sk0, sk1, sk2, sk3, sf0, sf1, sf2, sf3, r_tmp);
            const atome_astro::f64 w = (rk == 0U || rk == 3U) ? 1.0 : 2.0;
            ap1 += w * dx1; ap2 += w * dx2; ap3 += w * dx3;
            ak0 += w * sk0; ak1 += w * sk1; ak2 += w * sk2; ak3 += w * sk3;
            af0 += w * sf0; af1 += w * sf1; af2 += w * sf2; af3 += w * sf3;
        }
        const atome_astro::f64 s6 = nds / 6.0;
        px += s6 * ap1; py += s6 * ap2; pz += s6 * ap3;
        k0 += s6 * ak0; k1 += s6 * ak1; k2 += s6 * ak2; k3 += s6 * ak3;
        f0 += s6 * af0; f1 += s6 * af1; f2 += s6 * af2; f3 += s6 * af3;
    }
    out_i[idx] = si; out_q[idx] = sq; out_u[idx] = su; out_v[idx] = sv;
}
