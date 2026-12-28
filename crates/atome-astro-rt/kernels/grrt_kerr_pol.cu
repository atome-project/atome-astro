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
