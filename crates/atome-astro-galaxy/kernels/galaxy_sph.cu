// SPDX-License-Identifier: MIT
// Self-contained header-free CUDA C++20 kernels: galaxy_sph.cu.
//   - galaxy_sph_density_h: adaptive h, rho, div/curl, Balsara, P, c_s.
//   - galaxy_sph_forces: symmetric pressure + Monaghan-Balsara + du_dt.
//   - galaxy_sph_cool_sfr: implicit exponential cooling + K-S SFR.
//   - galaxy_kdk_hydro_step: opening half-kick + drift + half u_int.
//   - galaxy_kdk_hydro_close: closing half-kick + half u_int.
// Stackless DFS-preorder LBVH, O(1) particle_to_gas LUT, zero atomicAdd,
// zero #include, zero __ldg on mutable pointers; 0-ULP match with sph.rs.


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
astro_bits_to_f64(const uint64_t b)
{
#ifdef __CUDACC__
    return __longlong_as_double(static_cast<long long>(b));
#else
    return __builtin_bit_cast(f64, b);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64 astro_cbrt(const f64 x)
{
    if (!((x - x) == 0.0) || x <= 0.0) {
        return 0.0;
    }
    uint64_t bits = astro_f64_to_bits(x);
    int32_t exp_raw = static_cast<int32_t>((bits >> 52U) & 0x7FFULL);
    int32_t exp_bias = 0;
    if (exp_raw == 0) {
        const f64 scaled = x * 18014398509481984.0;
        bits = astro_f64_to_bits(scaled);
        exp_raw = static_cast<int32_t>((bits >> 52U) & 0x7FFULL);
        exp_bias = -54;
    }
    const uint64_t mant = bits & 0x000FFFFFFFFFFFFFULL;
    const int32_t e = exp_raw - 1023 + exp_bias;
    int32_t q = e / 3;
    int32_t r = e % 3;
    if (r < 0) {
        r += 3;
        --q;
    }
    const uint64_t y_exp = static_cast<uint64_t>(1023 + r);
    const f64 y = astro_bits_to_f64((y_exp << 52U) | mant);
    const f64 seed = 0.503 + y * (0.402 - 0.025 * y);
    const uint64_t g_exp = static_cast<uint64_t>(1023 + q);
    f64 g = astro_bits_to_f64(g_exp << 52U) * seed;
    for (uint32_t k = 0U; k < 6U; ++k) {
        g = (2.0 * g + x / (g * g)) / 3.0;
    }
    return g;
}

[[nodiscard]] __device__ __forceinline__ f64 astro_exp(const f64 x)
{
#ifdef __CUDACC__
    return exp(x);
#else
    return __builtin_exp(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64 astro_abs(const f64 x)
{
    return (x < 0.0) ? -x : x;
}

[[nodiscard]] __device__ __forceinline__ f64
astro_clamp(const f64 x, const f64 lo, const f64 hi)
{
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

}  // namespace atome_astro
#endif


// - constants and wendland c2 section                                     - //

#ifndef ATOME_ASTRO_CUDA_CONSTANTS_DEFINED
#define ATOME_ASTRO_CUDA_CONSTANTS_DEFINED
namespace atome_astro {

inline constexpr uint32_t kEmptyNode = 0xFFFFFFFFU;
inline constexpr uint8_t  kKindGas   = 3U;
#ifndef ATOME_ASTRO_KPI_DEFINED
#define ATOME_ASTRO_KPI_DEFINED
inline constexpr f64      kPi = 3.1415926535897932384626433832795;
#endif
inline constexpr f64      kFourPi3 = 4.0 * kPi / 3.0;

}  // namespace atome_astro
#endif

namespace atome_astro {

[[nodiscard]] __device__ __forceinline__ f64
sph_wendland_c2(const f64 q, const f64 h)
{
    if (q >= 2.0 || q < 0.0 || h <= 0.0) {
        return 0.0;
    }
    const f64 h3 = h * h * h;
    const f64 sigma = 21.0 / (16.0 * kPi * h3);
    const f64 term = 1.0 - 0.5 * q;
    const f64 t2 = term * term;
    const f64 t4 = t2 * t2;
    return sigma * t4 * (2.0 * q + 1.0);
}

[[nodiscard]] __device__ __forceinline__ f64
sph_wendland_c2_grad(const f64 q, const f64 h)
{
    if (q >= 2.0 || q <= 0.0 || h <= 0.0) {
        return 0.0;
    }
    const f64 h3 = h * h * h;
    const f64 h4 = h3 * h;
    const f64 sigma = 21.0 / (16.0 * kPi * h4);
    const f64 term = 1.0 - 0.5 * q;
    const f64 t2 = term * term;
    const f64 t3 = t2 * term;
    return -5.0 * sigma * t3 * q;
}

[[nodiscard]] __device__ __forceinline__ f64
sph_aabb_dist2(const f64 px, const f64 py, const f64 pz,
               const f64 minx, const f64 miny, const f64 minz,
               const f64 maxx, const f64 maxy, const f64 maxz)
{
    const f64 cx = astro_clamp(px, minx, maxx) - px;
    const f64 cy = astro_clamp(py, miny, maxy) - py;
    const f64 cz = astro_clamp(pz, minz, maxz) - pz;
    return cx * cx + cy * cy + cz * cz;
}

__device__ __forceinline__ void
sph_eval_eos_ideal(const f64 gamma, const f64 rho, const f64 u_int,
                   f64& p_out, f64& cs_out)
{
    const f64 r   = (rho > 0.0) ? rho : 0.0;
    const f64 u   = (u_int > 0.0) ? u_int : 0.0;
    const f64 gm1 = gamma - 1.0;
    p_out         = gm1 * r * u;
    const f64 c2  = gamma * gm1 * u;
    cs_out        = astro_sqrt((c2 > 0.0) ? c2 : 0.0);
}

__device__ __forceinline__ void
sph_eval_polytrope(const f64 k_poly, const f64 gamma_poly, const f64 rho,
                   f64& p_out, f64& cs_out)
{
    const f64 r = (rho > 0.0) ? rho : 0.0;
    if (r <= 0.0) {
        p_out  = 0.0;
        cs_out = 0.0;
        return;
    }
#ifdef __CUDACC__
    const f64 rp = exp(gamma_poly * log(r));
#else
    const f64 rp = __builtin_exp(gamma_poly * __builtin_log(r));
#endif
    const f64 p = k_poly * rp;
    p_out       = (p > 0.0) ? p : 0.0;
    const f64 c2 = gamma_poly * p_out / r;
    cs_out       = astro_sqrt((c2 > 0.0) ? c2 : 0.0);
}

__device__ __forceinline__ void
sph_eval_tillotson(const f64 rho0, const f64 a_bulk, const f64 b_bulk,
                   const f64 a_lin, const f64 b_lin, const f64 e0,
                   const f64 gamma, const f64 rho, const f64 u_int,
                   f64& p_out, f64& cs_out)
{
    const f64 r      = (rho > 0.0) ? rho : 0.0;
    const f64 u      = (u_int > 0.0) ? u_int : 0.0;
    const f64 r0     = (rho0 > 1.0e-30) ? rho0 : 1.0e-30;
    const f64 eta    = r / r0;
    const f64 mu     = eta - 1.0;
    const f64 es0    = e0 * eta * eta;
    const f64 e_scl  = (es0 > 1.0e-30) ? es0 : 1.0e-30;
    const f64 g_eff  = a_lin + b_lin / (u / e_scl + 1.0);
    const f64 p_raw  = g_eff * r * u + a_bulk * mu + b_bulk * mu * mu;
    p_out            = (p_raw > 0.0) ? p_raw : 0.0;
    const f64 c2_raw = a_bulk / r0 + (gamma - 1.0) * u;
    cs_out           = astro_sqrt((c2_raw > 0.0) ? c2_raw : 0.0);
}

}  // namespace atome_astro


// - kernel 1: density and smoothing length                                - //

/*@
  context_everywhere n_gas > 0 && n > 0 && blockDim.x == 256;
  requires \pointer(gas_idx, n_gas, read)
        && \pointer(x, n, read) && \pointer(y, n, read) && \pointer(z, n, read)
        && \pointer(vx, n, read) && \pointer(vy, n, read)
        && \pointer(vz, n, read) && \pointer(mass, n, read)
        && \pointer(kind, n, read)
        && \pointer(rho_out, n_gas, write) && \pointer(h_io, n_gas, read_write)
        && \pointer(u_int, n_gas, read)
        && \pointer(div_v_out, n_gas, write)
        && \pointer(curl_v_out, n_gas, write)
        && \pointer(balsara_out, n_gas, write)
        && \pointer(pressure_out, n_gas, write)
        && \pointer(cs_out, n_gas, write)
        && \pointer(node_left, 2*n-1, read)
        && \pointer(node_skip, 2*n-1, read)
        && \pointer(node_aabb_min_x, 2*n-1, read)
        && \pointer(node_aabb_min_y, 2*n-1, read)
        && \pointer(node_aabb_min_z, 2*n-1, read)
        && \pointer(node_aabb_max_x, 2*n-1, read)
        && \pointer(node_aabb_max_y, 2*n-1, read)
        && \pointer(node_aabb_max_z, 2*n-1, read)
        && \pointer(node_leaf_start, 2*n-1, read)
        && \pointer(node_leaf_count, 2*n-1, read)
        && \pointer(node_has_gas, 2*n-1, read)
        && \pointer(gas_order, n_gas, read)
        && \pointer(sorted_indices, n, read);
  ensures each thread tid < n_gas writes disjoint gas slot gas_order[tid];
@*/
extern "C" __global__ __launch_bounds__(256, 1) void galaxy_sph_density_h(
    const atome_astro::uint32_t* __restrict__ gas_idx,
    const atome_astro::uint32_t* __restrict__ gas_order,
    const atome_astro::f64* __restrict__ x,
    const atome_astro::f64* __restrict__ y,
    const atome_astro::f64* __restrict__ z,
    const atome_astro::f64* __restrict__ vx,
    const atome_astro::f64* __restrict__ vy,
    const atome_astro::f64* __restrict__ vz,
    const atome_astro::f64* __restrict__ mass,
    const atome_astro::uint8_t* __restrict__ kind,
    atome_astro::f64* __restrict__ rho_out,
    atome_astro::f64* __restrict__ h_io,
    const atome_astro::f64* __restrict__ u_int,
    atome_astro::f64* __restrict__ div_v_out,
    atome_astro::f64* __restrict__ curl_v_out,
    atome_astro::f64* __restrict__ balsara_out,
    atome_astro::f64* __restrict__ pressure_out,
    atome_astro::f64* __restrict__ cs_out,
    const atome_astro::uint32_t* __restrict__ node_left,
    const atome_astro::uint32_t* __restrict__ node_skip,
    const atome_astro::uint32_t* __restrict__ node_has_gas,
    const atome_astro::f64* __restrict__ node_aabb_min_x,
    const atome_astro::f64* __restrict__ node_aabb_min_y,
    const atome_astro::f64* __restrict__ node_aabb_min_z,
    const atome_astro::f64* __restrict__ node_aabb_max_x,
    const atome_astro::f64* __restrict__ node_aabb_max_y,
    const atome_astro::f64* __restrict__ node_aabb_max_z,
    const atome_astro::uint32_t* __restrict__ node_leaf_start,
    const atome_astro::uint32_t* __restrict__ node_leaf_count,
    const atome_astro::uint32_t* __restrict__ sorted_indices,
    const atome_astro::f64      gamma,
    const atome_astro::f64      target_ngb,
    const atome_astro::f64      h_min,
    const atome_astro::f64      h_default,
    const atome_astro::f64      h_max,
    const atome_astro::uint32_t n_gas,
    const atome_astro::uint32_t n)
{
    const atome_astro::uint32_t tid = blockIdx.x * 256U + threadIdx.x;
    if (tid >= n_gas) {
        return;
    }
    const atome_astro::uint32_t gi = atome_astro::ro_load(gas_order + tid);
    if (gi >= n_gas) {
        return;
    }
    const atome_astro::uint32_t i = atome_astro::ro_load(gas_idx + gi);
    if (i >= n) {
        return;
    }
    const atome_astro::f64 xi  = atome_astro::ro_load(x + i);
    const atome_astro::f64 yi  = atome_astro::ro_load(y + i);
    const atome_astro::f64 zi  = atome_astro::ro_load(z + i);
    const atome_astro::f64 vxi = atome_astro::ro_load(vx + i);
    const atome_astro::f64 vyi = atome_astro::ro_load(vy + i);
    const atome_astro::f64 vzi = atome_astro::ro_load(vz + i);
    const atome_astro::f64 mi  = atome_astro::ro_load(mass + i);
    const atome_astro::f64 raw_u = atome_astro::ro_load(u_int + gi);
    const atome_astro::f64 u_i = (raw_u > 0.0) ? raw_u : 0.0;
    const atome_astro::f64 prev_h = h_io[gi];
    atome_astro::f64 h = (prev_h > h_min) ? prev_h : h_default;

    const atome_astro::uint32_t n_nodes = 2U * n - 1U;
    atome_astro::f64 rho = 0.0;
    atome_astro::f64 div_sum = 0.0;
    atome_astro::f64 cx = 0.0;
    atome_astro::f64 cy = 0.0;
    atome_astro::f64 cz = 0.0;

    bool final_pass = false;
    for (atome_astro::uint32_t iter = 0U; iter < 17U; ++iter) {
        const atome_astro::f64 search_r = 2.0 * h;
        const atome_astro::f64 search_r2 = search_r * search_r;
        rho = mi * atome_astro::sph_wendland_c2(0.0, h);
        div_sum = 0.0;
        cx = 0.0;
        cy = 0.0;
        cz = 0.0;

        atome_astro::uint32_t cur = 0U;
        while (cur != atome_astro::kEmptyNode && cur < n_nodes) {
            const atome_astro::uint32_t lc =
                atome_astro::ro_load(node_leaf_count + cur);
            const atome_astro::uint32_t skip =
                atome_astro::ro_load(node_skip + cur);
            if (atome_astro::ro_load(node_has_gas + cur) == 0U) {
                cur = skip;
                continue;
            }
            const atome_astro::f64 d2 = atome_astro::sph_aabb_dist2(
                xi, yi, zi,
                atome_astro::ro_load(node_aabb_min_x + cur),
                atome_astro::ro_load(node_aabb_min_y + cur),
                atome_astro::ro_load(node_aabb_min_z + cur),
                atome_astro::ro_load(node_aabb_max_x + cur),
                atome_astro::ro_load(node_aabb_max_y + cur),
                atome_astro::ro_load(node_aabb_max_z + cur));
            if (d2 > search_r2) {
                cur = skip;
                continue;
            }
            if (lc > 0U) {
                const atome_astro::uint32_t start =
                    atome_astro::ro_load(node_leaf_start + cur);
                for (atome_astro::uint32_t k = 0U; k < lc; ++k) {
                    const atome_astro::uint32_t j =
                        atome_astro::ro_load(sorted_indices + start + k);
                    if (j == i
                        || atome_astro::ro_load(kind + j)
                           != atome_astro::kKindGas) {
                        continue;
                    }
                    const atome_astro::f64 rx =
                        xi - atome_astro::ro_load(x + j);
                    const atome_astro::f64 ry =
                        yi - atome_astro::ro_load(y + j);
                    const atome_astro::f64 rz =
                        zi - atome_astro::ro_load(z + j);
                    const atome_astro::f64 r2 = rx * rx + ry * ry + rz * rz;
                    if (r2 >= search_r2 || r2 <= 0.0) {
                        continue;
                    }
                    const atome_astro::f64 r = atome_astro::astro_sqrt(r2);
                    const atome_astro::f64 q = r / h;
                    const atome_astro::f64 mj = atome_astro::ro_load(mass + j);
                    const atome_astro::f64 w =
                        atome_astro::sph_wendland_c2(q, h);
                    const atome_astro::f64 dw_dr =
                        atome_astro::sph_wendland_c2_grad(q, h);
                    rho = rho + mj * w;
                    const atome_astro::f64 vxr =
                        vxi - atome_astro::ro_load(vx + j);
                    const atome_astro::f64 vyr =
                        vyi - atome_astro::ro_load(vy + j);
                    const atome_astro::f64 vzr =
                        vzi - atome_astro::ro_load(vz + j);
                    const atome_astro::f64 dw_ir = dw_dr * (1.0 / r);
                    const atome_astro::f64 vdotr =
                        vxr * rx + vyr * ry + vzr * rz;
                    div_sum = div_sum - mj * vdotr * dw_ir;
                    cx = cx - mj * (vyr * rz - vzr * ry) * dw_ir;
                    cy = cy - mj * (vzr * rx - vxr * rz) * dw_ir;
                    cz = cz - mj * (vxr * ry - vyr * rx) * dw_ir;
                }
                cur = skip;
            } else {
                cur = atome_astro::ro_load(node_left + cur);
            }
        }

        if (final_pass || iter == 15U || mi <= 0.0) {
            break;
        }
        const atome_astro::f64 two_h = 2.0 * h;
        const atome_astro::f64 vol =
            atome_astro::kFourPi3 * two_h * two_h * two_h;
        const atome_astro::f64 n_eff = (vol * rho) / mi;
        if (n_eff <= 0.0) {
            const atome_astro::f64 hn = h * 1.5;
            h = (hn > h_max) ? h_max : hn;
            continue;
        }
        if (atome_astro::astro_abs(n_eff - target_ngb) < 0.25) {
            break;
        }
        const atome_astro::f64 ratio = atome_astro::astro_clamp(
            atome_astro::astro_cbrt(target_ngb / n_eff), 0.5, 2.0);
        const atome_astro::f64 h_next =
            atome_astro::astro_clamp(h * ratio, h_min, h_max);
        if (atome_astro::astro_abs(h_next - h) <= 1.0e-6 * h) {
            h = h_next;
            final_pass = true;
            continue;
        }
        h = h_next;
    }

    const atome_astro::f64 gamma_m1 = gamma - 1.0;
    const atome_astro::f64 inv_rho = (rho > 0.0) ? (1.0 / rho) : 0.0;
    const atome_astro::f64 div_v = div_sum * inv_rho;
    const atome_astro::f64 curl_mag =
        atome_astro::astro_sqrt(cx * cx + cy * cy + cz * cz) * inv_rho;
    const atome_astro::f64 cs =
        atome_astro::astro_sqrt(gamma * gamma_m1 * u_i);
    const atome_astro::f64 abs_div = atome_astro::astro_abs(div_v);
    const atome_astro::f64 eps = (h > 0.0) ? (1.0e-4 * cs / h) : 1.0e-12;
    const atome_astro::f64 denom = abs_div + curl_mag + eps;
    const bool denom_fin = (denom - denom) == 0.0;
    const atome_astro::f64 f_i =
        (denom > 0.0 && denom_fin)
            ? atome_astro::astro_clamp(abs_div / denom, 0.0, 1.0)
            : ((denom > 0.0) ? 0.0 : 1.0);

    rho_out[gi]      = rho;
    h_io[gi]         = h;
    div_v_out[gi]    = div_v;
    curl_v_out[gi]   = curl_mag;
    balsara_out[gi]  = f_i;
    pressure_out[gi] = gamma_m1 * rho * u_i;
    cs_out[gi]       = cs;
}


// - kernel 2: symmetric pressure and monaghan-balsara forces              - //

/*@
  context_everywhere n_gas > 0 && n > 0 && blockDim.x == 256;
  requires \pointer(gas_idx, n_gas, read)
        && \pointer(particle_to_gas, n, read)
        && \pointer(x, n, read) && \pointer(y, n, read) && \pointer(z, n, read)
        && \pointer(vx, n, read) && \pointer(vy, n, read)
        && \pointer(vz, n, read) && \pointer(mass, n, read)
        && \pointer(rho, n_gas, read) && \pointer(h_smooth, n_gas, read)
        && \pointer(pressure, n_gas, read) && \pointer(cs, n_gas, read)
        && \pointer(balsara_f, n_gas, read)
        && \pointer(ax_hydro, n_gas, write)
        && \pointer(ay_hydro, n_gas, write)
        && \pointer(az_hydro, n_gas, write)
        && \pointer(du_dt, n_gas, write)
        && \pointer(node_left, 2*n-1, read)
        && \pointer(node_skip, 2*n-1, read)
        && \pointer(node_max_h, 2*n-1, read)
        && \pointer(node_aabb_min_x, 2*n-1, read)
        && \pointer(node_aabb_min_y, 2*n-1, read)
        && \pointer(node_aabb_min_z, 2*n-1, read)
        && \pointer(node_aabb_max_x, 2*n-1, read)
        && \pointer(node_aabb_max_y, 2*n-1, read)
        && \pointer(node_aabb_max_z, 2*n-1, read)
        && \pointer(node_leaf_start, 2*n-1, read)
        && \pointer(node_leaf_count, 2*n-1, read)
        && \pointer(node_has_gas, 2*n-1, read)
        && \pointer(gas_order, n_gas, read)
        && \pointer(sorted_indices, n, read);
  ensures each thread tid < n_gas writes disjoint gas slot gas_order[tid];
@*/
extern "C" __global__ __launch_bounds__(256, 1) void galaxy_sph_forces(
    const atome_astro::uint32_t* __restrict__ gas_idx,
    const atome_astro::uint32_t* __restrict__ gas_order,
    const atome_astro::uint32_t* __restrict__ particle_to_gas,
    const atome_astro::f64* __restrict__ x,
    const atome_astro::f64* __restrict__ y,
    const atome_astro::f64* __restrict__ z,
    const atome_astro::f64* __restrict__ vx,
    const atome_astro::f64* __restrict__ vy,
    const atome_astro::f64* __restrict__ vz,
    const atome_astro::f64* __restrict__ mass,
    const atome_astro::f64* __restrict__ rho,
    const atome_astro::f64* __restrict__ h_smooth,
    const atome_astro::f64* __restrict__ pressure,
    const atome_astro::f64* __restrict__ cs,
    const atome_astro::f64* __restrict__ balsara_f,
    atome_astro::f64* __restrict__ ax_hydro,
    atome_astro::f64* __restrict__ ay_hydro,
    atome_astro::f64* __restrict__ az_hydro,
    atome_astro::f64* __restrict__ du_dt,
    const atome_astro::uint32_t* __restrict__ node_left,
    const atome_astro::uint32_t* __restrict__ node_skip,
    const atome_astro::uint32_t* __restrict__ node_has_gas,
    const atome_astro::f64* __restrict__ node_max_h,
    const atome_astro::f64* __restrict__ node_aabb_min_x,
    const atome_astro::f64* __restrict__ node_aabb_min_y,
    const atome_astro::f64* __restrict__ node_aabb_min_z,
    const atome_astro::f64* __restrict__ node_aabb_max_x,
    const atome_astro::f64* __restrict__ node_aabb_max_y,
    const atome_astro::f64* __restrict__ node_aabb_max_z,
    const atome_astro::uint32_t* __restrict__ node_leaf_start,
    const atome_astro::uint32_t* __restrict__ node_leaf_count,
    const atome_astro::uint32_t* __restrict__ sorted_indices,
    const atome_astro::f64      alpha_visc,
    const atome_astro::f64      beta_visc,
    const atome_astro::uint32_t n_gas,
    const atome_astro::uint32_t n)
{
    const atome_astro::uint32_t tid = blockIdx.x * 256U + threadIdx.x;
    if (tid >= n_gas) {
        return;
    }
    const atome_astro::uint32_t gi = atome_astro::ro_load(gas_order + tid);
    if (gi >= n_gas) {
        return;
    }
    const atome_astro::uint32_t i = atome_astro::ro_load(gas_idx + gi);
    const atome_astro::f64 rho_i = atome_astro::ro_load(rho + gi);
    const atome_astro::f64 h_i = atome_astro::ro_load(h_smooth + gi);
    if (i >= n || rho_i <= 0.0 || h_i <= 0.0) {
        ax_hydro[gi] = 0.0;
        ay_hydro[gi] = 0.0;
        az_hydro[gi] = 0.0;
        du_dt[gi]    = 0.0;
        return;
    }
    const atome_astro::f64 xi  = atome_astro::ro_load(x + i);
    const atome_astro::f64 yi  = atome_astro::ro_load(y + i);
    const atome_astro::f64 zi  = atome_astro::ro_load(z + i);
    const atome_astro::f64 vxi = atome_astro::ro_load(vx + i);
    const atome_astro::f64 vyi = atome_astro::ro_load(vy + i);
    const atome_astro::f64 vzi = atome_astro::ro_load(vz + i);
    const atome_astro::f64 p_i = atome_astro::ro_load(pressure + gi);
    const atome_astro::f64 c_i = atome_astro::ro_load(cs + gi);
    const atome_astro::f64 f_i = atome_astro::ro_load(balsara_f + gi);
    const atome_astro::f64 p_term_i = p_i / (rho_i * rho_i);

    atome_astro::f64 axi = 0.0;
    atome_astro::f64 ayi = 0.0;
    atome_astro::f64 azi = 0.0;
    atome_astro::f64 dui = 0.0;

    const atome_astro::uint32_t n_nodes = 2U * n - 1U;
    atome_astro::uint32_t cur = 0U;
    while (cur != atome_astro::kEmptyNode && cur < n_nodes) {
        const atome_astro::uint32_t lc =
            atome_astro::ro_load(node_leaf_count + cur);
        const atome_astro::uint32_t skip =
            atome_astro::ro_load(node_skip + cur);
        if (atome_astro::ro_load(node_has_gas + cur) == 0U) {
            cur = skip;
            continue;
        }
        const atome_astro::f64 nmh =
            atome_astro::ro_load(node_max_h + cur);
        const atome_astro::f64 mh = (h_i > nmh) ? h_i : nmh;
        const atome_astro::f64 sr = 2.0 * mh;
        const atome_astro::f64 d2 = atome_astro::sph_aabb_dist2(
            xi, yi, zi,
            atome_astro::ro_load(node_aabb_min_x + cur),
            atome_astro::ro_load(node_aabb_min_y + cur),
            atome_astro::ro_load(node_aabb_min_z + cur),
            atome_astro::ro_load(node_aabb_max_x + cur),
            atome_astro::ro_load(node_aabb_max_y + cur),
            atome_astro::ro_load(node_aabb_max_z + cur));
        if (d2 > sr * sr) {
            cur = skip;
            continue;
        }
        if (lc > 0U) {
            const atome_astro::uint32_t start =
                atome_astro::ro_load(node_leaf_start + cur);
            for (atome_astro::uint32_t k = 0U; k < lc; ++k) {
                const atome_astro::uint32_t j =
                    atome_astro::ro_load(sorted_indices + start + k);
                if (j == i) {
                    continue;
                }
                const atome_astro::uint32_t jg =
                    atome_astro::ro_load(particle_to_gas + j);
                if (jg == atome_astro::kEmptyNode || jg >= n_gas) {
                    continue;
                }
                const atome_astro::f64 rho_j = atome_astro::ro_load(rho + jg);
                const atome_astro::f64 h_j =
                    atome_astro::ro_load(h_smooth + jg);
                if (rho_j <= 0.0 || h_j <= 0.0) {
                    continue;
                }
                const atome_astro::f64 dx = atome_astro::ro_load(x + j) - xi;
                const atome_astro::f64 dy = atome_astro::ro_load(y + j) - yi;
                const atome_astro::f64 dz = atome_astro::ro_load(z + j) - zi;
                const atome_astro::f64 r2 = dx * dx + dy * dy + dz * dz;
                const atome_astro::f64 rmax = 2.0 * ((h_i > h_j) ? h_i : h_j);
                if (r2 >= rmax * rmax || r2 <= 0.0) {
                    continue;
                }
                const atome_astro::f64 r = atome_astro::astro_sqrt(r2);
                const atome_astro::f64 inv_r = 1.0 / r;
                const atome_astro::f64 dw_i =
                    atome_astro::sph_wendland_c2_grad(r / h_i, h_i);
                const atome_astro::f64 dw_j =
                    atome_astro::sph_wendland_c2_grad(r / h_j, h_j);
                const atome_astro::f64 grad_w = 0.5 * (dw_i + dw_j);
                const atome_astro::f64 mj = atome_astro::ro_load(mass + j);
                const atome_astro::f64 p_j =
                    atome_astro::ro_load(pressure + jg);
                const atome_astro::f64 p_term_j = p_j / (rho_j * rho_j);

                const atome_astro::f64 vxr =
                    vxi - atome_astro::ro_load(vx + j);
                const atome_astro::f64 vyr =
                    vyi - atome_astro::ro_load(vy + j);
                const atome_astro::f64 vzr =
                    vzi - atome_astro::ro_load(vz + j);
                const atome_astro::f64 vdotr =
                    vxr * (-dx) + vyr * (-dy) + vzr * (-dz);

                atome_astro::f64 visc_ij = 0.0;
                if (vdotr < 0.0) {
                    const atome_astro::f64 c_j = atome_astro::ro_load(cs + jg);
                    const atome_astro::f64 f_j =
                        atome_astro::ro_load(balsara_f + jg);
                    const atome_astro::f64 h_bar = 0.5 * (h_i + h_j);
                    const atome_astro::f64 c_bar = 0.5 * (c_i + c_j);
                    const atome_astro::f64 rho_bar = 0.5 * (rho_i + rho_j);
                    const atome_astro::f64 mu_ij =
                        h_bar * vdotr / (r2 + 0.01 * h_bar * h_bar);
                    const atome_astro::f64 pi_ij =
                        (-alpha_visc * c_bar * mu_ij
                         + beta_visc * mu_ij * mu_ij) / rho_bar;
                    visc_ij = pi_ij * (0.5 * (f_i + f_j));
                }

                const atome_astro::f64 factor =
                    mj * (p_term_i + p_term_j + visc_ij) * grad_w * inv_r;
                axi = axi + factor * dx;
                ayi = ayi + factor * dy;
                azi = azi + factor * dz;
                dui = dui + mj * (p_term_i + 0.5 * visc_ij)
                            * vdotr * grad_w * inv_r;
            }
            cur = skip;
        } else {
            cur = atome_astro::ro_load(node_left + cur);
        }
    }

    ax_hydro[gi] = axi;
    ay_hydro[gi] = ayi;
    az_hydro[gi] = azi;
    du_dt[gi]    = dui;
}


// - kernel 3: cooling and star formation                                  - //

/*@
  context_everywhere n_gas > 0 && blockDim.x == 256;
  requires \pointer(rho, n_gas, read)
        && \pointer(u_io, n_gas, read_write)
        && \pointer(div_v, n_gas, read)
        && \pointer(sfr_out, n_gas, write);
  ensures each thread gi < n_gas writes disjoint gas slot gi with zero races;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void galaxy_sph_cool_sfr(
    const atome_astro::f64* __restrict__ rho,
    atome_astro::f64* __restrict__ u_io,
    const atome_astro::f64* __restrict__ div_v,
    atome_astro::f64* __restrict__ sfr_out,
    const atome_astro::f64      t_min,
    const atome_astro::f64      t_warm,
    const atome_astro::f64      t_cool,
    const atome_astro::f64      rho_crit,
    const atome_astro::f64      t_crit,
    const atome_astro::f64      eps_sf,
    const atome_astro::f64      dt,
    const atome_astro::uint32_t n_gas)
{
    const atome_astro::uint32_t gi = blockIdx.x * 256U + threadIdx.x;
    if (gi >= n_gas) {
        return;
    }
    const atome_astro::f64 r = atome_astro::ro_load(rho + gi);
    if (r <= 0.0) {
        sfr_out[gi] = 0.0;
        return;
    }
    const atome_astro::f64 u = u_io[gi];
    const atome_astro::f64 dv = atome_astro::ro_load(div_v + gi);
    const atome_astro::f64 ratio = r / rho_crit;
    const atome_astro::f64 t_eq =
        t_min + (t_warm - t_min) / (1.0 + ratio * ratio);
    const atome_astro::f64 decay = atome_astro::astro_exp(-dt / t_cool);
    const atome_astro::f64 raw_u = t_eq + (u - t_eq) * decay;
    const atome_astro::f64 u_new = (raw_u > t_min) ? raw_u : t_min;
    u_io[gi] = u_new;
    sfr_out[gi] = (r > rho_crit && dv < 0.0 && u_new < t_crit)
                      ? (eps_sf * r * atome_astro::astro_sqrt(r))
                      : 0.0;
}


// - kernel 4 & 5: kdk hydro open and close                                - //

/*@
  context_everywhere n > 0 && blockDim.x == 256;
  requires \pointer(x, n, read_write) && \pointer(y, n, read_write)
        && \pointer(z, n, read_write) && \pointer(vx, n, read_write)
        && \pointer(vy, n, read_write) && \pointer(vz, n, read_write)
        && \pointer(ax, n, read) && \pointer(ay, n, read)
        && \pointer(az, n, read) && \pointer(particle_to_gas, n, read)
        && \pointer(u_io, n_gas, read_write)
        && \pointer(du_dt, n_gas, read);
  ensures each thread i < n updates disjoint slot i with zero races;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void galaxy_kdk_hydro_step(
    atome_astro::f64* __restrict__ x,
    atome_astro::f64* __restrict__ y,
    atome_astro::f64* __restrict__ z,
    atome_astro::f64* __restrict__ vx,
    atome_astro::f64* __restrict__ vy,
    atome_astro::f64* __restrict__ vz,
    const atome_astro::f64* __restrict__ ax,
    const atome_astro::f64* __restrict__ ay,
    const atome_astro::f64* __restrict__ az,
    const atome_astro::uint32_t* __restrict__ particle_to_gas,
    atome_astro::f64* __restrict__ u_io,
    const atome_astro::f64* __restrict__ du_dt,
    const atome_astro::f64      dt,
    const atome_astro::uint32_t n_gas,
    const atome_astro::uint32_t n)
{
    const atome_astro::uint32_t i = blockIdx.x * 256U + threadIdx.x;
    if (i >= n) {
        return;
    }
    const atome_astro::f64 half_dt = 0.5 * dt;
    const atome_astro::f64 vxn =
        vx[i] + half_dt * atome_astro::ro_load(ax + i);
    const atome_astro::f64 vyn =
        vy[i] + half_dt * atome_astro::ro_load(ay + i);
    const atome_astro::f64 vzn =
        vz[i] + half_dt * atome_astro::ro_load(az + i);
    vx[i] = vxn;
    vy[i] = vyn;
    vz[i] = vzn;
    x[i]  = x[i] + dt * vxn;
    y[i]  = y[i] + dt * vyn;
    z[i]  = z[i] + dt * vzn;
    const atome_astro::uint32_t gi =
        atome_astro::ro_load(particle_to_gas + i);
    if (gi != atome_astro::kEmptyNode && gi < n_gas) {
        const atome_astro::f64 un =
            u_io[gi] + half_dt * atome_astro::ro_load(du_dt + gi);
        u_io[gi] = (un > 1.0e-12) ? un : 1.0e-12;
    }
}

/*@
  context_everywhere n > 0 && blockDim.x == 256;
  requires \pointer(vx, n, read_write) && \pointer(vy, n, read_write)
        && \pointer(vz, n, read_write)
        && \pointer(ax, n, read) && \pointer(ay, n, read)
        && \pointer(az, n, read)
        && \pointer(ax_hydro, n_gas, read)
        && \pointer(ay_hydro, n_gas, read)
        && \pointer(az_hydro, n_gas, read)
        && \pointer(particle_to_gas, n, read)
        && \pointer(u_io, n_gas, read_write)
        && \pointer(du_dt, n_gas, read);
  ensures each thread i < n updates disjoint slot i with zero races;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void galaxy_kdk_hydro_close(
    atome_astro::f64* __restrict__ vx,
    atome_astro::f64* __restrict__ vy,
    atome_astro::f64* __restrict__ vz,
    const atome_astro::f64* __restrict__ ax,
    const atome_astro::f64* __restrict__ ay,
    const atome_astro::f64* __restrict__ az,
    const atome_astro::f64* __restrict__ ax_hydro,
    const atome_astro::f64* __restrict__ ay_hydro,
    const atome_astro::f64* __restrict__ az_hydro,
    const atome_astro::uint32_t* __restrict__ particle_to_gas,
    atome_astro::f64* __restrict__ u_io,
    const atome_astro::f64* __restrict__ du_dt,
    const atome_astro::f64      dt,
    const atome_astro::uint32_t n_gas,
    const atome_astro::uint32_t n)
{
    const atome_astro::uint32_t i = blockIdx.x * 256U + threadIdx.x;
    if (i >= n) {
        return;
    }
    const atome_astro::f64 half_dt = 0.5 * dt;
    atome_astro::f64 axi = atome_astro::ro_load(ax + i);
    atome_astro::f64 ayi = atome_astro::ro_load(ay + i);
    atome_astro::f64 azi = atome_astro::ro_load(az + i);
    const atome_astro::uint32_t gi =
        atome_astro::ro_load(particle_to_gas + i);
    if (gi != atome_astro::kEmptyNode && gi < n_gas) {
        axi = axi + atome_astro::ro_load(ax_hydro + gi);
        ayi = ayi + atome_astro::ro_load(ay_hydro + gi);
        azi = azi + atome_astro::ro_load(az_hydro + gi);
        const atome_astro::f64 un =
            u_io[gi] + half_dt * atome_astro::ro_load(du_dt + gi);
        u_io[gi] = (un > 1.0e-12) ? un : 1.0e-12;
    }
    vx[i] = vx[i] + half_dt * axi;
    vy[i] = vy[i] + half_dt * ayi;
    vz[i] = vz[i] + half_dt * azi;
}
