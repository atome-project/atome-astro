// SPDX-License-Identifier: MIT
// Self-contained header-free CUDA C++20 kernels: galaxy_volrt.cu.
//   - galaxy_volrt_deposit: stackless-LBVH gather deposition (16 B/voxel).
//   - galaxy_volrt_majorant: 8x8x8 chromatic block majorant (>= 1.44 * kappa).
//   - galaxy_volrt_track: chromatic Woodcock delta-tracking + HG scattering.
// Zero #include, zero atomicAdd, zero atan2, zero powf, zero __ldg on mutable
// buffers; scalar grid bounds (no 684 MiB voxel_centers arrays); 0-ULP match.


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

[[nodiscard]] __device__ __forceinline__ f64 astro_cbrt(const f64 x)
{
#ifdef __CUDACC__
    return cbrt(x);
#else
    return __builtin_cbrt(x);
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

[[nodiscard]] __device__ __forceinline__ f64 astro_expm1(const f64 x)
{
#ifdef __CUDACC__
    return expm1(x);
#else
    return __builtin_expm1(x);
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


// - volrt constants and helpers section                                   - //

#ifndef ATOME_ASTRO_VOLRT_CONSTANTS_DEFINED
#define ATOME_ASTRO_VOLRT_CONSTANTS_DEFINED
namespace atome_astro {

inline constexpr uint32_t kVolrtEmpty   = 0xFFFFFFFFU;
inline constexpr uint8_t  kVolrtBulge   = 1U;
inline constexpr uint8_t  kVolrtDisk    = 2U;
inline constexpr uint8_t  kVolrtGas     = 3U;
inline constexpr uint32_t kMajBlock     = 8U;
inline constexpr uint32_t kMaxTrackStep = 4096U;
inline constexpr uint32_t kMaxBounces   = 4U;
#ifndef ATOME_ASTRO_KPI_DEFINED
#define ATOME_ASTRO_KPI_DEFINED
inline constexpr f64      kPi = 3.1415926535897932384626433832795;
#endif
inline constexpr f64      kTau = 2.0 * kPi;
inline constexpr f64      kCcmR = 0.68;
inline constexpr f64      kCcmG = 1.00;
inline constexpr f64      kCcmB = 1.44;
inline constexpr f64      kHgG  = 0.60;
inline constexpr f64      kAlbedo = 0.58;
inline constexpr f64      kMajSafety = 1.000001;
inline constexpr f64      kMajFloor  = 1.0e-6;

}  // namespace atome_astro
#endif

namespace atome_astro {

[[nodiscard]] __device__ __forceinline__ f64
volrt_splitmix_f64(uint64_t& state)
{
    state = state + 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return astro_bits_to_f64(0x3FF0000000000000ULL + (z >> 12U)) - 1.0;
}

[[nodiscard]] __device__ __forceinline__ f64
volrt_planck_chan(const f64 c_k, const f64 ref_k, const f64 temp_k)
{
    if (!(temp_k > 50.0)) {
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
volrt_planck_rgb(const f64 temp_k, f64& r, f64& g, f64& b)
{
    const f64 c_r   = 22135.028876923076;
    const f64 c_g   = 26644.01624074074;
    const f64 c_b   = 31972.819488888887;
    const f64 ref_r = 39.011682720672;
    const f64 ref_g = 83.831706765989;
    const f64 ref_b = 205.19106690127;
    r = volrt_planck_chan(c_r, ref_r, temp_k);
    g = volrt_planck_chan(c_g, ref_g, temp_k);
    b = volrt_planck_chan(c_b, ref_b, temp_k);
}

__device__ __forceinline__ void
volrt_planck_chroma_rgb(const f64 temp_k, f64& r, f64& g, f64& b)
{
    f64 rr = 0.0, rg = 0.0, rb = 0.0;
    volrt_planck_rgb(temp_k, rr, rg, rb);
    const f64 lum = 0.2126 * rr + 0.7152 * rg + 0.0722 * rb;
    if (lum > 1.0e-12) {
        r = rr / lum;
        g = rg / lum;
        b = rb / lum;
    } else {
        r = 1.0;
        g = 1.0;
        b = 1.0;
    }
}

__device__ __forceinline__ void
volrt_planck_chroma_rgb_deposit(const f64 temp_k, f64& r, f64& g, f64& b)
{
#ifdef __CUDACC__
    if (!(temp_k > 50.0)) {
        r = 1.0;
        g = 1.0;
        b = 1.0;
        return;
    }
    const f32 inv_t = 1.0F / static_cast<f32>(temp_k);
    const f32 xr    = 22135.0293F * inv_t;
    const f32 xg    = 26644.0156F * inv_t;
    const f32 xb    = 31972.8184F * inv_t;
    const f32 rr    = (xr > 88.0F)
                          ? 0.0F
                          : ((xr < 1.0e-4F)
                                 ? (39.0116844F / (xr * (1.0F + 0.5F * xr)))
                                 : (39.0116844F / (expf(xr) - 1.0F)));
    const f32 rg    = (xg > 88.0F)
                          ? 0.0F
                          : ((xg < 1.0e-4F)
                                 ? (83.8317032F / (xg * (1.0F + 0.5F * xg)))
                                 : (83.8317032F / (expf(xg) - 1.0F)));
    const f32 rb    = (xb > 88.0F)
                          ? 0.0F
                          : ((xb < 1.0e-4F)
                                 ? (205.191071F / (xb * (1.0F + 0.5F * xb)))
                                 : (205.191071F / (expf(xb) - 1.0F)));
    const f32 lum   = 0.2126F * rr + 0.7152F * rg + 0.0722F * rb;
    if (lum > 1.0e-12F) {
        const f32 inv_lum = 1.0F / lum;
        r                 = static_cast<f64>(rr * inv_lum);
        g                 = static_cast<f64>(rg * inv_lum);
        b                 = static_cast<f64>(rb * inv_lum);
    } else {
        r = 1.0;
        g = 1.0;
        b = 1.0;
    }
#else
    volrt_planck_chroma_rgb(temp_k, r, g, b);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64
volrt_fbm4_smooth(f64 ux, f64 uy, f64 uz, const f64 f0)
{
    f64 freq = f0;
    f64 amp = 1.0;
    f64 acc = 0.0;
    f64 wsum = 0.0;
    const f64 c_rot = 0.8150223511622114;
    const f64 s_rot = 0.5794295186785206;
#ifdef __CUDACC__
#pragma unroll 1
#endif
    for (int oct = 0; oct < 4; ++oct) {
        const f64 v = astro_sin(ux * freq + uz * (freq * 1.15))
                    * astro_cos(uy * (freq * 0.93) - uz * (freq * 0.87))
                    + 0.55 * astro_sin((ux * 0.72 + uy * 0.69)
                                       * (freq * 1.18) + 1.1);
        acc += amp * v;
        wsum += amp;
        const f64 nx = ux * c_rot - uy * s_rot + 1.73;
        const f64 ny = ux * s_rot + uy * c_rot - 1.19;
        ux = nx;
        uy = ny;
        uz = uz + 0.83;
        freq *= 2.08;
        amp *= 0.52;
    }
    return acc / wsum;
}

[[nodiscard]] __device__ __forceinline__ f64
volrt_dust_filament_mod(const f64 px, const f64 py, const f64 pz)
{
    const f64 r = astro_sqrt(px * px + py * py);
    const f64 twist = astro_log(r + 0.55) * 2.35;
    const f64 ct = astro_cos(twist);
    const f64 st = astro_sin(twist);
    const f64 rx = px * ct + py * st;
    const f64 ry = -px * st + py * ct;
    const f64 pz_s = pz * 0.52;
    // 2-stage domain-warped zero-contour continuous filament web.
    const f64 wx1 = 0.85 * astro_sin(ry * 0.55 + pz_s * 1.10)
                  + 0.42 * astro_cos(px * 0.82 - py * 0.61 + pz_s * 1.65);
    const f64 wy1 = 0.85 * astro_cos(rx * 0.60 - pz_s * 1.25)
                  + 0.42 * astro_sin(px * 0.58 + py * 0.86 - pz_s * 1.50);
    const f64 ux = rx + wx1;
    const f64 uy = ry + wy1;
    const f64 wx2 = 0.28 * astro_sin(uy * 1.85 + pz_s * 2.40);
    const f64 wy2 = 0.28 * astro_cos(ux * 1.92 - pz_s * 2.15);
    const f64 fx = ux + wx2;
    const f64 fy = uy + wy2;
    const f64 p1 = volrt_fbm4_smooth(fx, fy, pz_s, 0.92);
    const f64 q1 = p1 / 0.145;
    const f64 v1 = astro_exp(-(q1 * q1));
    const f64 p2 = volrt_fbm4_smooth(fx + 4.31, fy - 2.87, pz_s + 1.53, 2.25);
    const f64 q2 = p2 / 0.155;
    const f64 v2 = astro_exp(-(q2 * q2));
    const f64 p3 = volrt_fbm4_smooth(fx - 3.17, fy + 5.19, pz_s - 2.41, 5.40);
    const f64 q3 = p3 / 0.170;
    const f64 v3 = astro_exp(-(q3 * q3));
    const f64 web = 1.0 - (1.0 - v1) * (1.0 - 0.72 * v2) * (1.0 - 0.45 * v3);
    return astro_clamp(0.24 + 3.40 * web * web, 0.24, 3.64);
}

[[nodiscard]] __device__ __forceinline__ f64
volrt_star_cloud_mod(const f64 px, const f64 py, const f64 pz)
{
    // Crisp clumpy structure for blue spiral arms only (bulges stay smooth).
    const f64 wx = px + 0.55 * astro_sin(py * 0.85);
    const f64 wy = py + 0.55 * astro_cos(px * 0.85);
    const f64 c = volrt_fbm4_smooth(wx, wy, pz, 1.35);
    const f64 s = astro_clamp(0.5 + 0.65 * c, 0.0, 1.0);
    return astro_clamp(0.42 + 1.30 * (s * s), 0.42, 1.72);
}

[[nodiscard]] __device__ __forceinline__ f64
volrt_aabb_dist2(const f64 px, const f64 py, const f64 pz,
                 const f64 minx, const f64 miny, const f64 minz,
                 const f64 maxx, const f64 maxy, const f64 maxz)
{
    const f64 cx = astro_clamp(px, minx, maxx) - px;
    const f64 cy = astro_clamp(py, miny, maxy) - py;
    const f64 cz = astro_clamp(pz, minz, maxz) - pz;
    return cx * cx + cy * cy + cz * cz;
}

__device__ __forceinline__ void
volrt_sample_hg(const f64 dx, const f64 dy, const f64 dz,
                const f64 g, const f64 u1, const f64 u2,
                f64& ox, f64& oy, f64& oz)
{
    const f64 s = (1.0 - g * g) / (1.0 - g + 2.0 * g * u1);
    const f64 ct = astro_clamp((1.0 + g * g - s * s) / (2.0 * g), -1.0, 1.0);
    const f64 st2 = 1.0 - ct * ct;
    const f64 st = astro_sqrt((st2 > 0.0) ? st2 : 0.0);
    const f64 phi = kTau * u2;
    const f64 cp = astro_cos(phi);
    const f64 sp = astro_sin(phi);
    const bool use_z = astro_abs(dz) < 0.9;
    const f64 upx = use_z ? 0.0 : 1.0;
    const f64 upy = 0.0;
    const f64 upz = use_z ? 1.0 : 0.0;
    const f64 tx = upy * dz - upz * dy;
    const f64 ty = upz * dx - upx * dz;
    const f64 tz = upx * dy - upy * dx;
    const f64 tl = astro_sqrt(tx * tx + ty * ty + tz * tz);
    const f64 tli = (tl > 1.0e-15) ? (1.0 / tl) : 1.0e15;
    const f64 ux = tx * tli;
    const f64 uy = ty * tli;
    const f64 uz = tz * tli;
    const f64 vx = dy * uz - dz * uy;
    const f64 vy = dz * ux - dx * uz;
    const f64 vz = dx * uy - dy * ux;
    const f64 nx = st * cp * ux + st * sp * vx + ct * dx;
    const f64 ny = st * cp * uy + st * sp * vy + ct * dy;
    const f64 nz = st * cp * uz + st * sp * vz + ct * dz;
    const f64 nl = astro_sqrt(nx * nx + ny * ny + nz * nz);
    const f64 nli = (nl > 1.0e-15) ? (1.0 / nl) : 1.0e15;
    ox = nx * nli;
    oy = ny * nli;
    oz = nz * nli;
}

}  // namespace atome_astro


// - kernel 1: stackless gather deposition                                 - //

/*@
  context_everywhere n_vox > 0 && n_part > 0 && blockDim.x == 256;
  requires \pointer(x, n_part, read) && \pointer(y, n_part, read)
        && \pointer(z, n_part, read) && \pointer(mass, n_part, read)
        && \pointer(lum, n_part, read) && \pointer(temp_k, n_part, read)
        && \pointer(kind, n_part, read)
        && \pointer(particle_to_gas, n_part, read)
        && \pointer(gas_rho, n_gas, read) && \pointer(gas_h, n_gas, read)
        && \pointer(gas_dust, n_gas, read) && \pointer(gas_sfr, n_gas, read)
        && \pointer(kappa_out, n_vox, write)
        && \pointer(jr_out, n_vox, write)
        && \pointer(jg_out, n_vox, write)
        && \pointer(jb_out, n_vox, write)
        && \pointer(node_left, 2*n_part-1, read)
        && \pointer(node_skip, 2*n_part-1, read)
        && \pointer(node_max_h, 2*n_part-1, read)
        && \pointer(node_aabb_min_x, 2*n_part-1, read)
        && \pointer(node_aabb_min_y, 2*n_part-1, read)
        && \pointer(node_aabb_min_z, 2*n_part-1, read)
        && \pointer(node_aabb_max_x, 2*n_part-1, read)
        && \pointer(node_aabb_max_y, 2*n_part-1, read)
        && \pointer(node_aabb_max_z, 2*n_part-1, read)
        && \pointer(node_leaf_start, 2*n_part-1, read)
        && \pointer(node_leaf_count, 2*n_part-1, read)
        && \pointer(sorted_indices, n_part, read);
  ensures each thread flat < n_vox gathers into disjoint slot flat with zero
          atomicAdd and zero local-memory stack;
@*/
extern "C" __global__ __launch_bounds__(256, 1) void galaxy_volrt_deposit(
    const atome_astro::f64* __restrict__ x,
    const atome_astro::f64* __restrict__ y,
    const atome_astro::f64* __restrict__ z,
    const atome_astro::f64* __restrict__ mass,
    const atome_astro::f64* __restrict__ lum,
    const atome_astro::f64* __restrict__ temp_k,
    const atome_astro::uint8_t* __restrict__ kind,
    const atome_astro::uint32_t* __restrict__ particle_to_gas,
    const atome_astro::f64* __restrict__ gas_rho,
    const atome_astro::f64* __restrict__ gas_h,
    const atome_astro::f64* __restrict__ gas_dust,
    const atome_astro::f64* __restrict__ gas_sfr,
    atome_astro::uint32_t* __restrict__ kappa_out,
    atome_astro::uint32_t* __restrict__ jr_out,
    atome_astro::uint32_t* __restrict__ jg_out,
    atome_astro::uint32_t* __restrict__ jb_out,
    const atome_astro::uint32_t* __restrict__ node_left,
    const atome_astro::uint32_t* __restrict__ node_skip,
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
    const atome_astro::f64      cx0,
    const atome_astro::f64      cy0,
    const atome_astro::f64      cz0,
    const atome_astro::f64      hx,
    const atome_astro::f64      hy,
    const atome_astro::f64      hz,
    const atome_astro::uint32_t gnx,
    const atome_astro::uint32_t gny,
    const atome_astro::uint32_t gnz,
    const atome_astro::uint32_t n_gas,
    const atome_astro::uint32_t n_part,
    const atome_astro::uint32_t n_vox)
{
    if (gnx == 0U || gny == 0U || gnz == 0U) {
        return;
    }
    atome_astro::uint32_t vx   = 0U;
    atome_astro::uint32_t vy   = 0U;
    atome_astro::uint32_t vz   = 0U;
    atome_astro::uint32_t flat = blockIdx.x * 256U + threadIdx.x;
    if ((gnx & 7U) == 0U && (gny & 7U) == 0U && (gnz & 3U) == 0U
        && n_vox == gnx * gny * gnz) {
        const atome_astro::uint32_t bnx  = gnx >> 3U;
        const atome_astro::uint32_t bny  = gny >> 3U;
        const atome_astro::uint32_t bnz  = gnz >> 2U;
        const atome_astro::uint32_t bid  = blockIdx.x;
        const atome_astro::uint32_t bx   = bid % bnx;
        const atome_astro::uint32_t brem = bid / bnx;
        const atome_astro::uint32_t by   = brem % bny;
        const atome_astro::uint32_t bz   = brem / bny;
        if (bz >= bnz) {
            return;
        }
        const atome_astro::uint32_t tid  = threadIdx.x;
        const atome_astro::uint32_t wid  = tid >> 5U;
        const atome_astro::uint32_t lane = tid & 31U;
        vx   = (bx << 3U) | ((wid & 1U) << 2U) | (lane & 3U);
        vy   = (by << 3U) | (((wid >> 1U) & 1U) << 2U) | ((lane >> 2U) & 3U);
        vz   = (bz << 2U) | (((wid >> 2U) & 1U) << 1U) | ((lane >> 4U) & 1U);
        flat = vx + gnx * (vy + gny * vz);
    } else {
        if (flat >= n_vox) {
            return;
        }
        vx                              = flat % gnx;
        const atome_astro::uint32_t rem = flat / gnx;
        vy                              = rem % gny;
        vz                              = rem / gny;
    }
    const atome_astro::f64 vsx =
        (2.0 * hx) / static_cast<atome_astro::f64>(gnx);
    const atome_astro::f64 vsy =
        (2.0 * hy) / static_cast<atome_astro::f64>(gny);
    const atome_astro::f64 vsz =
        (2.0 * hz) / static_cast<atome_astro::f64>(gnz);
    const atome_astro::f64 cx =
        (cx0 - hx) + (static_cast<atome_astro::f64>(vx) + 0.5) * vsx;
    const atome_astro::f64 cy =
        (cy0 - hy) + (static_cast<atome_astro::f64>(vy) + 0.5) * vsy;
    const atome_astro::f64 cz =
        (cz0 - hz) + (static_cast<atome_astro::f64>(vz) + 0.5) * vsz;
    const atome_astro::f64 max_v =
        (vsx > vsy) ? ((vsx > vsz) ? vsx : vsz) : ((vsy > vsz) ? vsy : vsz);
    const atome_astro::f64 dc_x = cx - cx0;
    const atome_astro::f64 dc_y = cy - cy0;
    const atome_astro::f64 dc_z = cz - cz0;
    const atome_astro::f64 d_c =
        atome_astro::astro_sqrt(dc_x * dc_x + dc_y * dc_y + dc_z * dc_z);
    const atome_astro::f64 n_f = static_cast<atome_astro::f64>(n_part);
    const atome_astro::f64 n_eff = (n_f > 4096.0) ? n_f : 4096.0;
    const atome_astro::f64 n_fac = atome_astro::astro_clamp(
        atome_astro::astro_sqrt(65536.0 / n_eff), 0.48, 2.05);
    const atome_astro::f64 n_fac_bulge = (n_fac > 0.85) ? n_fac : 0.85;
    const atome_astro::f64 r_base = 0.22 + 0.045 * d_c;
    const atome_astro::f64 r_star_min = 1.40 * max_v;
    const atome_astro::f64 r_star_max =
        (1.15 > r_star_min) ? 1.15 : r_star_min;
    const atome_astro::f64 r_star =
        atome_astro::astro_clamp(r_base * n_fac, r_star_min, r_star_max);
    const atome_astro::f64 r_bulge_base = 0.38 + 0.22 * d_c;
    const atome_astro::f64 r_bulge_min = 1.85 * max_v;
    const atome_astro::f64 r_bulge_max =
        (3.00 > r_bulge_min) ? 3.00 : r_bulge_min;
    const atome_astro::f64 r_bulge = atome_astro::astro_clamp(
        r_bulge_base * n_fac_bulge, r_bulge_min, r_bulge_max);
    const atome_astro::f64 r_gas_min = 1.10 * max_v;
    const atome_astro::f64 r_gas_cap = (0.45 > r_gas_min) ? 0.45 : r_gas_min;
    const atome_astro::f64 r_z_min = 1.15 * vsz;
    const atome_astro::f64 k_norm = 15.0 / (2.0 * atome_astro::kPi);
    const atome_astro::f64 r_star_sq = r_star * r_star;
    const atome_astro::f64 r_bulge_sq = r_bulge * r_bulge;
    const atome_astro::f64 inv_norm_star =
        k_norm / (r_star_sq * r_star);
    const atome_astro::f64 inv_norm_bulge =
        k_norm / (r_bulge_sq * r_bulge);

    atome_astro::f64 kappa = 0.0;
    atome_astro::f64 jr = 0.0;
    atome_astro::f64 jg = 0.0;
    atome_astro::f64 jb = 0.0;

    const atome_astro::uint32_t n_nodes = 2U * n_part - 1U;
    atome_astro::uint32_t cur = 0U;
    while (cur != atome_astro::kVolrtEmpty && cur < n_nodes) {
        const atome_astro::uint32_t lc =
            atome_astro::ro_load(node_leaf_count + cur);
        const atome_astro::uint32_t skip =
            atome_astro::ro_load(node_skip + cur);
        const atome_astro::f64 nmh =
            atome_astro::ro_load(node_max_h + cur);
        const atome_astro::f64 sr_gas =
            atome_astro::astro_clamp(0.70 * nmh, r_gas_min, r_gas_cap);
        const atome_astro::f64 sr = (r_bulge > sr_gas) ? r_bulge : sr_gas;
        const atome_astro::f64 d2 = atome_astro::volrt_aabb_dist2(
            cx, cy, cz,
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
                const atome_astro::uint8_t pk = atome_astro::ro_load(kind + j);
                if (pk != atome_astro::kVolrtGas
                    && pk != atome_astro::kVolrtBulge
                    && pk != atome_astro::kVolrtDisk) {
                    continue;
                }
                const atome_astro::f64 dx = atome_astro::ro_load(x + j) - cx;
                const atome_astro::f64 dy = atome_astro::ro_load(y + j) - cy;
                const atome_astro::f64 dz = atome_astro::ro_load(z + j) - cz;
                const atome_astro::f64 dxy2 = dx * dx + dy * dy;
                const atome_astro::f64 dz2  = dz * dz;
                if (pk == atome_astro::kVolrtGas) {
                    const atome_astro::uint32_t gi =
                        atome_astro::ro_load(particle_to_gas + j);
                    const bool has_g =
                        (gi != atome_astro::kVolrtEmpty && gi < n_gas);
                    const atome_astro::f64 h_j =
                        has_g ? atome_astro::ro_load(gas_h + gi) : 0.0;
                    const atome_astro::f64 r_xy = atome_astro::astro_clamp(
                        0.70 * h_j, r_gas_min, r_gas_cap);
                    const atome_astro::f64 rz_raw = 0.28 * r_xy;
                    const atome_astro::f64 rz_cap =
                        (rz_raw > r_z_min) ? rz_raw : r_z_min;
                    const atome_astro::f64 r_z =
                        (rz_cap < r_xy) ? rz_cap : r_xy;
                    const atome_astro::f64 r_xy2 = r_xy * r_xy;
                    const atome_astro::f64 r_z2  = r_z * r_z;
                    if (dxy2 >= r_xy2 || dz2 >= r_z2) {
                        continue;
                    }
                    const atome_astro::f64 q2 = dxy2 / r_xy2 + dz2 / r_z2;
                    if (q2 >= 1.0) {
                        continue;
                    }
                    const atome_astro::f64 q   = atome_astro::astro_sqrt(q2);
                    const atome_astro::f64 omq = 1.0 - q;
                    const atome_astro::f64 w =
                        (omq * omq) * (k_norm / (r_xy2 * r_z));
                    const atome_astro::f64 mj = atome_astro::ro_load(mass + j);
                    const atome_astro::f64 rg =
                        has_g ? atome_astro::ro_load(gas_rho + gi)
                              : (mj * 0.05);
                    const atome_astro::f64 zg =
                        has_g ? atome_astro::ro_load(gas_dust + gi) : 0.015;
                    const atome_astro::f64 sg =
                        has_g ? atome_astro::ro_load(gas_sfr + gi) : 0.0;
                    kappa = kappa + 92000.0 * mj * zg * w;
                    const atome_astro::f64 h_sg =
                        (sg > 0.0015) ? ((sg - 0.0015) * 90.0) : 0.0;
                    const atome_astro::f64 h_rg =
                        (rg > 0.025) ? ((rg - 0.025) * 45.0) : 0.0;
                    const atome_astro::f64 h_raw = h_sg + h_rg;
                    const atome_astro::f64 h_act = (h_raw < 2.5) ? h_raw : 2.5;
                    if (h_act > 0.0 && q < 0.50) {
                        const atome_astro::f64 q_ha    = q / 0.50;
                        const atome_astro::f64 omq_ha  = 1.0 - q_ha;
                        const atome_astro::f64 r_ha_xy = 0.50 * r_xy;
                        const atome_astro::f64 r_ha_z  = 0.50 * r_z;
                        const atome_astro::f64 w_ha =
                            (omq_ha * omq_ha)
                            * (k_norm / (r_ha_xy * r_ha_xy * r_ha_z));
                        const atome_astro::f64 e_ha = 10.0 * mj * h_act * w_ha;
                        jr = jr + e_ha * 1.00;
                        jg = jg + e_ha * 0.16;
                        jb = jb + e_ha * 0.30;
                    }
                } else {
                    const bool is_bulge = (pk == atome_astro::kVolrtBulge);
                    const atome_astro::f64 r_sq =
                        is_bulge ? r_bulge_sq : r_star_sq;
                    const atome_astro::f64 d2_xyz = dxy2 + dz2;
                    if (d2_xyz >= r_sq) {
                        continue;
                    }
                    const atome_astro::f64 q =
                        atome_astro::astro_sqrt(d2_xyz / r_sq);
                    const atome_astro::f64 omq = 1.0 - q;
                    const atome_astro::f64 w =
                        (omq * omq)
                        * (is_bulge ? inv_norm_bulge : inv_norm_star);
                    const atome_astro::f64 mj = atome_astro::ro_load(mass + j);
                    const atome_astro::f64 lj = atome_astro::ro_load(lum + j);
                    const atome_astro::f64 tj =
                        atome_astro::ro_load(temp_k + j);
                    atome_astro::f64 pr = 0.0, pg = 0.0, pb = 0.0;
                    atome_astro::volrt_planck_chroma_rgb_deposit(
                        atome_astro::astro_clamp(
                            tj, 3800.0, is_bulge ? 5800.0 : 28000.0),
                        pr,
                        pg,
                        pb);
                    const atome_astro::f64 e =
                        (is_bulge ? 140.0 : 21.0) * mj * lj * w;
                    jr = jr + e * pr;
                    jg = jg + e * pg;
                    jb = jb + e * pb;
                }
            }
            cur = skip;
        } else {
            cur = atome_astro::ro_load(node_left + cur);
        }
    }

    kappa_out[flat] = atome_astro::astro_f32_to_bits(
        static_cast<atome_astro::f32>(kappa));
    jr_out[flat]    = atome_astro::astro_f32_to_bits(
        static_cast<atome_astro::f32>(jr));
    jg_out[flat]    = atome_astro::astro_f32_to_bits(
        static_cast<atome_astro::f32>(jg));
    jb_out[flat]    = atome_astro::astro_f32_to_bits(
        static_cast<atome_astro::f32>(jb));
}


// - kernel 2: 8x8x8 chromatic block majorant                              - //

/*@
  context_everywhere n_blocks > 0 && blockDim.x == 256;
  requires \pointer(kappa_in, gnx*gny*gnz, read)
        && \pointer(block_sigma_out, n_blocks, write);
  ensures each thread bi < n_blocks writes block majorant >= 1.44 * max;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void galaxy_volrt_majorant(
    const atome_astro::uint32_t* __restrict__ kappa_in,
    atome_astro::f64* __restrict__ block_sigma_out,
    const atome_astro::uint32_t gnx,
    const atome_astro::uint32_t gny,
    const atome_astro::uint32_t gnz,
    const atome_astro::uint32_t bnx,
    const atome_astro::uint32_t bny,
    const atome_astro::uint32_t n_blocks)
{
    const atome_astro::uint32_t bi = blockIdx.x * 256U + threadIdx.x;
    if (bi >= n_blocks || bnx == 0U || bny == 0U) {
        return;
    }
    const atome_astro::uint32_t bx = bi % bnx;
    const atome_astro::uint32_t rem = bi / bnx;
    const atome_astro::uint32_t by = rem % bny;
    const atome_astro::uint32_t bz = rem / bny;
    const atome_astro::uint32_t x0 = bx * atome_astro::kMajBlock;
    const atome_astro::uint32_t y0 = by * atome_astro::kMajBlock;
    const atome_astro::uint32_t z0 = bz * atome_astro::kMajBlock;
    const atome_astro::uint32_t x1 =
        (x0 + atome_astro::kMajBlock < gnx)
            ? (x0 + atome_astro::kMajBlock) : gnx;
    const atome_astro::uint32_t y1 =
        (y0 + atome_astro::kMajBlock < gny)
            ? (y0 + atome_astro::kMajBlock) : gny;
    const atome_astro::uint32_t z1 =
        (z0 + atome_astro::kMajBlock < gnz)
            ? (z0 + atome_astro::kMajBlock) : gnz;

    atome_astro::f64 g_max = atome_astro::kMajFloor;
    for (atome_astro::uint32_t z = z0; z < z1; ++z) {
        for (atome_astro::uint32_t y = y0; y < y1; ++y) {
            for (atome_astro::uint32_t x = x0; x < x1; ++x) {
                const atome_astro::uint32_t flat = x + gnx * (y + gny * z);
                const atome_astro::f64 k = static_cast<atome_astro::f64>(
                    atome_astro::astro_bits_to_f32(
                        atome_astro::ro_load(kappa_in + flat)));
                const atome_astro::f64 m =
                    atome_astro::kCcmB * k * atome_astro::kMajSafety;
                if (m > g_max) {
                    g_max = m;
                }
            }
        }
    }
    block_sigma_out[bi] = g_max;
}


// - kernel 3: chromatic woodcock delta-tracking                           - //

/*@
  context_everywhere n_rays > 0 && blockDim.x == 256;
  requires \pointer(orig_x, n_rays, read) && \pointer(orig_y, n_rays, read)
        && \pointer(orig_z, n_rays, read) && \pointer(dir_x, n_rays, read)
        && \pointer(dir_y, n_rays, read) && \pointer(dir_z, n_rays, read)
        && \pointer(rad_r, n_rays, write) && \pointer(rad_g, n_rays, write)
        && \pointer(rad_b, n_rays, write)
        && \pointer(tr_r, n_rays, write) && \pointer(tr_g, n_rays, write)
        && \pointer(tr_b, n_rays, write)
        && \pointer(rng_states, n_rays, read_write)
        && \pointer(kappa, gnx*gny*gnz, read)
        && \pointer(j_r, gnx*gny*gnz, read)
        && \pointer(j_g, gnx*gny*gnz, read)
        && \pointer(j_b, gnx*gny*gnz, read)
        && \pointer(block_sigma, bnx*bny*bnz, read);
  ensures each thread i < n_rays updates disjoint slot i with zero races;
@*/
extern "C" __global__ __launch_bounds__(256, 1) void galaxy_volrt_track(
    const atome_astro::f64* __restrict__ orig_x,
    const atome_astro::f64* __restrict__ orig_y,
    const atome_astro::f64* __restrict__ orig_z,
    const atome_astro::f64* __restrict__ dir_x,
    const atome_astro::f64* __restrict__ dir_y,
    const atome_astro::f64* __restrict__ dir_z,
    atome_astro::f64* __restrict__ rad_r,
    atome_astro::f64* __restrict__ rad_g,
    atome_astro::f64* __restrict__ rad_b,
    atome_astro::f64* __restrict__ tr_r,
    atome_astro::f64* __restrict__ tr_g,
    atome_astro::f64* __restrict__ tr_b,
    atome_astro::uint64_t* __restrict__ rng_states,
    const atome_astro::uint32_t* __restrict__ kappa,
    const atome_astro::uint32_t* __restrict__ j_r,
    const atome_astro::uint32_t* __restrict__ j_g,
    const atome_astro::uint32_t* __restrict__ j_b,
    const atome_astro::f64* __restrict__ block_sigma,
    const atome_astro::f64      cx0,
    const atome_astro::f64      cy0,
    const atome_astro::f64      cz0,
    const atome_astro::f64      hx,
    const atome_astro::f64      hy,
    const atome_astro::f64      hz,
    const atome_astro::uint32_t gnx,
    const atome_astro::uint32_t gny,
    const atome_astro::uint32_t gnz,
    const atome_astro::uint32_t bnx,
    const atome_astro::uint32_t bny,
    const atome_astro::uint32_t bnz,
    const atome_astro::f64      max_dist,
    const atome_astro::uint32_t scatter,
    const atome_astro::uint32_t n_rays)
{
    const atome_astro::uint32_t i = blockIdx.x * 256U + threadIdx.x;
    if (i >= n_rays || gnx == 0U || gny == 0U || gnz == 0U) {
        return;
    }
    const atome_astro::f64 ox = atome_astro::ro_load(orig_x + i);
    const atome_astro::f64 oy = atome_astro::ro_load(orig_y + i);
    const atome_astro::f64 oz = atome_astro::ro_load(orig_z + i);
    atome_astro::f64 dx = atome_astro::ro_load(dir_x + i);
    atome_astro::f64 dy = atome_astro::ro_load(dir_y + i);
    atome_astro::f64 dz = atome_astro::ro_load(dir_z + i);
    atome_astro::uint64_t rng = rng_states[i];

    // Ray-AABB slab intersection.
    atome_astro::f64 tmin = -1.0e300;
    atome_astro::f64 tmax = 1.0e300;
    const atome_astro::f64 oc[3] = {ox, oy, oz};
    const atome_astro::f64 dc[3] = {dx, dy, dz};
    const atome_astro::f64 cc[3] = {cx0, cy0, cz0};
    const atome_astro::f64 hc[3] = {hx, hy, hz};
#ifdef __CUDACC__
#pragma unroll
#endif
    for (int a = 0; a < 3; ++a) {
        const atome_astro::f64 bmin = cc[a] - hc[a];
        const atome_astro::f64 bmax = cc[a] + hc[a];
        if (atome_astro::astro_abs(dc[a]) < 1.0e-15) {
            if (oc[a] < bmin || oc[a] > bmax) {
                rad_r[i] = 0.0; rad_g[i] = 0.0; rad_b[i] = 0.0;
                tr_r[i]  = 1.0; tr_g[i]  = 1.0; tr_b[i]  = 1.0;
                rng_states[i] = rng;
                return;
            }
        } else {
            const atome_astro::f64 inv = 1.0 / dc[a];
            atome_astro::f64 t0 = (bmin - oc[a]) * inv;
            atome_astro::f64 t1 = (bmax - oc[a]) * inv;
            if (t0 > t1) {
                const atome_astro::f64 tmp = t0;
                t0 = t1;
                t1 = tmp;
            }
            if (t0 > tmin) { tmin = t0; }
            if (t1 < tmax) { tmax = t1; }
        }
    }
    const atome_astro::f64 t_start = (tmin > 0.0) ? tmin : 0.0;
    const atome_astro::f64 t_end = (tmax < max_dist) ? tmax : max_dist;
    if (t_start >= t_end) {
        rad_r[i] = 0.0; rad_g[i] = 0.0; rad_b[i] = 0.0;
        tr_r[i]  = 1.0; tr_g[i]  = 1.0; tr_b[i]  = 1.0;
        rng_states[i] = rng;
        return;
    }

    const atome_astro::f64 vsx =
        (2.0 * hx) / static_cast<atome_astro::f64>(gnx);
    const atome_astro::f64 vsy =
        (2.0 * hy) / static_cast<atome_astro::f64>(gny);
    const atome_astro::f64 vsz =
        (2.0 * hz) / static_cast<atome_astro::f64>(gnz);
    const atome_astro::f64 min_vs =
        (vsx < vsy) ? ((vsx < vsz) ? vsx : vsz) : ((vsy < vsz) ? vsy : vsz);
    const atome_astro::f64 eps_nudge = min_vs * 1.0e-6;
    const atome_astro::uint32_t n_vox = gnx * gny * gnz;
    const atome_astro::uint32_t n_blk = bnx * bny * bnz;

    atome_astro::f64 px = ox + (t_start + eps_nudge) * dx;
    atome_astro::f64 py = oy + (t_start + eps_nudge) * dy;
    atome_astro::f64 pz = oz + (t_start + eps_nudge) * dz;
    atome_astro::f64 dist = t_start;
    atome_astro::f64 rr = 0.0, rg = 0.0, rb = 0.0;
    atome_astro::f64 tr0 = 1.0, tr1 = 1.0, tr2 = 1.0;
    atome_astro::uint32_t bounces = 0U;

    for (atome_astro::uint32_t step_i = 0U;
         step_i < atome_astro::kMaxTrackStep && dist < t_end; ++step_i) {
        const atome_astro::f64 rx = (px - cx0) / hx;
        const atome_astro::f64 ry = (py - cy0) / hy;
        const atome_astro::f64 rz = (pz - cz0) / hz;
        if (rx < -1.0 || rx > 1.0 || ry < -1.0 || ry > 1.0
            || rz < -1.0 || rz > 1.0) {
            break;
        }
        const atome_astro::f64 fx =
            0.5 * (rx + 1.0) * static_cast<atome_astro::f64>(gnx);
        const atome_astro::f64 fy =
            0.5 * (ry + 1.0) * static_cast<atome_astro::f64>(gny);
        const atome_astro::f64 fz =
            0.5 * (rz + 1.0) * static_cast<atome_astro::f64>(gnz);
        atome_astro::uint32_t vx = static_cast<atome_astro::uint32_t>(
            (fx > 0.0) ? fx : 0.0);
        atome_astro::uint32_t vy = static_cast<atome_astro::uint32_t>(
            (fy > 0.0) ? fy : 0.0);
        atome_astro::uint32_t vz = static_cast<atome_astro::uint32_t>(
            (fz > 0.0) ? fz : 0.0);
        if (vx >= gnx) { vx = gnx - 1U; }
        if (vy >= gny) { vy = gny - 1U; }
        if (vz >= gnz) { vz = gnz - 1U; }
        const atome_astro::uint32_t flat = vx + gnx * (vy + gny * vz);
        if (flat >= n_vox) {
            break;
        }
        const atome_astro::uint32_t bi =
            (vx / atome_astro::kMajBlock)
            + bnx * ((vy / atome_astro::kMajBlock)
                     + bny * (vz / atome_astro::kMajBlock));
        const atome_astro::f64 sm =
            (bi < n_blk) ? atome_astro::ro_load(block_sigma + bi)
                         : atome_astro::kMajFloor;
        const atome_astro::f64 kv = static_cast<atome_astro::f64>(
            atome_astro::astro_bits_to_f32(
                atome_astro::ro_load(kappa + flat)));
        const atome_astro::f64 jrv = static_cast<atome_astro::f64>(
            atome_astro::astro_bits_to_f32(
                atome_astro::ro_load(j_r + flat)));
        const atome_astro::f64 jgv = static_cast<atome_astro::f64>(
            atome_astro::astro_bits_to_f32(
                atome_astro::ro_load(j_g + flat)));
        const atome_astro::f64 jbv = static_cast<atome_astro::f64>(
            atome_astro::astro_bits_to_f32(
                atome_astro::ro_load(j_b + flat)));

        atome_astro::f64 tf = 1.0e300;
        if (atome_astro::astro_abs(dx) >= 1.0e-15) {
            const atome_astro::f64 pl =
                (cx0 - hx) + static_cast<atome_astro::f64>(
                    (dx > 0.0) ? (vx + 1U) : vx) * vsx;
            const atome_astro::f64 t = (pl - px) / dx;
            if (t > 0.0 && t < tf) { tf = t; }
        }
        if (atome_astro::astro_abs(dy) >= 1.0e-15) {
            const atome_astro::f64 pl =
                (cy0 - hy) + static_cast<atome_astro::f64>(
                    (dy > 0.0) ? (vy + 1U) : vy) * vsy;
            const atome_astro::f64 t = (pl - py) / dy;
            if (t > 0.0 && t < tf) { tf = t; }
        }
        if (atome_astro::astro_abs(dz) >= 1.0e-15) {
            const atome_astro::f64 pl =
                (cz0 - hz) + static_cast<atome_astro::f64>(
                    (dz > 0.0) ? (vz + 1U) : vz) * vsz;
            const atome_astro::f64 t = (pl - pz) / dz;
            if (t > 0.0 && t < tf) { tf = t; }
        }
        const atome_astro::f64 rem_t = t_end - dist;
        const atome_astro::f64 max_step = (tf < rem_t) ? tf : rem_t;
        const atome_astro::f64 draw = atome_astro::volrt_splitmix_f64(rng);
        const atome_astro::f64 u = (1.0 - draw > 1.0e-15)
                                       ? (1.0 - draw)
                                       : 1.0e-15;
        const atome_astro::f64 s = -atome_astro::astro_log(u) / sm;

        if (s < max_step) {
            rr = rr + tr0 * jrv * s;
            rg = rg + tr1 * jgv * s;
            rb = rb + tr2 * jbv * s;
            px = px + s * dx;
            py = py + s * dy;
            pz = pz + s * dz;
            dist = dist + s;
            const atome_astro::f64 p_real =
                atome_astro::astro_clamp((atome_astro::kCcmB * kv) / sm,
                                         0.0, 1.0);
            if (atome_astro::volrt_splitmix_f64(rng) < p_real) {
                if (scatter == 0U) {
                    const atome_astro::f64 _uabs =
                        atome_astro::volrt_splitmix_f64(rng);
                    (void)_uabs;
                    tr0 = tr0
                          * (1.0 - atome_astro::kCcmR / atome_astro::kCcmB);
                    tr1 = tr1
                          * (1.0 - atome_astro::kCcmG / atome_astro::kCcmB);
                    tr2 = 0.0;
                    if (tr0 + tr1 < 1.0e-12) {
                        break;
                    }
                } else if (atome_astro::volrt_splitmix_f64(rng)
                               < atome_astro::kAlbedo
                           && bounces < atome_astro::kMaxBounces) {
                    const atome_astro::f64 u1 =
                        atome_astro::volrt_splitmix_f64(rng);
                    const atome_astro::f64 u2 =
                        atome_astro::volrt_splitmix_f64(rng);
                    atome_astro::f64 ndx = 0.0, ndy = 0.0, ndz = 0.0;
                    atome_astro::volrt_sample_hg(
                        dx, dy, dz, atome_astro::kHgG, u1, u2, ndx, ndy, ndz);
                    dx = ndx; dy = ndy; dz = ndz;
                    tr0 = tr0 * (atome_astro::kCcmR / atome_astro::kCcmB);
                    tr1 = tr1 * (atome_astro::kCcmG / atome_astro::kCcmB);
                    ++bounces;
                } else {
                    tr0 = 0.0; tr1 = 0.0; tr2 = 0.0;
                    break;
                }
            }
        } else {
            rr = rr + tr0 * jrv * max_step;
            rg = rg + tr1 * jgv * max_step;
            rb = rb + tr2 * jbv * max_step;
            const atome_astro::f64 adv = max_step + eps_nudge;
            px = px + adv * dx;
            py = py + adv * dy;
            pz = pz + adv * dz;
            dist = dist + max_step;
        }
    }

    rad_r[i] = rr;
    rad_g[i] = rg;
    rad_b[i] = rb;
    tr_r[i]  = tr0;
    tr_g[i]  = tr1;
    tr_b[i]  = tr2;
    rng_states[i] = rng;
}


// - kernel 4: nested 2-level volumetric raymarcher                        - //

namespace atome_astro {

[[nodiscard]] __device__ __forceinline__ bool
volrt_slab_axis(const f64 o, const f64 d, const f64 c, const f64 h,
                f64& tmin, f64& tmax)
{
    const f64 bmin = c - h;
    const f64 bmax = c + h;
    if (astro_abs(d) < 1.0e-15) {
        return !(o < bmin || o > bmax);
    }
    const f64 inv = 1.0 / d;
    f64 t0 = (bmin - o) * inv;
    f64 t1 = (bmax - o) * inv;
    if (t0 > t1) {
        const f64 tmp = t0;
        t0 = t1;
        t1 = tmp;
    }
    if (t0 > tmin) { tmin = t0; }
    if (t1 < tmax) { tmax = t1; }
    return true;
}

[[nodiscard]] __device__ __forceinline__ bool
volrt_sample_trilinear(const uint32_t* __restrict__ kap,
                       const uint32_t* __restrict__ jr_buf,
                       const uint32_t* __restrict__ jg_buf,
                       const uint32_t* __restrict__ jb_buf,
                       const f64 px, const f64 py, const f64 pz,
                       const f64 cx, const f64 cy, const f64 cz,
                       const f64 hx, const f64 hy, const f64 hz,
                       const uint32_t nx, const uint32_t ny, const uint32_t nz,
                       f64& k_out, f64& jr_out, f64& jg_out, f64& jb_out,
                       f64& h_vox_out)
{
    const f64 rx = (px - cx) / hx;
    const f64 ry = (py - cy) / hy;
    const f64 rz = (pz - cz) / hz;
    if (rx < -1.0 || rx > 1.0 || ry < -1.0 || ry > 1.0
        || rz < -1.0 || rz > 1.0) {
        return false;
    }
    const uint32_t mx = (nx > 0U) ? (nx - 1U) : 0U;
    const uint32_t my = (ny > 0U) ? (ny - 1U) : 0U;
    const uint32_t mz = (nz > 0U) ? (nz - 1U) : 0U;
    const f64 ux = astro_clamp(
        0.5 * (rx + 1.0) * static_cast<f64>(nx) - 0.5,
        0.0, static_cast<f64>(mx));
    const f64 uy = astro_clamp(
        0.5 * (ry + 1.0) * static_cast<f64>(ny) - 0.5,
        0.0, static_cast<f64>(my));
    const f64 uz = astro_clamp(
        0.5 * (rz + 1.0) * static_cast<f64>(nz) - 0.5,
        0.0, static_cast<f64>(mz));
    const uint32_t x0 = static_cast<uint32_t>(ux);
    const uint32_t y0 = static_cast<uint32_t>(uy);
    const uint32_t z0 = static_cast<uint32_t>(uz);
    const uint32_t x1 = (x0 + 1U < mx) ? (x0 + 1U) : mx;
    const uint32_t y1 = (y0 + 1U < my) ? (y0 + 1U) : my;
    const uint32_t z1 = (z0 + 1U < mz) ? (z0 + 1U) : mz;
    const f64 fx = astro_clamp(ux - static_cast<f64>(x0), 0.0, 1.0);
    const f64 fy = astro_clamp(uy - static_cast<f64>(y0), 0.0, 1.0);
    const f64 fz = astro_clamp(uz - static_cast<f64>(z0), 0.0, 1.0);
    const f64 ox = 1.0 - fx;
    const f64 oy = 1.0 - fy;
    const f64 oz = 1.0 - fz;
    f64 ka = 0.0, ra = 0.0, ga = 0.0, ba = 0.0;
#ifdef __CUDACC__
#pragma unroll 1
#endif
    for (uint32_t c = 0U; c < 8U; ++c) {
        const uint32_t cx_i = ((c & 1U) != 0U) ? x1 : x0;
        const uint32_t cy_i = ((c & 2U) != 0U) ? y1 : y0;
        const uint32_t cz_i = ((c & 4U) != 0U) ? z1 : z0;
        const f64 wx = ((c & 1U) != 0U) ? fx : ox;
        const f64 wy = ((c & 2U) != 0U) ? fy : oy;
        const f64 wz = ((c & 4U) != 0U) ? fz : oz;
        const f64 wt = wx * wy * wz;
        const uint32_t fl = cx_i + nx * (cy_i + ny * cz_i);
        ka += wt * static_cast<f64>(astro_bits_to_f32(ro_load(kap + fl)));
        ra += wt * static_cast<f64>(astro_bits_to_f32(ro_load(jr_buf + fl)));
        ga += wt * static_cast<f64>(astro_bits_to_f32(ro_load(jg_buf + fl)));
        ba += wt * static_cast<f64>(astro_bits_to_f32(ro_load(jb_buf + fl)));
    }
    k_out = ka; jr_out = ra; jg_out = ga; jb_out = ba;
    const f64 vsx = (2.0 * hx) / static_cast<f64>(nx);
    const f64 vsy = (2.0 * hy) / static_cast<f64>(ny);
    const f64 vsz = (2.0 * hz) / static_cast<f64>(nz);
    h_vox_out = (vsx < vsy) ? ((vsx < vsz) ? vsx : vsz)
                            : ((vsy < vsz) ? vsy : vsz);
    return true;
}

}  // namespace atome_astro

namespace atome_astro {

[[nodiscard]] __device__ __forceinline__ uint32_t
volrt_clamp_u32(const f64 v, const uint32_t max_i)
{
    if (!(v > 0.0)) {
        return 0U;
    }
    const f64 mf = static_cast<f64>(max_i);
    if (v >= mf) {
        return max_i;
    }
    return static_cast<uint32_t>(v);
}

[[nodiscard]] __device__ __forceinline__ f64
volrt_blk_exit_dt(const f64 px, const f64 py, const f64 pz,
                  const f64 dx, const f64 dy, const f64 dz,
                  const f64 cx, const f64 cy, const f64 cz,
                  const f64 hx, const f64 hy, const f64 hz,
                  const uint32_t nx, const uint32_t ny, const uint32_t nz,
                  const uint32_t bx, const uint32_t by, const uint32_t bz)
{
    f64 best = 1.0e300;
    const f64 p[3] = {px, py, pz};
    const f64 d[3] = {dx, dy, dz};
    const f64 c[3] = {cx, cy, cz};
    const f64 h[3] = {hx, hy, hz};
    const uint32_t n[3] = {nx, ny, nz};
    const uint32_t b[3] = {bx, by, bz};
    for (int a = 0; a < 3; ++a) {
        if (astro_abs(d[a]) < 1.0e-15) {
            continue;
        }
        const f64 vs = (2.0 * h[a]) / static_cast<f64>(n[a]);
        const uint32_t i_hi = ((b[a] + 1U) * kMajBlock < n[a])
                                  ? ((b[a] + 1U) * kMajBlock) : n[a];
        const uint32_t i_lo = b[a] * kMajBlock;
        const f64 plane = (c[a] - h[a])
            + static_cast<f64>((d[a] > 0.0) ? i_hi : i_lo) * vs;
        const f64 dt = (plane - p[a]) / d[a];
        if (dt > 0.0 && dt < best) {
            best = dt;
        }
    }
    return best;
}

[[nodiscard]] __device__ __forceinline__ uint32_t
volrt_pos_occ_idx(const f64 px, const f64 py, const f64 pz,
                  const f64 cx, const f64 cy, const f64 cz,
                  const f64 hx, const f64 hy, const f64 hz,
                  const uint32_t nx, const uint32_t ny, const uint32_t nz,
                  uint32_t& bx_o, uint32_t& by_o, uint32_t& bz_o)
{
    const uint32_t vx = volrt_clamp_u32(
        0.5 * ((px - cx) / hx + 1.0) * static_cast<f64>(nx),
        (nx > 0U) ? (nx - 1U) : 0U);
    const uint32_t vy = volrt_clamp_u32(
        0.5 * ((py - cy) / hy + 1.0) * static_cast<f64>(ny),
        (ny > 0U) ? (ny - 1U) : 0U);
    const uint32_t vz = volrt_clamp_u32(
        0.5 * ((pz - cz) / hz + 1.0) * static_cast<f64>(nz),
        (nz > 0U) ? (nz - 1U) : 0U);
    bx_o = vx / kMajBlock;
    by_o = vy / kMajBlock;
    bz_o = vz / kMajBlock;
    const uint32_t bnx = (nx + kMajBlock - 1U) / kMajBlock;
    const uint32_t bny = (ny + kMajBlock - 1U) / kMajBlock;
    return bx_o + bnx * (by_o + bny * bz_o);
}

}  // namespace atome_astro

/*@
  context_everywhere width > 0 && height > 0 && tile_h > 0
                  && blockDim.x == 256;
  requires \pointer(in_kappa, in_vox, read)
        && \pointer(in_jr, in_vox, read)
        && \pointer(in_jg, in_vox, read)
        && \pointer(in_jb, in_vox, read)
        && \pointer(in_occ, in_blk, read)
        && \pointer(out_kappa, out_vox, read)
        && \pointer(out_jr, out_vox, read)
        && \pointer(out_jg, out_vox, read)
        && \pointer(out_jb, out_vox, read)
        && \pointer(out_occ, out_blk, read)
        && \pointer(cam_f64, 16, read)
        && \pointer(grid_f64, 15, read)
        && \pointer(grid_u32, 6, read)
        && \pointer(out_r, width * tile_h, write)
        && \pointer(out_g, width * tile_h, write)
        && \pointer(out_b, width * tile_h, write)
        && \pointer(out_tau_r, width * tile_h, write)
        && \pointer(out_tau_g, width * tile_h, write)
        && \pointer(out_tau_b, width * tile_h, write);
  ensures each thread i < width * tile_h writes disjoint slot i with 0 races;
@*/
extern "C" __global__
__launch_bounds__(256, 1) void galaxy_volrt_render_nested(
    const atome_astro::uint32_t* __restrict__ in_kappa,
    const atome_astro::uint32_t* __restrict__ in_jr,
    const atome_astro::uint32_t* __restrict__ in_jg,
    const atome_astro::uint32_t* __restrict__ in_jb,
    const atome_astro::uint32_t* __restrict__ in_occ,
    const atome_astro::uint32_t* __restrict__ out_kappa,
    const atome_astro::uint32_t* __restrict__ out_jr,
    const atome_astro::uint32_t* __restrict__ out_jg,
    const atome_astro::uint32_t* __restrict__ out_jb,
    const atome_astro::uint32_t* __restrict__ out_occ,
    const atome_astro::f64* __restrict__ cam_f64,
    const atome_astro::f64* __restrict__ grid_f64,
    const atome_astro::uint32_t* __restrict__ grid_u32,
    atome_astro::f64* __restrict__ out_r,
    atome_astro::f64* __restrict__ out_g,
    atome_astro::f64* __restrict__ out_b,
    atome_astro::f64* __restrict__ out_tau_r,
    atome_astro::f64* __restrict__ out_tau_g,
    atome_astro::f64* __restrict__ out_tau_b,
    const atome_astro::uint32_t width,
    const atome_astro::uint32_t height,
    const atome_astro::uint32_t y0,
    const atome_astro::uint32_t tile_h,
    const atome_astro::uint64_t seed)
{
    const atome_astro::uint32_t idx = blockIdx.x * 256U + threadIdx.x;
    const atome_astro::uint32_t n_px = width * tile_h;
    if (idx >= n_px || width == 0U || height == 0U) {
        return;
    }
    const atome_astro::uint32_t ly = idx / width;
    const atome_astro::uint32_t lx = idx % width;
    const atome_astro::uint32_t gy = y0 + ly;

    const atome_astro::f64 ndc_x =
        (2.0 * (static_cast<atome_astro::f64>(lx) + 0.5)
         / static_cast<atome_astro::f64>(width)) - 1.0;
    const atome_astro::f64 ndc_y =
        1.0 - (2.0 * (static_cast<atome_astro::f64>(gy) + 0.5)
               / static_cast<atome_astro::f64>(height));
    const atome_astro::f64 half_w = atome_astro::ro_load(cam_f64 + 12);
    const atome_astro::f64 half_h = atome_astro::ro_load(cam_f64 + 13);
    const atome_astro::f64 raw_dx = atome_astro::ro_load(cam_f64 + 3)
        + ndc_x * half_w * atome_astro::ro_load(cam_f64 + 6)
        + ndc_y * half_h * atome_astro::ro_load(cam_f64 + 9);
    const atome_astro::f64 raw_dy = atome_astro::ro_load(cam_f64 + 4)
        + ndc_x * half_w * atome_astro::ro_load(cam_f64 + 7)
        + ndc_y * half_h * atome_astro::ro_load(cam_f64 + 10);
    const atome_astro::f64 raw_dz = atome_astro::ro_load(cam_f64 + 5)
        + ndc_x * half_w * atome_astro::ro_load(cam_f64 + 8)
        + ndc_y * half_h * atome_astro::ro_load(cam_f64 + 11);
    const atome_astro::f64 dl_raw = atome_astro::astro_sqrt(
        raw_dx * raw_dx + raw_dy * raw_dy + raw_dz * raw_dz);
    const atome_astro::f64 dl = (dl_raw > 1.0e-12) ? dl_raw : 1.0e-12;
    const atome_astro::f64 dx = raw_dx / dl;
    const atome_astro::f64 dy = raw_dy / dl;
    const atome_astro::f64 dz = raw_dz / dl;

    atome_astro::f64 tmin = -1.0e300;
    atome_astro::f64 tmax = 1.0e300;
    bool hit = atome_astro::volrt_slab_axis(
                   atome_astro::ro_load(cam_f64 + 0), dx,
                   atome_astro::ro_load(grid_f64 + 0),
                   atome_astro::ro_load(grid_f64 + 6), tmin, tmax)
            && atome_astro::volrt_slab_axis(
                   atome_astro::ro_load(cam_f64 + 1), dy,
                   atome_astro::ro_load(grid_f64 + 1),
                   atome_astro::ro_load(grid_f64 + 7), tmin, tmax)
            && atome_astro::volrt_slab_axis(
                   atome_astro::ro_load(cam_f64 + 2), dz,
                   atome_astro::ro_load(grid_f64 + 2),
                   atome_astro::ro_load(grid_f64 + 8), tmin, tmax);
    if (!hit || tmin > tmax || tmax <= 0.0) {
        out_r[idx] = 0.0; out_g[idx] = 0.0; out_b[idx] = 0.0;
        out_tau_r[idx] = 0.0; out_tau_g[idx] = 0.0; out_tau_b[idx] = 0.0;
        return;
    }
    const atome_astro::f64 t0 = (tmin > 0.0) ? tmin : 0.0;
    const atome_astro::f64 max_dist = atome_astro::ro_load(cam_f64 + 14);
    const atome_astro::f64 t_end = (tmax < max_dist) ? tmax : max_dist;

    atome_astro::f64 it0 = -1.0e300;
    atome_astro::f64 it1 = 1.0e300;
    const bool ihit = atome_astro::volrt_slab_axis(
                          atome_astro::ro_load(cam_f64 + 0), dx,
                          atome_astro::ro_load(grid_f64 + 0),
                          atome_astro::ro_load(grid_f64 + 3), it0, it1)
                   && atome_astro::volrt_slab_axis(
                          atome_astro::ro_load(cam_f64 + 1), dy,
                          atome_astro::ro_load(grid_f64 + 1),
                          atome_astro::ro_load(grid_f64 + 4), it0, it1)
                   && atome_astro::volrt_slab_axis(
                          atome_astro::ro_load(cam_f64 + 2), dz,
                          atome_astro::ro_load(grid_f64 + 2),
                          atome_astro::ro_load(grid_f64 + 5), it0, it1);
    const atome_astro::f64 t_in_enter =
        (ihit && it0 <= it1 && it1 > 0.0 && it0 > t0) ? it0 : -1.0;

    atome_astro::uint64_t rng = seed
        ^ (static_cast<atome_astro::uint64_t>(gy) * 0x9E3779B97F4A7C15ULL)
        ^ static_cast<atome_astro::uint64_t>(lx);

    const atome_astro::f64 t_nudge = t0 + 1.0e-6;
    atome_astro::f64 t = (t_nudge < t_end) ? t_nudge : t_end;
    atome_astro::f64 rr = 0.0, rg = 0.0, rb = 0.0;
    atome_astro::f64 tau0 = 0.0, tau1 = 0.0, tau2 = 0.0;

    for (atome_astro::uint32_t s_i = 0U; s_i < atome_astro::kMaxTrackStep;
         ++s_i) {
        if (t >= t_end) {
            break;
        }
        const atome_astro::f64 px = atome_astro::ro_load(cam_f64 + 0) + t * dx;
        const atome_astro::f64 py = atome_astro::ro_load(cam_f64 + 1) + t * dy;
        const atome_astro::f64 pz = atome_astro::ro_load(cam_f64 + 2) + t * dz;
        const atome_astro::f64 cx = atome_astro::ro_load(grid_f64 + 0);
        const atome_astro::f64 cy = atome_astro::ro_load(grid_f64 + 1);
        const atome_astro::f64 cz = atome_astro::ro_load(grid_f64 + 2);
        const atome_astro::f64 ihx = atome_astro::ro_load(grid_f64 + 3);
        const atome_astro::f64 ihy = atome_astro::ro_load(grid_f64 + 4);
        const atome_astro::f64 ihz = atome_astro::ro_load(grid_f64 + 5);
        const atome_astro::f64 mx = atome_astro::astro_abs((px - cx) / ihx);
        const atome_astro::f64 my = atome_astro::astro_abs((py - cy) / ihy);
        const atome_astro::f64 mz = atome_astro::astro_abs((pz - cz) / ihz);
        const atome_astro::f64 mxy = (mx > my) ? mx : my;
        const atome_astro::f64 m_norm = (mxy > mz) ? mxy : mz;

        atome_astro::uint32_t obx = 0U, oby = 0U, obz = 0U;
        const atome_astro::uint32_t out_bi = atome_astro::volrt_pos_occ_idx(
            px, py, pz, cx, cy, cz,
            atome_astro::ro_load(grid_f64 + 6),
            atome_astro::ro_load(grid_f64 + 7),
            atome_astro::ro_load(grid_f64 + 8),
            atome_astro::ro_load(grid_u32 + 3),
            atome_astro::ro_load(grid_u32 + 4),
            atome_astro::ro_load(grid_u32 + 5),
            obx, oby, obz);
        const atome_astro::uint32_t out_occ_v =
            atome_astro::ro_load(out_occ + out_bi);
        atome_astro::uint32_t ibx = 0U, iby = 0U, ibz = 0U;
        atome_astro::uint32_t in_occ_v = 0U;
        if (m_norm > 1.0) {
            if (out_occ_v == 0U) {
                atome_astro::f64 dt_s = atome_astro::volrt_blk_exit_dt(
                    px, py, pz, dx, dy, dz, cx, cy, cz,
                    atome_astro::ro_load(grid_f64 + 6),
                    atome_astro::ro_load(grid_f64 + 7),
                    atome_astro::ro_load(grid_f64 + 8),
                    atome_astro::ro_load(grid_u32 + 3),
                    atome_astro::ro_load(grid_u32 + 4),
                    atome_astro::ro_load(grid_u32 + 5),
                    obx, oby, obz);
                atome_astro::f64 t_exit = t + dt_s;
                if (t_in_enter > t && t_in_enter < t_exit) {
                    t_exit = t_in_enter;
                }
                const atome_astro::f64 t_n = t_exit + 1.0e-5;
                const atome_astro::f64 t_f = t + 1.0e-4;
                const atome_astro::f64 t_adv = (t_n > t_f) ? t_n : t_f;
                t = (t_adv < t_end) ? t_adv : t_end;
                continue;
            }
        } else {
            const atome_astro::uint32_t in_bi = atome_astro::volrt_pos_occ_idx(
                px, py, pz, cx, cy, cz, ihx, ihy, ihz,
                atome_astro::ro_load(grid_u32 + 0),
                atome_astro::ro_load(grid_u32 + 1),
                atome_astro::ro_load(grid_u32 + 2),
                ibx, iby, ibz);
            in_occ_v = atome_astro::ro_load(in_occ + in_bi);
            if (in_occ_v == 0U && out_occ_v == 0U) {
                const atome_astro::f64 di = atome_astro::volrt_blk_exit_dt(
                    px, py, pz, dx, dy, dz, cx, cy, cz, ihx, ihy, ihz,
                    atome_astro::ro_load(grid_u32 + 0),
                    atome_astro::ro_load(grid_u32 + 1),
                    atome_astro::ro_load(grid_u32 + 2),
                    ibx, iby, ibz);
                const atome_astro::f64 do_t = atome_astro::volrt_blk_exit_dt(
                    px, py, pz, dx, dy, dz, cx, cy, cz,
                    atome_astro::ro_load(grid_f64 + 6),
                    atome_astro::ro_load(grid_f64 + 7),
                    atome_astro::ro_load(grid_f64 + 8),
                    atome_astro::ro_load(grid_u32 + 3),
                    atome_astro::ro_load(grid_u32 + 4),
                    atome_astro::ro_load(grid_u32 + 5),
                    obx, oby, obz);
                const atome_astro::f64 dt_s = (di < do_t) ? di : do_t;
                const atome_astro::f64 t_n = t + dt_s + 1.0e-5;
                const atome_astro::f64 t_f = t + 1.0e-4;
                const atome_astro::f64 t_adv = (t_n > t_f) ? t_n : t_f;
                t = (t_adv < t_end) ? t_adv : t_end;
                continue;
            }
        }

        atome_astro::f64 hvox = 0.0;
        atome_astro::f64 k_raw = 0.0, jrv = 0.0, jgv = 0.0, jbv = 0.0;
        bool got_in = false;
        bool got_out = false;
#ifdef __CUDACC__
#pragma unroll 1
#endif
        for (int lvl = 0; lvl < 2; ++lvl) {
            const bool want = (lvl == 0) ? (m_norm <= 1.0)
                                         : (!got_in || m_norm > 0.82);
            if (!want) {
                continue;
            }
            const atome_astro::f64 shx =
                atome_astro::ro_load(grid_f64 + ((lvl == 0) ? 3 : 6));
            const atome_astro::f64 shy =
                atome_astro::ro_load(grid_f64 + ((lvl == 0) ? 4 : 7));
            const atome_astro::f64 shz =
                atome_astro::ro_load(grid_f64 + ((lvl == 0) ? 5 : 8));
            const atome_astro::uint32_t snx =
                atome_astro::ro_load(grid_u32 + ((lvl == 0) ? 0 : 3));
            const atome_astro::uint32_t sny =
                atome_astro::ro_load(grid_u32 + ((lvl == 0) ? 1 : 4));
            const atome_astro::uint32_t snz =
                atome_astro::ro_load(grid_u32 + ((lvl == 0) ? 2 : 5));
            const atome_astro::uint32_t occ_v =
                (lvl == 0) ? in_occ_v : out_occ_v;
            atome_astro::f64 sk = 0.0, sr = 0.0, sg = 0.0, sb = 0.0;
            atome_astro::f64 sh = 0.0;
            bool ok = false;
            if (occ_v == 0U) {
                const atome_astro::f64 arx = (px - cx) / shx;
                const atome_astro::f64 ary = (py - cy) / shy;
                const atome_astro::f64 arz = (pz - cz) / shz;
                if (arx >= -1.0 && arx <= 1.0 && ary >= -1.0 && ary <= 1.0
                    && arz >= -1.0 && arz <= 1.0) {
                    const atome_astro::f64 vx =
                        (2.0 * shx) / static_cast<atome_astro::f64>(snx);
                    const atome_astro::f64 vy =
                        (2.0 * shy) / static_cast<atome_astro::f64>(sny);
                    const atome_astro::f64 vz =
                        (2.0 * shz) / static_cast<atome_astro::f64>(snz);
                    sh = (vx < vy) ? ((vx < vz) ? vx : vz)
                                   : ((vy < vz) ? vy : vz);
                    ok = true;
                }
            } else {
                const atome_astro::uint32_t* pk =
                    (lvl == 0) ? in_kappa : out_kappa;
                const atome_astro::uint32_t* pr = (lvl == 0) ? in_jr : out_jr;
                const atome_astro::uint32_t* pg = (lvl == 0) ? in_jg : out_jg;
                const atome_astro::uint32_t* pb = (lvl == 0) ? in_jb : out_jb;
                ok = atome_astro::volrt_sample_trilinear(
                    pk, pr, pg, pb, px, py, pz, cx, cy, cz,
                    shx, shy, shz, snx, sny, snz, sk, sr, sg, sb, sh);
            }
            if (lvl == 0 && ok) {
                got_in = true;
                k_raw = sk; jrv = sr; jgv = sg; jbv = sb; hvox = sh;
            } else if (lvl == 1 && ok) {
                got_out = true;
                if (got_in) {
                    const atome_astro::f64 tt = atome_astro::astro_clamp(
                        (m_norm - 0.82) / 0.18, 0.0, 1.0);
                    const atome_astro::f64 wo = tt * tt * (3.0 - 2.0 * tt);
                    const atome_astro::f64 wi = 1.0 - wo;
                    k_raw = wi * k_raw + wo * sk;
                    jrv = wi * jrv + wo * sr;
                    jgv = wi * jgv + wo * sg;
                    jbv = wi * jbv + wo * sb;
                    hvox = wi * hvox + wo * sh;
                } else {
                    k_raw = sk; jrv = sr; jgv = sg; jbv = sb; hvox = sh;
                }
            }
        }
        if (!got_in && !got_out) {
            break;
        }
        const atome_astro::f64 df_gain = atome_astro::ro_load(grid_f64 + 9);
        const atome_astro::f64 cm_gain = atome_astro::ro_load(grid_f64 + 10);
        const atome_astro::f64 d_scale = atome_astro::ro_load(grid_f64 + 11);
        const atome_astro::f64 ext_r = atome_astro::ro_load(grid_f64 + 12);
        const atome_astro::f64 ext_g = atome_astro::ro_load(grid_f64 + 13);
        const atome_astro::f64 ext_b = atome_astro::ro_load(grid_f64 + 14);
        atome_astro::f64 kv = 0.0;
        if (k_raw > 0.0) {
            atome_astro::f64 kf = k_raw;
            if (df_gain == 1.0) {
                kf = k_raw * atome_astro::volrt_dust_filament_mod(px, py, pz);
            } else if (df_gain > 0.0) {
                const atome_astro::f64 rf =
                    atome_astro::volrt_dust_filament_mod(px, py, pz);
                const atome_astro::f64 fm = 1.0 + df_gain * (rf - 1.0);
                kf = k_raw * ((fm > 0.05) ? fm : 0.05);
            }
            if (d_scale == 1.0) {
                kv = kf;
            } else {
                kv = kf * ((d_scale > 0.0) ? d_scale : 0.0);
            }
        }
        const atome_astro::f64 j_sum = jrv + jgv + jbv;
        if (j_sum > 0.0 && cm_gain > 0.0) {
            const atome_astro::f64 arm_wt = atome_astro::astro_clamp(
                ((jbv - 0.96 * jrv) / (j_sum + 1.0e-6)) * 2.6, 0.0, 1.0);
            const atome_astro::f64 sc_raw =
                atome_astro::volrt_star_cloud_mod(px, py, pz);
            const atome_astro::f64 sc_mod =
                (cm_gain == 1.0) ? (1.0 + arm_wt * (sc_raw - 1.0))
                                 : (1.0 + arm_wt * cm_gain * (sc_raw - 1.0));
            jrv = jrv * sc_mod;
            jgv = jgv * sc_mod;
            jbv = jbv * sc_mod;
        }
        const atome_astro::f64 rem = t_end - t;
        const atome_astro::f64 step_fac = (k_raw > 0.015) ? 0.30 : 0.55;
        const atome_astro::f64 h55 = hvox * step_fac;
        const atome_astro::f64 st0 = (h55 < rem) ? h55 : rem;
        const atome_astro::f64 step = (st0 > 1.0e-4) ? st0 : 1.0e-4;
        const atome_astro::f64 tr0 = atome_astro::astro_exp(-tau0);
        const atome_astro::f64 tr1 = atome_astro::astro_exp(-tau1);
        const atome_astro::f64 tr2 = atome_astro::astro_exp(-tau2);
        const atome_astro::f64 dtau0 = kv * ext_r * step;
        const atome_astro::f64 dtau1 = kv * ext_g * step;
        const atome_astro::f64 dtau2 = kv * ext_b * step;
        const atome_astro::f64 att0 =
            (dtau0 > 1.0e-6) ? ((1.0 - atome_astro::astro_exp(-dtau0)) / dtau0)
                             : (1.0 - 0.5 * dtau0);
        const atome_astro::f64 att1 =
            (dtau1 > 1.0e-6) ? ((1.0 - atome_astro::astro_exp(-dtau1)) / dtau1)
                             : (1.0 - 0.5 * dtau1);
        const atome_astro::f64 att2 =
            (dtau2 > 1.0e-6) ? ((1.0 - atome_astro::astro_exp(-dtau2)) / dtau2)
                             : (1.0 - 0.5 * dtau2);
        rr += tr0 * jrv * step * att0;
        rg += tr1 * jgv * step * att1;
        rb += tr2 * jbv * step * att2;
        if (kv > 1.0e-5) {
            const atome_astro::f64 u = atome_astro::volrt_splitmix_f64(rng);
            const atome_astro::f64 scat_w =
                atome_astro::kAlbedo * 0.10 * (0.85 + 0.15 * u)
                * atome_astro::astro_exp(-0.55 * tau1);
            rr += tr0 * jrv * step * att0
                  * (1.0 - atome_astro::astro_exp(-dtau0)) * scat_w * 0.55;
            rg += tr1 * jgv * step * att1
                  * (1.0 - atome_astro::astro_exp(-dtau1)) * scat_w * 0.80;
            rb += tr2 * jbv * step * att2
                  * (1.0 - atome_astro::astro_exp(-dtau2)) * scat_w * 1.25;
        }
        tau0 += dtau0;
        tau1 += dtau1;
        tau2 += dtau2;
        if (tau0 > 18.0 && tau1 > 18.0 && tau2 > 18.0) {
            break;
        }
        t += step;
    }

    const atome_astro::f64 exposure = atome_astro::ro_load(cam_f64 + 15);
    out_r[idx] = rr * exposure;
    out_g[idx] = rg * exposure;
    out_b[idx] = rb * exposure;
    out_tau_r[idx] = tau0;
    out_tau_g[idx] = tau1;
    out_tau_b[idx] = tau2;
}


// - kernel 5: 1-voxel-padded 8x8x8 occupancy mask                         - //

/*@
  context_everywhere n_blocks > 0 && blockDim.x == 256;
  requires \pointer(kappa, gnx*gny*gnz, read)
        && \pointer(jr, gnx*gny*gnz, read)
        && \pointer(jg, gnx*gny*gnz, read)
        && \pointer(jb, gnx*gny*gnz, read)
        && \pointer(occ_out, n_blocks, write);
  ensures writes 1 iff any voxel in 1-padded 8x8x8 block has value > 0;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void galaxy_volrt_occ_mask(
    const atome_astro::uint32_t* __restrict__ kappa,
    const atome_astro::uint32_t* __restrict__ jr,
    const atome_astro::uint32_t* __restrict__ jg,
    const atome_astro::uint32_t* __restrict__ jb,
    atome_astro::uint32_t* __restrict__ occ_out,
    const atome_astro::uint32_t gnx,
    const atome_astro::uint32_t gny,
    const atome_astro::uint32_t gnz,
    const atome_astro::uint32_t bnx,
    const atome_astro::uint32_t bny,
    const atome_astro::uint32_t n_blocks)
{
    using atome_astro::uint32_t;
    const uint32_t bi = blockIdx.x * 256U + threadIdx.x;
    if (bi >= n_blocks || bnx == 0U || bny == 0U) {
        return;
    }
    const uint32_t bx = bi % bnx;
    const uint32_t rem = bi / bnx;
    const uint32_t by = rem % bny;
    const uint32_t bz = rem / bny;
    const uint32_t bx0 = bx * atome_astro::kMajBlock;
    const uint32_t by0 = by * atome_astro::kMajBlock;
    const uint32_t bz0 = bz * atome_astro::kMajBlock;
    const uint32_t x0 = (bx0 > 0U) ? (bx0 - 1U) : 0U;
    const uint32_t y0 = (by0 > 0U) ? (by0 - 1U) : 0U;
    const uint32_t z0 = (bz0 > 0U) ? (bz0 - 1U) : 0U;
    const uint32_t x1 = (bx0 + atome_astro::kMajBlock + 1U < gnx)
                            ? (bx0 + atome_astro::kMajBlock + 1U) : gnx;
    const uint32_t y1 = (by0 + atome_astro::kMajBlock + 1U < gny)
                            ? (by0 + atome_astro::kMajBlock + 1U) : gny;
    const uint32_t z1 = (bz0 + atome_astro::kMajBlock + 1U < gnz)
                            ? (bz0 + atome_astro::kMajBlock + 1U) : gnz;
    uint32_t occ = 0U;
    for (uint32_t z = z0; z < z1 && occ == 0U; ++z) {
        for (uint32_t y = y0; y < y1 && occ == 0U; ++y) {
            for (uint32_t x = x0; x < x1; ++x) {
                const uint32_t fl = x + gnx * (y + gny * z);
                const atome_astro::f32 kv = atome_astro::astro_bits_to_f32(
                    atome_astro::ro_load(kappa + fl));
                const atome_astro::f32 rv = atome_astro::astro_bits_to_f32(
                    atome_astro::ro_load(jr + fl));
                const atome_astro::f32 gv = atome_astro::astro_bits_to_f32(
                    atome_astro::ro_load(jg + fl));
                const atome_astro::f32 bv = atome_astro::astro_bits_to_f32(
                    atome_astro::ro_load(jb + fl));
                if (kv > 0.0F || rv > 0.0F || gv > 0.0F || bv > 0.0F) {
                    occ = 1U;
                    break;
                }
            }
        }
    }
    occ_out[bi] = occ;
}


// - kernel 6: gpu deep-field sky + perimeter spikes + packed f32          - //

namespace atome_astro {

[[nodiscard]] __device__ __forceinline__ uint64_t
volrt_sky_hash(uint64_t x)
{
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

[[nodiscard]] __device__ __forceinline__ f64
volrt_sky_u01(const uint64_t h)
{
    return astro_bits_to_f64(0x3FF0000000000000ULL | (h >> 12U)) - 1.0;
}

__device__ __forceinline__ void
volrt_sky_project(const f64 dx, const f64 dy, const f64 dz,
                  uint64_t& face, f64& u, f64& v)
{
    const f64 ax = astro_abs(dx);
    const f64 ay = astro_abs(dy);
    const f64 az = astro_abs(dz);
    if (ax >= ay && ax >= az) {
        if (dx >= 0.0) {
            face = 0ULL; u = -dz / ax; v = -dy / ax;
        } else {
            face = 1ULL; u = dz / ax; v = -dy / ax;
        }
    } else if (ay >= az) {
        if (dy >= 0.0) {
            face = 2ULL; u = dx / ay; v = dz / ay;
        } else {
            face = 3ULL; u = dx / ay; v = -dz / ay;
        }
    } else if (dz >= 0.0) {
        face = 4ULL; u = dx / az; v = -dy / az;
    } else {
        face = 5ULL; u = -dx / az; v = -dy / az;
    }
}

__device__ __forceinline__ void
volrt_sky_unproject(const uint64_t face, const f64 u, const f64 v,
                    f64& ox, f64& oy, f64& oz)
{
    f64 rx = 0.0, ry = 0.0, rz = 0.0;
    if (face == 0ULL) {
        rx = 1.0; ry = -v; rz = -u;
    } else if (face == 1ULL) {
        rx = -1.0; ry = -v; rz = u;
    } else if (face == 2ULL) {
        rx = u; ry = 1.0; rz = v;
    } else if (face == 3ULL) {
        rx = u; ry = -1.0; rz = -v;
    } else if (face == 4ULL) {
        rx = u; ry = -v; rz = 1.0;
    } else {
        rx = -u; ry = -v; rz = -1.0;
    }
    const f64 rl = astro_sqrt(rx * rx + ry * ry + rz * rz);
    const f64 inv = 1.0 / ((rl > 1.0e-12) ? rl : 1.0e-12);
    ox = rx * inv; oy = ry * inv; oz = rz * inv;
}

__device__ __forceinline__ void
volrt_sky_star_layer(const f64 dx, const f64 dy, const f64 dz,
                     const uint64_t face, const f64 u, const f64 v,
                     const uint32_t grid_n, const f64 prob,
                     const f64 sigma_rad, const f64 gain,
                     const uint64_t seed,
                     f64& or_, f64& og, f64& ob)
{
    const f64 gn_f = static_cast<f64>(grid_n);
    const uint32_t max_i = (grid_n > 0U) ? (grid_n - 1U) : 0U;
    const uint32_t ix0 = volrt_clamp_u32(0.5 * (u + 1.0) * gn_f, max_i);
    const uint32_t iy0 = volrt_clamp_u32(0.5 * (v + 1.0) * gn_f, max_i);
    const f64 inv_2s2 = 0.5 / (sigma_rad * sigma_rad);
    const f64 max_ch2 = 16.0 * sigma_rad * sigma_rad;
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
            const uint64_t key = (face << 40U)
                ^ (static_cast<uint64_t>(ix) << 20U)
                ^ static_cast<uint64_t>(iy) ^ seed;
            if (volrt_sky_u01(volrt_sky_hash(key)) >= prob) {
                continue;
            }
            const uint64_t h1 = volrt_sky_hash(key + 0x9E3779B97F4A7C15ULL);
            const uint64_t h2 = volrt_sky_hash(key + 0x3C6EF372FE94F82AULL);
            const f64 cx = 0.14 + 0.72 * volrt_sky_u01(h1);
            const f64 cy = 0.14 + 0.72 * volrt_sky_u01(h2);
            const f64 su = 2.0 * (static_cast<f64>(ix) + cx) / gn_f - 1.0;
            const f64 sv = 2.0 * (static_cast<f64>(iy) + cy) / gn_f - 1.0;
            f64 sx = 0.0, sy = 0.0, sz = 0.0;
            volrt_sky_unproject(face, su, sv, sx, sy, sz);
            const f64 rx = dx - sx, ry = dy - sy, rz = dz - sz;
            const f64 ch2 = rx * rx + ry * ry + rz * rz;
            if (ch2 >= max_ch2) {
                continue;
            }
            const uint64_t h3 = volrt_sky_hash(h1 ^ h2);
            const f64 ub = volrt_sky_u01(h3);
            const f64 mag = gain * (0.18 + 1.85 * ub * ub * ub);
            const f64 wt = astro_exp(-ch2 * inv_2s2);
            const f64 tu = volrt_sky_u01(volrt_sky_hash(h3));
            const f64 temp = 3400.0 + 18000.0 * tu * tu;
            f64 tr = 0.0, tg = 0.0, tb = 0.0;
            volrt_planck_chroma_rgb(temp, tr, tg, tb);
            or_ += mag * wt * tr;
            og += mag * wt * tg;
            ob += mag * wt * tb;
        }
    }
}

__device__ __forceinline__ void
volrt_sky_distant_galaxies(const f64 dx, const f64 dy, const f64 dz,
                           const uint64_t face, const f64 u, const f64 v,
                           f64& or_, f64& og, f64& ob)
{
    const uint32_t grid_n = 72U;
    const f64 gn_f = static_cast<f64>(grid_n);
    const uint32_t ix0 = volrt_clamp_u32(0.5 * (u + 1.0) * gn_f, grid_n - 1U);
    const uint32_t iy0 = volrt_clamp_u32(0.5 * (v + 1.0) * gn_f, grid_n - 1U);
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
            const uint64_t key = (face << 40U)
                ^ (static_cast<uint64_t>(ix) << 20U)
                ^ static_cast<uint64_t>(iy) ^ 0x4844465F47414C58ULL;
            if (volrt_sky_u01(volrt_sky_hash(key)) >= 0.045) {
                continue;
            }
            const uint64_t h1 = volrt_sky_hash(key + 0x9E3779B97F4A7C15ULL);
            const uint64_t h2 = volrt_sky_hash(h1);
            const uint64_t h3 = volrt_sky_hash(h2);
            const f64 cx = 0.22 + 0.56 * volrt_sky_u01(h1);
            const f64 cy = 0.22 + 0.56 * volrt_sky_u01(h2);
            const f64 su = 2.0 * (static_cast<f64>(ix) + cx) / gn_f - 1.0;
            const f64 sv = 2.0 * (static_cast<f64>(iy) + cy) / gn_f - 1.0;
            f64 gx = 0.0, gy = 0.0, gz = 0.0;
            volrt_sky_unproject(face, su, sv, gx, gy, gz);
            const f64 rx = dx - gx, ry = dy - gy, rz = dz - gz;
            const f64 ch2 = rx * rx + ry * ry + rz * rz;
            if (ch2 >= 1.2e-5) {
                continue;
            }
            f64 t1x = 0.0, t1y = 0.0, t1z = 0.0;
            if (astro_abs(gy) < 0.9) {
                const f64 bx = -gz, bz = gx;
                const f64 inv = 1.0 / astro_sqrt(bx * bx + bz * bz);
                t1x = bx * inv; t1y = 0.0; t1z = bz * inv;
            } else {
                const f64 by = gz, bz = -gy;
                const f64 inv = 1.0 / astro_sqrt(by * by + bz * bz);
                t1x = 0.0; t1y = by * inv; t1z = bz * inv;
            }
            const f64 t2x = gy * t1z - gz * t1y;
            const f64 t2y = gz * t1x - gx * t1z;
            const f64 t2z = gx * t1y - gy * t1x;
            const f64 px = rx * t1x + ry * t1y + rz * t1z;
            const f64 py = rx * t2x + ry * t2y + rz * t2z;
            const f64 ang = kTau * volrt_sky_u01(h3);
            const f64 sa = astro_sin(ang), ca = astro_cos(ang);
            const f64 q = 0.28 + 0.45 * volrt_sky_u01(volrt_sky_hash(h3));
            const f64 rg =
                4.2e-4 + 4.8e-4 * volrt_sky_u01(volrt_sky_hash(h3 + 7ULL));
            const f64 ux = px * ca - py * sa;
            const f64 uy = (px * sa + py * ca) / q;
            const f64 nr = astro_sqrt(ux * ux + uy * uy) / rg;
            if (nr > 4.2) {
                continue;
            }
            const f64 prof = 0.35 * astro_exp(-nr)
                           + 0.65 * astro_exp(-3.6 * nr);
            const f64 mag =
                (0.09 + 0.16 * volrt_sky_u01(volrt_sky_hash(h3 + 19ULL)))
                * prof;
            const bool warm =
                volrt_sky_u01(volrt_sky_hash(h3 + 31ULL)) < 0.60;
            or_ += mag * (warm ? 1.00 : 0.76);
            og += mag * (warm ? 0.84 : 0.86);
            ob += mag * (warm ? 0.62 : 1.00);
        }
    }
}

}  // namespace atome_astro

/*@
  context_everywhere width > 0 && height > 0 && tile_h > 0
                  && blockDim.x == 256;
  requires \pointer(in_r, width * tile_h, read)
        && \pointer(in_g, width * tile_h, read)
        && \pointer(in_b, width * tile_h, read)
        && \pointer(in_tr, width * tile_h, read)
        && \pointer(in_tg, width * tile_h, read)
        && \pointer(in_tb, width * tile_h, read)
        && \pointer(cam_f64, 16, read)
        && \pointer(out_rgb_u32, 3 * width * tile_h, write);
  ensures writes packed f32 RGB with deep-field sky and perimeter spikes;
@*/
extern "C" __global__
__launch_bounds__(256, 2) void galaxy_volrt_composite_sky_f32(
    const atome_astro::f64* __restrict__ in_r,
    const atome_astro::f64* __restrict__ in_g,
    const atome_astro::f64* __restrict__ in_b,
    const atome_astro::f64* __restrict__ in_tr,
    const atome_astro::f64* __restrict__ in_tg,
    const atome_astro::f64* __restrict__ in_tb,
    const atome_astro::f64* __restrict__ cam_f64,
    atome_astro::uint32_t* __restrict__ out_rgb_u32,
    const atome_astro::uint32_t width,
    const atome_astro::uint32_t height,
    const atome_astro::uint32_t y0,
    const atome_astro::uint32_t tile_h,
    const atome_astro::uint32_t show_bg,
    const atome_astro::f64 spike_scale,
    const atome_astro::uint64_t seed)
{
    using atome_astro::f64;
    using atome_astro::uint32_t;
    using atome_astro::uint64_t;
    const uint32_t idx = blockIdx.x * 256U + threadIdx.x;
    const uint32_t n_px = width * tile_h;
    if (idx >= n_px || width == 0U || height == 0U) {
        return;
    }
    f64 r = atome_astro::ro_load(in_r + idx);
    f64 g = atome_astro::ro_load(in_g + idx);
    f64 b = atome_astro::ro_load(in_b + idx);
    if (show_bg != 0U) {
        const uint32_t ly = idx / width;
        const uint32_t lx = idx % width;
        const uint32_t gy = y0 + ly;
        const f64 expv = atome_astro::ro_load(cam_f64 + 15);
        const f64 w_f = static_cast<f64>(width);
        const f64 h_f = static_cast<f64>(height);
        const f64 ndc_x = (2.0 * (static_cast<f64>(lx) + 0.5) / w_f) - 1.0;
        const f64 ndc_y = 1.0 - (2.0 * (static_cast<f64>(gy) + 0.5) / h_f);
        const f64 hw = atome_astro::ro_load(cam_f64 + 12);
        const f64 hh = atome_astro::ro_load(cam_f64 + 13);
        const f64 rdx = atome_astro::ro_load(cam_f64 + 3)
            + ndc_x * hw * atome_astro::ro_load(cam_f64 + 6)
            + ndc_y * hh * atome_astro::ro_load(cam_f64 + 9);
        const f64 rdy = atome_astro::ro_load(cam_f64 + 4)
            + ndc_x * hw * atome_astro::ro_load(cam_f64 + 7)
            + ndc_y * hh * atome_astro::ro_load(cam_f64 + 10);
        const f64 rdz = atome_astro::ro_load(cam_f64 + 5)
            + ndc_x * hw * atome_astro::ro_load(cam_f64 + 8)
            + ndc_y * hh * atome_astro::ro_load(cam_f64 + 11);
        const f64 dlr = atome_astro::astro_sqrt(
            rdx * rdx + rdy * rdy + rdz * rdz);
        const f64 dl = (dlr > 1.0e-12) ? dlr : 1.0e-12;
        const f64 dx = rdx / dl, dy = rdy / dl, dz = rdz / dl;
        uint64_t face = 0ULL;
        f64 fu = 0.0, fv = 0.0;
        atome_astro::volrt_sky_project(dx, dy, dz, face, fu, fv);
        f64 sr = 0.0005, sg = 0.0007, sb = 0.0012;
        atome_astro::volrt_sky_star_layer(
            dx, dy, dz, face, fu, fv, 96U, 0.22, 4.2e-4, 0.45,
            0xA1B20001ULL, sr, sg, sb);
        atome_astro::volrt_sky_star_layer(
            dx, dy, dz, face, fu, fv, 192U, 0.28, 2.5e-4, 0.28,
            0xA1B20002ULL, sr, sg, sb);
        atome_astro::volrt_sky_star_layer(
            dx, dy, dz, face, fu, fv, 320U, 0.24, 1.6e-4, 0.18,
            0xA1B20003ULL, sr, sg, sb);
        atome_astro::volrt_sky_distant_galaxies(
            dx, dy, dz, face, fu, fv, sr, sg, sb);
        r += sr * atome_astro::astro_exp(-atome_astro::ro_load(in_tr + idx))
             * expv;
        g += sg * atome_astro::astro_exp(-atome_astro::ro_load(in_tg + idx))
             * expv;
        b += sb * atome_astro::astro_exp(-atome_astro::ro_load(in_tb + idx))
             * expv;

        // 2 subtle corner Nancy Grace Roman 12-point diffraction stars.
        const f64 roman_c[6] = {
            0.9335804264972017, 0.7771459614569709, 0.1564344650402309,
            -0.1564344650402309, -0.7771459614569709, -0.9335804264972017
        };
        const f64 roman_s[6] = {
            0.3583679495453003, 0.6293203910498375, 0.9876883405951378,
            0.9876883405951378, 0.6293203910498375, 0.3583679495453003
        };
        const f64 px_c = static_cast<f64>(lx) + 0.5;
        const f64 py_c = static_cast<f64>(gy) + 0.5;
        for (uint32_t si = 0U; si < 2U; ++si) {
            const uint64_t ha = atome_astro::volrt_sky_hash(
                seed ^ (static_cast<uint64_t>(si) * 0x9E3779B97F4A7C15ULL));
            const uint64_t hr = atome_astro::volrt_sky_hash(
                ha + 0xBF58476D1CE4E5B9ULL);
            const uint64_t hm = atome_astro::volrt_sky_hash(
                hr + 0x94D049BB133111EBULL);
            const f64 ang = static_cast<f64>(si) * atome_astro::kPi
                + 0.32 + 0.90 * atome_astro::volrt_sky_u01(ha);
            const f64 rad = 0.42 + 0.06 * atome_astro::volrt_sky_u01(hr);
            const f64 u = atome_astro::astro_clamp(
                0.5 + rad * atome_astro::astro_cos(ang), 0.05, 0.95);
            const f64 v = atome_astro::astro_clamp(
                0.5 + rad * atome_astro::astro_sin(ang), 0.06, 0.94);
            const f64 mag = 0.42 + 0.52 * atome_astro::volrt_sky_u01(hm);
            const f64 sx = u * w_f, sy = v * h_f;
            const f64 csig = (0.52 + 0.25 * mag) * spike_scale;
            const f64 slen = (9.0 + 11.0 * mag) * spike_scale;
            const f64 reach = slen * 1.15;
            const f64 sdx = px_c - sx, sdy = py_c - sy;
            if (atome_astro::astro_abs(sdx) > reach + 1.0
                || atome_astro::astro_abs(sdy) > reach + 1.0) {
                continue;
            }
            const f64 inv_2c = 0.5 / (csig * csig);
            const f64 sw0 = csig * 0.14;
            const f64 sw = (sw0 > 0.26) ? sw0 : 0.26;
            const f64 inv_2w = 0.5 / (sw * sw);
            const f64 inv_dec = 1.0 / (slen * 0.65);
            const f64 r2 = sdx * sdx + sdy * sdy;
            const f64 core = atome_astro::astro_exp(-r2 * inv_2c);
            const f64 halo = 0.03
                * atome_astro::astro_exp(-r2 * inv_2c * 0.12);
            f64 sp_sum = 0.0;
            for (int rk = 0; rk < 6; ++rk) {
                const f64 along = atome_astro::astro_abs(
                    sdx * roman_c[rk] + sdy * roman_s[rk]);
                const f64 perp = atome_astro::astro_abs(
                    -sdx * roman_s[rk] + sdy * roman_c[rk]);
                sp_sum += atome_astro::astro_exp(-(perp * perp) * inv_2w)
                          * atome_astro::astro_exp(-along * inv_dec);
            }
            const f64 sgain = (si == 0U) ? 1.0 : 0.62;
            const f64 tot = (core + halo + 0.11 * sp_sum)
                * (1.5 + 2.4 * mag) * sgain * expv;
            if (tot > 1.0e-6) {
                const f64 pr = (si == 0U) ? 0.86 : 1.00;
                const f64 pg = (si == 0U) ? 0.93 : 0.92;
                const f64 pb = (si == 0U) ? 1.00 : 0.78;
                r += tot * pr;
                g += tot * pg;
                b += tot * pb;
            }
        }
    }
    const uint32_t o = idx * 3U;
    out_rgb_u32[o] = atome_astro::astro_f32_to_bits(static_cast<float>(r));
    out_rgb_u32[o + 1U] =
        atome_astro::astro_f32_to_bits(static_cast<float>(g));
    out_rgb_u32[o + 2U] =
        atome_astro::astro_f32_to_bits(static_cast<float>(b));
}


// - kernel 7: gpu dust optical depth to eye per particle                  - //

namespace atome_astro {

[[nodiscard]] __device__ __forceinline__ f64
volrt_sample_kappa_lvl(const uint32_t* __restrict__ kap,
                       const f64 px, const f64 py, const f64 pz,
                       const f64 cx, const f64 cy, const f64 cz,
                       const f64 hx, const f64 hy, const f64 hz,
                       const uint32_t nx, const uint32_t ny, const uint32_t nz,
                       bool& ok_out)
{
    const f64 rx = (px - cx) / hx;
    const f64 ry = (py - cy) / hy;
    const f64 rz = (pz - cz) / hz;
    if (rx < -1.0 || rx > 1.0 || ry < -1.0 || ry > 1.0
        || rz < -1.0 || rz > 1.0) {
        ok_out = false;
        return 0.0;
    }
    ok_out = true;
    const uint32_t mx = (nx > 0U) ? (nx - 1U) : 0U;
    const uint32_t my = (ny > 0U) ? (ny - 1U) : 0U;
    const uint32_t mz = (nz > 0U) ? (nz - 1U) : 0U;
    const f64 ux = astro_clamp(
        0.5 * (rx + 1.0) * static_cast<f64>(nx) - 0.5,
        0.0, static_cast<f64>(mx));
    const f64 uy = astro_clamp(
        0.5 * (ry + 1.0) * static_cast<f64>(ny) - 0.5,
        0.0, static_cast<f64>(my));
    const f64 uz = astro_clamp(
        0.5 * (rz + 1.0) * static_cast<f64>(nz) - 0.5,
        0.0, static_cast<f64>(mz));
    const uint32_t x0 = static_cast<uint32_t>(ux);
    const uint32_t y0 = static_cast<uint32_t>(uy);
    const uint32_t z0 = static_cast<uint32_t>(uz);
    const uint32_t x1 = (x0 + 1U < mx) ? (x0 + 1U) : mx;
    const uint32_t y1 = (y0 + 1U < my) ? (y0 + 1U) : my;
    const uint32_t z1 = (z0 + 1U < mz) ? (z0 + 1U) : mz;
    const f64 fx = astro_clamp(ux - static_cast<f64>(x0), 0.0, 1.0);
    const f64 fy = astro_clamp(uy - static_cast<f64>(y0), 0.0, 1.0);
    const f64 fz = astro_clamp(uz - static_cast<f64>(z0), 0.0, 1.0);
    const f64 ox = 1.0 - fx, oy = 1.0 - fy, oz = 1.0 - fz;
    f64 acc = 0.0;
    for (uint32_t c = 0U; c < 8U; ++c) {
        const uint32_t cx_i = ((c & 1U) != 0U) ? x1 : x0;
        const uint32_t cy_i = ((c & 2U) != 0U) ? y1 : y0;
        const uint32_t cz_i = ((c & 4U) != 0U) ? z1 : z0;
        const f64 wt = (((c & 1U) != 0U) ? fx : ox)
                     * (((c & 2U) != 0U) ? fy : oy)
                     * (((c & 4U) != 0U) ? fz : oz);
        const uint32_t fl = cx_i + nx * (cy_i + ny * cz_i);
        acc += wt * static_cast<f64>(astro_bits_to_f32(ro_load(kap + fl)));
    }
    return acc;
}

}  // namespace atome_astro

/*@
  context_everywhere n_part > 0 && blockDim.x == 256;
  requires \pointer(pos_x, n_part, read) && \pointer(pos_y, n_part, read)
        && \pointer(pos_z, n_part, read) && \pointer(kind, n_part, read)
        && \pointer(in_kappa, in_vox, read)
        && \pointer(out_kappa, out_vox, read)
        && \pointer(grid_f64, 15, read) && \pointer(grid_u32, 6, read)
        && \pointer(tau_out, n_part, write);
  ensures writes 20-step dust optical depth tau_V per non-DM particle;
@*/
extern "C" __global__
__launch_bounds__(256, 2) void galaxy_volrt_star_attenuate(
    const atome_astro::f64* __restrict__ pos_x,
    const atome_astro::f64* __restrict__ pos_y,
    const atome_astro::f64* __restrict__ pos_z,
    const atome_astro::uint8_t* __restrict__ kind,
    const atome_astro::uint32_t* __restrict__ in_kappa,
    const atome_astro::uint32_t* __restrict__ out_kappa,
    const atome_astro::f64* __restrict__ grid_f64,
    const atome_astro::uint32_t* __restrict__ grid_u32,
    const atome_astro::f64 eye_x,
    const atome_astro::f64 eye_y,
    const atome_astro::f64 eye_z,
    atome_astro::f64* __restrict__ tau_out,
    const atome_astro::uint32_t n_part)
{
    using atome_astro::f64;
    using atome_astro::uint32_t;
    const uint32_t i = blockIdx.x * 256U + threadIdx.x;
    if (i >= n_part) {
        return;
    }
    if (atome_astro::ro_load(kind + i) == 0U) {
        tau_out[i] = 0.0;
        return;
    }
    const f64 ox = atome_astro::ro_load(pos_x + i);
    const f64 oy = atome_astro::ro_load(pos_y + i);
    const f64 oz = atome_astro::ro_load(pos_z + i);
    const f64 vx = eye_x - ox, vy = eye_y - oy, vz = eye_z - oz;
    const f64 dist = atome_astro::astro_sqrt(vx * vx + vy * vy + vz * vz);
    if (dist < 1.0e-6) {
        tau_out[i] = 0.0;
        return;
    }
    const f64 inv = 1.0 / dist;
    const f64 dx = vx * inv, dy = vy * inv, dz = vz * inv;
    const f64 cx = atome_astro::ro_load(grid_f64 + 0);
    const f64 cy = atome_astro::ro_load(grid_f64 + 1);
    const f64 cz = atome_astro::ro_load(grid_f64 + 2);
    const f64 ihx = atome_astro::ro_load(grid_f64 + 3);
    const f64 ihy = atome_astro::ro_load(grid_f64 + 4);
    const f64 ihz = atome_astro::ro_load(grid_f64 + 5);
    const f64 ohx = atome_astro::ro_load(grid_f64 + 6);
    const f64 ohy = atome_astro::ro_load(grid_f64 + 7);
    const f64 ohz = atome_astro::ro_load(grid_f64 + 8);
    f64 t_max = dist;
    const f64 op[3] = {ox, oy, oz};
    const f64 dp[3] = {dx, dy, dz};
    const f64 cp[3] = {cx, cy, cz};
    const f64 hp[3] = {ohx, ohy, ohz};
    for (int a = 0; a < 3; ++a) {
        if (atome_astro::astro_abs(dp[a]) >= 1.0e-12) {
            const f64 bnd = (dp[a] > 0.0) ? (cp[a] + hp[a]) : (cp[a] - hp[a]);
            const f64 th = (bnd - op[a]) / dp[a];
            if (th > 0.0 && th < t_max) {
                t_max = th;
            }
        }
    }
    if (t_max <= 1.0e-5) {
        tau_out[i] = 0.0;
        return;
    }
    const f64 dt = t_max / 20.0;
    f64 tau = 0.0;
    for (uint32_t s = 0U; s < 20U; ++s) {
        const f64 t = (static_cast<f64>(s) + 0.5) * dt;
        const f64 px = ox + t * dx, py = oy + t * dy, pz = oz + t * dz;
        const f64 mx = atome_astro::astro_abs((px - cx) / ihx);
        const f64 my = atome_astro::astro_abs((py - cy) / ihy);
        const f64 mz = atome_astro::astro_abs((pz - cz) / ihz);
        const f64 mxy = (mx > my) ? mx : my;
        const f64 mn = (mxy > mz) ? mxy : mz;
        f64 kr = 0.0;
        bool ok_i = false;
        if (mn <= 1.0) {
            kr = atome_astro::volrt_sample_kappa_lvl(
                in_kappa, px, py, pz, cx, cy, cz, ihx, ihy, ihz,
                atome_astro::ro_load(grid_u32 + 0),
                atome_astro::ro_load(grid_u32 + 1),
                atome_astro::ro_load(grid_u32 + 2), ok_i);
            if (ok_i && mn > 0.82) {
                bool ok_o = false;
                const f64 ko = atome_astro::volrt_sample_kappa_lvl(
                    out_kappa, px, py, pz, cx, cy, cz, ohx, ohy, ohz,
                    atome_astro::ro_load(grid_u32 + 3),
                    atome_astro::ro_load(grid_u32 + 4),
                    atome_astro::ro_load(grid_u32 + 5), ok_o);
                if (ok_o) {
                    const f64 tt = atome_astro::astro_clamp(
                        (mn - 0.82) / 0.18, 0.0, 1.0);
                    const f64 wo = tt * tt * (3.0 - 2.0 * tt);
                    kr = (1.0 - wo) * kr + wo * ko;
                }
            }
        }
        if (!ok_i) {
            bool ok_o = false;
            kr = atome_astro::volrt_sample_kappa_lvl(
                out_kappa, px, py, pz, cx, cy, cz, ohx, ohy, ohz,
                atome_astro::ro_load(grid_u32 + 3),
                atome_astro::ro_load(grid_u32 + 4),
                atome_astro::ro_load(grid_u32 + 5), ok_o);
        }
        if (kr > 0.0) {
            tau += kr * atome_astro::volrt_dust_filament_mod(px, py, pz) * dt;
        }
        if (tau > 16.0) {
            tau = 16.0;
            break;
        }
    }
    tau_out[i] = tau;
}


// - kernel 8: agn cones, doppler jet, and strong lensing arcs             - //

namespace atome_astro {

[[nodiscard]] __device__ __forceinline__ f64
agn_doppler_factor(const f64 gamma, const f64 cos_theta)
{
    const f64 g = astro_clamp(gamma, 1.0, 1.0e4);
    const f64 b2 = 1.0 - 1.0 / (g * g);
    const f64 beta = astro_sqrt((b2 > 0.0) ? b2 : 0.0);
    const f64 ct = astro_clamp(cos_theta, -1.0, 1.0);
    const f64 md = 1.0 / (2.0 * g);
    const f64 d0 = g * (1.0 - beta * ct);
    return 1.0 / ((d0 > md) ? d0 : md);
}

[[nodiscard]] __device__ __forceinline__ f64
agn_torus_tau(const f64 tau_eq, const f64 half_angle, const f64 cos_polar)
{
    if (tau_eq <= 0.0) {
        return 0.0;
    }
    const f64 cp = astro_clamp(astro_abs(cos_polar), 0.0, 1.0);
    const f64 edge = astro_cos(astro_clamp(half_angle, 0.05, 1.50));
    if (cp >= edge || edge <= 1.0e-6) {
        return 0.0;
    }
    const f64 t = astro_clamp(1.0 - cp / edge, 0.0, 1.0);
    return tau_eq * t * t * (3.0 - 2.0 * t);
}

[[nodiscard]] __device__ __forceinline__ f64
agn_filament_wave_cu(const f64 x, const f64 y, const f64 z)
{
    const f64 w1 = astro_sin(x * 1.9 + y * 1.4 - z * 0.7);
    const f64 w2 = astro_cos(y * 2.7 - z * 2.1 + x * 0.9);
    const f64 w3 = astro_sin(z * 3.8 + x * 2.3 - y * 1.8);
    return astro_clamp(0.50 + 0.24 * w1 + 0.16 * w2 + 0.10 * w3, 0.15, 1.35);
}

}  // namespace atome_astro

/*@
  context_everywhere width > 0 && tile_h > 0 && blockDim.x == 256;
  requires \pointer(cam_f64, 16, read)
        && \pointer(agn_f64, 24, read)
        && \pointer(lens_f64, 8, read)
        && \pointer(in_tau_r, width * tile_h, read)
        && \pointer(in_tau_g, width * tile_h, read)
        && \pointer(in_tau_b, width * tile_h, read)
        && \pointer(out_r, width * tile_h, read_write)
        && \pointer(out_g, width * tile_h, read_write)
        && \pointer(out_b, width * tile_h, read_write);
  ensures adds AGN/jet/superwind and lensing arcs per disjoint pixel;
@*/
extern "C" __global__
__launch_bounds__(256, 2) void galaxy_volrt_agn_pass(
    const atome_astro::f64* __restrict__ cam_f64,
    const atome_astro::f64* __restrict__ agn_f64,
    const atome_astro::f64* __restrict__ lens_f64,
    const atome_astro::f64* __restrict__ in_tau_r,
    const atome_astro::f64* __restrict__ in_tau_g,
    const atome_astro::f64* __restrict__ in_tau_b,
    atome_astro::f64* __restrict__ out_r,
    atome_astro::f64* __restrict__ out_g,
    atome_astro::f64* __restrict__ out_b,
    const atome_astro::uint32_t width,
    const atome_astro::uint32_t height,
    const atome_astro::uint32_t y0,
    const atome_astro::uint32_t tile_h)
{
    using atome_astro::f64;
    using atome_astro::uint32_t;
    const uint32_t idx = blockIdx.x * 256U + threadIdx.x;
    const uint32_t n_px = width * tile_h;
    if (idx >= n_px || width == 0U || height == 0U) {
        return;
    }
    const f64 agn_en = atome_astro::ro_load(agn_f64 + 0);
    const f64 lens_en = atome_astro::ro_load(lens_f64 + 0);
    if (agn_en <= 0.0 && lens_en <= 0.0) {
        return;
    }
    const uint32_t ly = idx / width;
    const uint32_t lx = idx % width;
    const uint32_t gy = y0 + ly;
    const f64 ndc_x = (2.0 * (static_cast<f64>(lx) + 0.5)
                       / static_cast<f64>(width)) - 1.0;
    const f64 ndc_y = 1.0 - (2.0 * (static_cast<f64>(gy) + 0.5)
                             / static_cast<f64>(height));
    const f64 ox = atome_astro::ro_load(cam_f64 + 0);
    const f64 oy = atome_astro::ro_load(cam_f64 + 1);
    const f64 oz = atome_astro::ro_load(cam_f64 + 2);
    const f64 fx = atome_astro::ro_load(cam_f64 + 3);
    const f64 fy = atome_astro::ro_load(cam_f64 + 4);
    const f64 fz = atome_astro::ro_load(cam_f64 + 5);
    const f64 rx = atome_astro::ro_load(cam_f64 + 6);
    const f64 ry = atome_astro::ro_load(cam_f64 + 7);
    const f64 rz = atome_astro::ro_load(cam_f64 + 8);
    const f64 ux = atome_astro::ro_load(cam_f64 + 9);
    const f64 uy = atome_astro::ro_load(cam_f64 + 10);
    const f64 uz = atome_astro::ro_load(cam_f64 + 11);
    const f64 hw = atome_astro::ro_load(cam_f64 + 12);
    const f64 hh = atome_astro::ro_load(cam_f64 + 13);
    const f64 max_dist = atome_astro::ro_load(cam_f64 + 14);
    const f64 exposure = atome_astro::ro_load(cam_f64 + 15);
    const f64 rdx = fx + ndc_x * hw * rx + ndc_y * hh * ux;
    const f64 rdy = fy + ndc_x * hw * ry + ndc_y * hh * uy;
    const f64 rdz = fz + ndc_x * hw * rz + ndc_y * hh * uz;
    const f64 dlr = atome_astro::astro_sqrt(rdx * rdx + rdy * rdy + rdz * rdz);
    const f64 dl = (dlr > 1.0e-12) ? dlr : 1.0e-12;
    const f64 dx = rdx / dl, dy = rdy / dl, dz = rdz / dl;

    f64 ar = 0.0, ag = 0.0, ab = 0.0;
    if (agn_en > 0.0) {
        const f64 ax = atome_astro::ro_load(agn_f64 + 1);
        const f64 ay = atome_astro::ro_load(agn_f64 + 2);
        const f64 az = atome_astro::ro_load(agn_f64 + 3);
        const f64 cx = atome_astro::ro_load(agn_f64 + 4);
        const f64 cy = atome_astro::ro_load(agn_f64 + 5);
        const f64 cz = atome_astro::ro_load(agn_f64 + 6);
        const f64 core_lum = atome_astro::ro_load(agn_f64 + 7);
        const f64 tor_tau = atome_astro::ro_load(agn_f64 + 8);
        const f64 tor_ha = atome_astro::ro_load(agn_f64 + 9);
        const f64 cone_lum = atome_astro::ro_load(agn_f64 + 10);
        const f64 cone_len = atome_astro::ro_load(agn_f64 + 11);
        const f64 cone_ha = atome_astro::ro_load(agn_f64 + 12);
        const f64 ca0 = atome_astro::ro_load(agn_f64 + 13);
        const f64 ca1 = atome_astro::ro_load(agn_f64 + 14);
        const f64 ca2 = atome_astro::ro_load(agn_f64 + 15);
        const f64 cb0 = atome_astro::ro_load(agn_f64 + 16);
        const f64 cb1 = atome_astro::ro_load(agn_f64 + 17);
        const f64 cb2 = atome_astro::ro_load(agn_f64 + 18);
        const f64 j_gam = atome_astro::ro_load(agn_f64 + 19);
        const f64 j_alp = atome_astro::ro_load(agn_f64 + 20);
        const f64 j_lum = atome_astro::ro_load(agn_f64 + 21);
        const f64 j_len = atome_astro::ro_load(agn_f64 + 22);
        const f64 l_lum = atome_astro::ro_load(agn_f64 + 23);
        const f64 t0r = atome_astro::ro_load(in_tau_r + idx);
        const f64 t0g = atome_astro::ro_load(in_tau_g + idx);
        const f64 t0b = atome_astro::ro_load(in_tau_b + idx);

        const f64 r_b0 = (cone_len > j_len + 3.0) ? cone_len : (j_len + 3.0);
        const f64 r_b = (r_b0 > 2.0) ? r_b0 : 2.0;
        const f64 ocx = ox - cx, ocy = oy - cy, ocz = oz - cz;
        const f64 b = ocx * dx + ocy * dy + ocz * dz;
        const f64 c = ocx * ocx + ocy * ocy + ocz * ocz - r_b * r_b;
        const f64 disc = b * b - c;
        if (disc > 0.0 && (cone_lum > 0.0 || j_lum > 0.0 || l_lum > 0.0)) {
            const f64 sd = atome_astro::astro_sqrt(disc);
            const f64 t0 = (-b - sd > 0.0) ? (-b - sd) : 0.0;
            const f64 t1 = (-b + sd < max_dist) ? (-b + sd) : max_dist;
            if (t1 > t0) {
                const f64 dt = (t1 - t0) / 48.0;
                const f64 cc = atome_astro::astro_cos(cone_ha);
                const f64 bexp = 3.0 + j_alp;
                const f64 ctp = -(dx * ax + dy * ay + dz * az);
                const f64 dp = atome_astro::agn_doppler_factor(j_gam, ctp);
                const f64 dn = atome_astro::agn_doppler_factor(j_gam, -ctp);
                const f64 bp0 = atome_astro::astro_exp(
                    bexp * atome_astro::astro_log(dp));
                const f64 bn0 = atome_astro::astro_exp(
                    bexp * atome_astro::astro_log(dn));
                const f64 bp = (bp0 < 28.0) ? bp0 : 28.0;
                const f64 bn = (bn0 < 28.0) ? bn0 : 28.0;
                const f64 dmr = atome_astro::astro_exp(-0.45 * t0r);
                const f64 dmg = atome_astro::astro_exp(-0.45 * t0g);
                const f64 dmb = atome_astro::astro_exp(-0.45 * t0b);
                for (uint32_t s = 0U; s < 48U; ++s) {
                    const f64 t = t0 + (static_cast<f64>(s) + 0.5) * dt;
                    const f64 px = ox + t * dx - cx;
                    const f64 py = oy + t * dy - cy;
                    const f64 pz = oz + t * dz - cz;
                    const f64 za = px * ax + py * ay + pz * az;
                    const f64 qx = px - za * ax;
                    const f64 qy = py - za * ay;
                    const f64 qz = pz - za * az;
                    const f64 rp = atome_astro::astro_sqrt(
                        qx * qx + qy * qy + qz * qz);
                    const f64 rr0 = atome_astro::astro_sqrt(
                        px * px + py * py + pz * pz);
                    const f64 rr = (rr0 > 1.0e-6) ? rr0 : 1.0e-6;
                    const f64 ac = atome_astro::astro_abs(za / rr);
                    if (cone_lum > 0.0 && rr < cone_len && ac > cc * 0.85) {
                        const f64 den0 = 1.0 - cc * 0.85;
                        const f64 ang = atome_astro::astro_clamp(
                            (ac - cc * 0.85) / ((den0 > 1.0e-4) ? den0 : 1e-4),
                            0.0, 1.0);
                        const f64 as = ang * ang * (3.0 - 2.0 * ang);
                        const f64 rf0 = 1.0 - rr / cone_len;
                        const f64 rf = (rf0 > 0.0) ? rf0 : 0.0;
                        const f64 rad = rf * rf / (1.0 + 0.14 * rr * rr);
                        const f64 fl = atome_astro::agn_filament_wave_cu(
                            px * 0.9, py * 0.9, pz * 0.9);
                        const f64 et = atome_astro::astro_clamp(
                            (ac - cc) / 0.18, 0.0, 1.0);
                        const f64 em = cone_lum * 0.18 * as * rad * fl * dt;
                        ar += em * (et * ca0 + (1.0 - et) * cb0) * dmr;
                        ag += em * (et * ca1 + (1.0 - et) * cb1) * dmg;
                        ab += em * (et * ca2 + (1.0 - et) * cb2) * dmb;
                    }
                    const f64 aza = atome_astro::astro_abs(za);
                    if (j_lum > 0.0 && aza > 0.25 && aza < j_len) {
                        const f64 w0 = 0.14 + 0.068 * aza;
                        const f64 wj = (w0 > 0.14) ? w0 : 0.14;
                        const f64 q = rp / wj;
                        if (q < 3.0) {
                            const f64 jc = atome_astro::astro_exp(
                                -q * q * 1.4);
                            const f64 sv = atome_astro::astro_sin(aza * 1.65);
                            const f64 cs = atome_astro::astro_cos(
                                px * 2.2 - py * 2.2);
                            const f64 kn = 0.45 + 0.55 * (
                                (sv * sv) * (0.65 + 0.35 * cs));
                            const f64 fd0 = 1.0 - 0.55 * (aza / j_len);
                            const f64 fd = (fd0 > 0.0) ? fd0 : 0.0;
                            const f64 bst = (za >= 0.0) ? bp : bn;
                            const f64 em = j_lum * 0.22 * jc * kn * fd
                                           * bst * dt;
                            ar += em * 0.36;
                            ag += em * 0.62;
                            ab += em * 1.00;
                        }
                    }
                    if (l_lum > 0.0 && j_len > 2.0) {
                        const f64 dzl = aza - j_len * 0.92;
                        const f64 d2l = dzl * dzl * 0.45 + rp * rp;
                        if (d2l < 14.0) {
                            const f64 lb = atome_astro::astro_exp(-d2l * 0.38);
                            const f64 bs = (za >= 0.0)
                                ? ((bp < 2.5) ? bp : 2.5)
                                : ((bn < 2.5) ? bn : 2.5);
                            const f64 em = l_lum * 0.055 * lb
                                           * (0.72 + 0.28 * bs) * dt;
                            ar += em * 0.34;
                            ag += em * 0.52;
                            ab += em * 1.00;
                        }
                    }
                }
            }
        }
        if (core_lum > 0.0) {
            const f64 tca = -b;
            if (tca > 0.0 && tca < max_dist) {
                const f64 px = ocx + tca * dx;
                const f64 py = ocy + tca * dy;
                const f64 pz = ocz + tca * dz;
                const f64 bi2 = px * px + py * py + pz * pz;
                const f64 bi = atome_astro::astro_sqrt(bi2);
                const f64 vc = -(dx * ax + dy * ay + dz * az);
                const f64 tt = atome_astro::agn_torus_tau(tor_tau, tor_ha, vc);
                const f64 tr0 = atome_astro::astro_exp(-tt * 0.68 - t0r * 0.5);
                const f64 tr1 = atome_astro::astro_exp(-tt * 1.00 - t0g * 0.5);
                const f64 tr2 = atome_astro::astro_exp(-tt * 1.44 - t0b * 0.5);
                const f64 psf = atome_astro::astro_exp(-bi2 / 0.045)
                                + 0.22 / (1.0 + bi2 * 6.5)
                                + 0.035 / (1.0 + bi2 * 0.45);
                const f64 ocl0 = atome_astro::astro_sqrt(
                    ocx * ocx + ocy * ocy + ocz * ocz);
                const f64 ocl = (ocl0 > 1.0e-12) ? ocl0 : 1.0e-12;
                const f64 cvx = -ocx / ocl;
                const f64 cvy = -ocy / ocl;
                const f64 cvz = -ocz / ocl;
                const bool zsm = atome_astro::astro_abs(cvz) < 0.9;
                const f64 rux = 0.0;
                const f64 ruy = zsm ? 0.0 : 1.0;
                const f64 ruz = zsm ? 1.0 : 0.0;
                const f64 trx = cvy * ruz - cvz * ruy;
                const f64 try_ = cvz * rux - cvx * ruz;
                const f64 trz = cvx * ruy - cvy * rux;
                const f64 tl0 = atome_astro::astro_sqrt(
                    trx * trx + try_ * try_ + trz * trz);
                const f64 tl = (tl0 > 1.0e-12) ? tl0 : 1.0e-12;
                const f64 erx = trx / tl, ery = try_ / tl, erz = trz / tl;
                const f64 eux = ery * cvz - erz * cvy;
                const f64 euy = erz * cvx - erx * cvz;
                const f64 euz = erx * cvy - ery * cvx;
                const f64 cx_s = px * erx + py * ery + pz * erz;
                const f64 cy_s = px * eux + py * euy + pz * euz;
                const f64 roman_c[6] = {
                    0.9335804264972017, 0.7771459614569709,
                    0.1564344650402309, -0.1564344650402309,
                    -0.7771459614569709, -0.9335804264972017
                };
                const f64 roman_s[6] = {
                    0.3583679495453003, 0.6293203910498375,
                    0.9876883405951378, 0.9876883405951378,
                    0.6293203910498375, 0.3583679495453003
                };
                f64 spk = 0.0;
                if (bi < 8.5) {
                    const f64 fade = 1.0 - bi / 8.5;
                    const f64 fade3 = fade * fade * fade;
                    f64 sp = 0.0;
                    for (int rk = 0; rk < 6; ++rk) {
                        const f64 al = atome_astro::astro_abs(
                            cx_s * roman_c[rk] + cy_s * roman_s[rk]);
                        const f64 pp = atome_astro::astro_abs(
                            -cx_s * roman_s[rk] + cy_s * roman_c[rk]);
                        sp += atome_astro::astro_exp(-(pp * pp) / 0.00075)
                              * atome_astro::astro_exp(-al / 1.85);
                    }
                    spk = 0.10 * fade3 * sp;
                }
                const f64 val = core_lum * (psf + spk);
                ar += val * 0.78 * tr0;
                ag += val * 0.90 * tr1;
                ab += val * 1.15 * tr2;
            }
        }
    }

    if (lens_en > 0.0) {
        const f64 te = atome_astro::ro_load(lens_f64 + 1);
        const f64 rc0 = atome_astro::ro_load(lens_f64 + 2);
        const f64 rc = (rc0 > 0.05) ? rc0 : 0.05;
        const f64 ell = atome_astro::astro_clamp(
            atome_astro::ro_load(lens_f64 + 3), 0.0, 0.55);
        const f64 shr = atome_astro::ro_load(lens_f64 + 4);
        const f64 dz0 = dx * fx + dy * fy + dz * fz;
        const f64 denz = (dz0 > 1.0e-6) ? dz0 : 1.0e-6;
        const f64 tpl = -(ox * fx + oy * fy + oz * fz) / denz;
        if (tpl > 0.0) {
            const f64 ix = ox + tpl * dx;
            const f64 iy = oy + tpl * dy;
            const f64 iz = oz + tpl * dz;
            const f64 tx = ix * rx + iy * ry + iz * rz;
            const f64 ty = ix * ux + iy * uy + iz * uz;
            const f64 q = 1.0 - ell;
            const f64 rel = atome_astro::astro_sqrt(
                tx * tx + (ty / q) * (ty / q) + rc * rc);
            f64 ax = te * (tx / rel) + shr * tx;
            f64 ay = te * ((ty / (q * q)) / rel) - shr * ty;
            const f64 sp_x[4] = {3.6, -4.2, 1.8, -2.9};
            const f64 sp_y[4] = {2.4, -1.8, -4.6, 3.9};
            const f64 sp_w[4] = {0.95, 0.85, 0.75, 0.80};
            for (int k = 0; k < 4; ++k) {
                const f64 ddx = tx - sp_x[k];
                const f64 ddy = ty - sp_y[k];
                const f64 rrs = atome_astro::astro_sqrt(
                    ddx * ddx + ddy * ddy + 0.55);
                ax += sp_w[k] * ddx / rrs;
                ay += sp_w[k] * ddy / rrs;
            }
            const f64 bx = tx - ax;
            const f64 by = ty - ay;
            const f64 sx[6] = {0.42, -0.36, 0.18, -0.55, 0.64, -0.08};
            const f64 sy[6] = {0.25, 0.48, -0.52, -0.22, -0.14, 0.14};
            const f64 sr[6] = {0.11, 0.095, 0.125, 0.105, 0.090, 0.085};
            const f64 cr[6] = {0.45, 0.35, 0.52, 1.15, 0.50, 1.25};
            const f64 cg[6] = {0.72, 0.68, 0.78, 0.78, 0.82, 0.92};
            const f64 cb[6] = {1.35, 1.45, 1.25, 0.42, 1.30, 0.55};
            const f64 rm = atome_astro::astro_clamp(
                atome_astro::astro_sqrt(tx * tx + ty * ty) - 1.4, 0.0, 1.0);
            const f64 kn = 0.78 + 0.22
                * atome_astro::astro_cos(tx * 2.5 - ty * 2.1);
            for (int k = 0; k < 6; ++k) {
                const f64 ddx = bx - sx[k];
                const f64 ddy = by - sy[k];
                const f64 pr = atome_astro::astro_exp(
                    -(ddx * ddx + ddy * ddy) / (2.0 * sr[k] * sr[k]));
                if (pr > 1.0e-4) {
                    const f64 v = 2.4 * pr * rm * kn;
                    ar += v * cr[k];
                    ag += v * cg[k];
                    ab += v * cb[k];
                }
            }
        }
    }

    out_r[idx] = out_r[idx] + ar * exposure;
    out_g[idx] = out_g[idx] + ag * exposure;
    out_b[idx] = out_b[idx] + ab * exposure;
}
