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

[[nodiscard]] __device__ __forceinline__ f64
volrt_dust_filament_mod(const f64 px, const f64 py, const f64 pz)
{
    const f64 r = astro_sqrt(px * px + py * py);
    const f64 twist = astro_log(r + 0.65) * 2.15;
    const f64 ct = astro_cos(twist);
    const f64 st = astro_sin(twist);
    const f64 rx0 = px * ct + py * st;
    const f64 ry0 = -px * st + py * ct;
    // Multi-angle domain-warped cellular filaments (zero parallel grooves).
    const f64 w1x = 0.75 * astro_sin(ry0 * 0.58 + pz * 1.15)
                  + 0.40 * astro_cos(px * 0.72 - py * 0.49 + pz * 1.85);
    const f64 w1y = 0.75 * astro_cos(rx0 * 0.63 - pz * 1.30)
                  + 0.40 * astro_sin(px * 0.45 + py * 0.81 - pz * 1.65);
    const f64 ax = rx0 + w1x;
    const f64 ay = ry0 + w1y;
    const f64 b1 = 0.5 + 0.5 * astro_sin(ax * 0.95 + pz * 1.40)
                             * astro_cos(ay * 0.88 - pz * 1.10);
    const f64 c1 = 0.5 + 0.5 * astro_sin(px * 1.75 + py * 1.32 + w1y * 1.65)
                             * astro_cos(px * 1.18 - py * 1.84 + w1x * 1.50);
    const f64 d1 = 0.5 + 0.5 * astro_sin(px * 3.15 - py * 2.45 + w1x * 2.10
                                         + pz * 2.60)
                             * astro_cos(px * 2.25 + py * 3.30 - w1y * 1.95
                                         - pz * 2.20);
    const f64 f = 0.44 * b1 + 0.34 * c1 + 0.22 * d1;
    const f64 ridge = 1.0 - astro_abs(2.0 * f - 1.0);
    const f64 s = ridge * ridge * (3.0 - 2.0 * ridge);
    const f64 s2 = s * s;
    return astro_clamp(0.08 + 3.40 * s2, 0.08, 3.48);
}

[[nodiscard]] __device__ __forceinline__ f64
volrt_star_cloud_mod(const f64 px, const f64 py, const f64 pz)
{
    // Isotropic domain-warped cloud modulation (zero concentric stripes).
    const f64 wx = 0.65 * astro_sin(py * 0.55 + pz * 0.90);
    const f64 wy = 0.65 * astro_cos(px * 0.52 - pz * 0.85);
    const f64 c1 = 0.5 + 0.5 * astro_sin((px + wx) * 1.10 + pz * 0.70)
                             * astro_cos((py + wy) * 1.05 - pz * 0.80);
    const f64 c2 = 0.5 + 0.5 * astro_sin((px - wy) * 2.35 + (py + wx) * 1.65)
                             * astro_cos((px + wx) * 1.55 - (py - wy) * 2.20);
    const f64 f = 0.60 * c1 + 0.40 * c2;
    return astro_clamp(0.74 + 0.56 * f, 0.74, 1.30);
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
    const atome_astro::uint32_t flat = blockIdx.x * 256U + threadIdx.x;
    if (flat >= n_vox || gnx == 0U || gny == 0U || gnz == 0U) {
        return;
    }
    const atome_astro::uint32_t vx = flat % gnx;
    const atome_astro::uint32_t rem = flat / gnx;
    const atome_astro::uint32_t vy = rem % gny;
    const atome_astro::uint32_t vz = rem / gny;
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
        atome_astro::astro_sqrt(65536.0 / n_eff), 0.72, 1.45);
    const atome_astro::f64 r_base = 0.34 + 0.065 * d_c;
    const atome_astro::f64 r_star_min = 1.55 * max_v;
    const atome_astro::f64 r_star_max =
        (2.25 > r_star_min) ? 2.25 : r_star_min;
    const atome_astro::f64 r_star =
        atome_astro::astro_clamp(r_base * n_fac, r_star_min, r_star_max);
    const atome_astro::f64 r_bulge_min = 1.85 * max_v;
    const atome_astro::f64 r_bulge_max =
        (2.85 > r_bulge_min) ? 2.85 : r_bulge_min;
    const atome_astro::f64 r_bulge =
        atome_astro::astro_clamp(r_star * 1.45, r_bulge_min, r_bulge_max);
    const atome_astro::f64 r_gas_min = 1.15 * max_v;
    const atome_astro::f64 r_gas_cap = (0.72 > r_gas_min) ? 0.72 : r_gas_min;
    const atome_astro::f64 k_norm = 15.0 / (2.0 * atome_astro::kPi);
    const atome_astro::f64 inv_norm_star =
        k_norm / (r_star * r_star * r_star);
    const atome_astro::f64 inv_norm_bulge =
        k_norm / (r_bulge * r_bulge * r_bulge);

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
            atome_astro::astro_clamp(0.85 * nmh, r_gas_min, r_gas_cap);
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
                const atome_astro::f64 dx = atome_astro::ro_load(x + j) - cx;
                const atome_astro::f64 dy = atome_astro::ro_load(y + j) - cy;
                const atome_astro::f64 dz = atome_astro::ro_load(z + j) - cz;
                const atome_astro::f64 r2 = dx * dx + dy * dy + dz * dz;
                const atome_astro::uint8_t pk = atome_astro::ro_load(kind + j);
                const atome_astro::uint32_t gi =
                    atome_astro::ro_load(particle_to_gas + j);
                const bool has_g =
                    (gi != atome_astro::kVolrtEmpty && gi < n_gas);
                const atome_astro::f64 h_j =
                    has_g ? atome_astro::ro_load(gas_h + gi) : 0.0;
                const atome_astro::f64 r_eff =
                    (pk == atome_astro::kVolrtGas)
                        ? atome_astro::astro_clamp(0.85 * h_j,
                                                   r_gas_min, r_gas_cap)
                        : ((pk == atome_astro::kVolrtBulge)
                               ? r_bulge
                               : r_star);
                if (r2 >= r_eff * r_eff) {
                    continue;
                }
                const atome_astro::f64 q =
                    atome_astro::astro_sqrt(r2) / r_eff;
                const atome_astro::f64 omq = 1.0 - q;
                const atome_astro::f64 inv_n =
                    (pk == atome_astro::kVolrtGas)
                        ? (k_norm / (r_eff * r_eff * r_eff))
                        : ((pk == atome_astro::kVolrtBulge)
                               ? inv_norm_bulge
                               : inv_norm_star);
                const atome_astro::f64 w = (omq * omq) * inv_n;
                const atome_astro::f64 mj = atome_astro::ro_load(mass + j);
                const atome_astro::f64 lj = atome_astro::ro_load(lum + j);
                const atome_astro::f64 tj = atome_astro::ro_load(temp_k + j);
                if (pk == atome_astro::kVolrtGas) {
                    const atome_astro::f64 rg =
                        has_g ? atome_astro::ro_load(gas_rho + gi)
                              : (mj * 0.05);
                    const atome_astro::f64 zg =
                        has_g ? atome_astro::ro_load(gas_dust + gi) : 0.015;
                    const atome_astro::f64 sg =
                        has_g ? atome_astro::ro_load(gas_sfr + gi) : 0.0;
                    kappa = kappa + 135000.0 * mj * zg * w;
                    const atome_astro::f64 h_sg =
                        (sg > 0.0015) ? ((sg - 0.0015) * 90.0) : 0.0;
                    const atome_astro::f64 h_rg =
                        (rg > 0.025) ? ((rg - 0.025) * 45.0) : 0.0;
                    const atome_astro::f64 h_raw = h_sg + h_rg;
                    const atome_astro::f64 h_act = (h_raw < 2.5) ? h_raw : 2.5;
                    if (h_act > 0.0 && q < 0.55) {
                        const atome_astro::f64 q_ha = q / 0.55;
                        const atome_astro::f64 omq_ha = 1.0 - q_ha;
                        const atome_astro::f64 r_ha = 0.55 * r_eff;
                        const atome_astro::f64 w_ha =
                            (omq_ha * omq_ha)
                            * (k_norm / (r_ha * r_ha * r_ha));
                        const atome_astro::f64 e_ha = 22.0 * mj * h_act * w_ha;
                        jr = jr + e_ha * 1.00;
                        jg = jg + e_ha * 0.16;
                        jb = jb + e_ha * 0.30;
                    }
                } else if (pk == atome_astro::kVolrtBulge) {
                    atome_astro::f64 pr = 0.0, pg = 0.0, pb = 0.0;
                    atome_astro::volrt_planck_chroma_rgb(
                        atome_astro::astro_clamp(tj, 3600.0, 5600.0),
                        pr, pg, pb);
                    const atome_astro::f64 e = 115.0 * mj * lj * w;
                    jr = jr + e * pr;
                    jg = jg + e * pg;
                    jb = jb + e * pb;
                } else if (pk == atome_astro::kVolrtDisk) {
                    atome_astro::f64 pr = 0.0, pg = 0.0, pb = 0.0;
                    atome_astro::volrt_planck_chroma_rgb(
                        atome_astro::astro_clamp(tj, 3800.0, 28000.0),
                        pr, pg, pb);
                    const atome_astro::f64 e = 92.0 * mj * lj * w;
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

/*@
  context_everywhere width > 0 && height > 0 && tile_h > 0
                  && blockDim.x == 256;
  requires \pointer(in_kappa, in_vox, read)
        && \pointer(in_jr, in_vox, read)
        && \pointer(in_jg, in_vox, read)
        && \pointer(in_jb, in_vox, read)
        && \pointer(out_kappa, out_vox, read)
        && \pointer(out_jr, out_vox, read)
        && \pointer(out_jg, out_vox, read)
        && \pointer(out_jb, out_vox, read)
        && \pointer(cam_f64, 16, read)
        && \pointer(grid_f64, 9, read)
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
    const atome_astro::uint32_t* __restrict__ out_kappa,
    const atome_astro::uint32_t* __restrict__ out_jr,
    const atome_astro::uint32_t* __restrict__ out_jg,
    const atome_astro::uint32_t* __restrict__ out_jb,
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
    const atome_astro::f64 half_w = atome_astro::ro_load(cam_f64 + 12);
    const atome_astro::f64 half_h = atome_astro::ro_load(cam_f64 + 13);
    const atome_astro::f64 max_dist = atome_astro::ro_load(cam_f64 + 14);
    const atome_astro::f64 exposure = atome_astro::ro_load(cam_f64 + 15);

    const atome_astro::f64 ndc_x =
        (2.0 * (static_cast<atome_astro::f64>(lx) + 0.5)
         / static_cast<atome_astro::f64>(width)) - 1.0;
    const atome_astro::f64 ndc_y =
        1.0 - (2.0 * (static_cast<atome_astro::f64>(gy) + 0.5)
               / static_cast<atome_astro::f64>(height));
    const atome_astro::f64 raw_dx = fx + ndc_x * half_w * rx
                                    + ndc_y * half_h * ux;
    const atome_astro::f64 raw_dy = fy + ndc_x * half_w * ry
                                    + ndc_y * half_h * uy;
    const atome_astro::f64 raw_dz = fz + ndc_x * half_w * rz
                                    + ndc_y * half_h * uz;
    const atome_astro::f64 dl_raw = atome_astro::astro_sqrt(
        raw_dx * raw_dx + raw_dy * raw_dy + raw_dz * raw_dz);
    const atome_astro::f64 dl = (dl_raw > 1.0e-12) ? dl_raw : 1.0e-12;
    const atome_astro::f64 dx = raw_dx / dl;
    const atome_astro::f64 dy = raw_dy / dl;
    const atome_astro::f64 dz = raw_dz / dl;

    const atome_astro::f64 cx = atome_astro::ro_load(grid_f64 + 0);
    const atome_astro::f64 cy = atome_astro::ro_load(grid_f64 + 1);
    const atome_astro::f64 cz = atome_astro::ro_load(grid_f64 + 2);
    const atome_astro::f64 ihx = atome_astro::ro_load(grid_f64 + 3);
    const atome_astro::f64 ihy = atome_astro::ro_load(grid_f64 + 4);
    const atome_astro::f64 ihz = atome_astro::ro_load(grid_f64 + 5);
    const atome_astro::f64 ohx = atome_astro::ro_load(grid_f64 + 6);
    const atome_astro::f64 ohy = atome_astro::ro_load(grid_f64 + 7);
    const atome_astro::f64 ohz = atome_astro::ro_load(grid_f64 + 8);

    const atome_astro::uint32_t inx = atome_astro::ro_load(grid_u32 + 0);
    const atome_astro::uint32_t iny = atome_astro::ro_load(grid_u32 + 1);
    const atome_astro::uint32_t inz = atome_astro::ro_load(grid_u32 + 2);
    const atome_astro::uint32_t onx = atome_astro::ro_load(grid_u32 + 3);
    const atome_astro::uint32_t ony = atome_astro::ro_load(grid_u32 + 4);
    const atome_astro::uint32_t onz = atome_astro::ro_load(grid_u32 + 5);

    atome_astro::f64 tmin = -1.0e300;
    atome_astro::f64 tmax = 1.0e300;
    bool hit = atome_astro::volrt_slab_axis(ex, dx, cx, ohx, tmin, tmax)
            && atome_astro::volrt_slab_axis(ey, dy, cy, ohy, tmin, tmax)
            && atome_astro::volrt_slab_axis(ez, dz, cz, ohz, tmin, tmax);
    if (!hit || tmin > tmax || tmax <= 0.0) {
        out_r[idx] = 0.0; out_g[idx] = 0.0; out_b[idx] = 0.0;
        out_tau_r[idx] = 0.0; out_tau_g[idx] = 0.0; out_tau_b[idx] = 0.0;
        return;
    }
    const atome_astro::f64 t0 = (tmin > 0.0) ? tmin : 0.0;
    const atome_astro::f64 t_end = (tmax < max_dist) ? tmax : max_dist;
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
        const atome_astro::f64 px = ex + t * dx;
        const atome_astro::f64 py = ey + t * dy;
        const atome_astro::f64 pz = ez + t * dz;
        atome_astro::f64 hvox = 0.0;
        atome_astro::f64 k_raw = 0.0, jrv = 0.0, jgv = 0.0, jbv = 0.0;
        const atome_astro::f64 mx = atome_astro::astro_abs((px - cx) / ihx);
        const atome_astro::f64 my = atome_astro::astro_abs((py - cy) / ihy);
        const atome_astro::f64 mz = atome_astro::astro_abs((pz - cz) / ihz);
        const atome_astro::f64 mxy = (mx > my) ? mx : my;
        const atome_astro::f64 m_norm = (mxy > mz) ? mxy : mz;
        bool got_in = false;
        bool got_out = false;
        atome_astro::f64 ko = 0.0, ro = 0.0, go = 0.0, bo = 0.0, ho = 0.0;
#ifdef __CUDACC__
#pragma unroll 1
#endif
        for (int lvl = 0; lvl < 2; ++lvl) {
            const bool want = (lvl == 0) ? (m_norm <= 1.0)
                                         : (!got_in || m_norm > 0.82);
            if (!want) {
                continue;
            }
            const atome_astro::uint32_t* pk =
                (lvl == 0) ? in_kappa : out_kappa;
            const atome_astro::uint32_t* pr = (lvl == 0) ? in_jr : out_jr;
            const atome_astro::uint32_t* pg = (lvl == 0) ? in_jg : out_jg;
            const atome_astro::uint32_t* pb = (lvl == 0) ? in_jb : out_jb;
            const atome_astro::f64 shx = (lvl == 0) ? ihx : ohx;
            const atome_astro::f64 shy = (lvl == 0) ? ihy : ohy;
            const atome_astro::f64 shz = (lvl == 0) ? ihz : ohz;
            const atome_astro::uint32_t snx = (lvl == 0) ? inx : onx;
            const atome_astro::uint32_t sny = (lvl == 0) ? iny : ony;
            const atome_astro::uint32_t snz = (lvl == 0) ? inz : onz;
            atome_astro::f64 sk = 0.0, sr = 0.0, sg = 0.0, sb = 0.0;
            atome_astro::f64 sh = 0.0;
            const bool ok = atome_astro::volrt_sample_trilinear(
                pk, pr, pg, pb, px, py, pz, cx, cy, cz,
                shx, shy, shz, snx, sny, snz, sk, sr, sg, sb, sh);
            if (lvl == 0 && ok) {
                got_in = true;
                k_raw = sk; jrv = sr; jgv = sg; jbv = sb; hvox = sh;
            } else if (lvl == 1 && ok) {
                got_out = true;
                ko = sk; ro = sr; go = sg; bo = sb; ho = sh;
            }
        }
        if (!got_in && !got_out) {
            break;
        }
        if (got_in && got_out) {
            const atome_astro::f64 tt = atome_astro::astro_clamp(
                (m_norm - 0.82) / 0.18, 0.0, 1.0);
            const atome_astro::f64 wo = tt * tt * (3.0 - 2.0 * tt);
            const atome_astro::f64 wi = 1.0 - wo;
            k_raw = wi * k_raw + wo * ko;
            jrv = wi * jrv + wo * ro;
            jgv = wi * jgv + wo * go;
            jbv = wi * jbv + wo * bo;
            hvox = wi * hvox + wo * ho;
        } else if (!got_in) {
            k_raw = ko; jrv = ro; jgv = go; jbv = bo; hvox = ho;
        }
        const atome_astro::f64 kv =
            (k_raw > 0.0)
                ? (k_raw * atome_astro::volrt_dust_filament_mod(px, py, pz))
                : 0.0;
        if (jrv + jgv + jbv > 0.0) {
            const atome_astro::f64 sc_mod =
                atome_astro::volrt_star_cloud_mod(px, py, pz);
            jrv = jrv * sc_mod;
            jgv = jgv * sc_mod;
            jbv = jbv * sc_mod;
        }
        const atome_astro::f64 rem = t_end - t;
        const atome_astro::f64 h55 = hvox * 0.55;
        const atome_astro::f64 st0 = (h55 < rem) ? h55 : rem;
        const atome_astro::f64 step = (st0 > 1.0e-4) ? st0 : 1.0e-4;
        const atome_astro::f64 tr0 = atome_astro::astro_exp(-tau0);
        const atome_astro::f64 tr1 = atome_astro::astro_exp(-tau1);
        const atome_astro::f64 tr2 = atome_astro::astro_exp(-tau2);
        const atome_astro::f64 dtau0 = kv * atome_astro::kCcmR * step;
        const atome_astro::f64 dtau1 = kv * atome_astro::kCcmG * step;
        const atome_astro::f64 dtau2 = kv * atome_astro::kCcmB * step;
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

    out_r[idx] = rr * exposure;
    out_g[idx] = rg * exposure;
    out_b[idx] = rb * exposure;
    out_tau_r[idx] = tau0;
    out_tau_g[idx] = tau1;
    out_tau_b[idx] = tau2;
}
