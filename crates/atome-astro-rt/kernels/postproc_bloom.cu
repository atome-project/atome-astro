// SPDX-License-Identifier: MIT
// Self-contained header-free CUDA C++20 kernels: postproc_bloom.cu.
//   - postproc_regrade_hdr:   linear HDR regrade (orange/jwst/bw).
//   - postproc_bright_down2:  soft-knee bright pass + 2x2 downsample.
//   - postproc_down2:         2x2 box downsample across pyramid levels.
//   - postproc_blur_h/v:      separable 9-tap Gaussian (sigma=1.6).
//   - postproc_accum_up:      bilinear upsample + weighted accumulation.
//   - postproc_tonemap_u8:    ACES / Lupton asinh / B&W + sqrt + u8.
// Zero #include, zero atomicAdd, zero atan2, zero powf; f32 buffers passed
// as uint32_t bits matching CheckedLaunch ParamKind.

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

namespace atome_astro {

template <class T>
[[nodiscard]] __device__ __forceinline__ T pp_ro_load(const T* ptr)
{
#ifdef __CUDACC__
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

[[nodiscard]] __device__ __forceinline__ bool pp_isfinite_f32(const f32 x)
{
#ifdef __CUDACC__
    return isfinite(x);
#else
    return __builtin_isfinite(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ bool pp_isfinite_f64(const f64 x)
{
#ifdef __CUDACC__
    return isfinite(x);
#else
    return __builtin_isfinite(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f32 pp_bits_to_f32(const uint32_t b)
{
#ifdef __CUDACC__
    return __uint_as_float(b);
#else
    return __builtin_bit_cast(f32, b);
#endif
}

[[nodiscard]] __device__ __forceinline__ uint32_t pp_f32_to_bits(const f32 x)
{
#ifdef __CUDACC__
    return __float_as_uint(x);
#else
    return __builtin_bit_cast(uint32_t, x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64 pp_sqrt(const f64 x)
{
#ifdef __CUDACC__
    return sqrt(x);
#else
    return __builtin_sqrt(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64 pp_log(const f64 x)
{
#ifdef __CUDACC__
    return log(x);
#else
    return __builtin_log(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64 pp_exp(const f64 x)
{
#ifdef __CUDACC__
    return exp(x);
#else
    return __builtin_exp(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64 pp_expm1(const f64 x)
{
#ifdef __CUDACC__
    return expm1(x);
#else
    return __builtin_expm1(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64 pp_fabs(const f64 x)
{
    return (x < 0.0) ? -x : x;
}

[[nodiscard]] __device__ __forceinline__ f64
pp_clamp(const f64 x, const f64 lo, const f64 hi)
{
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

[[nodiscard]] __device__ __forceinline__ f32
pp_clamp_f32(const f32 x, const f32 lo, const f32 hi)
{
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

[[nodiscard]] __device__ __forceinline__ f64
pp_smoothstep(const f64 e0, const f64 e1, const f64 x)
{
    const f64 t = pp_clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

[[nodiscard]] __device__ __forceinline__ f32 pp_soft_knee(const f32 v)
{
    if (!pp_isfinite_f32(v) || v <= 0.0F) {
        return 0.0F;
    }
    const f32 thresh = 0.78F;
    const f32 knee = 0.35F;
    const f32 soft = pp_clamp_f32(v - thresh + knee, 0.0F, 2.0F * knee);
    const f32 sterm = (soft * soft) / (4.0F * knee + 1.0e-5F);
    const f32 c = (v - thresh > sterm) ? (v - thresh) : sterm;
    return (c > 0.0F) ? c : 0.0F;
}

[[nodiscard]] __device__ __forceinline__ f64 pp_planck_log_br(const f64 tk)
{
    const f64 cr = 22135.028876923076;
    const f64 cb = 31972.819488888887;
    const f64 rr = 39.011682720672;
    const f64 rb = 205.19106690127;
    const f64 r = rr / pp_expm1(cr / tk);
    const f64 b = rb / pp_expm1(cb / tk);
    return pp_log(b / r);
}

[[nodiscard]] __device__ __forceinline__ f64 pp_invert_planck(const f64 lbr)
{
    const f64 tmin = 400.0;
    const f64 tmax = 120000.0;
    if (lbr <= pp_planck_log_br(tmin)) {
        return tmin;
    }
    if (lbr >= pp_planck_log_br(tmax)) {
        return tmax;
    }
    f64 lo = pp_log(tmin);
    f64 hi = pp_log(tmax);
    for (uint32_t i = 0U; i < 40U; ++i) {
        const f64 mid = 0.5 * (lo + hi);
        if (pp_planck_log_br(pp_exp(mid)) < lbr) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return pp_clamp(pp_exp(0.5 * (lo + hi)), tmin, tmax);
}

[[nodiscard]] __device__ __forceinline__ uint8_t pp_unit_to_u8(const f64 x)
{
    const f64 c = pp_isfinite_f64(x) ? pp_clamp(x, 0.0, 1.0) : 0.0;
    const f64 sc = c * 255.0 + 0.5;
    uint32_t lo = 0U;
    uint32_t hi = 255U;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) + 1U) / 2U;
        if (sc >= static_cast<f64>(mid)) {
            lo = mid;
        } else {
            hi = mid - 1U;
        }
    }
    return static_cast<uint8_t>(lo);
}

[[nodiscard]] __device__ __forceinline__ f64 pp_aces(const f64 x)
{
    const f64 v = (x > 0.0 && pp_isfinite_f64(x)) ? x : 0.0;
    if (v >= 1.0e100) {
        return 1.0;
    }
    const f64 num = v * (2.51 * v + 0.03);
    const f64 den = v * (2.43 * v + 0.59) + 0.14;
    return pp_clamp(num / den, 0.0, 1.0);
}

[[nodiscard]] __device__ __forceinline__ uint32_t
pp_floor_idx(const f64 x, const uint32_t max_i)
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
pp_sample_bilinear(const uint32_t* __restrict__ buf,
                   const uint32_t w,
                   const uint32_t h,
                   const f64 u,
                   const f64 v,
                   f32& out_r,
                   f32& out_g,
                   f32& out_b)
{
    if (w == 0U || h == 0U) {
        out_r = 0.0F; out_g = 0.0F; out_b = 0.0F;
        return;
    }
    const f64 wf = static_cast<f64>(w);
    const f64 hf = static_cast<f64>(h);
    const f64 fx = pp_clamp(u * wf - 0.5, 0.0, (wf > 1.0) ? (wf - 1.0) : 0.0);
    const f64 fy = pp_clamp(v * hf - 0.5, 0.0, (hf > 1.0) ? (hf - 1.0) : 0.0);
    const uint32_t x0 = pp_floor_idx(fx, w - 1U);
    const uint32_t y0 = pp_floor_idx(fy, h - 1U);
    const uint32_t x1 = (x0 + 1U < w) ? (x0 + 1U) : (w - 1U);
    const uint32_t y1 = (y0 + 1U < h) ? (y0 + 1U) : (h - 1U);
    const f32 tx = static_cast<f32>(fx - static_cast<f64>(x0));
    const f32 ty = static_cast<f32>(fy - static_cast<f64>(y0));
    const uint32_t i00 = (y0 * w + x0) * 3U;
    const uint32_t i10 = (y0 * w + x1) * 3U;
    const uint32_t i01 = (y1 * w + x0) * 3U;
    const uint32_t i11 = (y1 * w + x1) * 3U;
    f32 o[3] = {0.0F, 0.0F, 0.0F};
    for (uint32_t c = 0U; c < 3U; ++c) {
        const f32 a = pp_bits_to_f32(pp_ro_load(buf + i00 + c));
        const f32 b = pp_bits_to_f32(pp_ro_load(buf + i10 + c));
        const f32 cc = pp_bits_to_f32(pp_ro_load(buf + i01 + c));
        const f32 d = pp_bits_to_f32(pp_ro_load(buf + i11 + c));
        const f32 top = a + (b - a) * tx;
        const f32 bot = cc + (d - cc) * tx;
        o[c] = top + (bot - top) * ty;
    }
    out_r = o[0]; out_g = o[1]; out_b = o[2];
}

__device__ __forceinline__ f32 pp_blur_weight(const uint32_t k)
{
    if (k == 0U || k == 8U) { return 0.01166F; }
    if (k == 1U || k == 7U) { return 0.04382F; }
    if (k == 2U || k == 6U) { return 0.11496F; }
    if (k == 3U || k == 5U) { return 0.20991F; }
    return 0.23930F;
}

}  // namespace atome_astro

// - kernel 1: linear HDR regrade (mode: 2=orange, 3=jwst, 4=bw)           - //

/*@
  context_everywhere n_px > 0 && blockDim.x == 256;
  requires \pointer(in_rgb, 3 * n_px, read)
        && \pointer(out_rgb, 3 * n_px, write);
  ensures each thread i < n_px writes disjoint pixel i with zero races;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void postproc_regrade_hdr(
    const atome_astro::uint32_t* __restrict__ in_rgb,
    atome_astro::uint32_t* __restrict__ out_rgb,
    const atome_astro::uint32_t mode_id,
    const atome_astro::uint32_t n_px)
{
    const atome_astro::uint32_t i = blockIdx.x * 256U + threadIdx.x;
    if (i >= n_px) {
        return;
    }
    const atome_astro::uint32_t o = i * 3U;
    const atome_astro::f64 r0 = static_cast<atome_astro::f64>(
        atome_astro::pp_bits_to_f32(atome_astro::pp_ro_load(in_rgb + o)));
    const atome_astro::f64 g0 = static_cast<atome_astro::f64>(
        atome_astro::pp_bits_to_f32(atome_astro::pp_ro_load(in_rgb + o + 1U)));
    const atome_astro::f64 b0 = static_cast<atome_astro::f64>(
        atome_astro::pp_bits_to_f32(atome_astro::pp_ro_load(in_rgb + o + 2U)));
    const atome_astro::f64 r =
        (r0 > 0.0 && atome_astro::pp_isfinite_f64(r0)) ? r0 : 0.0;
    const atome_astro::f64 g =
        (g0 > 0.0 && atome_astro::pp_isfinite_f64(g0)) ? g0 : 0.0;
    const atome_astro::f64 b =
        (b0 > 0.0 && atome_astro::pp_isfinite_f64(b0)) ? b0 : 0.0;
    atome_astro::f64 nr = r, ng = g, nb = b;

    if (mode_id == 2U) {
        const atome_astro::f64 lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        const atome_astro::f64 ex = 1.12;
        if (lum <= 0.002) {
            nr = r * ex; ng = g * ex; nb = b * ex;
        } else {
            const atome_astro::f64 lbr =
                atome_astro::pp_log((b + 1.0e-9) / (r + 1.0e-9));
            const atome_astro::f64 x = atome_astro::pp_clamp(
                atome_astro::pp_invert_planck(lbr) / 9200.0, 0.0, 1.28);
            atome_astro::f64 rr = 0.0, rg = 0.0, rb = 0.0;
            if (x < 0.15) {
                const atome_astro::f64 u = x / 0.15;
                rr = 0.65 * u; rg = 0.08 * u; rb = 0.01 * u;
            } else if (x < 0.55) {
                const atome_astro::f64 u = (x - 0.15) / 0.40;
                rr = 0.65 + 0.35 * u; rg = 0.08 + 0.26 * u;
                rb = 0.01 + 0.03 * u;
            } else if (x < 0.95) {
                const atome_astro::f64 u = (x - 0.55) / 0.40;
                rr = 1.00; rg = 0.34 + 0.38 * u; rb = 0.04 + 0.26 * u;
            } else {
                const atome_astro::f64 u = (x - 0.95) / 0.40;
                rr = 1.00; rg = 0.72 + 0.22 * u; rb = 0.30 + 0.52 * u;
            }
            const atome_astro::f64 yr =
                0.2126 * rr + 0.7152 * rg + 0.0722 * rb;
            const atome_astro::f64 sc =
                (lum / (1.0 + 0.05 * lum)) / (yr + 1.0e-12);
            const atome_astro::f64 wd =
                atome_astro::pp_smoothstep(0.002, 0.015, lum);
            const atome_astro::f64 iw = 1.0 - wd;
            nr = (rr * sc * wd + r * iw) * ex;
            ng = (rg * sc * wd + g * iw) * ex;
            nb = (rb * sc * wd + b * iw) * ex;
        }
    } else if (mode_id == 3U) {
        const atome_astro::f64 lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        if (lum <= 1.0e-12) {
            nr = 0.0; ng = 0.0; nb = 0.0;
        } else {
            const atome_astro::f64 ws =
                atome_astro::pp_smoothstep(0.0018, 0.022, lum);
            const atome_astro::f64 iw = 1.0 - ws;
            const atome_astro::f64 warm = atome_astro::pp_clamp(
                (r - 0.85 * b) / (r + b + 1.0e-9), -1.0, 1.0);
            const atome_astro::f64 tw =
                atome_astro::pp_smoothstep(-0.06, 0.42, warm);
            const atome_astro::f64 tc =
                atome_astro::pp_smoothstep(0.06, -0.38, warm);
            const atome_astro::f64 tm0 = 1.0 - tw - tc;
            const atome_astro::f64 tm = (tm0 > 0.0) ? tm0 : 0.0;
            const atome_astro::f64 ha =
                atome_astro::pp_smoothstep(1.38, 1.95, r / (g + 1.0e-9));
            const atome_astro::f64 ih = 1.0 - ha;
            const atome_astro::f64 wr = 1.32 * ih + 1.78 * ha;
            const atome_astro::f64 wg = 0.98 * ih + 0.68 * ha;
            const atome_astro::f64 wb = 0.64 * ih + 0.18 * ha;
            atome_astro::f64 pr = tw * wr + tm * 1.10 + tc * 0.42;
            atome_astro::f64 pg = tw * wg + tm * 1.02 + tc * 0.92;
            atome_astro::f64 pb = tw * wb + tm * 0.94 + tc * 1.54;
            const atome_astro::f64 core_w =
                atome_astro::pp_smoothstep(0.9, 4.5, lum) * 0.52;
            const atome_astro::f64 icw = 1.0 - core_w;
            pr = pr * icw + 1.06 * core_w;
            pg = pg * icw + 1.01 * core_w;
            pb = pb * icw + 0.94 * core_w;
            const atome_astro::f64 yp =
                0.2126 * pr + 0.7152 * pg + 0.0722 * pb;
            const atome_astro::f64 sc =
                (lum * (1.18 + 0.24 * tw)) / (yp + 1.0e-12);
            nr = pr * sc * ws + r * 0.38 * iw;
            ng = pg * sc * ws + g * 0.48 * iw;
            nb = pb * sc * ws + b * 0.72 * iw;
        }
    } else if (mode_id == 4U) {
        const atome_astro::f64 y = 0.28 * r + 0.50 * g + 0.22 * b;
        const atome_astro::f64 yc =
            y * (0.20 + 0.80 * atome_astro::pp_smoothstep(0.0012, 0.015, y));
        nr = yc; ng = yc; nb = yc;
    }

    out_rgb[o]      = atome_astro::pp_f32_to_bits(
        static_cast<atome_astro::f32>(nr));
    out_rgb[o + 1U] = atome_astro::pp_f32_to_bits(
        static_cast<atome_astro::f32>(ng));
    out_rgb[o + 2U] = atome_astro::pp_f32_to_bits(
        static_cast<atome_astro::f32>(nb));
}

// - kernel 2: soft-knee bright-pass + 2x2 downsample                      - //

/*@
  context_everywhere dst_w > 0 && dst_h > 0 && blockDim.x == 256;
  requires \pointer(in_rgb, 3 * src_w * src_h, read)
        && \pointer(out_rgb, 3 * dst_w * dst_h, write);
  ensures each thread i < dst_w * dst_h writes disjoint slot i;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void postproc_bright_down2(
    const atome_astro::uint32_t* __restrict__ in_rgb,
    atome_astro::uint32_t* __restrict__ out_rgb,
    const atome_astro::uint32_t src_w,
    const atome_astro::uint32_t src_h,
    const atome_astro::uint32_t dst_w,
    const atome_astro::uint32_t dst_h)
{
    const atome_astro::uint32_t i = blockIdx.x * 256U + threadIdx.x;
    const atome_astro::uint32_t n = dst_w * dst_h;
    if (i >= n || src_w == 0U || src_h == 0U) {
        return;
    }
    const atome_astro::uint32_t x = i % dst_w;
    const atome_astro::uint32_t y = i / dst_w;
    const atome_astro::uint32_t sy0 =
        (y * 2U < src_h) ? (y * 2U) : (src_h - 1U);
    const atome_astro::uint32_t sy1 =
        (sy0 + 1U < src_h) ? (sy0 + 1U) : (src_h - 1U);
    const atome_astro::uint32_t sx0 =
        (x * 2U < src_w) ? (x * 2U) : (src_w - 1U);
    const atome_astro::uint32_t sx1 =
        (sx0 + 1U < src_w) ? (sx0 + 1U) : (src_w - 1U);
    const atome_astro::uint32_t i00 = (sy0 * src_w + sx0) * 3U;
    const atome_astro::uint32_t i10 = (sy0 * src_w + sx1) * 3U;
    const atome_astro::uint32_t i01 = (sy1 * src_w + sx0) * 3U;
    const atome_astro::uint32_t i11 = (sy1 * src_w + sx1) * 3U;
    const atome_astro::uint32_t dst = i * 3U;
    for (atome_astro::uint32_t c = 0U; c < 3U; ++c) {
        const atome_astro::f32 s =
            atome_astro::pp_soft_knee(
                atome_astro::pp_bits_to_f32(
                    atome_astro::pp_ro_load(in_rgb + i00 + c)))
            + atome_astro::pp_soft_knee(
                atome_astro::pp_bits_to_f32(
                    atome_astro::pp_ro_load(in_rgb + i10 + c)))
            + atome_astro::pp_soft_knee(
                atome_astro::pp_bits_to_f32(
                    atome_astro::pp_ro_load(in_rgb + i01 + c)))
            + atome_astro::pp_soft_knee(
                atome_astro::pp_bits_to_f32(
                    atome_astro::pp_ro_load(in_rgb + i11 + c)));
        out_rgb[dst + c] = atome_astro::pp_f32_to_bits(0.25F * s);
    }
}

// - kernel 3: 2x2 box downsample                                          - //

/*@
  context_everywhere dst_w > 0 && dst_h > 0 && blockDim.x == 256;
  requires \pointer(in_rgb, 3 * src_w * src_h, read)
        && \pointer(out_rgb, 3 * dst_w * dst_h, write);
  ensures each thread i < dst_w * dst_h writes disjoint slot i;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void postproc_down2(
    const atome_astro::uint32_t* __restrict__ in_rgb,
    atome_astro::uint32_t* __restrict__ out_rgb,
    const atome_astro::uint32_t src_w,
    const atome_astro::uint32_t src_h,
    const atome_astro::uint32_t dst_w,
    const atome_astro::uint32_t dst_h)
{
    const atome_astro::uint32_t i = blockIdx.x * 256U + threadIdx.x;
    const atome_astro::uint32_t n = dst_w * dst_h;
    if (i >= n || src_w == 0U || src_h == 0U) {
        return;
    }
    const atome_astro::uint32_t x = i % dst_w;
    const atome_astro::uint32_t y = i / dst_w;
    const atome_astro::uint32_t sy0 =
        (y * 2U < src_h) ? (y * 2U) : (src_h - 1U);
    const atome_astro::uint32_t sy1 =
        (sy0 + 1U < src_h) ? (sy0 + 1U) : (src_h - 1U);
    const atome_astro::uint32_t sx0 =
        (x * 2U < src_w) ? (x * 2U) : (src_w - 1U);
    const atome_astro::uint32_t sx1 =
        (sx0 + 1U < src_w) ? (sx0 + 1U) : (src_w - 1U);
    const atome_astro::uint32_t i00 = (sy0 * src_w + sx0) * 3U;
    const atome_astro::uint32_t i10 = (sy0 * src_w + sx1) * 3U;
    const atome_astro::uint32_t i01 = (sy1 * src_w + sx0) * 3U;
    const atome_astro::uint32_t i11 = (sy1 * src_w + sx1) * 3U;
    const atome_astro::uint32_t dst = i * 3U;
    for (atome_astro::uint32_t c = 0U; c < 3U; ++c) {
        const atome_astro::f32 p00 = atome_astro::pp_bits_to_f32(
            atome_astro::pp_ro_load(in_rgb + i00 + c));
        const atome_astro::f32 p10 = atome_astro::pp_bits_to_f32(
            atome_astro::pp_ro_load(in_rgb + i10 + c));
        const atome_astro::f32 p01 = atome_astro::pp_bits_to_f32(
            atome_astro::pp_ro_load(in_rgb + i01 + c));
        const atome_astro::f32 p11 = atome_astro::pp_bits_to_f32(
            atome_astro::pp_ro_load(in_rgb + i11 + c));
        out_rgb[dst + c] =
            atome_astro::pp_f32_to_bits(0.25F * (p00 + p10 + p01 + p11));
    }
}

// - kernel 4 & 5: separable 9-tap Gaussian blur (horizontal + vertical)   - //

/*@
  context_everywhere w > 0 && h > 0 && blockDim.x == 256;
  requires \pointer(in_rgb, 3 * w * h, read)
        && \pointer(out_rgb, 3 * w * h, write);
  ensures each thread i < w * h writes disjoint slot i;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void postproc_blur_h(
    const atome_astro::uint32_t* __restrict__ in_rgb,
    atome_astro::uint32_t* __restrict__ out_rgb,
    const atome_astro::uint32_t w,
    const atome_astro::uint32_t h)
{
    const atome_astro::uint32_t i = blockIdx.x * 256U + threadIdx.x;
    const atome_astro::uint32_t n = w * h;
    if (i >= n) {
        return;
    }
    const atome_astro::uint32_t x = i % w;
    const atome_astro::uint32_t y = i / w;
    const atome_astro::uint32_t row = y * w;
    const atome_astro::uint32_t wmax = w - 1U;
    atome_astro::f32 a0 = 0.0F, a1 = 0.0F, a2 = 0.0F;
    for (atome_astro::uint32_t k = 0U; k < 9U; ++k) {
        const atome_astro::uint32_t raw = x + k;
        const atome_astro::uint32_t sx0 = (raw > 4U) ? (raw - 4U) : 0U;
        const atome_astro::uint32_t sx = (sx0 < wmax) ? sx0 : wmax;
        const atome_astro::f32 wt = atome_astro::pp_blur_weight(k);
        const atome_astro::uint32_t o = (row + sx) * 3U;
        a0 += atome_astro::pp_bits_to_f32(
            atome_astro::pp_ro_load(in_rgb + o)) * wt;
        a1 += atome_astro::pp_bits_to_f32(
            atome_astro::pp_ro_load(in_rgb + o + 1U)) * wt;
        a2 += atome_astro::pp_bits_to_f32(
            atome_astro::pp_ro_load(in_rgb + o + 2U)) * wt;
    }
    const atome_astro::uint32_t dst = i * 3U;
    out_rgb[dst]      = atome_astro::pp_f32_to_bits(a0);
    out_rgb[dst + 1U] = atome_astro::pp_f32_to_bits(a1);
    out_rgb[dst + 2U] = atome_astro::pp_f32_to_bits(a2);
}

/*@
  context_everywhere w > 0 && h > 0 && blockDim.x == 256;
  requires \pointer(in_rgb, 3 * w * h, read)
        && \pointer(out_rgb, 3 * w * h, write);
  ensures each thread i < w * h writes disjoint slot i;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void postproc_blur_v(
    const atome_astro::uint32_t* __restrict__ in_rgb,
    atome_astro::uint32_t* __restrict__ out_rgb,
    const atome_astro::uint32_t w,
    const atome_astro::uint32_t h)
{
    const atome_astro::uint32_t i = blockIdx.x * 256U + threadIdx.x;
    const atome_astro::uint32_t n = w * h;
    if (i >= n) {
        return;
    }
    const atome_astro::uint32_t x = i % w;
    const atome_astro::uint32_t y = i / w;
    const atome_astro::uint32_t hmax = h - 1U;
    atome_astro::f32 a0 = 0.0F, a1 = 0.0F, a2 = 0.0F;
    for (atome_astro::uint32_t k = 0U; k < 9U; ++k) {
        const atome_astro::uint32_t raw = y + k;
        const atome_astro::uint32_t sy0 = (raw > 4U) ? (raw - 4U) : 0U;
        const atome_astro::uint32_t sy = (sy0 < hmax) ? sy0 : hmax;
        const atome_astro::f32 wt = atome_astro::pp_blur_weight(k);
        const atome_astro::uint32_t o = (sy * w + x) * 3U;
        a0 += atome_astro::pp_bits_to_f32(
            atome_astro::pp_ro_load(in_rgb + o)) * wt;
        a1 += atome_astro::pp_bits_to_f32(
            atome_astro::pp_ro_load(in_rgb + o + 1U)) * wt;
        a2 += atome_astro::pp_bits_to_f32(
            atome_astro::pp_ro_load(in_rgb + o + 2U)) * wt;
    }
    const atome_astro::uint32_t dst = i * 3U;
    out_rgb[dst]      = atome_astro::pp_f32_to_bits(a0);
    out_rgb[dst + 1U] = atome_astro::pp_f32_to_bits(a1);
    out_rgb[dst + 2U] = atome_astro::pp_f32_to_bits(a2);
}

// - kernel 6: bilinear upsample & weighted pyramid accumulate             - //

/*@
  context_everywhere base_w > 0 && base_h > 0 && blockDim.x == 256;
  requires \pointer(lvl_rgb, 3 * lvl_w * lvl_h, read)
        && \pointer(accum_rgb, 3 * base_w * base_h, read_write);
  ensures each thread i < base_w * base_h updates disjoint slot i;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void postproc_accum_up(
    const atome_astro::uint32_t* __restrict__ lvl_rgb,
    atome_astro::uint32_t* __restrict__ accum_rgb,
    const atome_astro::uint32_t lvl_w,
    const atome_astro::uint32_t lvl_h,
    const atome_astro::uint32_t base_w,
    const atome_astro::uint32_t base_h,
    const atome_astro::f64      weight,
    const atome_astro::uint32_t replace)
{
    const atome_astro::uint32_t i = blockIdx.x * 256U + threadIdx.x;
    const atome_astro::uint32_t n = base_w * base_h;
    if (i >= n) {
        return;
    }
    const atome_astro::uint32_t dst = i * 3U;
    const atome_astro::f32 wt = static_cast<atome_astro::f32>(weight);
    if (replace != 0U) {
        const atome_astro::f32 r =
            atome_astro::pp_bits_to_f32(
                atome_astro::pp_ro_load(lvl_rgb + dst)) * wt;
        const atome_astro::f32 g =
            atome_astro::pp_bits_to_f32(
                atome_astro::pp_ro_load(lvl_rgb + dst + 1U)) * wt;
        const atome_astro::f32 b =
            atome_astro::pp_bits_to_f32(
                atome_astro::pp_ro_load(lvl_rgb + dst + 2U)) * wt;
        accum_rgb[dst]      = atome_astro::pp_f32_to_bits(r);
        accum_rgb[dst + 1U] = atome_astro::pp_f32_to_bits(g);
        accum_rgb[dst + 2U] = atome_astro::pp_f32_to_bits(b);
        return;
    }
    const atome_astro::uint32_t x = i % base_w;
    const atome_astro::uint32_t y = i / base_w;
    const atome_astro::f64 u =
        (static_cast<atome_astro::f64>(x) + 0.5)
        / static_cast<atome_astro::f64>(base_w);
    const atome_astro::f64 v =
        (static_cast<atome_astro::f64>(y) + 0.5)
        / static_cast<atome_astro::f64>(base_h);
    atome_astro::f32 sr = 0.0F, sg = 0.0F, sb = 0.0F;
    atome_astro::pp_sample_bilinear(lvl_rgb, lvl_w, lvl_h, u, v, sr, sg, sb);
    const atome_astro::f32 r =
        atome_astro::pp_bits_to_f32(accum_rgb[dst]) + wt * sr;
    const atome_astro::f32 g =
        atome_astro::pp_bits_to_f32(accum_rgb[dst + 1U]) + wt * sg;
    const atome_astro::f32 b =
        atome_astro::pp_bits_to_f32(accum_rgb[dst + 2U]) + wt * sb;
    accum_rgb[dst]      = atome_astro::pp_f32_to_bits(r);
    accum_rgb[dst + 1U] = atome_astro::pp_f32_to_bits(g);
    accum_rgb[dst + 2U] = atome_astro::pp_f32_to_bits(b);
}

// - kernel 7: combine bloom + exact tonemap -> RGB u8                     - //

/*@
  context_everywhere w > 0 && h > 0 && blockDim.x == 256;
  requires \pointer(base_rgb, 3 * w * h, read)
        && \pointer(bloom_rgb, 3 * bloom_w * bloom_h, read)
        && \pointer(out_u8, 3 * w * h, write);
  ensures each thread i < w * h writes disjoint RGB triplet i;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void postproc_tonemap_u8(
    const atome_astro::uint32_t* __restrict__ base_rgb,
    const atome_astro::uint32_t* __restrict__ bloom_rgb,
    atome_astro::uint8_t* __restrict__ out_u8,
    const atome_astro::uint32_t w,
    const atome_astro::uint32_t h,
    const atome_astro::uint32_t bloom_w,
    const atome_astro::uint32_t bloom_h,
    const atome_astro::f64      bloom_strength,
    const atome_astro::uint32_t out_mode)
{
    const atome_astro::uint32_t i = blockIdx.x * 256U + threadIdx.x;
    const atome_astro::uint32_t n = w * h;
    if (i >= n) {
        return;
    }
    const atome_astro::uint32_t o = i * 3U;
    atome_astro::f64 cr = static_cast<atome_astro::f64>(
        atome_astro::pp_bits_to_f32(atome_astro::pp_ro_load(base_rgb + o)));
    atome_astro::f64 cg = static_cast<atome_astro::f64>(
        atome_astro::pp_bits_to_f32(
            atome_astro::pp_ro_load(base_rgb + o + 1U)));
    atome_astro::f64 cb = static_cast<atome_astro::f64>(
        atome_astro::pp_bits_to_f32(
            atome_astro::pp_ro_load(base_rgb + o + 2U)));
    if (bloom_strength > 0.0 && bloom_w > 0U && bloom_h > 0U) {
        const atome_astro::uint32_t x = i % w;
        const atome_astro::uint32_t y = i / w;
        const atome_astro::f64 u =
            (static_cast<atome_astro::f64>(x) + 0.5)
            / static_cast<atome_astro::f64>(w);
        const atome_astro::f64 v =
            (static_cast<atome_astro::f64>(y) + 0.5)
            / static_cast<atome_astro::f64>(h);
        atome_astro::f32 gr = 0.0F, gg = 0.0F, gb = 0.0F;
        atome_astro::pp_sample_bilinear(
            bloom_rgb, bloom_w, bloom_h, u, v, gr, gg, gb);
        cr += bloom_strength * static_cast<atome_astro::f64>(gr);
        cg += bloom_strength * static_cast<atome_astro::f64>(gg);
        cb += bloom_strength * static_cast<atome_astro::f64>(gb);
    }

    if (out_mode == 1U) {
        const atome_astro::f64 r =
            (cr > 0.0 && atome_astro::pp_isfinite_f64(cr)) ? cr : 0.0;
        const atome_astro::f64 g =
            (cg > 0.0 && atome_astro::pp_isfinite_f64(cg)) ? cg : 0.0;
        const atome_astro::f64 b =
            (cb > 0.0 && atome_astro::pp_isfinite_f64(cb)) ? cb : 0.0;
        const atome_astro::f64 lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        if (lum <= 1.0e-12) {
            out_u8[o] = 0U; out_u8[o + 1U] = 0U; out_u8[o + 2U] = 0U;
            return;
        }
        const atome_astro::f64 y = 4.0 * lum;
        const atome_astro::f64 mapped =
            0.17 * atome_astro::pp_log(y + atome_astro::pp_sqrt(y * y + 1.0));
        const atome_astro::f64 s = mapped / lum;
        atome_astro::f64 lr = r * s, lg = g * s, lb = b * s;
        const atome_astro::f64 m0 = (lr > lg) ? lr : lg;
        const atome_astro::f64 m = (lb > m0) ? lb : m0;
        if (m > 1.0) {
            lr /= m; lg /= m; lb /= m;
            const atome_astro::f64 wm = (m - 1.0) / (m + 3.0);
            lr += wm * (1.0 - lr);
            lg += wm * (1.0 - lg);
            lb += wm * (1.0 - lb);
        }
        out_u8[o] = atome_astro::pp_unit_to_u8(
            atome_astro::pp_sqrt(atome_astro::pp_clamp(lr, 0.0, 1.0)));
        out_u8[o + 1U] = atome_astro::pp_unit_to_u8(
            atome_astro::pp_sqrt(atome_astro::pp_clamp(lg, 0.0, 1.0)));
        out_u8[o + 2U] = atome_astro::pp_unit_to_u8(
            atome_astro::pp_sqrt(atome_astro::pp_clamp(lb, 0.0, 1.0)));
    } else if (out_mode == 4U) {
        const atome_astro::f64 r =
            (cr > 0.0 && atome_astro::pp_isfinite_f64(cr)) ? cr : 0.0;
        const atome_astro::f64 g =
            (cg > 0.0 && atome_astro::pp_isfinite_f64(cg)) ? cg : 0.0;
        const atome_astro::f64 b =
            (cb > 0.0 && atome_astro::pp_isfinite_f64(cb)) ? cb : 0.0;
        const atome_astro::f64 y = 0.28 * r + 0.50 * g + 0.22 * b;
        if (y <= 1.0e-12) {
            out_u8[o] = 0U; out_u8[o + 1U] = 0U; out_u8[o + 2U] = 0U;
            return;
        }
        const atome_astro::f64 z = 5.4 * y;
        const atome_astro::f64 m = atome_astro::pp_clamp(
            0.168 * atome_astro::pp_log(z + atome_astro::pp_sqrt(z * z + 1.0)),
            0.0, 1.0);
        const atome_astro::f64 sc = m * m * (3.0 - 2.0 * m);
        const atome_astro::uint8_t u =
            atome_astro::pp_unit_to_u8(atome_astro::pp_sqrt(0.72 * m
                                                            + 0.28 * sc));
        out_u8[o] = u; out_u8[o + 1U] = u; out_u8[o + 2U] = u;
    } else {
        out_u8[o] = atome_astro::pp_unit_to_u8(
            atome_astro::pp_sqrt(atome_astro::pp_aces(cr)));
        out_u8[o + 1U] = atome_astro::pp_unit_to_u8(
            atome_astro::pp_sqrt(atome_astro::pp_aces(cg)));
        out_u8[o + 2U] = atome_astro::pp_unit_to_u8(
            atome_astro::pp_sqrt(atome_astro::pp_aces(cb)));
    }
}
