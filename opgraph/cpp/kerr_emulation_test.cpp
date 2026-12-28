// SPDX-License-Identifier: MIT
// Layer 3 C++20 host-emulation parity driver combining:
//   - crates/atome-astro-rt/kernels/grrt_kerr.cu (rotating Kerr domain)
//   - ../atome-mc/crates/atome-mc-cuda/kernels/compact_queue.cu (shared core)
//   - ../atome-mc/crates/atome-mc-cuda/kernels/reduce_tallies.cu (shared core)
// Executes the full outgoing Kerr-Schild Hamiltonian RK4 + Woodcock wave-front
// pipeline under ascending and reversed CTA arrival schedules, asserts 0-bit
// CTA+batch+tile invariance, and emits SHA-256 + IEEE-754 red_bits verified
// against Rust `atome-astro --mode kerr-parity`.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "cuda_host_shim.h"

#include "grrt_kerr.cu"
#include "compact_queue.cu"
#include "reduce_tallies.cu"

namespace {

using atome_astro::uint8_t;
using atome_astro::uint16_t;
using atome_astro::uint32_t;
using atome_astro::uint64_t;

class Sha256 {
  public:
    void update(const uint8_t* data, const std::size_t len)
    {
        for (std::size_t i = 0; i < len; ++i) {
            buf_[buf_len_++] = data[i];
            if (buf_len_ == 64U) {
                compress(buf_);
                bit_len_ += 512ULL;
                buf_len_ = 0U;
            }
        }
    }

    std::string final_hex()
    {
        const uint64_t total_bits = bit_len_
                                    + static_cast<uint64_t>(buf_len_) * 8ULL;
        buf_[buf_len_++] = 0x80U;
        if (buf_len_ > 56U) {
            while (buf_len_ < 64U) {
                buf_[buf_len_++] = 0U;
            }
            compress(buf_);
            buf_len_ = 0U;
        }
        while (buf_len_ < 56U) {
            buf_[buf_len_++] = 0U;
        }
        for (int shift = 56; shift >= 0; shift -= 8) {
            buf_[buf_len_++] =
                static_cast<uint8_t>((total_bits >> shift) & 0xFFU);
        }
        compress(buf_);
        static constexpr char kHex[] = "0123456789abcdef";
        std::string           out;
        out.reserve(64U);
        for (int i = 0; i < 8; ++i) {
            for (int shift = 28; shift >= 0; shift -= 4) {
                out.push_back(kHex[(h_[i] >> shift) & 0xFU]);
            }
        }
        return out;
    }

  private:
    static uint32_t rotr(const uint32_t x, const uint32_t n)
    {
        return (x >> n) | (x << (32U - n));
    }

    void compress(const uint8_t block[64])
    {
        static constexpr uint32_t k[64] = {
            0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU,
            0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U, 0xd807aa98U, 0x12835b01U,
            0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U,
            0xc19bf174U, 0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
            0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU, 0x983e5152U,
            0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U,
            0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU,
            0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
            0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U,
            0xd6990624U, 0xf40e3585U, 0x106aa070U, 0x19a4c116U, 0x1e376c08U,
            0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU,
            0x682e6ff3U, 0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
            0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U};
        uint32_t w[64]{};
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4]) << 24U)
                   | (static_cast<uint32_t>(block[i * 4 + 1]) << 16U)
                   | (static_cast<uint32_t>(block[i * 4 + 2]) << 8U)
                   | static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7U) ^ rotr(w[i - 15], 18U)
                                ^ (w[i - 15] >> 3U);
            const uint32_t s1 = rotr(w[i - 2], 17U) ^ rotr(w[i - 2], 19U)
                                ^ (w[i - 2] >> 10U);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1  = rotr(e, 6U) ^ rotr(e, 11U) ^ rotr(e, 25U);
            const uint32_t ch  = (e & f) ^ ((~e) & g);
            const uint32_t t1  = h + s1 + ch + k[i] + w[i];
            const uint32_t s0  = rotr(a, 2U) ^ rotr(a, 13U) ^ rotr(a, 22U);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2  = s0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }

    uint32_t    h_[8] = {0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
                         0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};
    uint8_t     buf_[64]{};
    std::size_t buf_len_{0U};
    uint64_t    bit_len_{0ULL};
};

double aces_filmic(const double x)
{
    const double v   = (x > 0.0 && std::isfinite(x)) ? x : 0.0;
    const double num = v * (2.51 * v + 0.03);
    const double den = v * (2.43 * v + 0.59) + 0.14;
    return atome_astro::astro_clamp(num / den, 0.0, 1.0);
}

uint8_t unit_f64_to_u8(const double x)
{
    const double clamped = std::isfinite(x)
                               ? atome_astro::astro_clamp(x, 0.0, 1.0)
                               : 0.0;
    const double scaled = clamped * 255.0 + 0.5;
    uint16_t     lo = 0U, hi = 255U;
    while (lo < hi) {
        const uint16_t mid = static_cast<uint16_t>(lo + ((hi - lo + 1U) / 2U));
        if (scaled >= static_cast<double>(mid)) {
            lo = mid;
        } else {
            hi = static_cast<uint16_t>(mid - 1U);
        }
    }
    return static_cast<uint8_t>(lo);
}

double kerr_isco_prograde(const double mass, const double spin)
{
    const double s   = atome_astro::astro_clamp(spin, 0.0, 0.999999);
    const double c1  = std::cbrt(std::max(0.0, 1.0 - s * s));
    const double z1  = 1.0 + c1 * (std::cbrt(1.0 + s) + std::cbrt(1.0 - s));
    const double z2  = std::sqrt(3.0 * s * s + z1 * z1);
    const double trm = std::sqrt(std::max(0.0, (3.0 - z1) * (3.0 + z1 + 2.0 * z2)));
    return mass * (3.0 + z2 - trm);
}

std::vector<unsigned> make_schedule(const unsigned grid, const bool reversed)
{
    std::vector<unsigned> sched(grid);
    for (unsigned b = 0U; b < grid; ++b) {
        sched[b] = reversed ? (grid - 1U - b) : b;
    }
    return sched;
}

double run_gpu_reduce(const std::vector<double>& vals, const bool reversed)
{
    const uint32_t        n_lanes  = static_cast<uint32_t>(vals.size());
    const uint32_t        n_blocks = (n_lanes + 255U) / 256U;
    std::vector<double>   partials(n_blocks, 0.0);
    std::vector<uint32_t> blk_status(n_blocks, 0U);
    double                out_sum    = 0.0;
    uint32_t              out_status = 0U;

    const auto sched = make_schedule(n_blocks, reversed);
    atome_astro_shim::launch_permuted_1d(sched, n_blocks, 256U, [&] {
        reduce_tallies_pass1(vals.data(), partials.data(), blk_status.data(),
                             n_lanes, 1U, n_blocks);
    });
    atome_astro_shim::launch_cta_1d(1U, 256U, [&] {
        reduce_tallies(partials.data(), blk_status.data(), &out_sum,
                       &out_status, n_lanes, 1U, n_blocks);
    });
    if (out_status != atome_mc::k_ok) {
        std::fprintf(stderr, "FAIL: reduce_tallies failed status=%u\n", out_status);
        std::exit(1);
    }
    return out_sum;
}

struct EmulatedResult {
    std::string ppm_sha256;
    uint64_t    red_bits;
    std::vector<uint8_t> rgb_u8;
};

EmulatedResult render_kerr_tile(const bool     reversed_cta,
                                const uint32_t steps_per_launch,
                                const uint32_t row_start,
                                const uint32_t tile_height,
                                const double   disk_time = 0.0)
{
    constexpr uint32_t width     = 16U;
    constexpr uint32_t height    = 12U;
    constexpr uint32_t spp       = 2U;
    constexpr uint32_t max_steps = 512U;
    constexpr uint64_t seed      = 0x4E455252ULL;
    constexpr double   mass      = 1.0;
    constexpr double   spin      = 0.998;
    const double       a         = spin * mass;
    const double       r_isco    = kerr_isco_prograde(mass, spin);
    const double       r_out_bl  = 24.0 * mass;
    const atome_astro::KerrSceneParams sc{
        mass,
        spin,
        60.0 * mass,
        std::sqrt(r_isco * r_isco + a * a),
        std::sqrt(r_out_bl * r_out_bl + a * a),
        14.0,
        0.0014,
        0.08,
        0.48,
        6500.0 + 4000.0 * spin,
        36.0,
        disk_time};

    constexpr double cam_az = 1.5707963267948966;
    constexpr double cam_el = 0.045;
    constexpr double fov_y  = 0.72;
    const double eye_x = sc.r_cam * std::cos(cam_el) * std::cos(cam_az);
    const double eye_y = sc.r_cam * std::sin(cam_el);
    const double eye_z = sc.r_cam * std::cos(cam_el) * std::sin(cam_az);
    double fwd_u = -eye_x, fwd_v = -eye_y, fwd_w = -eye_z;
    atome_astro::astro_normalize_dir(fwd_u, fwd_v, fwd_w);
    double right_u = -fwd_w, right_v = 0.0, right_w = fwd_u;
    atome_astro::astro_normalize_dir(right_u, right_v, right_w);
    double up_u = right_v * fwd_w - right_w * fwd_v;
    double up_v = right_w * fwd_u - right_u * fwd_w;
    double up_w = right_u * fwd_v - right_v * fwd_u;
    atome_astro::astro_normalize_dir(up_u, up_v, up_w);
    const double half_h = std::tan(fov_y * 0.5);
    const double half_w = half_h * (static_cast<double>(width)
                                    / static_cast<double>(height));

    const uint32_t total_rays = width * tile_height * spp;
    const uint64_t stride     = static_cast<uint64_t>(max_steps) * 4ULL + 16ULL;

    std::vector<double>   pos_x(total_rays), pos_y(total_rays), pos_z(total_rays);
    std::vector<double>   mom_x(total_rays), mom_y(total_rays), mom_z(total_rays);
    std::vector<double>   th_r(total_rays), th_g(total_rays), th_b(total_rays);
    std::vector<double>   rad_r(total_rays), rad_g(total_rays), rad_b(total_rays);
    std::vector<uint64_t> rng_origin(total_rays), rng_counter(total_rays);
    std::vector<uint32_t> active_in(total_rays), active_out(total_rays);
    std::vector<uint32_t> ray_err(total_rays, 99U), status(total_rays);
    std::vector<uint32_t> local_offsets(total_rays);
    std::vector<uint8_t>  keep_flags(total_rays);
    std::vector<uint8_t>  escaped_flags(total_rays, 0U);

    const uint32_t init_blocks = (total_rays + 255U) / 256U;
    const auto     init_sched  = make_schedule(init_blocks, reversed_cta);
    atome_astro_shim::launch_permuted_1d(init_sched, init_blocks, 256U, [&] {
        grrt_kerr_init_rays(width, height, row_start, tile_height, spp, 0U, spp,
                            seed, 0ULL, stride, sc.mass, sc.spin,
                            eye_x, eye_y, eye_z, fwd_u, fwd_v, fwd_w,
                            right_u, right_v, right_w, up_u, up_v, up_w,
                            half_w, half_h, pos_x.data(), pos_y.data(),
                            pos_z.data(), mom_x.data(), mom_y.data(),
                            mom_z.data(), th_r.data(), th_g.data(), th_b.data(),
                            rad_r.data(), rad_g.data(), rad_b.data(),
                            rng_origin.data(), rng_counter.data(),
                            active_in.data(), ray_err.data());
    });

    uint32_t n_active = total_rays, done = 0U;
    while (done < max_steps && n_active > 0U) {
        const uint32_t rem      = max_steps - done;
        const uint32_t sub      = (steps_per_launch < rem) ? steps_per_launch : rem;
        const uint32_t n_blocks = (n_active + 255U) / 256U;
        const auto     sched    = make_schedule(n_blocks, reversed_cta);
        atome_astro_shim::launch_permuted_1d(sched, n_blocks, 256U, [&] {
            grrt_kerr_step(active_in.data(), pos_x.data(), pos_y.data(),
                           pos_z.data(), mom_x.data(), mom_y.data(),
                           mom_z.data(), th_r.data(), th_g.data(), th_b.data(),
                           rad_r.data(), rad_g.data(), rad_b.data(),
                           rng_origin.data(), rng_counter.data(), stride,
                           keep_flags.data(), escaped_flags.data(),
                           ray_err.data(), sc.mass, sc.spin,
                           sc.r_outer, sc.rho_in, sc.rho_out, sc.disk_sigma0,
                           sc.corona_sigma0, sc.albedo, sc.hg_asymmetry,
                           sc.t_peak_k, sc.r_cam, sc.disk_time, sub,
                           n_active);
        });
        std::vector<uint32_t> bt(n_blocks), bo(n_blocks), go(n_active + 1U);
        uint32_t kept = 0U, sst = 0U;
        atome_astro_shim::launch_permuted_1d(sched, n_blocks, 256U, [&] {
            compact_queue_block_scan(keep_flags.data(), local_offsets.data(),
                                     bt.data(), status.data(), n_active);
        });
        atome_astro_shim::launch_cta_1d(1U, 256U, [&] {
            compact_queue_scan_blocks(bt.data(), bo.data(), &kept, &sst,
                                      n_blocks);
        });
        if (sst != atome_mc::k_ok) {
            std::fprintf(stderr, "FAIL: compact scan status=%u\n", sst);
            std::exit(1);
        }
        atome_astro_shim::launch_permuted_1d(sched, n_blocks, 256U, [&] {
            compact_queue(active_in.data(), keep_flags.data(),
                          local_offsets.data(), bo.data(), &kept,
                          active_out.data(), go.data(), status.data(),
                          n_active);
        });
        active_in.swap(active_out);
        n_active = kept;
        done += sub;
    }

    atome_astro_shim::launch_permuted_1d(init_sched, init_blocks, 256U, [&] {
        grrt_kerr_shade_escaped(
            escaped_flags.data(), pos_x.data(), pos_y.data(), pos_z.data(),
            mom_x.data(), mom_y.data(), mom_z.data(),
            th_r.data(), th_g.data(), th_b.data(),
            rad_r.data(), rad_g.data(), rad_b.data(),
            sc.mass, sc.spin, total_rays);
    });

    for (uint32_t i = 0U; i < total_rays; ++i) {
        if (ray_err[i] != atome_astro::k_ok) {
            std::fprintf(stderr, "FAIL: ray_err[%u]=%u\n", i, ray_err[i]);
            std::exit(1);
        }
    }

    const uint32_t      n_pixels = width * tile_height;
    std::vector<double> ar(n_pixels, 0.0), ag(n_pixels, 0.0), ab(n_pixels, 0.0);
    const uint32_t      px_blocks = (n_pixels + 255U) / 256U;
    const auto          px_sched  = make_schedule(px_blocks, reversed_cta);
    atome_astro_shim::launch_permuted_1d(px_sched, px_blocks, 256U, [&] {
        grrt_kerr_accumulate_chunk(rad_r.data(), rad_g.data(), rad_b.data(),
                                   ar.data(), ag.data(), ab.data(), n_pixels,
                                   spp);
    });

    const double         inv_spp = 1.0 / static_cast<double>(spp);
    std::vector<double>  red_ch(n_pixels, 0.0);
    std::vector<uint8_t> rgb_u8;
    rgb_u8.reserve(n_pixels * 3U);
    for (uint32_t p = 0U; p < n_pixels; ++p) {
        const double r = ar[p] * inv_spp;
        const double g = ag[p] * inv_spp;
        const double b = ab[p] * inv_spp;
        red_ch[p] = r;
        rgb_u8.push_back(unit_f64_to_u8(std::sqrt(aces_filmic(r))));
        rgb_u8.push_back(unit_f64_to_u8(std::sqrt(aces_filmic(g))));
        rgb_u8.push_back(unit_f64_to_u8(std::sqrt(aces_filmic(b))));
    }
    const std::string header = "P6\n" + std::to_string(width) + " "
                               + std::to_string(tile_height) + "\n255\n";
    Sha256 sha;
    sha.update(reinterpret_cast<const uint8_t*>(header.data()), header.size());
    sha.update(rgb_u8.data(), rgb_u8.size());
    return {sha.final_hex(),
            atome_astro::astro_f64_to_bits(run_gpu_reduce(red_ch, reversed_cta)),
            std::move(rgb_u8)};
}

bool run_slowlight_flare_regression()
{
    constexpr atome_astro::uint32_t w         = 256U;
    constexpr atome_astro::uint32_t h         = 144U;
    constexpr atome_astro::uint32_t row_start = 44U;
    constexpr atome_astro::uint32_t tile_h    = 4U;
    constexpr atome_astro::uint32_t spp       = 4U;
    constexpr atome_astro::uint32_t max_steps = 512U;
    constexpr atome_astro::uint64_t seed      = 0x4E455252ULL;
    constexpr atome_astro::uint64_t stride =
        static_cast<atome_astro::uint64_t>(max_steps) * 4ULL + 16ULL;
    constexpr double mass     = 1.0;
    constexpr double spin     = 0.998;
    const double     a        = spin * mass;
    const double     r_isco   = kerr_isco_prograde(mass, spin);
    const double     r_out_bl = 24.0 * mass;
    const double     r_cam    = 36.0;
    constexpr double cam_az   = 1.5707963267948966;
    constexpr double cam_el   = 0.045;
    constexpr double fov_y    = 0.72;
    const double     eye_x    = r_cam * std::cos(cam_el) * std::cos(cam_az);
    const double     eye_y    = r_cam * std::sin(cam_el);
    const double     eye_z    = r_cam * std::cos(cam_el) * std::sin(cam_az);
    double fwd_u = -eye_x, fwd_v = -eye_y, fwd_w = -eye_z;
    atome_astro::astro_normalize_dir(fwd_u, fwd_v, fwd_w);
    double rgt_u = -fwd_w, rgt_v = 0.0, rgt_w = fwd_u;
    atome_astro::astro_normalize_dir(rgt_u, rgt_v, rgt_w);
    double up_u = rgt_v * fwd_w - rgt_w * fwd_v;
    double up_v = rgt_w * fwd_u - rgt_u * fwd_w;
    double up_w = rgt_u * fwd_v - rgt_v * fwd_u;
    atome_astro::astro_normalize_dir(up_u, up_v, up_w);
    const double half_h = std::tan(fov_y * 0.5);
    const double half_w =
        half_h * (static_cast<double>(w) / static_cast<double>(h));
    const double params_f64[30] = {
        mass,
        spin,
        eye_x, eye_y, eye_z,
        fwd_u, fwd_v, fwd_w,
        rgt_u, rgt_v, rgt_w,
        up_u, up_v, up_w,
        half_w, half_h,
        60.0 * mass,
        std::sqrt(r_isco * r_isco + a * a),
        std::sqrt(r_out_bl * r_out_bl + a * a),
        14.0,
        0.0014,
        0.08,
        0.48,
        6500.0 + 4000.0 * spin,
        r_cam,
        0.0,
        2.2,
        0.0,
        0.3,
        12000.0,
    };
    const atome_astro::uint32_t             n_rays = w * tile_h * spp;
    std::vector<double>                     rr(n_rays, 0.0), rg(n_rays, 0.0);
    std::vector<double>                     rb(n_rays, 0.0);
    std::vector<atome_astro::uint32_t>      rerr(n_rays, 99U);
    const atome_astro::uint32_t             nb    = (n_rays + 255U) / 256U;
    const auto                              sched = make_schedule(nb, false);
    atome_astro_shim::launch_permuted_1d(sched, nb, 256U, [&] {
        grrt_kerr_slowlight_trace(
            w, h, row_start, tile_h, spp, 0U, spp,
            seed, 0ULL, stride, max_steps, params_f64,
            1U, 1U, rr.data(), rg.data(), rb.data(), rerr.data());
    });
    double sum_r = 0.0;
    for (atome_astro::uint32_t i = 0U; i < n_rays; ++i) {
        if (rerr[i] != atome_astro::k_ok) {
            const atome_astro::uint32_t g_lane = row_start * w * spp + i;
            std::fprintf(stderr,
                         "FAIL: slowlight flare ray_err[%u]=%u "
                         "(global_lane=%u)\n",
                         i, rerr[i], g_lane);
            return false;
        }
        if (!std::isfinite(rr[i]) || !std::isfinite(rg[i])
            || !std::isfinite(rb[i]) || rr[i] < 0.0 || rg[i] < 0.0
            || rb[i] < 0.0) {
            std::fprintf(stderr,
                         "FAIL: slowlight flare bad radiance at lane %u\n", i);
            return false;
        }
        sum_r += rr[i];
    }
    if (!(sum_r > 0.0)) {
        std::fprintf(stderr, "FAIL: slowlight flare sum_r=%g\n", sum_r);
        return false;
    }
    std::printf("SLOWLIGHT_RED_BITS=0x%016llx\n",
                static_cast<unsigned long long>(
                    atome_astro::astro_f64_to_bits(sum_r)));
    std::printf("kerr_slowlight_flare_regression: PASS "
                "(n_rays=%u, sum_r=%.6f)\n",
                n_rays, sum_r);
    return true;
}

bool run_grmhd_smoke()
{
    constexpr atome_astro::uint32_t w = 16U, h = 12U;
    constexpr atome_astro::uint32_t nr = 8U, nt = 8U, np = 8U;
    constexpr atome_astro::uint32_t n_cells = nr * nt * np;
    constexpr atome_astro::uint32_t n_px    = w * h;
    std::vector<double>             rho(n_cells, 0.0), u_int(n_cells, 0.0);
    std::vector<double>             sig(n_cells, 0.0);
    for (atome_astro::uint32_t ip = 0U; ip < np; ++ip) {
        for (atome_astro::uint32_t it = 0U; it < nt; ++it) {
            for (atome_astro::uint32_t ir = 0U; ir < nr; ++ir) {
                const atome_astro::uint32_t fl = ir + nr * (it + nt * ip);
                if (it >= 2U && it <= 5U && ir >= 1U) {
                    rho[fl]   = 0.5;
                    u_int[fl] = 0.2;
                    sig[fl]   = 0.15;
                }
            }
        }
    }
    constexpr double r_cam = 36.0, cam_az = 1.5707963267948966;
    constexpr double cam_el = 0.045, fov_y = 0.72;
    const double     eye_x = r_cam * std::cos(cam_el) * std::cos(cam_az);
    const double     eye_y = r_cam * std::sin(cam_el);
    const double     eye_z = r_cam * std::cos(cam_el) * std::sin(cam_az);
    double fwd_u = -eye_x, fwd_v = -eye_y, fwd_w = -eye_z;
    atome_astro::astro_normalize_dir(fwd_u, fwd_v, fwd_w);
    double rgt_u = -fwd_w, rgt_v = 0.0, rgt_w = fwd_u;
    atome_astro::astro_normalize_dir(rgt_u, rgt_v, rgt_w);
    double up_u = rgt_v * fwd_w - rgt_w * fwd_v;
    double up_v = rgt_w * fwd_u - rgt_u * fwd_w;
    double up_w = rgt_u * fwd_v - rgt_v * fwd_u;
    atome_astro::astro_normalize_dir(up_u, up_v, up_w);
    const double half_h = std::tan(fov_y * 0.5);
    const double half_w =
        half_h * (static_cast<double>(w) / static_cast<double>(h));
    const double cam_f64[17] = {
        eye_x, eye_y, eye_z,
        fwd_u, fwd_v, fwd_w,
        rgt_u, rgt_v, rgt_w,
        up_u, up_v, up_w,
        half_w, half_h,
        1.5, 20.0, 0.998,
    };
    std::vector<double>                out_r(n_px, 0.0), out_g(n_px, 0.0);
    std::vector<double>                out_b(n_px, 0.0);
    std::vector<atome_astro::uint64_t> out_abs(n_px, 0ULL);
    const atome_astro::uint32_t        nb    = (n_px + 255U) / 256U;
    const auto                         sched = make_schedule(nb, false);
    atome_astro_shim::launch_permuted_1d(sched, nb, 256U, [&] {
        grrt_kerr_grmhd_trace(
            rho.data(), u_int.data(), sig.data(), cam_f64,
            nr, nt, np, w, h, 1U, 128U, 0x4E455252ULL,
            out_r.data(), out_g.data(), out_b.data(), out_abs.data());
    });
    double                sum_r   = 0.0;
    atome_astro::uint64_t sum_abs = 0ULL;
    for (atome_astro::uint32_t i = 0U; i < n_px; ++i) {
        if (!std::isfinite(out_r[i]) || !std::isfinite(out_g[i])
            || !std::isfinite(out_b[i]) || out_r[i] < 0.0 || out_g[i] < 0.0
            || out_b[i] < 0.0) {
            std::fprintf(stderr, "FAIL: grmhd bad pixel %u\n", i);
            return false;
        }
        sum_r += out_r[i];
        sum_abs += out_abs[i];
    }
    if (!(sum_r > 0.0) || sum_abs == 0ULL) {
        std::fprintf(stderr, "FAIL: grmhd sum_r=%g sum_abs=%llu\n", sum_r,
                     static_cast<unsigned long long>(sum_abs));
        return false;
    }
    std::printf("GRMHD_RED_BITS=0x%016llx\n",
                static_cast<unsigned long long>(
                    atome_astro::astro_f64_to_bits(sum_r)));
    std::printf("kerr_grmhd_smoke: PASS (sum_r=%.6f, sum_abs=%llu)\n", sum_r,
                static_cast<unsigned long long>(sum_abs));
    return true;
}

}  // namespace

int main()
{
    const EmulatedResult asc1  = render_kerr_tile(false, 1U, 0U, 12U);
    const EmulatedResult rev16 = render_kerr_tile(true, 16U, 0U, 12U);
    if (asc1.ppm_sha256 != rev16.ppm_sha256
        || asc1.red_bits != rev16.red_bits) {
        std::fprintf(stderr,
                     "FAIL: Kerr CTA/batch mismatch (asc1=%s/0x%016llx vs "
                     "rev16=%s/0x%016llx)\n",
                     asc1.ppm_sha256.c_str(),
                     static_cast<unsigned long long>(asc1.red_bits),
                     rev16.ppm_sha256.c_str(),
                     static_cast<unsigned long long>(rev16.red_bits));
        return 1;
    }
    const std::string header = "P6\n16 12\n255\n";
    Sha256 tiled_sha;
    tiled_sha.update(reinterpret_cast<const uint8_t*>(header.data()),
                     header.size());
    for (atome_astro::uint32_t y0 = 0U; y0 < 12U; y0 += 5U) {
        const atome_astro::uint32_t th = (5U < (12U - y0)) ? 5U : (12U - y0);
        const EmulatedResult strip = render_kerr_tile(false, 16U, y0, th);
        tiled_sha.update(strip.rgb_u8.data(), strip.rgb_u8.size());
    }
    const std::string tsha = tiled_sha.final_hex();
    if (asc1.ppm_sha256 != tsha) {
        std::fprintf(stderr, "FAIL: Kerr tiled SHA-256 mismatch (%s vs %s)\n",
                     asc1.ppm_sha256.c_str(), tsha.c_str());
        return 1;
    }
    const EmulatedResult live_a = render_kerr_tile(false, 16U, 0U, 12U, 25.0);
    const EmulatedResult live_b = render_kerr_tile(true, 16U, 0U, 12U, 25.0);
    if (live_a.ppm_sha256 != live_b.ppm_sha256
        || live_a.red_bits != live_b.red_bits) {
        std::fprintf(stderr, "FAIL: Kerr live CTA mismatch\n");
        return 1;
    }
    if (live_a.ppm_sha256 == asc1.ppm_sha256) {
        std::fprintf(stderr, "FAIL: Kerr live disk_time=25 matched t=0\n");
        return 1;
    }
    std::printf("KERR_CUDA_PPM_SHA256=%s\n", asc1.ppm_sha256.c_str());
    std::printf("KERR_CUDA_RED_BITS=0x%016llx\n",
                static_cast<unsigned long long>(asc1.red_bits));
    std::printf("kerr_emulation_test: PASS (3 Kerr kernels + 2 shared "
                "atome-mc-cuda kernels, CTA+batch+tile 0-bit invariant)\n");

    if (!run_slowlight_flare_regression() || !run_grmhd_smoke()) {
        return 1;
    }
    return 0;
}
