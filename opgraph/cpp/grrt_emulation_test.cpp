// SPDX-License-Identifier: MIT
// Layer 3 C++20 host-emulation parity driver combining:
//   - crates/atome-astro-rt/kernels/grrt_woodcock.cu (astrophysics domain)
//   - ../atome-mc/crates/atome-mc-cuda/kernels/compact_queue.cu (shared core)
//   - ../atome-mc/crates/atome-mc-cuda/kernels/reduce_tallies.cu (shared core)
// Executes the full Schwarzschild Woodcock wave-front pipeline under both
// ascending and reversed CTA arrival schedules, asserts 0-bit CTA invariance,
// and emits SHA-256 + IEEE-754 red_bits verified against Rust atome-mc-kernel.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "cuda_host_shim.h"

// Include LIVE astrophysics domain kernel + LIVE shared atome-mc-cuda kernels.
#include "grrt_woodcock.cu"
#include "compact_queue.cu"
#include "reduce_tallies.cu"

namespace {

using atome_astro::uint8_t;
using atome_astro::uint16_t;
using atome_astro::uint32_t;
using atome_astro::uint64_t;

// Minimal self-contained FIPS 180-4 SHA-256 for zero-dependency parity digest.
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
        const uint64_t total_bits = bit_len_ + static_cast<uint64_t>(buf_len_) * 8ULL;
        buf_[buf_len_++]          = 0x80U;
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
            buf_[buf_len_++] = static_cast<uint8_t>((total_bits >> shift) & 0xFFU);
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
            w[i]              = w[i - 16] + s0 + w[i - 7] + s1;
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
            h                  = g;
            g                  = f;
            f                  = e;
            e                  = d + t1;
            d                  = c;
            c                  = b;
            b                  = a;
            a                  = t1 + t2;
        }
        h_[0] += a;
        h_[1] += b;
        h_[2] += c;
        h_[3] += d;
        h_[4] += e;
        h_[5] += f;
        h_[6] += g;
        h_[7] += h;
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
    const double scaled  = clamped * 255.0 + 0.5;
    uint16_t     lo      = 0U;
    uint16_t     hi      = 255U;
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
    const uint32_t n_lanes  = static_cast<uint32_t>(vals.size());
    const uint32_t n_blocks = (n_lanes + 255U) / 256U;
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
        std::fprintf(stderr, "FAIL: reduce_tallies failed status=%u\n",
                     out_status);
        std::exit(1);
    }
    return out_sum;
}

struct EmulatedResult {
    std::string ppm_sha256;
    uint64_t    red_bits;
};

EmulatedResult render_emulated_tile(const bool     reversed_cta,
                                     const uint32_t steps_per_launch,
                                     const uint32_t row_start,
                                     const uint32_t tile_height)
{
    constexpr uint32_t width     = 16U;
    constexpr uint32_t height    = 12U;
    constexpr uint32_t spp       = 2U;
    constexpr uint32_t max_steps = 384U;
    constexpr uint64_t seed      = 0xB1AC401EULL;

    const atome_astro::SceneParams sc{
        2.0, 68.0, 4.0, 28.0, 14.0, 0.0014, 0.08, 0.48};

    constexpr double cam_radius = 44.0;
    constexpr double cam_az     = 0.35;
    constexpr double cam_el     = 0.095;
    constexpr double fov_y      = 0.72;

    const double cos_el = std::cos(cam_el);
    const double sin_el = std::sin(cam_el);
    const double cos_az = std::cos(cam_az);
    const double sin_az = std::sin(cam_az);
    const double eye_x  = cam_radius * cos_el * cos_az;
    const double eye_y  = cam_radius * sin_el;
    const double eye_z  = cam_radius * cos_el * sin_az;

    double fwd_u = -eye_x, fwd_v = -eye_y, fwd_w = -eye_z;
    atome_astro::astro_normalize_dir(fwd_u, fwd_v, fwd_w);
    double right_u = -fwd_w, right_v = 0.0, right_w = fwd_u;
    atome_astro::astro_normalize_dir(right_u, right_v, right_w);
    double up_u = right_v * fwd_w - right_w * fwd_v;
    double up_v = right_w * fwd_u - right_u * fwd_w;
    double up_w = right_u * fwd_v - right_v * fwd_u;
    atome_astro::astro_normalize_dir(up_u, up_v, up_w);

    const double w_f    = static_cast<double>(width);
    const double h_f    = static_cast<double>(height);
    const double half_h = std::tan(fov_y * 0.5);
    const double half_w = half_h * (w_f / h_f);

    const uint32_t total_rays = width * tile_height * spp;
    const uint64_t stride     = static_cast<uint64_t>(max_steps) * 4ULL + 16ULL;

    std::vector<double>   pos_x(total_rays), pos_y(total_rays), pos_z(total_rays);
    std::vector<double>   dir_u(total_rays), dir_v(total_rays), dir_w(total_rays);
    std::vector<double>   th_r(total_rays, 0.0), th_g(total_rays, 0.0), th_b(total_rays, 0.0);
    std::vector<double>   rad_r(total_rays, 0.0), rad_g(total_rays, 0.0), rad_b(total_rays, 0.0);
    std::vector<uint64_t> rng_origin(total_rays, 0ULL);
    std::vector<uint64_t> rng_counter(total_rays, 0ULL);
    std::vector<uint32_t> active_in(total_rays, 0U);
    std::vector<uint32_t> ray_err(total_rays, 99U);

    const uint32_t init_blocks = (total_rays + 255U) / 256U;
    const auto     init_sched  = make_schedule(init_blocks, reversed_cta);
    atome_astro_shim::launch_permuted_1d(init_sched, init_blocks, 256U, [&] {
        grrt_init_rays(width, height, row_start, tile_height, spp, 0U, spp,
                       seed, 0ULL, stride,
                       eye_x, eye_y, eye_z, fwd_u, fwd_v, fwd_w,
                       right_u, right_v, right_w, up_u, up_v, up_w,
                       half_w, half_h, pos_x.data(), pos_y.data(),
                       pos_z.data(), dir_u.data(), dir_v.data(), dir_w.data(),
                       th_r.data(), th_g.data(), th_b.data(),
                       rad_r.data(), rad_g.data(), rad_b.data(),
                       rng_origin.data(), rng_counter.data(),
                       active_in.data(), ray_err.data());
    });

    std::vector<uint32_t> active_out(total_rays);
    std::vector<uint8_t>  keep_flags(total_rays);
    std::vector<uint32_t> status(total_rays);
    std::vector<uint32_t> local_offsets(total_rays);

    uint32_t n_active = total_rays;
    uint32_t done     = 0U;
    while (done < max_steps && n_active > 0U) {
        const uint32_t rem = max_steps - done;
        const uint32_t sub = (steps_per_launch < rem) ? steps_per_launch : rem;
        const uint32_t n_blocks = (n_active + 255U) / 256U;
        const auto     sched    = make_schedule(n_blocks, reversed_cta);

        atome_astro_shim::launch_permuted_1d(sched, n_blocks, 256U, [&] {
            grrt_woodcock_step(active_in.data(), pos_x.data(), pos_y.data(),
                               pos_z.data(), dir_u.data(), dir_v.data(),
                               dir_w.data(), th_r.data(), th_g.data(),
                               th_b.data(), rad_r.data(), rad_g.data(),
                               rad_b.data(), rng_origin.data(),
                               rng_counter.data(), stride, keep_flags.data(),
                               ray_err.data(), sc.r_s, sc.r_outer, sc.r_in,
                               sc.r_out, sc.disk_sigma0, sc.corona_sigma0,
                               sc.albedo, sc.hg_asymmetry, sub, n_active);
        });

        std::vector<uint32_t> block_totals(n_blocks, 0U);
        std::vector<uint32_t> block_offsets(n_blocks, 0U);
        std::vector<uint32_t> global_offsets(n_active + 1U, 0U);
        uint32_t              kept        = 0U;
        uint32_t              scan_status = 0U;

        atome_astro_shim::launch_permuted_1d(sched, n_blocks, 256U, [&] {
            compact_queue_block_scan(keep_flags.data(), local_offsets.data(),
                                     block_totals.data(), status.data(),
                                     n_active);
        });
        atome_astro_shim::launch_cta_1d(1U, 256U, [&] {
            compact_queue_scan_blocks(block_totals.data(),
                                      block_offsets.data(), &kept,
                                      &scan_status, n_blocks);
        });
        if (scan_status != atome_mc::k_ok) {
            std::fprintf(stderr, "FAIL: compact scan status=%u\n", scan_status);
            std::exit(1);
        }
        atome_astro_shim::launch_permuted_1d(sched, n_blocks, 256U, [&] {
            compact_queue(active_in.data(), keep_flags.data(),
                          local_offsets.data(), block_offsets.data(), &kept,
                          active_out.data(), global_offsets.data(),
                          status.data(), n_active);
        });

        active_in.swap(active_out);
        n_active = kept;
        done += sub;
    }

    for (uint32_t i = 0U; i < total_rays; ++i) {
        if (ray_err[i] != atome_astro::k_ok) {
            std::fprintf(stderr, "FAIL: ray_err[%u]=%u\n", i, ray_err[i]);
            std::exit(1);
        }
    }

    const uint32_t      n_pixels = width * tile_height;
    std::vector<double> accum_r(n_pixels, 0.0);
    std::vector<double> accum_g(n_pixels, 0.0);
    std::vector<double> accum_b(n_pixels, 0.0);
    const uint32_t      px_blocks = (n_pixels + 255U) / 256U;
    const auto          px_sched  = make_schedule(px_blocks, reversed_cta);
    atome_astro_shim::launch_permuted_1d(px_sched, px_blocks, 256U, [&] {
        grrt_accumulate_chunk(rad_r.data(), rad_g.data(), rad_b.data(),
                              accum_r.data(), accum_g.data(), accum_b.data(),
                              n_pixels, spp);
    });

    const double        inv_spp  = 1.0 / static_cast<double>(spp);
    std::vector<double> red_channel(n_pixels, 0.0);

    std::string header = "P6\n" + std::to_string(width) + " "
                         + std::to_string(tile_height) + "\n255\n";
    std::vector<uint8_t> ppm(header.begin(), header.end());
    ppm.reserve(ppm.size() + n_pixels * 3U);

    for (uint32_t p = 0U; p < n_pixels; ++p) {
        const double r = accum_r[p] * inv_spp;
        const double g = accum_g[p] * inv_spp;
        const double b = accum_b[p] * inv_spp;
        red_channel[p] = r;
        ppm.push_back(unit_f64_to_u8(std::sqrt(aces_filmic(r))));
        ppm.push_back(unit_f64_to_u8(std::sqrt(aces_filmic(g))));
        ppm.push_back(unit_f64_to_u8(std::sqrt(aces_filmic(b))));
    }

    const double red_sum = run_gpu_reduce(red_channel, reversed_cta);
    Sha256       sha;
    sha.update(ppm.data(), ppm.size());
    return {sha.final_hex(), atome_astro::astro_f64_to_bits(red_sum)};
}

std::string render_emulated_tiled_sha(const uint32_t steps_per_launch,
                                      const uint32_t tile_h)
{
    constexpr uint32_t width  = 16U;
    constexpr uint32_t height = 12U;
    std::string        header = "P6\n" + std::to_string(width) + " "
                         + std::to_string(height) + "\n255\n";
    Sha256 sha;
    sha.update(reinterpret_cast<const uint8_t*>(header.data()), header.size());
    for (uint32_t y0 = 0U; y0 < height; y0 += tile_h) {
        const uint32_t th = (tile_h < (height - y0)) ? tile_h : (height - y0);
        // Re-render strip and hash its raw RGB payload by calling the strip helper.
        constexpr uint32_t spp       = 2U;
        constexpr uint32_t max_steps = 384U;
        constexpr uint64_t seed      = 0xB1AC401EULL;
        const atome_astro::SceneParams sc{
            2.0, 68.0, 4.0, 28.0, 14.0, 0.0014, 0.08, 0.48};
        constexpr double cam_radius = 44.0, cam_az = 0.35, cam_el = 0.095,
                         fov_y = 0.72;
        const double eye_x = cam_radius * std::cos(cam_el) * std::cos(cam_az);
        const double eye_y = cam_radius * std::sin(cam_el);
        const double eye_z = cam_radius * std::cos(cam_el) * std::sin(cam_az);
        double fwd_u = -eye_x, fwd_v = -eye_y, fwd_w = -eye_z;
        atome_astro::astro_normalize_dir(fwd_u, fwd_v, fwd_w);
        double right_u = -fwd_w, right_v = 0.0, right_w = fwd_u;
        atome_astro::astro_normalize_dir(right_u, right_v, right_w);
        double up_u = right_v * fwd_w - right_w * fwd_v;
        double up_v = right_w * fwd_u - right_u * fwd_w;
        double up_w = right_u * fwd_v - right_v * fwd_u;
        atome_astro::astro_normalize_dir(up_u, up_v, up_w);
        const double half_h     = std::tan(fov_y * 0.5);
        const double half_w     = half_h * (static_cast<double>(width)
                                        / static_cast<double>(height));
        const uint32_t total_rays = width * th * spp;
        const uint64_t stride = static_cast<uint64_t>(max_steps) * 4ULL + 16ULL;
        std::vector<double> pos_x(total_rays), pos_y(total_rays),
            pos_z(total_rays), dir_u(total_rays), dir_v(total_rays),
            dir_w(total_rays), th_r(total_rays), th_g(total_rays),
            th_b(total_rays), rad_r(total_rays), rad_g(total_rays),
            rad_b(total_rays);
        std::vector<uint64_t> rng_origin(total_rays), rng_counter(total_rays);
        std::vector<uint32_t> active_in(total_rays), active_out(total_rays),
            ray_err(total_rays), status(total_rays), local_offsets(total_rays);
        std::vector<uint8_t> keep_flags(total_rays);
        const uint32_t init_blocks = (total_rays + 255U) / 256U;
        atome_astro_shim::launch_cta_1d(init_blocks, 256U, [&] {
            grrt_init_rays(width, height, y0, th, spp, 0U, spp, seed, 0ULL,
                           stride, eye_x, eye_y, eye_z, fwd_u, fwd_v, fwd_w,
                           right_u, right_v, right_w, up_u, up_v, up_w,
                           half_w, half_h, pos_x.data(), pos_y.data(),
                           pos_z.data(), dir_u.data(), dir_v.data(),
                           dir_w.data(), th_r.data(), th_g.data(), th_b.data(),
                           rad_r.data(), rad_g.data(), rad_b.data(),
                           rng_origin.data(), rng_counter.data(),
                           active_in.data(), ray_err.data());
        });
        uint32_t n_active = total_rays, done = 0U;
        while (done < max_steps && n_active > 0U) {
            const uint32_t rem      = max_steps - done;
            const uint32_t sub      = (steps_per_launch < rem) ? steps_per_launch : rem;
            const uint32_t n_blocks = (n_active + 255U) / 256U;
            atome_astro_shim::launch_cta_1d(n_blocks, 256U, [&] {
                grrt_woodcock_step(
                    active_in.data(), pos_x.data(), pos_y.data(), pos_z.data(),
                    dir_u.data(), dir_v.data(), dir_w.data(), th_r.data(),
                    th_g.data(), th_b.data(), rad_r.data(), rad_g.data(),
                    rad_b.data(), rng_origin.data(), rng_counter.data(),
                    stride, keep_flags.data(), ray_err.data(), sc.r_s,
                    sc.r_outer, sc.r_in, sc.r_out, sc.disk_sigma0,
                    sc.corona_sigma0, sc.albedo, sc.hg_asymmetry, sub,
                    n_active);
            });
            std::vector<uint32_t> bt(n_blocks), bo(n_blocks), go(n_active + 1U);
            uint32_t kept = 0U, sst = 0U;
            atome_astro_shim::launch_cta_1d(n_blocks, 256U, [&] {
                compact_queue_block_scan(keep_flags.data(),
                                         local_offsets.data(), bt.data(),
                                         status.data(), n_active);
            });
            atome_astro_shim::launch_cta_1d(1U, 256U, [&] {
                compact_queue_scan_blocks(bt.data(), bo.data(), &kept, &sst,
                                          n_blocks);
            });
            atome_astro_shim::launch_cta_1d(n_blocks, 256U, [&] {
                compact_queue(active_in.data(), keep_flags.data(),
                              local_offsets.data(), bo.data(), &kept,
                              active_out.data(), go.data(), status.data(),
                              n_active);
            });
            active_in.swap(active_out);
            n_active = kept;
            done += sub;
        }
        const uint32_t      n_px = width * th;
        std::vector<double> ar(n_px), ag(n_px), ab(n_px);
        atome_astro_shim::launch_cta_1d((n_px + 255U) / 256U, 256U, [&] {
            grrt_accumulate_chunk(rad_r.data(), rad_g.data(), rad_b.data(),
                                  ar.data(), ag.data(), ab.data(), n_px, spp);
        });
        const double inv_spp = 1.0 / static_cast<double>(spp);
        std::vector<uint8_t> strip;
        strip.reserve(n_px * 3U);
        for (uint32_t p = 0U; p < n_px; ++p) {
            strip.push_back(unit_f64_to_u8(std::sqrt(aces_filmic(ar[p] * inv_spp))));
            strip.push_back(unit_f64_to_u8(std::sqrt(aces_filmic(ag[p] * inv_spp))));
            strip.push_back(unit_f64_to_u8(std::sqrt(aces_filmic(ab[p] * inv_spp))));
        }
        sha.update(strip.data(), strip.size());
    }
    return sha.final_hex();
}

}  // namespace

int main()
{
    const EmulatedResult asc1      = render_emulated_tile(false, 1U, 0U, 12U);
    const EmulatedResult rev16     = render_emulated_tile(true, 16U, 0U, 12U);
    const std::string    tiled_sha = render_emulated_tiled_sha(16U, 5U);
    if (asc1.ppm_sha256 != rev16.ppm_sha256
        || asc1.red_bits != rev16.red_bits) {
        std::fprintf(stderr,
                     "FAIL: CTA/batching permutation changed output "
                     "(asc1=%s/0x%016llx vs rev16=%s/0x%016llx)\n",
                     asc1.ppm_sha256.c_str(),
                     static_cast<unsigned long long>(asc1.red_bits),
                     rev16.ppm_sha256.c_str(),
                     static_cast<unsigned long long>(rev16.red_bits));
        return 1;
    }
    if (asc1.ppm_sha256 != tiled_sha) {
        std::fprintf(stderr,
                     "FAIL: tiled strip SHA-256 mismatch "
                     "(untiled=%s vs tiled=%s)\n",
                     asc1.ppm_sha256.c_str(), tiled_sha.c_str());
        return 1;
    }
    std::printf("ASTRO_CUDA_PPM_SHA256=%s\n", asc1.ppm_sha256.c_str());
    std::printf("ASTRO_CUDA_RED_BITS=0x%016llx\n",
                static_cast<unsigned long long>(asc1.red_bits));
    std::printf("grrt_emulation_test: PASS (3 astro kernels + 2 shared "
                "atome-mc-cuda kernels, CTA+batch+tile 0-bit invariant)\n");
    return 0;
}
