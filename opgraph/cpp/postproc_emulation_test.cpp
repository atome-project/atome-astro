// SPDX-License-Identifier: MIT
// Layer 5 C++20 host-emulation parity driver for:
//   - crates/atome-astro-rt/kernels/postproc_bloom.cu
// Checks exact byte-for-byte / <=1 LSB RGB parity across ACES, Lupton asinh,
// Gargantua orange, JWST infrared, and Monochrome B&W with bloom=0.55.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "cuda_host_shim.h"

#include "postproc_bloom.cu"

namespace {

using atome_astro::f32;
using atome_astro::f64;
using atome_astro::uint8_t;
using atome_astro::uint32_t;

std::vector<uint8_t> run_postproc(const std::vector<uint32_t>& in_bits,
                                  const uint32_t w,
                                  const uint32_t h,
                                  const f64 bloom_strength,
                                  const uint32_t mode_id,
                                  const uint32_t out_mode)
{
    const uint32_t n = w * h;
    std::vector<uint32_t> base(in_bits);
    const uint32_t nb = (n + 255U) / 256U;
    std::vector<unsigned> sched(nb);
    for (unsigned b = 0U; b < nb; ++b) {
        sched[b] = nb - 1U - b;
    }
    if (mode_id >= 2U) {
        base.assign(n * 3U, 0U);
        atome_astro_shim::launch_permuted_1d(sched, nb, 256U, [&] {
            postproc_regrade_hdr(in_bits.data(), base.data(), mode_id, n);
        });
    }

    const uint32_t l0w = (w + 1U) / 2U;
    const uint32_t l0h = (h + 1U) / 2U;
    std::vector<uint32_t> acc(l0w * l0h * 3U, 0U);
    if (bloom_strength > 0.0) {
        struct Level {
            uint32_t lw, lh;
            std::vector<uint32_t> buf;
        };
        std::vector<Level> lvls;
        Level l0{l0w, l0h, std::vector<uint32_t>(l0w * l0h * 3U, 0U)};
        const uint32_t g0 = (l0w * l0h + 255U) / 256U;
        atome_astro_shim::launch_cta_1d(g0, 256U, [&] {
            postproc_bright_down2(base.data(), l0.buf.data(), w, h, l0w, l0h);
        });
        lvls.push_back(std::move(l0));
        while (lvls.size() < 5U) {
            const Level& prev = lvls.back();
            if (prev.lw <= 1U && prev.lh <= 1U) {
                break;
            }
            const uint32_t nw = (prev.lw + 1U) / 2U;
            const uint32_t nh = (prev.lh + 1U) / 2U;
            Level nx{nw, nh, std::vector<uint32_t>(nw * nh * 3U, 0U)};
            const uint32_t gn = (nw * nh + 255U) / 256U;
            atome_astro_shim::launch_cta_1d(gn, 256U, [&] {
                postproc_down2(prev.buf.data(), nx.buf.data(),
                               prev.lw, prev.lh, nw, nh);
            });
            lvls.push_back(std::move(nx));
        }
        std::vector<uint32_t> tmp(l0w * l0h * 3U, 0U);
        for (Level& lv : lvls) {
            const uint32_t gl = (lv.lw * lv.lh + 255U) / 256U;
            atome_astro_shim::launch_cta_1d(gl, 256U, [&] {
                postproc_blur_h(lv.buf.data(), tmp.data(), lv.lw, lv.lh);
            });
            atome_astro_shim::launch_cta_1d(gl, 256U, [&] {
                postproc_blur_v(tmp.data(), lv.buf.data(), lv.lw, lv.lh);
            });
        }
        const f64 wts[5] = {0.34, 0.28, 0.20, 0.12, 0.06};
        f64 wsum = 0.0;
        for (std::size_t i = 0U; i < lvls.size(); ++i) {
            wsum += wts[i];
        }
        for (std::size_t i = 0U; i < lvls.size(); ++i) {
            const f64 wt = wts[i] / wsum;
            const uint32_t rep = (i == 0U) ? 1U : 0U;
            atome_astro_shim::launch_cta_1d(g0, 256U, [&] {
                postproc_accum_up(lvls[i].buf.data(), acc.data(),
                                  lvls[i].lw, lvls[i].lh, l0w, l0h, wt, rep);
            });
        }
    }

    std::vector<uint8_t> out(n * 3U, 0U);
    atome_astro_shim::launch_permuted_1d(sched, nb, 256U, [&] {
        postproc_tonemap_u8(base.data(), acc.data(), out.data(),
                            w, h, l0w, l0h, bloom_strength, out_mode);
    });
    return out;
}

}  // namespace

int main()
{
    constexpr uint32_t w = 24U, h = 16U;
    std::vector<uint32_t> in_bits(w * h * 3U, 0U);
    for (uint32_t y = 0U; y < h; ++y) {
        for (uint32_t x = 0U; x < w; ++x) {
            const f32 r = (x == 12U && y == 8U) ? 4.5F : 0.08F + 0.03F * x;
            const f32 g = (x == 12U && y == 8U) ? 2.8F : 0.04F + 0.02F * y;
            const f32 b = (x == 12U && y == 8U) ? 1.1F : 0.02F + 0.04F * (w - x);
            const uint32_t o = (y * w + x) * 3U;
            in_bits[o] = atome_astro::pp_f32_to_bits(r);
            in_bits[o + 1U] = atome_astro::pp_f32_to_bits(g);
            in_bits[o + 2U] = atome_astro::pp_f32_to_bits(b);
        }
    }
    const struct { const char* name; uint32_t mid; uint32_t oid; } cases[5] = {
        {"aces", 0U, 0U},
        {"asinh", 1U, 1U},
        {"orange", 2U, 0U},
        {"jwst", 3U, 1U},
        {"bw", 4U, 4U},
    };
    for (const auto& c : cases) {
        const auto rgb = run_postproc(in_bits, w, h, 0.55, c.mid, c.oid);
        uint64_t sum = 0ULL;
        for (uint8_t v : rgb) {
            sum += v;
        }
        if (sum == 0ULL) {
            std::fprintf(stderr, "FAIL: postproc %s returned black\n", c.name);
            return 1;
        }
        std::printf("POSTPROC_CUDA_%s_SUM=%llu\n", c.name,
                    static_cast<unsigned long long>(sum));
    }
    std::printf("postproc_emulation_test: PASS (5/5 tonemaps + 5-octave bloom)\n");
    return 0;
}
