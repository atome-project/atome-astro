// SPDX-License-Identifier: MIT
// Layer 3 C++20 host-emulation parity driver combining:
//   - crates/atome-astro-galaxy/kernels/galaxy_nbody.cu (galaxy N-body domain)
//   - ../atome-mc/crates/atome-mc-cuda/kernels/reduce_tallies.cu (shared core)
// Reproduces generate_parity_cluster(64, 0x6A1A4701ULL) bit-for-bit, runs
// initialize_accel + 8 KDK steps under ascending and reversed CTA schedules,
// verifies 0-bit CTA invariance, and emits IEEE-754 energy and position bits.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "cuda_host_shim.h"

#include "galaxy_nbody.cu"
#include "reduce_tallies.cu"

namespace {

using atome_astro::f64;
using atome_astro::uint32_t;
using atome_astro::uint64_t;

inline constexpr uint64_t kGolden     = 0x9E3779B97F4A7C15ULL;
inline constexpr uint64_t kMix1       = 0xBF58476D1CE4E5B9ULL;
inline constexpr uint64_t kMix2       = 0x94D049BB133111EBULL;
inline constexpr uint64_t kF64OneBits = 0x3FF0000000000000ULL;
inline constexpr f64      kTau        = 6.283185307179586476925286766559;

class SplitMix64 {
  public:
    explicit SplitMix64(const uint64_t origin) : origin_(origin) {}

    uint64_t next_word()
    {
        const uint64_t next_c = counter_ + 1ULL;
        const uint64_t state  = origin_ + next_c * kGolden;
        uint64_t       z      = state;
        z                     = (z ^ (z >> 30U)) * kMix1;
        z                     = (z ^ (z >> 27U)) * kMix2;
        counter_              = next_c;
        return z ^ (z >> 31U);
    }

    f64 next_f64()
    {
        const uint64_t word = next_word();
        const uint64_t bits = kF64OneBits + (word / 4096ULL);
        return atome_astro::astro_bits_to_f64(bits) - 1.0;
    }

  private:
    uint64_t origin_{0ULL};
    uint64_t counter_{0ULL};
};

struct GalaxySoa {
    uint32_t         n{0U};
    std::vector<f64> x, y, z;
    std::vector<f64> vx, vy, vz;
    std::vector<f64> ax, ay, az;
    std::vector<f64> pot;
    std::vector<f64> mass;
    std::vector<f64> ke_lane;
    std::vector<f64> pe_lane;
};

GalaxySoa generate_parity_cluster(const uint32_t n, const uint64_t seed)
{
    GalaxySoa s;
    s.n = n;
    s.x.resize(n, 0.0);
    s.y.resize(n, 0.0);
    s.z.resize(n, 0.0);
    s.vx.resize(n, 0.0);
    s.vy.resize(n, 0.0);
    s.vz.resize(n, 0.0);
    s.ax.resize(n, 0.0);
    s.ay.resize(n, 0.0);
    s.az.resize(n, 0.0);
    s.pot.resize(n, 0.0);
    s.mass.resize(n, 0.0);
    s.ke_lane.resize(n, 0.0);
    s.pe_lane.resize(n, 0.0);

    const f64 m_i = 1.0 / static_cast<f64>(n);
    for (uint32_t i = 0U; i < n; ++i) {
        const uint64_t origin = seed
                                + (static_cast<uint64_t>(i) * 16ULL) * kGolden;
        SplitMix64     rng(origin);
        const f64      u1 = rng.next_f64();
        const f64      u2 = rng.next_f64();
        const f64      u3 = rng.next_f64();
        const f64      u4 = rng.next_f64();
        const f64      u5 = rng.next_f64();
        const f64      u6 = rng.next_f64();

        const f64 sr      = std::sqrt(u1);
        const f64 r       = 1.2 * sr / (1.0 - 0.90 * sr);
        const f64 cz      = 1.0 - 2.0 * u2;
        const f64 sz_arg  = 1.0 - cz * cz;
        const f64 sz      = std::sqrt((sz_arg > 0.0) ? sz_arg : 0.0);
        const f64 phi     = kTau * u3;
        s.x[i]            = r * sz * std::cos(phi);
        s.y[i]            = r * sz * std::sin(phi);
        s.z[i]            = r * cz;

        const f64 v_circ  = std::sqrt(1.0 / (r + 1.2)) * 0.45;
        const f64 vcz     = 1.0 - 2.0 * u4;
        const f64 vsz_arg = 1.0 - vcz * vcz;
        const f64 vsz     = std::sqrt((vsz_arg > 0.0) ? vsz_arg : 0.0);
        const f64 vphi    = kTau * u5;
        const f64 vmag    = v_circ * (0.4 + 0.8 * u6);
        s.vx[i]           = vmag * vsz * std::cos(vphi);
        s.vy[i]           = vmag * vsz * std::sin(vphi);
        s.vz[i]           = vmag * vcz;
        s.mass[i]         = m_i;
    }
    return s;
}

std::vector<unsigned> make_schedule(const unsigned grid, const bool reversed)
{
    std::vector<unsigned> sched(grid);
    for (unsigned b = 0U; b < grid; ++b) {
        sched[b] = reversed ? (grid - 1U - b) : b;
    }
    return sched;
}

f64 run_gpu_reduce(const std::vector<f64>& vals, const bool reversed)
{
    const uint32_t        n_lanes  = static_cast<uint32_t>(vals.size());
    const uint32_t        n_blocks = (n_lanes + 255U) / 256U;
    std::vector<f64>      partials(n_blocks, 0.0);
    std::vector<uint32_t> blk_status(n_blocks, 0U);
    f64                   out_sum    = 0.0;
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
        std::fprintf(stderr, "FAIL: reduce_tallies status=%u\n", out_status);
        std::exit(1);
    }
    return out_sum;
}

struct EmulatedResult {
    uint64_t energy_bits;
    uint64_t pos_bits;
};

EmulatedResult run_emulation(const uint32_t n_particles,
                             const uint64_t seed,
                             const uint32_t steps,
                             const bool     reversed_cta)
{
    constexpr f64 g_const   = 1.0;
    constexpr f64 softening = 0.08;
    constexpr f64 eps2      = softening * softening;
    constexpr f64 dt        = 0.015;

    GalaxySoa      s      = generate_parity_cluster(n_particles, seed);
    const uint32_t n_blks = (s.n + 255U) / 256U;
    const auto     sched  = make_schedule(n_blks, reversed_cta);

    atome_astro_shim::launch_permuted_1d(sched, n_blks, 256U, [&] {
        galaxy_direct_accel(s.x.data(), s.y.data(), s.z.data(), s.mass.data(),
                            s.ax.data(), s.ay.data(), s.az.data(),
                            s.pot.data(), g_const, eps2, s.n);
    });

    f64 ke = 0.0;
    f64 pe = 0.0;
    for (uint32_t step = 0U; step < steps; ++step) {
        atome_astro_shim::launch_permuted_1d(sched, n_blks, 256U, [&] {
            galaxy_kick_drift(s.x.data(), s.y.data(), s.z.data(), s.vx.data(),
                              s.vy.data(), s.vz.data(), s.ax.data(),
                              s.ay.data(), s.az.data(), dt, s.n);
        });
        atome_astro_shim::launch_permuted_1d(sched, n_blks, 256U, [&] {
            galaxy_direct_accel(s.x.data(), s.y.data(), s.z.data(),
                                s.mass.data(), s.ax.data(), s.ay.data(),
                                s.az.data(), s.pot.data(), g_const, eps2, s.n);
        });
        atome_astro_shim::launch_permuted_1d(sched, n_blks, 256U, [&] {
            galaxy_kick_close(s.vx.data(), s.vy.data(), s.vz.data(),
                              s.ax.data(), s.ay.data(), s.az.data(),
                              s.mass.data(), s.pot.data(), s.ke_lane.data(),
                              s.pe_lane.data(), dt, s.n);
        });
        ke = run_gpu_reduce(s.ke_lane, reversed_cta);
        pe = run_gpu_reduce(s.pe_lane, reversed_cta);
    }

    const f64 total_energy = ke + pe;
    const f64 pos_sum      = run_gpu_reduce(s.x, reversed_cta);
    return {
        atome_astro::astro_f64_to_bits(total_energy),
        atome_astro::astro_f64_to_bits(pos_sum),
    };
}

}  // namespace

int main()
{
    constexpr atome_astro::uint64_t seed  = 0x6A1A4701ULL;
    constexpr atome_astro::uint32_t steps = 8U;

    const EmulatedResult asc = run_emulation(64U, seed, steps, false);
    const EmulatedResult rev = run_emulation(64U, seed, steps, true);
    if (asc.energy_bits != rev.energy_bits || asc.pos_bits != rev.pos_bits) {
        std::fprintf(stderr,
                     "FAIL: CTA permutation mismatch (n=64) "
                     "asc=(0x%016llx,0x%016llx) rev=(0x%016llx,0x%016llx)\n",
                     static_cast<unsigned long long>(asc.energy_bits),
                     static_cast<unsigned long long>(asc.pos_bits),
                     static_cast<unsigned long long>(rev.energy_bits),
                     static_cast<unsigned long long>(rev.pos_bits));
        return 1;
    }

    // Exercise multi-CTA arrival permutation invariance across 2 blocks.
    const EmulatedResult m_asc = run_emulation(300U, seed, 2U, false);
    const EmulatedResult m_rev = run_emulation(300U, seed, 2U, true);
    if (m_asc.energy_bits != m_rev.energy_bits
        || m_asc.pos_bits != m_rev.pos_bits) {
        std::fprintf(stderr,
                     "FAIL: multi-CTA permutation mismatch (n=300) "
                     "asc=(0x%016llx,0x%016llx) rev=(0x%016llx,0x%016llx)\n",
                     static_cast<unsigned long long>(m_asc.energy_bits),
                     static_cast<unsigned long long>(m_asc.pos_bits),
                     static_cast<unsigned long long>(m_rev.energy_bits),
                     static_cast<unsigned long long>(m_rev.pos_bits));
        return 1;
    }

    std::printf("GALAXY_CUDA_ENERGY_BITS=0x%016llx\n",
                static_cast<unsigned long long>(asc.energy_bits));
    std::printf("GALAXY_CUDA_POS_BITS=0x%016llx\n",
                static_cast<unsigned long long>(asc.pos_bits));
    std::printf("galaxy_emulation_test: PASS (3 galaxy kernels + "
                "reduce_tallies, single+multi-CTA 0-bit invariant)\n");
    return 0;
}
