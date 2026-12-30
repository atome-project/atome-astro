// SPDX-License-Identifier: MIT
// Host C++20 opgraph parity test for galaxy_lbvh_build.cu (4/4 kernels).
// Matches `atome-galaxy --mode lbvh-build-parity` at exact 0-ULP.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <vector>

#include "cuda_host_shim.h"
#include "galaxy_lbvh_build.cu"

namespace {

inline constexpr uint64_t kGolden     = 0x9E3779B97F4A7C15ULL;
inline constexpr uint64_t kMix1       = 0xBF58476D1CE4E5B9ULL;
inline constexpr uint64_t kMix2       = 0x94D049BB133111EBULL;
inline constexpr uint64_t kF64OneBits = 0x3FF0000000000000ULL;
inline constexpr double   kTau        = 6.283185307179586476925286766559;

inline uint64_t f64_bits(const double v)
{
    uint64_t b = 0ULL;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

inline double bits_to_f64(const uint64_t b)
{
    double v = 0.0;
    std::memcpy(&v, &b, sizeof(v));
    return v;
}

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

    double next_f64()
    {
        const uint64_t word = next_word();
        const uint64_t bits = kF64OneBits + (word / 4096ULL);
        return bits_to_f64(bits) - 1.0;
    }

  private:
    uint64_t origin_{0ULL};
    uint64_t counter_{0ULL};
};

inline double canonical_reduce_host(const std::vector<double>& vals)
{
    // Exact ascending sum matching canonical_reduce_f64 for N <= 256.
    double acc = 0.0;
    for (const double x : vals) {
        acc += x;
    }
    return acc;
}

void compute_levels_bfs(
    const uint32_t n,
    const std::vector<uint32_t>& left,
    const std::vector<uint32_t>& right,
    std::vector<std::vector<uint32_t>>& out_levels)
{
    out_levels.clear();
    if (n <= 1U) {
        return;
    }
    const uint32_t n_int = n - 1U;
    std::vector<uint32_t> frontier = {0U};
    while (!frontier.empty()) {
        std::vector<uint32_t> next;
        for (const uint32_t u : frontier) {
            if (left[u] < n_int) {
                next.push_back(left[u]);
            }
            if (right[u] < n_int) {
                next.push_back(right[u]);
            }
        }
        out_levels.push_back(frontier);
        frontier = std::move(next);
    }
    std::reverse(out_levels.begin(), out_levels.end());
}

}  // namespace

int main()
{
    constexpr uint32_t N       = 64U;
    constexpr uint32_t N_INT   = N - 1U;
    constexpr uint32_t N_NODES = 2U * N - 1U;
    constexpr uint64_t kSeed   = 0x6A1A4701ULL;

    // Exact mirror of ic::generate_parity_cluster(64, 0x6A1A4701).
    std::vector<double> x(N), y(N), z(N), mass(N);
    const double m_i = 1.0 / static_cast<double>(N);
    for (uint32_t i = 0U; i < N; ++i) {
        const uint64_t origin = kSeed + (static_cast<uint64_t>(i) * 16ULL) * kGolden;
        SplitMix64 rng(origin);
        const double u1 = rng.next_f64();
        const double u2 = rng.next_f64();
        const double u3 = rng.next_f64();
        const double sr = std::sqrt(u1);
        const double r = 1.2 * sr / (1.0 - 0.90 * sr);
        const double cz = 1.0 - 2.0 * u2;
        const double sz_arg = 1.0 - cz * cz;
        const double sz = std::sqrt((sz_arg > 0.0) ? sz_arg : 0.0);
        const double phi = kTau * u3;
        x[i] = r * sz * std::cos(phi);
        y[i] = r * sz * std::sin(phi);
        z[i] = r * cz;
        mass[i] = m_i;
    }

    double min_x = x[0], min_y = y[0], min_z = z[0];
    double max_x = x[0], max_y = y[0], max_z = z[0];
    for (uint32_t i = 1; i < N; ++i) {
        min_x = std::min(min_x, x[i]);
        min_y = std::min(min_y, y[i]);
        min_z = std::min(min_z, z[i]);
        max_x = std::max(max_x, x[i]);
        max_y = std::max(max_y, y[i]);
        max_z = std::max(max_z, z[i]);
    }
    const double span =
        std::max({max_x - min_x, max_y - min_y, max_z - min_z, 1.0e-12});
    const double scale = 2097151.0 / span;

    std::vector<atome_astro::uint64_t> codes(N, 0ULL);
    for (uint32_t i = 0; i < N; ++i) {
        blockIdx.x = i / 256U;
        threadIdx.x = i % 256U;
        galaxy_lbvh_morton_codes(
            x.data(), y.data(), z.data(), codes.data(),
            min_x, min_y, min_z, scale, N);
    }

    uint64_t morton_hash = 0ULL;
    for (uint32_t i = 0; i < N; ++i) {
        const uint64_t w = static_cast<uint64_t>(i) + 1ULL;
        morton_hash ^=
            static_cast<uint64_t>(codes[i]) * ((w * kGolden) | 1ULL);
    }

    std::vector<uint32_t> order(N);
    std::iota(order.begin(), order.end(), 0U);
    std::sort(order.begin(), order.end(), [&](const uint32_t a, const uint32_t b) {
        if (codes[a] != codes[b]) {
            return codes[a] < codes[b];
        }
        return a < b;
    });
    std::vector<atome_astro::uint64_t> sorted_codes(N);
    for (uint32_t i = 0; i < N; ++i) {
        sorted_codes[i] = codes[order[i]];
    }

    std::vector<atome_astro::uint32_t> left(N_INT, 0U), right(N_INT, 0U);
    for (uint32_t i = 0; i < N_INT; ++i) {
        blockIdx.x = i / 256U;
        threadIdx.x = i % 256U;
        galaxy_lbvh_karras_ranges(
            sorted_codes.data(), left.data(), right.data(), N);
    }

    uint64_t topo_hash = 0ULL;
    for (uint32_t i = 0; i < N_INT; ++i) {
        const uint64_t iw = static_cast<uint64_t>(i) + 1ULL;
        topo_hash = topo_hash * 1099511628211ULL
                    + (static_cast<uint64_t>(left[i])
                       ^ (static_cast<uint64_t>(right[i]) << 17)
                       ^ iw);
    }

    std::vector<double> aabb_min_x(N_NODES, 0.0), aabb_min_y(N_NODES, 0.0),
        aabb_min_z(N_NODES, 0.0), aabb_max_x(N_NODES, 0.0),
        aabb_max_y(N_NODES, 0.0), aabb_max_z(N_NODES, 0.0),
        com_x(N_NODES, 0.0), com_y(N_NODES, 0.0), com_z(N_NODES, 0.0),
        node_mass(N_NODES, 0.0);

    for (uint32_t i = 0; i < N; ++i) {
        blockIdx.x = i / 256U;
        threadIdx.x = i % 256U;
        galaxy_lbvh_aabb_leaf(
            x.data(), y.data(), z.data(), mass.data(), order.data(),
            aabb_min_x.data(), aabb_min_y.data(), aabb_min_z.data(),
            aabb_max_x.data(), aabb_max_y.data(), aabb_max_z.data(),
            com_x.data(), com_y.data(), com_z.data(), node_mass.data(), N);
    }

    std::vector<std::vector<uint32_t>> levels;
    compute_levels_bfs(N, left, right, levels);
    for (const auto& lvl : levels) {
        const uint32_t cnt = static_cast<uint32_t>(lvl.size());
        for (uint32_t tid = 0; tid < cnt; ++tid) {
            blockIdx.x = tid / 256U;
            threadIdx.x = tid % 256U;
            galaxy_lbvh_aabb_merge(
                left.data(), right.data(),
                aabb_min_x.data(), aabb_min_y.data(), aabb_min_z.data(),
                aabb_max_x.data(), aabb_max_y.data(), aabb_max_z.data(),
                com_x.data(), com_y.data(), com_z.data(), node_mass.data(),
                lvl.data(), cnt, N);
        }
    }

    const double aabb_sum =
        canonical_reduce_host(aabb_min_x) + canonical_reduce_host(aabb_max_z);
    const double com_sum =
        canonical_reduce_host(com_x) + canonical_reduce_host(node_mass);

    std::cout << std::hex;
    std::cout << "GALAXY_LBVH_BUILD_CUDA_MORTON_BITS=0x";
    std::cout.width(16);
    std::cout.fill('0');
    std::cout << morton_hash << "\n";
    std::cout << "GALAXY_LBVH_BUILD_CUDA_TOPO_BITS=0x";
    std::cout.width(16);
    std::cout.fill('0');
    std::cout << topo_hash << "\n";
    std::cout << "GALAXY_LBVH_BUILD_CUDA_AABB_BITS=0x";
    std::cout.width(16);
    std::cout.fill('0');
    std::cout << f64_bits(aabb_sum) << "\n";
    std::cout << "GALAXY_LBVH_BUILD_CUDA_COM_BITS=0x";
    std::cout.width(16);
    std::cout.fill('0');
    std::cout << f64_bits(com_sum) << "\n";

    // Also verify GPU-resident bbox + 4-bit LSD radix sort + skip links.
    std::vector<atome_astro::f64> blk_b(6U, 0.0), bbox(8U, 0.0);
    blockDim.x = 256U; gridDim.x = 1U; blockIdx.x = 0U;
    for (uint32_t tid = 0U; tid < 256U; ++tid) {
        threadIdx.x = tid;
        galaxy_lbvh_bbox_block(x.data(), y.data(), z.data(), blk_b.data(), N);
    }
    for (uint32_t tid = 0U; tid < 256U; ++tid) {
        threadIdx.x = tid;
        galaxy_lbvh_bbox_finalize(blk_b.data(), bbox.data(), 1U);
    }
    std::vector<atome_astro::uint64_t> k_a(N), k_b(N);
    std::vector<atome_astro::uint32_t> v_a(N), v_b(N);
    for (uint32_t tid = 0U; tid < 256U; ++tid) {
        threadIdx.x = tid;
        galaxy_lbvh_morton_init(x.data(), y.data(), z.data(), bbox.data(),
                                k_a.data(), v_a.data(), N);
    }
    std::vector<atome_astro::uint32_t> bc(16U, 0U), off(16U, 0U), tsum(1U, 0U);
    for (uint32_t shift = 0U; shift < 64U; shift += 4U) {
        for (uint32_t tid = 0U; tid < 256U; ++tid) {
            threadIdx.x = tid;
            galaxy_radix_hist(k_a.data(), bc.data(), shift, N, 1U);
        }
        for (uint32_t tid = 0U; tid < 256U; ++tid) {
            threadIdx.x = tid;
            galaxy_radix_scan_tile(bc.data(), off.data(), tsum.data(), 16U);
        }
        for (uint32_t tid = 0U; tid < 256U; ++tid) {
            threadIdx.x = tid;
            galaxy_radix_scatter(k_a.data(), v_a.data(), off.data(),
                                 k_b.data(), v_b.data(), shift, N, 1U);
        }
        k_a.swap(k_b);
        v_a.swap(v_b);
    }
    for (uint32_t i = 0U; i < N; ++i) {
        if (k_a[i] != sorted_codes[i] || v_a[i] != order[i]) {
            std::cerr << "FAIL: GPU radix sort mismatch at i=" << i << "\n";
            return 1;
        }
    }

    // Multi-CTA (N=300, 2 blocks of 256) ascending vs reversed schedule check.
    auto run_multicta = [&](const std::vector<unsigned>& sched) {
        constexpr uint32_t NM       = 300U;
        constexpr uint32_t NM_INT   = NM - 1U;
        constexpr uint32_t NM_NODES = 2U * NM - 1U;
        constexpr uint32_t NB       = (NM + 255U) / 256U;
        std::vector<double> mx(NM), my(NM), mz(NM), mm(NM, 1.0 / NM);
        for (uint32_t i = 0U; i < NM; ++i) {
            const uint64_t orig = kSeed + (static_cast<uint64_t>(i) * 16ULL) * kGolden;
            SplitMix64 rng(orig);
            const double u1 = rng.next_f64();
            const double u2 = rng.next_f64();
            const double u3 = rng.next_f64();
            const double sr = std::sqrt(u1);
            const double r  = 1.2 * sr / (1.0 - 0.90 * sr);
            const double cz = 1.0 - 2.0 * u2;
            const double sz = std::sqrt(std::max(0.0, 1.0 - cz * cz));
            const double ph = kTau * u3;
            mx[i] = r * sz * std::cos(ph);
            my[i] = r * sz * std::sin(ph);
            mz[i] = r * cz;
        }
        double lx = mx[0], ly = my[0], lz = mz[0];
        double hx = mx[0], hy = my[0], hz = mz[0];
        for (uint32_t i = 1U; i < NM; ++i) {
            lx = std::min(lx, mx[i]); ly = std::min(ly, my[i]); lz = std::min(lz, mz[i]);
            hx = std::max(hx, mx[i]); hy = std::max(hy, my[i]); hz = std::max(hz, mz[i]);
        }
        const double sp = std::max({hx - lx, hy - ly, hz - lz, 1.0e-12});
        const double sc = 2097151.0 / sp;
        std::vector<atome_astro::uint64_t> mc(NM, 0ULL);
        atome_astro_shim::launch_permuted_1d(sched, NB, 256U, [&] {
            galaxy_lbvh_morton_codes(
                mx.data(), my.data(), mz.data(), mc.data(), lx, ly, lz, sc, NM);
        });
        uint64_t mh = 0ULL;
        for (uint32_t i = 0U; i < NM; ++i) {
            const uint64_t w = static_cast<uint64_t>(i) + 1ULL;
            mh ^= static_cast<uint64_t>(mc[i]) * ((w * kGolden) | 1ULL);
        }
        std::vector<uint32_t> ord(NM);
        std::iota(ord.begin(), ord.end(), 0U);
        std::sort(ord.begin(), ord.end(), [&](const uint32_t a, const uint32_t b) {
            return (mc[a] != mc[b]) ? (mc[a] < mc[b]) : (a < b);
        });
        std::vector<atome_astro::uint64_t> scodes(NM);
        for (uint32_t i = 0U; i < NM; ++i) {
            scodes[i] = mc[ord[i]];
        }
        std::vector<atome_astro::uint32_t> lf(NM_INT, 0U), rt(NM_INT, 0U);
        atome_astro_shim::launch_permuted_1d(sched, NB, 256U, [&] {
            galaxy_lbvh_karras_ranges(scodes.data(), lf.data(), rt.data(), NM);
        });
        uint64_t th = 0ULL;
        for (uint32_t i = 0U; i < NM_INT; ++i) {
            const uint64_t iw = static_cast<uint64_t>(i) + 1ULL;
            th = th * 1099511628211ULL
                 + (static_cast<uint64_t>(lf[i])
                    ^ (static_cast<uint64_t>(rt[i]) << 17) ^ iw);
        }
        std::vector<double> ax0(NM_NODES, 0.0), ay0(NM_NODES, 0.0), az0(NM_NODES, 0.0),
            ax1(NM_NODES, 0.0), ay1(NM_NODES, 0.0), az1(NM_NODES, 0.0),
            cx(NM_NODES, 0.0), cy(NM_NODES, 0.0), cz(NM_NODES, 0.0), nm(NM_NODES, 0.0);
        atome_astro_shim::launch_permuted_1d(sched, NB, 256U, [&] {
            galaxy_lbvh_aabb_leaf(
                mx.data(), my.data(), mz.data(), mm.data(), ord.data(),
                ax0.data(), ay0.data(), az0.data(), ax1.data(), ay1.data(), az1.data(),
                cx.data(), cy.data(), cz.data(), nm.data(), NM);
        });
        std::vector<std::vector<uint32_t>> lvls;
        compute_levels_bfs(NM, lf, rt, lvls);
        for (const auto& lv : lvls) {
            const uint32_t cnt = static_cast<uint32_t>(lv.size());
            const uint32_t g   = (cnt + 255U) / 256U;
            std::vector<unsigned> ls(g);
            for (unsigned bi = 0U; bi < g; ++bi) {
                ls[bi] = (sched[0] == 0U) ? bi : (g - 1U - bi);
            }
            atome_astro_shim::launch_permuted_1d(ls, g, 256U, [&] {
                galaxy_lbvh_aabb_merge(
                    lf.data(), rt.data(),
                    ax0.data(), ay0.data(), az0.data(), ax1.data(), ay1.data(), az1.data(),
                    cx.data(), cy.data(), cz.data(), nm.data(), lv.data(), cnt, NM);
            });
        }
        return std::tuple<uint64_t, uint64_t, uint64_t, uint64_t>{
            mh, th,
            f64_bits(canonical_reduce_host(ax0) + canonical_reduce_host(az1)),
            f64_bits(canonical_reduce_host(cx) + canonical_reduce_host(nm)),
        };
    };
    const auto asc_m = run_multicta({0U, 1U});
    const auto rev_m = run_multicta({1U, 0U});
    if (asc_m != rev_m) {
        std::cerr << "FAIL: LBVH build multi-CTA permutation mismatch\n";
        return 1;
    }
    std::cout << "galaxy_lbvh_build_emulation_test: PASS (multi-CTA 0-bit invariant)\n";
    return 0;
}
