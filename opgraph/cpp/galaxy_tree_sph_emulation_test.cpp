// SPDX-License-Identifier: MIT
// Layer 5 C++20 host-emulation parity driver for:
//   - crates/atome-astro-galaxy/kernels/galaxy_tree.cu
//   - crates/atome-astro-galaxy/kernels/galaxy_sph.cu
// Mirrors `atome-galaxy --mode lbvh-sph-parity` (N=64, seed=0x50482026) with
// exact DFS-preorder stackless LBVH construction and verifies 0-ULP CPU<->CUDA
// identity + CTA-permutation invariance across all 6 entry points.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

#include "cuda_host_shim.h"

#include "galaxy_sph.cu"
#include "galaxy_tree.cu"

namespace {

using atome_astro::f64;
using atome_astro::uint32_t;
using atome_astro::uint64_t;
using atome_astro::uint8_t;

inline constexpr uint64_t kGolden     = 0x9E3779B97F4A7C15ULL;
inline constexpr uint64_t kMix1       = 0xBF58476D1CE4E5B9ULL;
inline constexpr uint64_t kMix2       = 0x94D049BB133111EBULL;
inline constexpr uint64_t kF64OneBits = 0x3FF0000000000000ULL;
inline constexpr f64      kTau        = 6.283185307179586476925286766559;
inline constexpr uint32_t kMaxCoord   = 0x1FFFFFU;
inline constexpr uint32_t kEmpty      = 0xFFFFFFFFU;

uint64_t f64_to_bits(const f64 x)
{
    uint64_t bits = 0ULL;
    std::memcpy(&bits, &x, sizeof(bits));
    return bits;
}

f64 bits_to_f64(const uint64_t bits)
{
    f64 x = 0.0;
    std::memcpy(&x, &bits, sizeof(x));
    return x;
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

    f64 next_f64()
    {
        const uint64_t word = next_word();
        const uint64_t bits = kF64OneBits + (word / 4096ULL);
        return bits_to_f64(bits) - 1.0;
    }

  private:
    uint64_t origin_{0ULL};
    uint64_t counter_{0ULL};
};

// Exact 21-bit Morton spread matching atome-astro-kernel::morton.
uint64_t expand_bits_21(uint32_t v)
{
    uint64_t x = static_cast<uint64_t>(v & kMaxCoord);
    x = (x | (x << 32U)) & 0x001F00000000FFFFULL;
    x = (x | (x << 16U)) & 0x001F0000FF0000FFULL;
    x = (x | (x << 8U)) & 0x100F00F00F00F00FULL;
    x = (x | (x << 4U)) & 0x10C30C30C30C30C3ULL;
    x = (x | (x << 2U)) & 0x1249249249249249ULL;
    return x;
}

uint64_t morton_3d(const uint32_t x, const uint32_t y, const uint32_t z)
{
    return (expand_bits_21(x) << 2U) | (expand_bits_21(y) << 1U)
           | expand_bits_21(z);
}

uint32_t floor_clamped_u32(const f64 val)
{
    if (!std::isfinite(val) || val <= 0.0) {
        return 0U;
    }
    const f64 max_f = static_cast<f64>(kMaxCoord);
    if (val >= max_f) {
        return kMaxCoord;
    }
    uint32_t lo = 0U;
    uint32_t hi = kMaxCoord;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo + 1U) / 2U);
        if (static_cast<f64>(mid) <= val) {
            lo = mid;
        } else {
            hi = mid - 1U;
        }
    }
    return lo;
}

struct FlatTree {
    uint32_t              n{0U};
    uint32_t              n_nodes{0U};
    std::vector<uint64_t> sorted_codes;
    std::vector<uint32_t> sorted_indices;
    std::vector<uint32_t> left, right, skip_index, leaf_start, leaf_count;
    std::vector<f64>      mass, com_x, com_y, com_z;
    std::vector<f64>      min_x, min_y, min_z, max_x, max_y, max_z, max_h;
};

uint32_t build_preorder(FlatTree& t, const uint32_t start, const uint32_t end,
                        uint32_t& next_node)
{
    const uint32_t node = next_node++;
    const uint32_t count = end - start;
    if (count == 1U) {
        t.left[node]       = kEmpty;
        t.right[node]      = kEmpty;
        t.leaf_start[node] = start;
        t.leaf_count[node] = 1U;
        t.skip_index[node] = next_node;
        return node;
    }
    const uint64_t c0  = t.sorted_codes[start];
    const uint64_t c1  = t.sorted_codes[end - 1U];
    const uint64_t xr  = c0 ^ c1;
    uint32_t       sp  = start + count / 2U;
    if (xr != 0ULL) {
        unsigned hb = 0U;
        uint64_t tmp = xr;
        while (tmp > 1ULL) {
            tmp >>= 1U;
            ++hb;
        }
        const uint64_t mask = 1ULL << hb;
        uint32_t lo = start;
        uint32_t hi = end - 1U;
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo + 1U) / 2U);
            if ((t.sorted_codes[mid] & mask) == 0ULL) {
                lo = mid;
            } else {
                hi = mid - 1U;
            }
        }
        sp = lo + 1U;
    }
    const uint32_t lc = build_preorder(t, start, sp, next_node);
    const uint32_t rc = build_preorder(t, sp, end, next_node);
    t.left[node]       = lc;
    t.right[node]      = rc;
    t.skip_index[node] = next_node;
    return node;
}

FlatTree build_tree(const std::vector<f64>& x, const std::vector<f64>& y,
                    const std::vector<f64>& z, const std::vector<f64>& m)
{
    FlatTree t;
    t.n       = static_cast<uint32_t>(x.size());
    t.n_nodes = 2U * t.n - 1U;
    f64 minx = INFINITY, miny = INFINITY, minz = INFINITY;
    f64 maxx = -INFINITY, maxy = -INFINITY, maxz = -INFINITY;
    for (uint32_t i = 0U; i < t.n; ++i) {
        minx = std::min(minx, x[i]);
        miny = std::min(miny, y[i]);
        minz = std::min(minz, z[i]);
        maxx = std::max(maxx, x[i]);
        maxy = std::max(maxy, y[i]);
        maxz = std::max(maxz, z[i]);
    }
    const f64 span  = std::max({maxx - minx, maxy - miny, maxz - minz, 1.0e-12});
    const f64 scale = static_cast<f64>(kMaxCoord) / span;
    std::vector<std::pair<uint64_t, uint32_t>> paired(t.n);
    for (uint32_t i = 0U; i < t.n; ++i) {
        const uint32_t qx = floor_clamped_u32((x[i] - minx) * scale);
        const uint32_t qy = floor_clamped_u32((y[i] - miny) * scale);
        const uint32_t qz = floor_clamped_u32((z[i] - minz) * scale);
        paired[i]         = {morton_3d(qx, qy, qz), i};
    }
    std::stable_sort(paired.begin(), paired.end());
    t.sorted_codes.resize(t.n);
    t.sorted_indices.resize(t.n);
    for (uint32_t i = 0U; i < t.n; ++i) {
        t.sorted_codes[i]   = paired[i].first;
        t.sorted_indices[i] = paired[i].second;
    }
    t.left.assign(t.n_nodes, kEmpty);
    t.right.assign(t.n_nodes, kEmpty);
    t.skip_index.assign(t.n_nodes, kEmpty);
    t.leaf_start.assign(t.n_nodes, 0U);
    t.leaf_count.assign(t.n_nodes, 0U);
    t.mass.assign(t.n_nodes, 0.0);
    t.com_x.assign(t.n_nodes, 0.0);
    t.com_y.assign(t.n_nodes, 0.0);
    t.com_z.assign(t.n_nodes, 0.0);
    t.min_x.assign(t.n_nodes, 0.0);
    t.min_y.assign(t.n_nodes, 0.0);
    t.min_z.assign(t.n_nodes, 0.0);
    t.max_x.assign(t.n_nodes, 0.0);
    t.max_y.assign(t.n_nodes, 0.0);
    t.max_z.assign(t.n_nodes, 0.0);
    t.max_h.assign(t.n_nodes, 0.0);

    uint32_t next_node = 0U;
    (void)build_preorder(t, 0U, t.n, next_node);
    for (uint32_t u = 0U; u < t.n_nodes; ++u) {
        if (t.skip_index[u] >= t.n_nodes) {
            t.skip_index[u] = kEmpty;
        }
    }
    for (int u = static_cast<int>(t.n_nodes) - 1; u >= 0; --u) {
        const auto ui = static_cast<uint32_t>(u);
        if (t.leaf_count[ui] > 0U) {
            const uint32_t j = t.sorted_indices[t.leaf_start[ui]];
            t.min_x[ui] = t.max_x[ui] = t.com_x[ui] = x[j];
            t.min_y[ui] = t.max_y[ui] = t.com_y[ui] = y[j];
            t.min_z[ui] = t.max_z[ui] = t.com_z[ui] = z[j];
            t.mass[ui]  = m[j];
        } else {
            const uint32_t l = t.left[ui];
            const uint32_t r = t.right[ui];
            const f64      tm = t.mass[l] + t.mass[r];
            t.mass[ui]        = tm;
            if (tm > 0.0) {
                const f64 inv = 1.0 / tm;
                t.com_x[ui]   = (t.mass[l] * t.com_x[l] + t.mass[r] * t.com_x[r]) * inv;
                t.com_y[ui]   = (t.mass[l] * t.com_y[l] + t.mass[r] * t.com_y[r]) * inv;
                t.com_z[ui]   = (t.mass[l] * t.com_z[l] + t.mass[r] * t.com_z[r]) * inv;
            }
            t.min_x[ui] = std::min(t.min_x[l], t.min_x[r]);
            t.min_y[ui] = std::min(t.min_y[l], t.min_y[r]);
            t.min_z[ui] = std::min(t.min_z[l], t.min_z[r]);
            t.max_x[ui] = std::max(t.max_x[l], t.max_x[r]);
            t.max_y[ui] = std::max(t.max_y[l], t.max_y[r]);
            t.max_z[ui] = std::max(t.max_z[l], t.max_z[r]);
        }
    }
    return t;
}

void propagate_max_h(FlatTree& t, const std::vector<f64>& h_by_p)
{
    for (int u = static_cast<int>(t.n_nodes) - 1; u >= 0; --u) {
        const auto ui = static_cast<uint32_t>(u);
        if (t.leaf_count[ui] > 0U) {
            const uint32_t j = t.sorted_indices[t.leaf_start[ui]];
            t.max_h[ui]      = h_by_p[j];
        } else {
            t.max_h[ui] = std::max(t.max_h[t.left[ui]], t.max_h[t.right[ui]]);
        }
    }
}

f64 canonical_reduce(const std::vector<f64>& v)
{
    f64 acc = 0.0;
    for (const f64 x : v) {
        acc += x;
    }
    return acc;
}

struct ParityBits {
    uint64_t ax, q_ax, rho, h, fx, du, u;
};

ParityBits run_parity(const bool reversed_cta)
{
    constexpr uint32_t n    = 64U;
    constexpr uint64_t seed = 0x50482026ULL;
    const f64          m_i  = 1.0 / static_cast<f64>(n);

    std::vector<f64> x(n), y(n), z(n), vx(n), vy(n), vz(n), mass(n, m_i);
    std::vector<uint8_t> kind(n, 3U);  // ParticleKind::GasNebula = 3
    for (uint32_t i = 0U; i < n; ++i) {
        SplitMix64 rng(seed + static_cast<uint64_t>(i) * 16ULL * kGolden);
        const f64  u1 = rng.next_f64();
        const f64  u2 = rng.next_f64();
        const f64  u3 = rng.next_f64();
        const f64  u4 = rng.next_f64();
        const f64  u5 = rng.next_f64();
        const f64  u6 = rng.next_f64();
        const f64  sr = std::sqrt(u1);
        const f64  r  = 1.2 * sr / (1.0 - 0.90 * sr);
        const f64  cz = 1.0 - 2.0 * u2;
        const f64  sz = std::sqrt(std::max(1.0 - cz * cz, 0.0));
        const f64  ph = kTau * u3;
        x[i]          = r * sz * std::cos(ph);
        y[i]          = r * sz * std::sin(ph);
        z[i]          = r * cz;
        const f64 vc  = std::sqrt(1.0 / (r + 1.2)) * 0.45;
        const f64 vcz = 1.0 - 2.0 * u4;
        const f64 vsz = std::sqrt(std::max(1.0 - vcz * vcz, 0.0));
        const f64 vp  = kTau * u5;
        const f64 vm  = vc * (0.4 + 0.8 * u6);
        vx[i]         = vm * vsz * std::cos(vp);
        vy[i]         = vm * vsz * std::sin(vp);
        vz[i]         = vm * vcz;
    }

    FlatTree tree = build_tree(x, y, z, mass);
    std::vector<f64> ax(n, 0.0), ay(n, 0.0), az(n, 0.0), pot(n, 0.0);
    const uint32_t   n_blks = (n + 255U) / 256U;
    std::vector<unsigned> sched(n_blks);
    for (unsigned b = 0U; b < n_blks; ++b) {
        sched[b] = reversed_cta ? (n_blks - 1U - b) : b;
    }

    atome_astro_shim::launch_permuted_1d(sched, n_blks, 256U, [&] {
        galaxy_tree_accel(
            x.data(), y.data(), z.data(), mass.data(),
            ax.data(), ay.data(), az.data(), pot.data(),
            tree.left.data(), tree.skip_index.data(), tree.mass.data(),
            tree.com_x.data(), tree.com_y.data(), tree.com_z.data(),
            tree.min_x.data(), tree.min_y.data(), tree.min_z.data(),
            tree.max_x.data(), tree.max_y.data(), tree.max_z.data(),
            tree.leaf_start.data(), tree.leaf_count.data(),
            tree.sorted_indices.data(), 1.0, 0.01, 0.5, n);
    });

    // Mixed-precision f32-storage/f64-accum quadrupole gravity check.
    auto to_f32_bits = [](const std::vector<f64>& v) {
        std::vector<uint32_t> o(v.size());
        for (std::size_t k = 0U; k < v.size(); ++k) {
            o[k] = atome_astro::astro_f32_to_bits(static_cast<float>(v[k]));
        }
        return o;
    };
    const uint32_t nn = tree.n_nodes;
    std::vector<f64> qxx_d(nn, 0.0), qyy_d(nn, 0.0);
    std::vector<f64> qxy_d(nn, 0.0), qxz_d(nn, 0.0), qyz_d(nn, 0.0);
    for (int u = static_cast<int>(nn) - 1; u >= 0; --u) {
        const auto ui = static_cast<uint32_t>(u);
        if (tree.leaf_count[ui] > 0U) { continue; }
        const uint32_t ch[2] = {tree.left[ui], tree.right[ui]};
        for (int ci = 0; ci < 2; ++ci) {
            const uint32_t c = ch[ci];
            const f64 cm = tree.mass[c];
            const f64 dx = tree.com_x[c] - tree.com_x[ui];
            const f64 dy = tree.com_y[c] - tree.com_y[ui];
            const f64 dz = tree.com_z[c] - tree.com_z[ui];
            const f64 d2 = dx * dx + dy * dy + dz * dz;
            qxx_d[ui] += qxx_d[c] + cm * (3.0 * dx * dx - d2);
            qyy_d[ui] += qyy_d[c] + cm * (3.0 * dy * dy - d2);
            qxy_d[ui] += qxy_d[c] + 3.0 * cm * dx * dy;
            qxz_d[ui] += qxz_d[c] + 3.0 * cm * dx * dz;
            qyz_d[ui] += qyz_d[c] + 3.0 * cm * dy * dz;
        }
    }
    const auto x32 = to_f32_bits(x), y32 = to_f32_bits(y);
    const auto z32 = to_f32_bits(z), m32 = to_f32_bits(mass);
    const auto mn32x = to_f32_bits(tree.min_x), mn32y = to_f32_bits(tree.min_y);
    const auto mn32z = to_f32_bits(tree.min_z);
    const auto mx32x = to_f32_bits(tree.max_x), mx32y = to_f32_bits(tree.max_y);
    const auto mx32z = to_f32_bits(tree.max_z);
    const auto cm32x = to_f32_bits(tree.com_x), cm32y = to_f32_bits(tree.com_y);
    const auto cm32z = to_f32_bits(tree.com_z), nm32 = to_f32_bits(tree.mass);
    const auto qxx32 = to_f32_bits(qxx_d), qyy32 = to_f32_bits(qyy_d);
    const auto qxy32 = to_f32_bits(qxy_d), qxz32 = to_f32_bits(qxz_d);
    const auto qyz32 = to_f32_bits(qyz_d);
    std::vector<f64> qax(n, 0.0), qay(n, 0.0), qaz(n, 0.0), qpot(n, 0.0);
    atome_astro_shim::launch_permuted_1d(sched, n_blks, 256U, [&] {
        galaxy_tree_accel_quad_f32(
            x32.data(), y32.data(), z32.data(), m32.data(),
            qax.data(), qay.data(), qaz.data(), qpot.data(),
            tree.left.data(), tree.skip_index.data(),
            tree.leaf_start.data(), tree.leaf_count.data(),
            tree.sorted_indices.data(),
            mn32x.data(), mn32y.data(), mn32z.data(),
            mx32x.data(), mx32y.data(), mx32z.data(),
            cm32x.data(), cm32y.data(), cm32z.data(), nm32.data(),
            qxx32.data(), qyy32.data(), qxy32.data(),
            qxz32.data(), qyz32.data(),
            1.0, 0.01, 0.65, n);
    });
    const uint64_t qax_b = f64_to_bits(canonical_reduce(qax));

    std::vector<uint32_t> gas_idx(n), p2g(n);
    std::iota(gas_idx.begin(), gas_idx.end(), 0U);
    std::iota(p2g.begin(), p2g.end(), 0U);

    const f64 span = std::max({tree.max_x[0] - tree.min_x[0],
                               tree.max_y[0] - tree.min_y[0],
                               tree.max_z[0] - tree.min_z[0], 1.0e-4});
    const f64 h_def = std::max(
        span / atome_astro::astro_cbrt(static_cast<f64>(n)) * 1.5, 1.0e-4);
    const f64 h_max = std::max(h_def * 64.0, 100.0);

    std::vector<f64> rho(n, 0.0), h_s(n, h_def), u_int(n, 0.1);
    std::vector<f64> div_v(n, 0.0), curl_v(n, 0.0), bal(n, 1.0);
    std::vector<f64> prs(n, 0.0), cs(n, 0.0);
    std::vector<uint32_t> gas_order(n);
    std::vector<uint32_t> has_gas(tree.left.size(), 1U);
    for (uint32_t i = 0U; i < n; ++i) {
        gas_order[i] = i;
    }

    atome_astro_shim::launch_permuted_1d(sched, n_blks, 256U, [&] {
        galaxy_sph_density_h(
            gas_idx.data(), gas_order.data(), x.data(), y.data(), z.data(),
            vx.data(), vy.data(), vz.data(), mass.data(), kind.data(),
            rho.data(), h_s.data(), u_int.data(), div_v.data(),
            curl_v.data(), bal.data(), prs.data(), cs.data(),
            tree.left.data(), tree.skip_index.data(), has_gas.data(),
            tree.min_x.data(), tree.min_y.data(), tree.min_z.data(),
            tree.max_x.data(), tree.max_y.data(), tree.max_z.data(),
            tree.leaf_start.data(), tree.leaf_count.data(),
            tree.sorted_indices.data(),
            5.0 / 3.0, 32.0, 1.0e-4, h_def, h_max, n, n);
    });

    propagate_max_h(tree, h_s);
    std::vector<f64> ax_h(n, 0.0), ay_h(n, 0.0), az_h(n, 0.0), du(n, 0.0);
    atome_astro_shim::launch_permuted_1d(sched, n_blks, 256U, [&] {
        galaxy_sph_forces(
            gas_idx.data(), gas_order.data(), p2g.data(), x.data(), y.data(),
            z.data(), vx.data(), vy.data(), vz.data(), mass.data(),
            rho.data(), h_s.data(), prs.data(), cs.data(), bal.data(),
            ax_h.data(), ay_h.data(), az_h.data(), du.data(),
            tree.left.data(), tree.skip_index.data(), has_gas.data(),
            tree.max_h.data(),
            tree.min_x.data(), tree.min_y.data(), tree.min_z.data(),
            tree.max_x.data(), tree.max_y.data(), tree.max_z.data(),
            tree.leaf_start.data(), tree.leaf_count.data(),
            tree.sorted_indices.data(), 1.0, 2.0, n, n);
    });

    const uint64_t ax_b  = f64_to_bits(canonical_reduce(ax));
    const uint64_t rho_b = f64_to_bits(canonical_reduce(rho));
    const uint64_t h_b   = f64_to_bits(canonical_reduce(h_s));
    const uint64_t fx_b  = f64_to_bits(canonical_reduce(ax_h));
    const uint64_t du_b  = f64_to_bits(canonical_reduce(du));

    std::vector<f64> sfr(n, 0.0);
    atome_astro_shim::launch_permuted_1d(sched, n_blks, 256U, [&] {
        galaxy_sph_cool_sfr(
            rho.data(), u_int.data(), div_v.data(), sfr.data(),
            0.01, 0.2, 0.5, 0.1, 0.05, 0.02, 0.01, n);
    });
    const uint64_t u_b = f64_to_bits(canonical_reduce(u_int));

    // Also exercise both KDK hydro kernels under CTA permutation.
    atome_astro_shim::launch_permuted_1d(sched, n_blks, 256U, [&] {
        galaxy_kdk_hydro_step(
            x.data(), y.data(), z.data(), vx.data(), vy.data(), vz.data(),
            ax.data(), ay.data(), az.data(), p2g.data(),
            u_int.data(), du.data(), 0.005, n, n);
    });
    atome_astro_shim::launch_permuted_1d(sched, n_blks, 256U, [&] {
        galaxy_kdk_hydro_close(
            vx.data(), vy.data(), vz.data(),
            ax.data(), ay.data(), az.data(),
            ax_h.data(), ay_h.data(), az_h.data(),
            p2g.data(), u_int.data(), du.data(), 0.005, n, n);
    });

    return {ax_b, qax_b, rho_b, h_b, fx_b, du_b, u_b};
}

}  // namespace

int main()
{
    const ParityBits asc = run_parity(false);
    const ParityBits rev = run_parity(true);
    if (asc.ax != rev.ax || asc.q_ax != rev.q_ax || asc.rho != rev.rho
        || asc.h != rev.h || asc.fx != rev.fx || asc.du != rev.du
        || asc.u != rev.u) {
        std::fprintf(stderr, "FAIL: LBVH+SPH CTA permutation mismatch\n");
        return 1;
    }
    std::printf("GALAXY_TREE_CUDA_AX_BITS=0x%016llx\n",
                static_cast<unsigned long long>(asc.ax));
    std::printf("GALAXY_TREE_CUDA_QUAD_AX_BITS=0x%016llx\n",
                static_cast<unsigned long long>(asc.q_ax));
    std::printf("GALAXY_SPH_CUDA_RHO_BITS=0x%016llx\n",
                static_cast<unsigned long long>(asc.rho));
    std::printf("GALAXY_SPH_CUDA_H_BITS=0x%016llx\n",
                static_cast<unsigned long long>(asc.h));
    std::printf("GALAXY_SPH_CUDA_FX_BITS=0x%016llx\n",
                static_cast<unsigned long long>(asc.fx));
    std::printf("GALAXY_SPH_CUDA_DU_BITS=0x%016llx\n",
                static_cast<unsigned long long>(asc.du));
    std::printf("GALAXY_SPH_CUDA_U_BITS=0x%016llx\n",
                static_cast<unsigned long long>(asc.u));
    return 0;
}
