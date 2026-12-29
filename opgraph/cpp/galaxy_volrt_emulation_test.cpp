// SPDX-License-Identifier: MIT
// Layer 5 C++20 host-emulation parity driver for:
//   - crates/atome-astro-galaxy/kernels/galaxy_volrt.cu
// Mirrors `atome-galaxy --mode volrt-parity` (N=64, seed=0x564F4C52, 8^3 grid)
// with uint32_t bitwise-f32 voxel buffers + 8x8x8 block majorants and verifies
// 0-ULP CPU<->CUDA identity + CTA-permutation invariance across all 3 kernels.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "cuda_host_shim.h"

#include "galaxy_volrt.cu"
#include "galaxy_sph.cu"

namespace {

using atome_astro::f32;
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
    uint64_t b = 0ULL;
    std::memcpy(&b, &x, sizeof(b));
    return b;
}

f64 bits_to_f64(const uint64_t b)
{
    f64 x = 0.0;
    std::memcpy(&x, &b, sizeof(x));
    return x;
}

f32 bits_to_f32_local(const uint32_t b)
{
    f32 x = 0.0f;
    std::memcpy(&x, &b, sizeof(x));
    return x;
}

class SplitMix64 {
  public:
    explicit SplitMix64(const uint64_t origin) : origin_(origin) {}

    uint64_t next_word()
    {
        const uint64_t nc = counter_ + 1ULL;
        uint64_t       z  = origin_ + nc * kGolden;
        z                 = (z ^ (z >> 30U)) * kMix1;
        z                 = (z ^ (z >> 27U)) * kMix2;
        counter_          = nc;
        return z ^ (z >> 31U);
    }

    f64 next_f64()
    {
        const uint64_t word = next_word();
        return bits_to_f64(kF64OneBits + (word / 4096ULL)) - 1.0;
    }

  private:
    uint64_t origin_{0ULL};
    uint64_t counter_{0ULL};
};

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

uint32_t floor_clamped_u32(const f64 val)
{
    if (!std::isfinite(val) || val <= 0.0) {
        return 0U;
    }
    if (val >= static_cast<f64>(kMaxCoord)) {
        return kMaxCoord;
    }
    uint32_t lo = 0U, hi = kMaxCoord;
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
    uint32_t              n{0U}, n_nodes{0U};
    std::vector<uint64_t> sorted_codes;
    std::vector<uint32_t> sorted_indices, left, right, skip, ls, lc, has_gas;
    std::vector<f64>      minx, miny, minz, maxx, maxy, maxz, maxh;
};

uint32_t build_pre(FlatTree& t, uint32_t s, uint32_t e, uint32_t& nxt)
{
    const uint32_t u = nxt++;
    if (e - s == 1U) {
        t.ls[u]   = s;
        t.lc[u]   = 1U;
        t.skip[u] = nxt;
        return u;
    }
    const uint64_t xr = t.sorted_codes[s] ^ t.sorted_codes[e - 1U];
    uint32_t       sp = s + (e - s) / 2U;
    if (xr != 0ULL) {
        unsigned hb = 0U;
        uint64_t tmp = xr;
        while (tmp > 1ULL) {
            tmp >>= 1U;
            ++hb;
        }
        const uint64_t mask = 1ULL << hb;
        uint32_t lo = s, hi = e - 1U;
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
    t.left[u]  = build_pre(t, s, sp, nxt);
    t.right[u] = build_pre(t, sp, e, nxt);
    t.skip[u]  = nxt;
    return u;
}

FlatTree build_tree(const std::vector<f64>& x, const std::vector<f64>& y,
                    const std::vector<f64>& z)
{
    FlatTree t;
    t.n       = static_cast<uint32_t>(x.size());
    t.n_nodes = 2U * t.n - 1U;
    f64 lx = INFINITY, ly = INFINITY, lz = INFINITY;
    f64 hx = -INFINITY, hy = -INFINITY, hz = -INFINITY;
    for (uint32_t i = 0U; i < t.n; ++i) {
        lx = std::min(lx, x[i]); ly = std::min(ly, y[i]); lz = std::min(lz, z[i]);
        hx = std::max(hx, x[i]); hy = std::max(hy, y[i]); hz = std::max(hz, z[i]);
    }
    const f64 sc = static_cast<f64>(kMaxCoord)
                   / std::max({hx - lx, hy - ly, hz - lz, 1.0e-12});
    std::vector<std::pair<uint64_t, uint32_t>> p(t.n);
    for (uint32_t i = 0U; i < t.n; ++i) {
        const uint64_t qx = expand_bits_21(floor_clamped_u32((x[i] - lx) * sc));
        const uint64_t qy = expand_bits_21(floor_clamped_u32((y[i] - ly) * sc));
        const uint64_t qz = expand_bits_21(floor_clamped_u32((z[i] - lz) * sc));
        p[i] = {(qx << 2U) | (qy << 1U) | qz, i};
    }
    std::stable_sort(p.begin(), p.end());
    t.sorted_codes.resize(t.n);
    t.sorted_indices.resize(t.n);
    for (uint32_t i = 0U; i < t.n; ++i) {
        t.sorted_codes[i]   = p[i].first;
        t.sorted_indices[i] = p[i].second;
    }
    t.left.assign(t.n_nodes, kEmpty);
    t.right.assign(t.n_nodes, kEmpty);
    t.skip.assign(t.n_nodes, kEmpty);
    t.ls.assign(t.n_nodes, 0U);
    t.lc.assign(t.n_nodes, 0U);
    t.has_gas.assign(t.n_nodes, 1U);
    t.minx.assign(t.n_nodes, 0.0); t.miny.assign(t.n_nodes, 0.0);
    t.minz.assign(t.n_nodes, 0.0); t.maxx.assign(t.n_nodes, 0.0);
    t.maxy.assign(t.n_nodes, 0.0); t.maxz.assign(t.n_nodes, 0.0);
    t.maxh.assign(t.n_nodes, 0.0);
    uint32_t nxt = 0U;
    (void)build_pre(t, 0U, t.n, nxt);
    for (uint32_t u = 0U; u < t.n_nodes; ++u) {
        if (t.skip[u] >= t.n_nodes) {
            t.skip[u] = kEmpty;
        }
    }
    for (int u = static_cast<int>(t.n_nodes) - 1; u >= 0; --u) {
        const auto ui = static_cast<uint32_t>(u);
        if (t.lc[ui] > 0U) {
            const uint32_t j = t.sorted_indices[t.ls[ui]];
            t.minx[ui] = t.maxx[ui] = x[j];
            t.miny[ui] = t.maxy[ui] = y[j];
            t.minz[ui] = t.maxz[ui] = z[j];
        } else {
            const uint32_t l = t.left[ui], r = t.right[ui];
            t.minx[ui] = std::min(t.minx[l], t.minx[r]);
            t.miny[ui] = std::min(t.miny[l], t.miny[r]);
            t.minz[ui] = std::min(t.minz[l], t.minz[r]);
            t.maxx[ui] = std::max(t.maxx[l], t.maxx[r]);
            t.maxy[ui] = std::max(t.maxy[l], t.maxy[r]);
            t.maxz[ui] = std::max(t.maxz[l], t.maxz[r]);
        }
    }
    return t;
}

struct VolrtBits {
    uint64_t kappa, jr, sigma, tr0, nested, agn;
};

VolrtBits run_parity(const bool reversed_cta)
{
    constexpr uint32_t n    = 64U;
    constexpr uint64_t seed = 0x564F4C52ULL;
    const f64          m_i  = 1.0 / static_cast<f64>(n);

    std::vector<f64> x(n), y(n), z(n), vx(n), vy(n), vz(n), mass(n, m_i);
    std::vector<f64> lum(n, 1.0), temp_k(n, 6500.0);
    std::vector<uint8_t> kind(n, 0U);
    std::vector<uint32_t> gas_idx, p2g(n, kEmpty);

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
        // ParticleKind: Bulge=1, DiskStar=2, GasNebula=3
        if (i % 4U == 0U) {
            kind[i] = 3U;
            p2g[i]  = static_cast<uint32_t>(gas_idx.size());
            gas_idx.push_back(i);
        } else if (i % 4U == 1U) {
            kind[i] = 1U;
        } else {
            kind[i] = 2U;
        }
    }

    FlatTree tree = build_tree(x, y, z);
    const auto n_gas = static_cast<uint32_t>(gas_idx.size());
    const f64 span = std::max({tree.maxx[0] - tree.minx[0],
                               tree.maxy[0] - tree.miny[0],
                               tree.maxz[0] - tree.minz[0], 0.05});
    const f64 h_def = std::max(span / std::cbrt(static_cast<f64>(n_gas)) * 1.5, 0.05);

    std::vector<f64> rho(n_gas, 0.0), h_s(n_gas, h_def), u_int(n_gas, 0.05);
    std::vector<f64> div_v(n_gas, 0.0), curl_v(n_gas, 0.0), bal(n_gas, 1.0);
    std::vector<f64> prs(n_gas, 0.0), cs(n_gas, 0.0);
    std::vector<f64> dust(n_gas, 0.2), sfr(n_gas, 0.0);

    std::vector<uint32_t> gas_order(n_gas, 0U);
    for (uint32_t i = 0U; i < n_gas; ++i) {
        gas_order[i] = i;
    }
    for (int u = static_cast<int>(tree.n_nodes) - 1; u >= 0; --u) {
        const auto ui = static_cast<uint32_t>(u);
        if (tree.lc[ui] > 0U) {
            const uint32_t j = tree.sorted_indices[tree.ls[ui]];
            tree.has_gas[ui] = (kind[j] == 3U) ? 1U : 0U;
        } else {
            tree.has_gas[ui] =
                tree.has_gas[tree.left[ui]] | tree.has_gas[tree.right[ui]];
        }
    }
    std::vector<unsigned> sched1{0U};
    atome_astro_shim::launch_permuted_1d(sched1, 1U, 256U, [&] {
        galaxy_sph_density_h(
            gas_idx.data(), gas_order.data(), x.data(), y.data(), z.data(),
            vx.data(), vy.data(), vz.data(), mass.data(), kind.data(),
            rho.data(), h_s.data(), u_int.data(), div_v.data(),
            curl_v.data(), bal.data(), prs.data(), cs.data(),
            tree.left.data(), tree.skip.data(), tree.has_gas.data(),
            tree.minx.data(), tree.miny.data(), tree.minz.data(),
            tree.maxx.data(), tree.maxy.data(), tree.maxz.data(),
            tree.ls.data(), tree.lc.data(), tree.sorted_indices.data(),
            5.0 / 3.0, 32.0, 0.05, h_def, 15.0, n_gas, n);
    });

    for (int u = static_cast<int>(tree.n_nodes) - 1; u >= 0; --u) {
        const auto ui = static_cast<uint32_t>(u);
        if (tree.lc[ui] > 0U) {
            const uint32_t j  = tree.sorted_indices[tree.ls[ui]];
            const uint32_t gi = p2g[j];
            tree.maxh[ui]     = (gi != kEmpty) ? h_s[gi] : 0.0;
        } else {
            tree.maxh[ui] = std::max(tree.maxh[tree.left[ui]],
                                     tree.maxh[tree.right[ui]]);
        }
    }

    constexpr uint32_t gx = 8U, gy = 8U, gz = 8U;
    constexpr uint32_t nv = gx * gy * gz;
    std::vector<uint32_t> kappa(nv, 0U), jr(nv, 0U), jg(nv, 0U), jb(nv, 0U);
    const uint32_t nb = (nv + 255U) / 256U;
    std::vector<unsigned> sched(nb);
    for (unsigned b = 0U; b < nb; ++b) {
        sched[b] = reversed_cta ? (nb - 1U - b) : b;
    }

    atome_astro_shim::launch_permuted_1d(sched, nb, 256U, [&] {
        galaxy_volrt_deposit(
            x.data(), y.data(), z.data(), mass.data(), lum.data(),
            temp_k.data(), kind.data(), p2g.data(), rho.data(), h_s.data(),
            dust.data(), sfr.data(),
            kappa.data(), jr.data(), jg.data(), jb.data(),
            tree.left.data(), tree.skip.data(), tree.maxh.data(),
            tree.minx.data(), tree.miny.data(), tree.minz.data(),
            tree.maxx.data(), tree.maxy.data(), tree.maxz.data(),
            tree.ls.data(), tree.lc.data(), tree.sorted_indices.data(),
            0.0, 0.0, 0.0, 6.0, 6.0, 6.0, gx, gy, gz, n_gas, n, nv);
    });

    std::vector<f64> block_sig(1U, 0.0);
    std::vector<uint32_t> occ_mask(1U, 0U);
    atome_astro_shim::launch_permuted_1d(sched1, 1U, 256U, [&] {
        galaxy_volrt_majorant(kappa.data(), block_sig.data(),
                              gx, gy, gz, 1U, 1U, 1U);
    });
    atome_astro_shim::launch_permuted_1d(sched1, 1U, 256U, [&] {
        galaxy_volrt_occ_mask(kappa.data(), jr.data(), jg.data(), jb.data(),
                              occ_mask.data(), gx, gy, gz, 1U, 1U, 1U);
    });

    f64 ox = 0.0, oy = 0.0, oz = -8.0, dx = 0.0, dy = 0.0, dz = 1.0;
    f64 rr = 0.0, rg = 0.0, rb = 0.0, tr0 = 1.0, tr1 = 1.0, tr2 = 1.0;
    uint64_t rstate = 0x123456789ABCDEF0ULL;
    atome_astro_shim::launch_permuted_1d(sched1, 1U, 256U, [&] {
        galaxy_volrt_track(
            &ox, &oy, &oz, &dx, &dy, &dz,
            &rr, &rg, &rb, &tr0, &tr1, &tr2, &rstate,
            kappa.data(), jr.data(), jg.data(), jb.data(),
            block_sig.data(), 0.0, 0.0, 0.0, 6.0, 6.0, 6.0,
            gx, gy, gz, 1U, 1U, 1U, 20.0, 0U, 1U);
    });

    // Verify galaxy_volrt_render_nested on the deposited 8^3 grid (both inner/outer).
    constexpr uint32_t rw = 8U, rh = 6U, rpx = rw * rh;
    const f64 dist = 20.0, el = 0.7, az = 0.4, fov = 0.72;
    const f64 se = std::sin(el), ce = std::cos(el);
    const f64 sa = std::sin(az), ca = std::cos(az);
    const f64 ex = dist * ce * ca, ey = dist * ce * sa, ez = dist * se;
    const f64 flen = std::max(std::sqrt(ex * ex + ey * ey + ez * ez), 1.0e-12);
    const f64 fwdx = -ex / flen, fwdy = -ey / flen, fwdz = -ez / flen;
    const bool use_z = std::fabs(fwdz) < 0.95;
    const f64 wux = 0.0, wuy = use_z ? 0.0 : 1.0, wuz = use_z ? 1.0 : 0.0;
    const f64 rtx = fwdy * wuz - fwdz * wuy;
    const f64 rty = fwdz * wux - fwdx * wuz;
    const f64 rtz = fwdx * wuy - fwdy * wux;
    const f64 rlen = std::max(std::sqrt(rtx * rtx + rty * rty + rtz * rtz), 1.0e-12);
    const f64 rx = rtx / rlen, ry = rty / rlen, rz = rtz / rlen;
    const f64 ux = ry * fwdz - rz * fwdy;
    const f64 uy = rz * fwdx - rx * fwdz;
    const f64 uz = rx * fwdy - ry * fwdx;
    const f64 half_h = std::tan(0.5 * fov);
    const f64 half_w = half_h * (static_cast<f64>(rw) / static_cast<f64>(rh));
    const f64 max_dist = dist + 2.5 * 60.0;
    const f64 cam_f64[16] = {
        ex, ey, ez, fwdx, fwdy, fwdz, rx, ry, rz, ux, uy, uz,
        half_w, half_h, max_dist, 1.0
    };
    const f64 grid_f64[15] = {
        0.0, 0.0, 0.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0,
        1.0, 1.0, 1.0, 0.68, 1.00, 1.44
    };
    const uint32_t grid_u32[6] = {gx, gy, gz, gx, gy, gz};
    std::vector<f64> or_(rpx, 0.0), og(rpx, 0.0), ob(rpx, 0.0);
    std::vector<f64> otr(rpx, 0.0), otg(rpx, 0.0), otb(rpx, 0.0);
    atome_astro_shim::launch_permuted_1d(sched1, 1U, 256U, [&] {
        galaxy_volrt_render_nested(
            kappa.data(), jr.data(), jg.data(), jb.data(), occ_mask.data(),
            kappa.data(), jr.data(), jg.data(), jb.data(), occ_mask.data(),
            cam_f64, grid_f64, grid_u32,
            or_.data(), og.data(), ob.data(),
            otr.data(), otg.data(), otb.data(),
            rw, rh, 0U, rh, seed);
    });
    // Smoke-verify GPU deep-field sky + perimeter spikes + packed f32 output.
    std::vector<uint32_t> rgb_u32(rpx * 3U, 0U);
    atome_astro_shim::launch_permuted_1d(sched1, 1U, 256U, [&] {
        galaxy_volrt_composite_sky_f32(
            or_.data(), og.data(), ob.data(),
            otr.data(), otg.data(), otb.data(),
            cam_f64, rgb_u32.data(), rw, rh, 0U, rh, 1U, 0.75, seed);
    });
    f64 sky_sum = 0.0;
    for (uint32_t u : rgb_u32) {
        sky_sum += static_cast<f64>(bits_to_f32_local(u));
    }
    if (!(sky_sum > 0.0) || !std::isfinite(sky_sum)) {
        std::fprintf(stderr, "FAIL: composite_sky_f32 invalid output\n");
        std::exit(1);
    }
    // Smoke-verify GPU per-particle dust optical depth.
    std::vector<f64> star_tau(n, 0.0);
    atome_astro_shim::launch_permuted_1d(sched1, 1U, 256U, [&] {
        galaxy_volrt_star_attenuate(
            x.data(), y.data(), z.data(), kind.data(),
            kappa.data(), kappa.data(), grid_f64, grid_u32,
            ex, ey, ez, star_tau.data(), n);
    });
    for (f64 tv : star_tau) {
        if (!std::isfinite(tv) || tv < 0.0 || tv > 16.0) {
            std::fprintf(stderr, "FAIL: star_attenuate out of range\n");
            std::exit(1);
        }
    }
    f64 nested_sum = 0.0;
    for (uint32_t i = 0U; i < rpx; ++i) {
        nested_sum += or_[i] + og[i] + ob[i];
    }

    // Verify galaxy_volrt_agn_pass (Seyfert 2 cone + core + lensing arcs).
    const f64 agn_f64[24] = {
        1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 16.0,
        14.0, 0.62, 8.5, 11.5, 0.58,
        0.16, 0.95, 0.90, 1.00, 0.16, 0.28,
        5.5, 0.7, 2.6, 18.0, 4.2
    };
    const f64 lens_f64[8] = {1.0, 5.4, 0.42, 0.24, 0.06, 0.0, 0.0, 0.0};
    std::vector<f64> ar(rpx, 0.0), ag(rpx, 0.0), ab(rpx, 0.0);
    atome_astro_shim::launch_permuted_1d(sched1, 1U, 256U, [&] {
        galaxy_volrt_agn_pass(
            cam_f64, agn_f64, lens_f64,
            otr.data(), otg.data(), otb.data(),
            ar.data(), ag.data(), ab.data(),
            rw, rh, 0U, rh);
    });
    f64 agn_sum = 0.0;
    for (uint32_t i = 0U; i < rpx; ++i) {
        agn_sum += ar[i] + ag[i] + ab[i];
    }

    f64 k_sum = 0.0, jr_sum = 0.0, sm_sum = 0.0;
    for (uint32_t i = 0U; i < nv; ++i) {
        k_sum  += static_cast<f64>(bits_to_f32_local(kappa[i]));
        jr_sum += static_cast<f64>(bits_to_f32_local(jr[i]));
    }
    for (const f64 s : block_sig) {
        sm_sum += s;
    }
    return {f64_to_bits(k_sum), f64_to_bits(jr_sum), f64_to_bits(sm_sum),
            f64_to_bits(tr0), f64_to_bits(nested_sum), f64_to_bits(agn_sum)};
}

}  // namespace

int main()
{
    const VolrtBits asc = run_parity(false);
    const VolrtBits rev = run_parity(true);
    if (asc.kappa != rev.kappa || asc.jr != rev.jr || asc.sigma != rev.sigma
        || asc.tr0 != rev.tr0 || asc.nested != rev.nested
        || asc.agn != rev.agn) {
        std::fprintf(stderr, "FAIL: VolRT CTA permutation mismatch\n");
        return 1;
    }
    std::printf("GALAXY_VOLRT_CUDA_KAPPA_BITS=0x%016llx\n",
                static_cast<unsigned long long>(asc.kappa));
    std::printf("GALAXY_VOLRT_CUDA_JR_BITS=0x%016llx\n",
                static_cast<unsigned long long>(asc.jr));
    std::printf("GALAXY_VOLRT_CUDA_SIGMA_BITS=0x%016llx\n",
                static_cast<unsigned long long>(asc.sigma));
    std::printf("GALAXY_VOLRT_CUDA_TR0_BITS=0x%016llx\n",
                static_cast<unsigned long long>(asc.tr0));
    std::printf("GALAXY_VOLRT_CUDA_NESTED_BITS=0x%016llx\n",
                static_cast<unsigned long long>(asc.nested));
    std::printf("GALAXY_VOLRT_CUDA_AGN_BITS=0x%016llx\n",
                static_cast<unsigned long long>(asc.agn));
    return 0;
}
