// SPDX-License-Identifier: MIT
// C++20 host emulation parity harness for Track E stars_rt.cu (4 kernels).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "cuda_host_shim.h"
#include "stars_rt.cu"

namespace {

uint64_t f64_bits(const double v)
{
    uint64_t out = 0ULL;
    std::memcpy(&out, &v, sizeof(out));
    return out;
}

void cross3(const double a[3], const double b[3], double out[3])
{
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

void norm3(double v[3])
{
    const double l = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (l > 1.0e-15) {
        v[0] /= l;
        v[1] /= l;
        v[2] /= l;
    } else {
        v[0] = 0.0;
        v[1] = 0.0;
        v[2] = 1.0;
    }
}

void star_tint(const double temp_k, double out[3])
{
    const double t = std::min(std::max(temp_k, 1200.0), 80000.0) * 0.01;
    if (t <= 66.0) {
        out[0] = 1.0;
        out[1] = std::clamp(0.390081578 * std::log(t) - 0.631841444, 0.0, 1.0);
    } else {
        const double u = std::max(t - 60.0, 1.0);
        out[0] = std::clamp(
            1.292936186 * std::exp(std::log(u) * -0.1332047592), 0.0, 1.0);
        out[1] = std::clamp(
            1.129890861 * std::exp(std::log(u) * -0.0755148492), 0.0, 1.0);
    }
    if (t >= 66.0) {
        out[2] = 1.0;
    } else if (t <= 19.0) {
        out[2] = 0.0;
    } else {
        out[2] = std::clamp(
            0.543206789 * std::log(t - 10.0) - 1.196254089, 0.0, 1.0);
    }
}

template <class Fn>
uint64_t launch_and_sum(
    Fn kernel,
    const double u[24],
    const double* field,
    const uint32_t field_n,
    const uint32_t w,
    const uint32_t h,
    const uint64_t seed)
{
    const uint32_t n = w * h;
    std::vector<double> r(n, 0.0), g(n, 0.0), b(n, 0.0);
    blockDim = {256U, 1U, 1U};
    const uint32_t grid = (n + 255U) / 256U;
    gridDim = {grid, 1U, 1U};
    for (uint32_t bx = 0U; bx < grid; ++bx) {
        blockIdx = {bx, 0U, 0U};
        for (uint32_t tx = 0U; tx < 256U; ++tx) {
            threadIdx = {tx, 0U, 0U};
            kernel(u, field, r.data(), g.data(), b.data(),
                w, h, 0U, h, field_n, seed);
        }
    }
    double s = 0.0;
    for (uint32_t i = 0U; i < n; ++i) {
        s += r[i] + g[i] + b[i];
    }
    return f64_bits(s);
}

template <class Fn>
uint64_t launch_tiled_and_sum(
    Fn kernel,
    const double u[24],
    const double* field,
    const uint32_t field_n,
    const uint32_t w,
    const uint32_t h,
    const uint32_t tile_h,
    const uint64_t seed)
{
    double s = 0.0;
    blockDim = {256U, 1U, 1U};
    for (uint32_t y0 = 0U; y0 < h; y0 += tile_h) {
        const uint32_t tr = std::min(tile_h, h - y0);
        const uint32_t n = w * tr;
        std::vector<double> r(n, 0.0), g(n, 0.0), b(n, 0.0);
        const uint32_t grid = (n + 255U) / 256U;
        gridDim = {grid, 1U, 1U};
        for (uint32_t bx = 0U; bx < grid; ++bx) {
            blockIdx = {bx, 0U, 0U};
            for (uint32_t tx = 0U; tx < 256U; ++tx) {
                threadIdx = {tx, 0U, 0U};
                kernel(u, field, r.data(), g.data(), b.data(),
                    w, h, y0, tr, field_n, seed);
            }
        }
        for (uint32_t i = 0U; i < n; ++i) {
            s += r[i] + g[i] + b[i];
        }
    }
    return f64_bits(s);
}

template <class Fn>
uint64_t launch_permuted_and_sum(
    Fn kernel,
    const double u[24],
    const double* field,
    const uint32_t field_n,
    const uint32_t w,
    const uint32_t h,
    const uint64_t seed,
    const std::vector<unsigned>& sched)
{
    const uint32_t n = w * h;
    std::vector<double> r(n, 0.0), g(n, 0.0), b(n, 0.0);
    const uint32_t grid = (n + 255U) / 256U;
    atome_astro_shim::launch_permuted_1d(sched, grid, 256U, [&] {
        kernel(u, field, r.data(), g.data(), b.data(),
            w, h, 0U, h, field_n, seed);
    });
    double s = 0.0;
    for (uint32_t i = 0U; i < n; ++i) {
        s += r[i] + g[i] + b[i];
    }
    return f64_bits(s);
}

std::vector<double> build_parity_tde_voxel_field(double& rho_max_out)
{
    constexpr uint32_t GN = 8U;
    std::vector<double> data(GN * GN * GN * 4U, 0.0);
    const double bx = -10.0, by = -10.0, bz = -4.0;
    const double idx = 7.0 / 20.0, idy = 7.0 / 20.0, idz = 7.0 / 8.0;
    rho_max_out = 0.0;
    for (uint32_t iz = 0U; iz < GN; ++iz) {
        const double z = bz + static_cast<double>(iz) / idz;
        for (uint32_t iy = 0U; iy < GN; ++iy) {
            const double y = by + static_cast<double>(iy) / idy;
            for (uint32_t ix = 0U; ix < GN; ++ix) {
                const double x = bx + static_cast<double>(ix) / idx;
                const double r = std::sqrt(x * x + y * y);
                const double dr = (r - 4.5) / 2.6;
                const double dz = z / 1.8;
                const double rho = std::exp(-(dr * dr) - dz * dz);
                const double tk = 6000.0 + 12000.0 * rho;
                const double vx = -y * 0.08;
                const double vy = x * 0.08;
                const size_t off = ((iz * GN + iy) * GN + ix) * 4U;
                data[off] = rho;
                data[off + 1U] = tk;
                data[off + 2U] = vx;
                data[off + 3U] = vy;
                if (rho > rho_max_out) { rho_max_out = rho; }
            }
        }
    }
    return data;
}

std::vector<double> build_parity_stellar_tbl(
    const double t_eff, const double wind)
{
    std::vector<double> tbl;
    tbl.reserve(16U * 8U);
    for (uint32_t k = 0U; k < 16U; ++k) {
        const double f = static_cast<double>(k) / 15.0;
        const double rn = 0.2 + 2.4 * f;
        const double rho_rel = std::max(1.0 - 0.55 * f, 0.25);
        const double tk = t_eff * (1.08 - 0.16 * f);
        const double kap_rel = std::clamp(
            0.85 + 0.25 * wind * (1.0 - f), 0.4, 1.8);
        const double tau_o = std::max(1.0 - f, 0.0) * 1.5;
        tbl.push_back(rn); tbl.push_back(rho_rel); tbl.push_back(tk);
        tbl.push_back(kap_rel); tbl.push_back(tau_o); tbl.push_back(1.0);
        tbl.push_back(0.35); tbl.push_back(0.63);
    }
    return tbl;
}

std::vector<double> build_parity_sn_tbl(const double sn_mode)
{
    std::vector<double> tbl;
    tbl.reserve(16U * 8U);
    for (uint32_t k = 0U; k < 16U; ++k) {
        const double f = static_cast<double>(k) / 15.0;
        const double rn = 0.02 + 1.54 * f;
        const double rho_rel = std::max(1.0 - 0.45 * f, 0.3);
        const double kap_rel = std::clamp(
            0.8 + 0.3 * ((sn_mode > 0.5) ? (1.0 - f) : f), 0.5, 1.5);
        const double q_s = std::clamp(0.85 + 0.30 * (1.0 - f), 0.5, 1.5);
        const double x_fe = std::clamp(0.65 * (1.0 - f), 0.05, 0.85);
        const double x_ime = std::clamp(
            0.25 + 0.20 * (1.0 - std::abs(f - 0.5) * 2.0), 0.05, 0.65);
        const double x_co = std::clamp(1.0 - x_fe - x_ime, 0.05, 0.90);
        tbl.push_back(rn); tbl.push_back(rho_rel);
        tbl.push_back(9500.0 - 4000.0 * f); tbl.push_back(kap_rel);
        tbl.push_back(q_s); tbl.push_back(x_fe);
        tbl.push_back(x_ime); tbl.push_back(x_co);
    }
    return tbl;
}

}  // namespace

int main()
{
    constexpr uint32_t W = 16U;
    constexpr uint32_t H = 12U;
    constexpr uint64_t SEED = 0x57A40001ULL;
    constexpr double TAU = 6.28318530717958647692;

    double tde_rho_max = 0.0;
    const std::vector<double> tde_field =
        build_parity_tde_voxel_field(tde_rho_max);
    const std::vector<double> pho_tbl = build_parity_stellar_tbl(5778.0, 0.25);
    const std::vector<double> wr_tbl = build_parity_stellar_tbl(45000.0, 1.35);
    const std::vector<double> sn_tbl = build_parity_sn_tbl(1.0);
    const std::vector<double> snw7_tbl = build_parity_sn_tbl(0.0);
    const std::vector<double> snrem_tbl = build_parity_sn_tbl(2.0);
    const double dummy_f = 0.0;

    // 1. E1 TDE uniforms (matching TdeConfig::default(), phase=0.2 + voxel field)
    double u_tde[24] = {};
    {
        const double cam_d = 24.0, el = 0.42, az = 0.55 + 0.2 * 0.25;
        const double ox = cam_d * std::cos(el) * std::cos(az);
        const double oy = cam_d * std::cos(el) * std::sin(az);
        const double oz = cam_d * std::sin(el);
        double fwd[3] = {-ox, -oy, -oz};
        norm3(fwd);
        const double zu[3] = {0.0, 0.0, 1.0};
        double right[3] = {}, up[3] = {};
        cross3(fwd, zu, right);
        norm3(right);
        cross3(right, fwd, up);
        u_tde[0] = ox; u_tde[1] = oy; u_tde[2] = oz;
        u_tde[3] = fwd[0]; u_tde[4] = fwd[1]; u_tde[5] = fwd[2];
        u_tde[6] = right[0]; u_tde[7] = right[1]; u_tde[8] = right[2];
        u_tde[9] = up[0]; u_tde[10] = up[1]; u_tde[11] = up[2];
        u_tde[12] = 0.48 * 2.5;
        u_tde[13] = 0.85;
        u_tde[14] = 1.75;
        u_tde[15] = 0.52;
        u_tde[16] = 0.2;
        u_tde[17] = 1.0 / std::max(tde_rho_max, 1.0e-12);
        u_tde[18] = -10.0; u_tde[19] = -10.0; u_tde[20] = -4.0;
        u_tde[21] = 7.0 / 20.0; u_tde[22] = 7.0 / 20.0; u_tde[23] = 7.0 / 8.0;
    }

    // 2. E2 Pulsar uniforms (matching PulsarConfig::default(), r_km=11.8)
    double u_pul[24] = {};
    {
        const double g_msun = 1.476625;
        const double rs_km = (2.0 * 6.67430e-8 * (1.4 * 1.98847e33))
                             / (2.99792458e10 * 2.99792458e10 * 1.0e5);
        const double x_c = (g_msun * 1.4) / 11.8;
        const double omega = TAU * 400.0;
        const double ob2 = (omega * omega * 11.8 * 11.8 * 11.8)
                           / (g_msun * 1.4 * 299792.458 * 299792.458);
        const double rat = std::clamp(1.0 + (-0.788 + 1.030 * x_c) * ob2,
                                      0.65, 1.0);
        const double r_eq = 11.8 / rs_km;
        const double r_pol = (11.8 * rat) / rs_km;
        const double cam_d = r_eq * 6.8;
        const double inc = 1.26, obl = 0.92, ph = 0.42;
        const double ox = cam_d * std::sin(inc), oy = 0.0;
        const double oz = cam_d * std::cos(inc);
        double fwd[3] = {-ox, -oy, -oz};
        norm3(fwd);
        const double zu[3] = {0.0, 0.0, 1.0};
        double right[3] = {}, up[3] = {};
        cross3(fwd, zu, right);
        norm3(right);
        cross3(right, fwd, up);
        const double b_eq = (TAU * 400.0 * 11.8 * 1.0e5) / 2.99792458e10;
        u_pul[0] = ox; u_pul[1] = oy; u_pul[2] = oz;
        u_pul[3] = fwd[0]; u_pul[4] = fwd[1]; u_pul[5] = fwd[2];
        u_pul[6] = right[0]; u_pul[7] = right[1]; u_pul[8] = right[2];
        u_pul[9] = up[0]; u_pul[10] = up[1]; u_pul[11] = up[2];
        u_pul[12] = r_eq; u_pul[13] = r_pol; u_pul[14] = b_eq;
        u_pul[15] = std::sin(obl) * std::cos(ph);
        u_pul[16] = std::sin(obl) * std::sin(ph);
        u_pul[17] = std::cos(obl);
        u_pul[18] = 0.42; u_pul[19] = 0.34;
        u_pul[20] = obl; u_pul[21] = inc; u_pul[22] = ph; u_pul[23] = 1.0;
    }

    // 3. E3 Photosphere uniforms (Solar, phase=0.35)
    double u_pho[24] = {};
    {
        const double ph = 0.35, cam_d = 5.45;
        const double ox = cam_d * std::cos(ph * 0.2);
        const double oy = cam_d * std::sin(ph * 0.2);
        const double oz = 0.42;
        double fwd[3] = {-ox, -oy, -oz};
        norm3(fwd);
        const double zu[3] = {0.0, 0.0, 1.0};
        double right[3] = {}, up[3] = {};
        cross3(fwd, zu, right);
        norm3(right);
        cross3(right, fwd, up);
        double base[3] = {};
        star_tint(5778.0, base);
        u_pho[0] = ox; u_pho[1] = oy; u_pho[2] = oz;
        u_pho[3] = fwd[0]; u_pho[4] = fwd[1]; u_pho[5] = fwd[2];
        u_pho[6] = right[0]; u_pho[7] = right[1]; u_pho[8] = right[2];
        u_pho[9] = up[0]; u_pho[10] = up[1]; u_pho[11] = up[2];
        u_pho[12] = 1.0; u_pho[13] = 5778.0;
        u_pho[14] = base[0]; u_pho[15] = base[1]; u_pho[16] = base[2];
        u_pho[17] = 20.0; u_pho[18] = 0.42; u_pho[19] = 0.95;
        u_pho[20] = 0.25; u_pho[21] = 0.48; u_pho[22] = 0.80; u_pho[23] = ph;
    }

    // 3b. E3 JWST WR 124 Wolf-Rayet nebula uniforms (phase=0.35)
    double u_wr[24] = {};
    {
        std::memcpy(u_wr, u_pho, sizeof(u_wr));
        double base[3] = {};
        star_tint(45000.0, base);
        u_wr[13] = 45000.0;
        u_wr[14] = base[0]; u_wr[15] = base[1]; u_wr[16] = base[2];
        u_wr[17] = 18.0; u_wr[18] = 0.05; u_wr[19] = 1.65;
        u_wr[20] = 1.35; u_wr[21] = 0.36; u_wr[22] = 0.58; u_wr[23] = 0.35;
    }

    // 4. E4 Supernova uniforms (KilonovaGw170817, day=1.5)
    double u_sn[24] = {};
    {
        const double day = 1.5, cam_d = 14.0, el = 0.24, az = 0.52 + day * 0.02;
        const double ox = cam_d * std::cos(el) * std::cos(az);
        const double oy = cam_d * std::cos(el) * std::sin(az);
        const double oz = cam_d * std::sin(el);
        double fwd[3] = {-ox, -oy, -oz};
        norm3(fwd);
        const double zu[3] = {0.0, 0.0, 1.0};
        double right[3] = {}, up[3] = {};
        cross3(fwd, zu, right);
        norm3(right);
        cross3(right, fwd, up);
        u_sn[0] = ox; u_sn[1] = oy; u_sn[2] = oz;
        u_sn[3] = fwd[0]; u_sn[4] = fwd[1]; u_sn[5] = fwd[2];
        u_sn[6] = right[0]; u_sn[7] = right[1]; u_sn[8] = right[2];
        u_sn[9] = up[0]; u_sn[10] = up[1]; u_sn[11] = up[2];
        u_sn[12] = 1.0; u_sn[13] = day; u_sn[14] = 3.6; u_sn[15] = 0.50;
    }

    // 5. E4 Supernova uniforms (SnIaW7, day=18.0) and (SnIaRemnant, day=18.0)
    double u_snw7[24] = {};
    double u_snrem[24] = {};
    {
        const double day = 18.0, cam_d = 14.0, el = 0.34, az = 0.52 + day * 0.02;
        const double ox = cam_d * std::cos(el) * std::cos(az);
        const double oy = cam_d * std::cos(el) * std::sin(az);
        const double oz = cam_d * std::sin(el);
        double fwd[3] = {-ox, -oy, -oz};
        norm3(fwd);
        const double zu[3] = {0.0, 0.0, 1.0};
        double right[3] = {}, up[3] = {};
        cross3(fwd, zu, right);
        norm3(right);
        cross3(right, fwd, up);
        u_snw7[0] = ox; u_snw7[1] = oy; u_snw7[2] = oz;
        u_snw7[3] = fwd[0]; u_snw7[4] = fwd[1]; u_snw7[5] = fwd[2];
        u_snw7[6] = right[0]; u_snw7[7] = right[1]; u_snw7[8] = right[2];
        u_snw7[9] = up[0]; u_snw7[10] = up[1]; u_snw7[11] = up[2];
        u_snw7[12] = 0.0; u_snw7[13] = day; u_snw7[14] = 3.6; u_snw7[15] = 0.50;
        std::memcpy(u_snrem, u_snw7, sizeof(u_snrem));
        u_snrem[12] = 2.0;
    }

    const uint64_t wr_full = launch_and_sum(
        stars_photosphere_trace, u_wr, wr_tbl.data(), 16U, W, H, SEED);
    const uint64_t wr_tiled = launch_tiled_and_sum(
        stars_photosphere_trace, u_wr, wr_tbl.data(), 16U, W, H, 6U, SEED);
    if (wr_full != wr_tiled) {
        std::fprintf(stderr, "FAIL: WR tile-split mismatch 0x%016llx vs 0x%016llx\n",
            static_cast<unsigned long long>(wr_full),
            static_cast<unsigned long long>(wr_tiled));
        return 1;
    }
    const uint64_t snrem_full = launch_and_sum(
        stars_supernova_trace, u_snrem, snrem_tbl.data(), 16U, W, H, SEED);
    const uint64_t snrem_tiled = launch_tiled_and_sum(
        stars_supernova_trace, u_snrem, snrem_tbl.data(), 16U, W, H, 6U, SEED);
    if (snrem_full != snrem_tiled) {
        std::fprintf(stderr, "FAIL: SNREM tile-split mismatch 0x%016llx vs 0x%016llx\n",
            static_cast<unsigned long long>(snrem_full),
            static_cast<unsigned long long>(snrem_tiled));
        return 1;
    }

    std::printf("STARS_CUDA_TDE_BITS=0x%016llx\n",
        static_cast<unsigned long long>(launch_and_sum(
            stars_tde_trace, u_tde, tde_field.data(), 8U, W, H, SEED)));
    std::printf("STARS_CUDA_PULSAR_BITS=0x%016llx\n",
        static_cast<unsigned long long>(launch_and_sum(
            stars_pulsar_trace, u_pul, &dummy_f, 0U, W, H, SEED)));
    std::printf("STARS_CUDA_PHOTO_BITS=0x%016llx\n",
        static_cast<unsigned long long>(launch_and_sum(
            stars_photosphere_trace, u_pho, pho_tbl.data(), 16U, W, H, SEED)));
    std::printf("STARS_CUDA_WR_BITS=0x%016llx\n",
        static_cast<unsigned long long>(wr_full));
    std::printf("STARS_CUDA_SN_BITS=0x%016llx\n",
        static_cast<unsigned long long>(launch_and_sum(
            stars_supernova_trace, u_sn, sn_tbl.data(), 16U, W, H, SEED)));
    std::printf("STARS_CUDA_SNW7_BITS=0x%016llx\n",
        static_cast<unsigned long long>(launch_and_sum(
            stars_supernova_trace, u_snw7, snw7_tbl.data(), 16U, W, H, SEED)));
    std::printf("STARS_CUDA_SNREM_BITS=0x%016llx\n",
        static_cast<unsigned long long>(snrem_full));

    // Multi-CTA (32x16 = 512 px = 2 blocks of 256) permutation invariance.
    constexpr uint32_t MW = 32U;
    constexpr uint32_t MH = 16U;
    const std::vector<unsigned> asc_s{0U, 1U};
    const std::vector<unsigned> rev_s{1U, 0U};
    if (launch_permuted_and_sum(stars_tde_trace, u_tde, tde_field.data(), 8U, MW, MH, SEED, asc_s)
            != launch_permuted_and_sum(stars_tde_trace, u_tde, tde_field.data(), 8U, MW, MH, SEED, rev_s)
        || launch_permuted_and_sum(stars_pulsar_trace, u_pul, &dummy_f, 0U, MW, MH, SEED, asc_s)
            != launch_permuted_and_sum(stars_pulsar_trace, u_pul, &dummy_f, 0U, MW, MH, SEED, rev_s)
        || launch_permuted_and_sum(stars_photosphere_trace, u_pho, pho_tbl.data(), 16U, MW, MH, SEED, asc_s)
            != launch_permuted_and_sum(stars_photosphere_trace, u_pho, pho_tbl.data(), 16U, MW, MH, SEED, rev_s)
        || launch_permuted_and_sum(stars_supernova_trace, u_sn, sn_tbl.data(), 16U, MW, MH, SEED, asc_s)
            != launch_permuted_and_sum(stars_supernova_trace, u_sn, sn_tbl.data(), 16U, MW, MH, SEED, rev_s)) {
        std::fprintf(stderr, "FAIL: stars_rt multi-CTA permutation mismatch\n");
        return 1;
    }
    std::printf("stars_emulation_test: PASS (4/4 kernels multi-CTA 0-bit invariant)\n");
    return 0;
}
