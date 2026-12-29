// SPDX-License-Identifier: MIT
// Layer 5 C++20 host-emulation parity driver for:
//   - crates/atome-astro-rt/kernels/grrt_kerr_pol.cu (4-Stokes polarized GRRT)
// Mirrors `atome-astro --mode kerr-pol-parity` (`n=64`) at exact 0-ULP under
// both ascending and reversed CTA schedules.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "cuda_host_shim.h"

#include "grrt_kerr_pol.cu"

namespace {

using atome_astro::f64;
using atome_astro::uint32_t;
using atome_astro::uint64_t;

uint64_t f64_to_bits(const f64 x)
{
    uint64_t bits = 0ULL;
    std::memcpy(&bits, &x, sizeof(bits));
    return bits;
}

struct PolResult {
    uint64_t stokes_bits;
    uint64_t f_bits;
};

PolResult run_fixture(const bool reversed_cta)
{
    constexpr uint32_t n = 64U;
    std::vector<f64> stokes_i(n), stokes_q(n), stokes_u(n), stokes_v(n);
    std::vector<f64> j_i(n), j_q(n), j_u(n), j_v(n);
    std::vector<f64> alpha_i(n), alpha_q(n), alpha_u(n), alpha_v(n);
    std::vector<f64> rho_q(n), rho_u(n), rho_v(n);
    std::vector<f64> f_t(n), f_x(n), f_y(n), f_z(n);
    std::vector<f64> k_t(n), k_x(n), k_y(n), k_z(n);
    std::vector<f64> pos_x(n), pos_y(n), pos_z(n);

    for (uint32_t idx = 0U; idx < n; ++idx) {
        const f64 t  = static_cast<f64>(idx) * 0.03125;
        stokes_i[idx] = 1.0 + 0.1 * t;
        stokes_q[idx] = 0.4 - 0.05 * t;
        stokes_u[idx] = 0.2 * t;
        stokes_v[idx] = -0.05;
        j_i[idx]      = 0.35 + 0.02 * t;
        j_q[idx]      = 0.12;
        j_u[idx]      = -0.04;
        j_v[idx]      = 0.01;
        alpha_i[idx]  = 0.08 + 0.01 * t;
        alpha_q[idx]  = 0.02;
        alpha_u[idx]  = -0.01;
        alpha_v[idx]  = 0.005;
        rho_q[idx]    = 0.15 + 0.01 * t;
        rho_u[idx]    = -0.03;
        rho_v[idx]    = 0.42 + 0.02 * t;
        f_t[idx]      = 0.05;
        f_x[idx]      = 0.7;
        f_y[idx]      = 0.2;
        f_z[idx]      = -0.15;
        k_t[idx]      = 1.0;
        k_x[idx]      = -0.2;
        k_y[idx]      = 0.05;
        k_z[idx]      = -0.85;
        pos_x[idx]    = 5.5 + 0.1 * t;
        pos_y[idx]    = 1.2 - 0.05 * t;
        pos_z[idx]    = 4.0 + 0.08 * t;
    }

    const uint32_t n_blks = (n + 255U) / 256U;
    std::vector<unsigned> sched(n_blks);
    for (unsigned b = 0U; b < n_blks; ++b) {
        sched[b] = reversed_cta ? (n_blks - 1U - b) : b;
    }

    atome_astro_shim::launch_permuted_1d(sched, n_blks, 256U, [&] {
        grrt_kerr_pol_step(
            stokes_i.data(), stokes_q.data(), stokes_u.data(), stokes_v.data(),
            j_i.data(), j_q.data(), j_u.data(), j_v.data(),
            alpha_i.data(), alpha_q.data(), alpha_u.data(), alpha_v.data(),
            rho_q.data(), rho_u.data(), rho_v.data(),
            0.125, n);
    });

    atome_astro_shim::launch_permuted_1d(sched, n_blks, 256U, [&] {
        grrt_kerr_pol_transport(
            f_t.data(), f_x.data(), f_y.data(), f_z.data(),
            k_t.data(), k_x.data(), k_y.data(), k_z.data(),
            pos_x.data(), pos_y.data(), pos_z.data(),
            1.0, 0.9, 0.025, n);
    });

    f64 s_acc = 0.0;
    f64 f_acc = 0.0;
    for (uint32_t i = 0U; i < n; ++i) {
        s_acc += stokes_i[i] + 1.5 * stokes_q[i] + 2.25 * stokes_u[i]
                 + 3.125 * stokes_v[i];
        f_acc += f_t[i] + 1.5 * f_x[i] + 2.25 * f_y[i] + 3.125 * f_z[i];
    }
    return {f64_to_bits(s_acc), f64_to_bits(f_acc)};
}

bool run_pol_trace_smoke()
{
    constexpr atome_astro::uint32_t w = 16U, h = 12U, n_px = w * h;
    constexpr atome_astro::f64      r_cam  = 36.0;
    constexpr atome_astro::f64      cam_az = 1.5707963267948966;
    constexpr atome_astro::f64      cam_el = 0.045, fov_y = 0.72;
    constexpr atome_astro::f64      spin  = 0.998;
    const atome_astro::f64 eye_x = r_cam * std::cos(cam_el) * std::cos(cam_az);
    const atome_astro::f64 eye_y = r_cam * std::sin(cam_el);
    const atome_astro::f64 eye_z = r_cam * std::cos(cam_el) * std::sin(cam_az);
    auto norm3 = [](atome_astro::f64& x, atome_astro::f64& y,
                    atome_astro::f64& z) {
        const atome_astro::f64 l = std::sqrt(x * x + y * y + z * z);
        x /= l; y /= l; z /= l;
    };
    atome_astro::f64 fx = -eye_x, fy = -eye_y, fz = -eye_z;
    norm3(fx, fy, fz);
    atome_astro::f64 rx = -fz, ry = 0.0, rz = fx;
    norm3(rx, ry, rz);
    atome_astro::f64 ux = ry * fz - rz * fy;
    atome_astro::f64 uy = rz * fx - rx * fz;
    atome_astro::f64 uz = rx * fy - ry * fx;
    norm3(ux, uy, uz);
    const atome_astro::f64 hh = std::tan(fov_y * 0.5);
    const atome_astro::f64 hw =
        hh * (static_cast<atome_astro::f64>(w)
              / static_cast<atome_astro::f64>(h));
    const atome_astro::f64 s  = spin;
    const atome_astro::f64 c1 = std::cbrt(std::max(0.0, 1.0 - s * s));
    const atome_astro::f64 z1 =
        1.0 + c1 * (std::cbrt(1.0 + s) + std::cbrt(1.0 - s));
    const atome_astro::f64 z2     = std::sqrt(3.0 * s * s + z1 * z1);
    const atome_astro::f64 r_isco =
        3.0 + z2
        - std::sqrt(std::max(0.0, (3.0 - z1) * (3.0 + z1 + 2.0 * z2)));
    const atome_astro::f64 r_plus = 1.0 + std::sqrt(std::max(0.0, 1.0 - s * s));
    const atome_astro::f64 cam[16] = {
        eye_x, eye_y, eye_z,
        fx, fy, fz,
        rx, ry, rz,
        ux, uy, uz,
        hw, hh, r_isco, r_plus,
    };
    std::vector<atome_astro::f64> oi(n_px, 0.0), oq(n_px, 0.0);
    std::vector<atome_astro::f64> ou(n_px, 0.0), ov(n_px, 0.0);
    const atome_astro::uint32_t   nb = (n_px + 255U) / 256U;
    std::vector<unsigned>         sched(nb);
    for (unsigned b = 0U; b < nb; ++b) {
        sched[b] = b;
    }
    atome_astro_shim::launch_permuted_1d(sched, nb, 256U, [&] {
        grrt_kerr_pol_trace(cam, w, h, 128U, spin, 230.0,
                            oi.data(), oq.data(), ou.data(), ov.data());
    });
    atome_astro::f64 max_i = 0.0;
    for (atome_astro::uint32_t i = 0U; i < n_px; ++i) {
        if (!std::isfinite(oi[i]) || !std::isfinite(oq[i])
            || !std::isfinite(ou[i]) || !std::isfinite(ov[i])
            || oi[i] < 0.0) {
            std::fprintf(stderr, "FAIL: pol_trace bad Stokes at %u\n", i);
            return false;
        }
        const atome_astro::f64 pnorm =
            std::sqrt(oq[i] * oq[i] + ou[i] * ou[i] + ov[i] * ov[i]);
        if (pnorm > oi[i] + 1.0e-12) {
            std::fprintf(stderr, "FAIL: pol_trace unphysical P>I at %u\n", i);
            return false;
        }
        if (oi[i] > max_i) {
            max_i = oi[i];
        }
    }
    if (!(max_i > 0.0)) {
        std::fprintf(stderr, "FAIL: pol_trace max_i=%g\n", max_i);
        return false;
    }
    std::printf("kerr_pol_trace_smoke: PASS (max_i=%.6e)\n", max_i);
    return true;
}

bool run_eht_trace_parity()
{
    constexpr atome_astro::uint32_t w = 16U, h = 16U, n_px = w * h;
    constexpr atome_astro::f64      r_cam  = 36.0;
    constexpr atome_astro::f64      cam_az = 1.5707963267948966;
    constexpr atome_astro::f64      cam_el = 1.274, fov_y = 0.56;
    constexpr atome_astro::f64      spin  = 0.9375;
    const atome_astro::f64 eye_x = r_cam * std::cos(cam_el) * std::cos(cam_az);
    const atome_astro::f64 eye_y = r_cam * std::sin(cam_el);
    const atome_astro::f64 eye_z = r_cam * std::cos(cam_el) * std::sin(cam_az);
    auto norm3 = [](atome_astro::f64& x, atome_astro::f64& y,
                    atome_astro::f64& z) {
        const atome_astro::f64 l = std::sqrt(x * x + y * y + z * z);
        x /= l; y /= l; z /= l;
    };
    atome_astro::f64 fx = -eye_x, fy = -eye_y, fz = -eye_z;
    norm3(fx, fy, fz);
    atome_astro::f64 rx = -fz, ry = 0.0, rz = fx;
    norm3(rx, ry, rz);
    atome_astro::f64 ux = ry * fz - rz * fy;
    atome_astro::f64 uy = rz * fx - rx * fz;
    atome_astro::f64 uz = rx * fy - ry * fx;
    norm3(ux, uy, uz);
    const atome_astro::f64 hh = std::tan(fov_y * 0.5);
    const atome_astro::f64 hw =
        hh * (static_cast<atome_astro::f64>(w)
              / static_cast<atome_astro::f64>(h));
    const atome_astro::f64 s  = spin;
    const atome_astro::f64 c1 = std::cbrt(std::max(0.0, 1.0 - s * s));
    const atome_astro::f64 z1 =
        1.0 + c1 * (std::cbrt(1.0 + s) + std::cbrt(1.0 - s));
    const atome_astro::f64 z2     = std::sqrt(3.0 * s * s + z1 * z1);
    const atome_astro::f64 r_isco =
        3.0 + z2
        - std::sqrt(std::max(0.0, (3.0 - z1) * (3.0 + z1 + 2.0 * z2)));
    const atome_astro::f64 r_plus = 1.0 + std::sqrt(std::max(0.0, 1.0 - s * s));
    const atome_astro::f64 cam[16] = {
        eye_x, eye_y, eye_z,
        fx, fy, fz,
        rx, ry, rz,
        ux, uy, uz,
        hw, hh, r_isco, r_plus,
    };
    std::vector<atome_astro::f64> oi(n_px, 0.0), oq(n_px, 0.0);
    std::vector<atome_astro::f64> ou(n_px, 0.0), ov(n_px, 0.0);
    const atome_astro::uint32_t   nb = (n_px + 255U) / 256U;
    std::vector<unsigned>         sched(nb);
    for (unsigned b = 0U; b < nb; ++b) {
        sched[b] = b;
    }
    atome_astro_shim::launch_permuted_1d(sched, nb, 256U, [&] {
        grrt_kerr_pol_trace(cam, w, h, 384U, spin, 230.0,
                            oi.data(), oq.data(), ou.data(), ov.data());
    });
    atome_astro::f64 acc = 0.0;
    for (atome_astro::uint32_t i = 0U; i < n_px; ++i) {
        if (!std::isfinite(oi[i]) || !std::isfinite(oq[i])
            || !std::isfinite(ou[i]) || !std::isfinite(ov[i])
            || oi[i] < 0.0) {
            std::fprintf(stderr, "FAIL: eht_trace bad Stokes at %u\n", i);
            return false;
        }
        const atome_astro::f64 pnorm =
            std::sqrt(oq[i] * oq[i] + ou[i] * ou[i] + ov[i] * ov[i]);
        if (pnorm > oi[i] + 1.0e-12) {
            std::fprintf(stderr, "FAIL: eht_trace unphysical P>I at %u\n", i);
            return false;
        }
        acc += oi[i] + 1.5 * oq[i] + 2.25 * ou[i] + 3.125 * ov[i];
    }
    std::printf("KERR_POL_CUDA_TRACE_SUM=%.17e\n", acc);
    return true;
}

}  // namespace

int main()
{
    const PolResult asc = run_fixture(false);
    const PolResult rev = run_fixture(true);
    if (asc.stokes_bits != rev.stokes_bits || asc.f_bits != rev.f_bits) {
        std::fprintf(stderr, "FAIL: Kerr pol CTA permutation mismatch\n");
        return 1;
    }
    std::printf("KERR_POL_CUDA_STOKES_BITS=0x%016llx\n",
                static_cast<unsigned long long>(asc.stokes_bits));
    std::printf("KERR_POL_CUDA_F_BITS=0x%016llx\n",
                static_cast<unsigned long long>(asc.f_bits));
    if (!run_pol_trace_smoke()) {
        return 1;
    }
    if (!run_eht_trace_parity()) {
        return 1;
    }
    return 0;
}
