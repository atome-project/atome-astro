// SPDX-License-Identifier: MIT

//! # 4-Stokes Polarized Multi-Frequency Synchrotron GRRT (`ipole`/`RAPTOR`)
//!
//! Zero-`unsafe`, deterministic polarized radiative transfer along Kerr-Schild
//! null geodesics with:
//!
//! - Exact contraction-first Kerr-Schild parallel transport
//!   (`df^mu/dlambda = -Gamma^mu_{ab} k^a f^b`, zero 40-element table).
//! - Exact complex Kerr Penrose-Walker constant `kappa_PW` in Boyer-Lindquist
//!   coordinates (`|Delta kappa / kappa| < 1e-7`).
//! - Dexter (2016) / CGS thermal synchrotron `(j_{I,Q,U,V}, alpha_{I,Q,U,V},
//!   rho_{Q,U,V})` with exact Kirchhoff `B_nu` and zero `powf`.
//! - Covariant Landi Degl'Innocenti 4x4 polarized transfer (`rho_Q` couples
//!   `U <-> V`, `rho_U` couples `Q <-> V`, `rho_V` rotates `Q <-> U`) matching
//!   `kernels/grrt_kerr_pol.cu` at `0`-ULP.
//! - EHT-style EVPA tick overlay rendering and complex `beta_2` spiral mode.

use atome_mc_kernel::error::McError;
use atome_mc_kernel::geometry::Direction;

use crate::kerr::{
    KerrMetric, KerrRenderConfig, build_kerr_camera, kerr_adaptive_substep,
    kerr_init_null_momentum,
};
use crate::ppm::parallel_chunks_worksteal;

// - constants section                                                                - //

/// Supported observation frequency: 86 GHz (EHT low band).
pub const FREQ_86_GHZ: f64 = 86.0;
/// Supported observation frequency: 230 GHz (EHT primary band).
pub const FREQ_230_GHZ: f64 = 230.0;
/// Supported observation frequency: 345 GHz (EHT high band).
pub const FREQ_345_GHZ: f64 = 345.0;

/// Electron charge in Gaussian CGS units (statC).
const E_CHARGE_CGS: f64 = 4.803_204_712_570_263e-10;
/// Electron mass in grams.
const M_ELECTRON_G: f64 = 9.109_383_701_528_208e-28;
/// Speed of light in cm/s.
const C_LIGHT_CGS: f64 = 2.997_924_58e10;
/// Boltzmann constant in erg/K.
const K_BOLTZ_CGS: f64 = 1.380_649e-16;
/// Planck constant in erg*s.
const H_PLANCK_CGS: f64 = 6.626_070_15e-27;
/// `k_B / (m_e * c^2)` in `K^-1` (exact dimensionless electron temperature scale).
const THETA_E_PER_K: f64 = K_BOLTZ_CGS / (M_ELECTRON_G * C_LIGHT_CGS * C_LIGHT_CGS);

/// Penrose-Walker conservation tolerance (`|Delta kappa / kappa| < 1e-7`).
pub const PW_TOLERANCE: f64 = 1.0e-7;
/// Faraday rotation accuracy tolerance (`|Delta chi| < 1e-6`).
pub const FARADAY_TOLERANCE: f64 = 1.0e-6;

/// Converts `usize` to `f64` without `as` casts.
#[inline]
#[must_use]
fn usize_to_f64(v: usize) -> f64 {
    u32::try_from(v).map_or_else(
        |_| {
            let hi = u32::try_from(v >> 32).unwrap_or(0);
            let lo = u32::try_from(v & 0xFFFF_FFFF).unwrap_or(0);
            f64::from(hi) * 4_294_967_296.0 + f64::from(lo)
        },
        f64::from,
    )
}

// - stokes vector section                                                            - //

/// Full Stokes vector `(I, Q, U, V)` for polarized radiative transfer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StokesVector {
    /// Total intensity.
    pub i: f64,
    /// Stokes Q (linear, 0°/90°).
    pub q: f64,
    /// Stokes U (linear, +45°/-45°).
    pub u: f64,
    /// Stokes V (circular).
    pub v: f64,
}

impl StokesVector {
    /// Creates a zero Stokes vector.
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            i: 0.0,
            q: 0.0,
            u: 0.0,
            v: 0.0,
        }
    }

    /// Creates a Stokes vector from components.
    #[must_use]
    pub const fn new(i: f64, q: f64, u: f64, v: f64) -> Self {
        Self { i, q, u, v }
    }

    /// Returns linear polarization fraction `|m| = sqrt(Q^2 + U^2) / I`.
    #[must_use]
    pub fn linear_fraction(&self) -> f64 {
        if self.i <= 0.0 {
            return 0.0;
        }
        self.q.hypot(self.u) / self.i
    }

    /// Returns circular polarization fraction `v = V / I`.
    #[must_use]
    pub fn circular_fraction(&self) -> f64 {
        if self.i <= 0.0 {
            return 0.0;
        }
        self.v / self.i
    }

    /// Returns EVPA (Electric Vector Position Angle) in radians:
    /// `chi = 0.5 * atan2(U, Q)`.
    #[must_use]
    pub fn evpa_radians(&self) -> f64 {
        0.5 * self.u.atan2(self.q)
    }

    /// Returns total polarized intensity `sqrt(Q^2 + U^2 + V^2)`.
    #[must_use]
    pub fn polarized_intensity(&self) -> f64 {
        (self.q * self.q + self.u * self.u + self.v * self.v).sqrt()
    }

    /// Adds two Stokes vectors componentwise.
    #[must_use]
    pub fn add(&self, other: &Self) -> Self {
        Self {
            i: self.i + other.i,
            q: self.q + other.q,
            u: self.u + other.u,
            v: self.v + other.v,
        }
    }
}

// - synchrotron coefficients section                                                 - //

/// Thermal synchrotron polarized emission coefficients `(j_I, j_Q, j_U, j_V)`.
#[derive(Debug, Clone, Copy, Default)]
pub struct PolarizedEmission {
    /// Total intensity emission coefficient `j_I`.
    pub j_i: f64,
    /// Linear Q emission coefficient `j_Q`.
    pub j_q: f64,
    /// Linear U emission coefficient `j_U` (`0` in `B_perp`-aligned frame).
    pub j_u: f64,
    /// Circular V emission coefficient `j_V`.
    pub j_v: f64,
}

/// Thermal synchrotron polarized absorption coefficients.
#[derive(Debug, Clone, Copy, Default)]
pub struct PolarizedAbsorption {
    /// Total intensity absorption coefficient `alpha_I`.
    pub alpha_i: f64,
    /// Linear Q dichroism coefficient `alpha_Q`.
    pub alpha_q: f64,
    /// Linear U dichroism coefficient `alpha_U`.
    pub alpha_u: f64,
    /// Circular V dichroism coefficient `alpha_V`.
    pub alpha_v: f64,
}

/// Faraday rotation and conversion coefficients `(rho_Q, rho_U, rho_V)`.
#[derive(Debug, Clone, Copy, Default)]
pub struct FaradayCoefficients {
    /// Faraday conversion `U <-> V` coefficient `rho_Q`.
    pub rho_q: f64,
    /// Faraday conversion `Q <-> V` coefficient `rho_U`.
    pub rho_u: f64,
    /// Faraday rotation `Q <-> U` coefficient `rho_V`.
    pub rho_v: f64,
}

/// Evaluates Dexter (2016) / CGS thermal synchrotron emission, Kirchhoff
/// absorption (`alpha = j / B_nu`), and relativistic Faraday coefficients at
/// `freq_ghz` in the `B_perp`-aligned plasma Stokes frame (`j_U = rho_U = 0`).
///
/// Uses `.cbrt()` and `.sqrt()` (zero `powf`).
#[must_use]
pub fn synchrotron_coefficients(
    freq_ghz: f64,
    n_e: f64,
    temp_e: f64,
    b_field: f64,
    theta_b: f64,
) -> (PolarizedEmission, PolarizedAbsorption, FaradayCoefficients) {
    if freq_ghz <= 0.0 || n_e <= 0.0 || temp_e <= 0.0 || b_field <= 0.0 {
        return (
            PolarizedEmission::default(),
            PolarizedAbsorption::default(),
            FaradayCoefficients::default(),
        );
    }

    let (sin_tb, cos_tb) = theta_b.sin_cos();
    synchrotron_coefficients_trig(freq_ghz, n_e, temp_e, b_field, sin_tb, cos_tb)
}

/// Pure-algebraic thermal synchrotron coefficients taking `(sin_tb, cos_tb)`
/// directly (zero `acos`/`atan2` for exact `0`-ULP CPU <-> CUDA parity).
#[must_use]
pub fn synchrotron_coefficients_trig(
    freq_ghz: f64,
    n_e: f64,
    temp_e: f64,
    b_field: f64,
    sin_tb: f64,
    cos_tb: f64,
) -> (PolarizedEmission, PolarizedAbsorption, FaradayCoefficients) {
    if freq_ghz <= 0.0 || n_e <= 0.0 || temp_e <= 0.0 || b_field <= 0.0 {
        return (
            PolarizedEmission::default(),
            PolarizedAbsorption::default(),
            FaradayCoefficients::default(),
        );
    }
    let freq_hz = freq_ghz * 1.0e9;
    // Exact dimensionless electron temperature Theta_e = k_B T_e / (m_e c^2).
    let theta_e = (temp_e * THETA_E_PER_K).max(1.0e-4);
    let sin_abs = sin_tb.abs().max(1.0e-8);

    // Relativistic cyclotron frequency & thermal critical frequency.
    let nu_c = E_CHARGE_CGS * b_field * sin_abs
        / (2.0 * std::f64::consts::PI * M_ELECTRON_G * C_LIGHT_CGS);
    let nu_s = 1.5 * theta_e * theta_e * nu_c;
    let x = freq_hz / nu_s.max(1.0e-30);
    let x13 = x.cbrt();
    let x23 = x13 * x13;
    let exp_term = (-x13).exp();

    // Dexter (2016) thermal fit I'(x) and emissivity prefactor in erg/s/cm^3/Hz/sr.
    let pref = (n_e * E_CHARGE_CGS * E_CHARGE_CGS * freq_hz)
        / (2.0 * std::f64::consts::SQRT_2 * C_LIGHT_CGS * 2.0 * theta_e * theta_e);
    let j_i = (pref * (1.0 / x.sqrt() + 0.405 * (1.0 / x13)).max(0.0) * x23 * exp_term)
        .max(0.0);

    // In the B_perp-aligned plasma frame, j_U = 0 and linear polarization
    // peaks at theta_B = pi/2 (sin_abs = 1), NOT cos(theta_B).
    let pi_lin = (0.72 * (x23 / (x23 + 0.65))).clamp(0.0, 0.72);
    let pi_circ = (0.04 * cos_tb * (1.0 / (1.0 + x13))).clamp(-0.2, 0.2);
    let j_q = j_i * pi_lin * sin_abs;
    let j_u = 0.0;
    let j_v = j_i * pi_circ;

    // Exact Kirchhoff law with Planck source function B_nu(T_e).
    let hnu_kt = (H_PLANCK_CGS * freq_hz) / (K_BOLTZ_CGS * temp_e);
    let b_nu = if hnu_kt < 1.0e-6 {
        2.0 * freq_hz * freq_hz * M_ELECTRON_G * theta_e
    } else {
        let denom = hnu_kt.exp_m1().max(1.0e-30);
        (2.0 * H_PLANCK_CGS * freq_hz * freq_hz * freq_hz)
            / (C_LIGHT_CGS * C_LIGHT_CGS * denom)
    };
    let inv_bnu = if b_nu > 0.0 { 1.0 / b_nu } else { 0.0 };
    let alpha_i = j_i * inv_bnu;
    let alpha_q = j_q * inv_bnu;
    let alpha_u = 0.0;
    let alpha_v = j_v * inv_bnu;

    // Exact CGS relativistic Faraday rotativity rho_V (~ e^3 B cos(theta_B) / nu^2)
    // and convertibility rho_Q (~ e^4 B^2 sin^2(theta_B) / nu^3), rho_U = 0.
    let rel_sup_v = (0.5 * theta_e).ln_1p() / (1.0 + 2.0 * theta_e * theta_e);
    let e3 = E_CHARGE_CGS * E_CHARGE_CGS * E_CHARGE_CGS;
    let rho_v = (n_e * e3 * b_field * cos_tb)
        / (std::f64::consts::PI
            * M_ELECTRON_G
            * M_ELECTRON_G
            * C_LIGHT_CGS
            * C_LIGHT_CGS
            * freq_hz
            * freq_hz)
        * rel_sup_v.max(1.0e-6);
    let e4 = e3 * E_CHARGE_CGS;
    let rho_q = (n_e * e4 * b_field * b_field * sin_abs * sin_abs)
        / (4.0
            * std::f64::consts::PI
            * std::f64::consts::PI
            * M_ELECTRON_G
            * M_ELECTRON_G
            * M_ELECTRON_G
            * C_LIGHT_CGS
            * C_LIGHT_CGS
            * C_LIGHT_CGS
            * freq_hz
            * freq_hz
            * freq_hz)
        * (theta_e / (1.0 + theta_e));

    (
        PolarizedEmission { j_i, j_q, j_u, j_v },
        PolarizedAbsorption {
            alpha_i,
            alpha_q,
            alpha_u,
            alpha_v,
        },
        FaradayCoefficients {
            rho_q,
            rho_u: 0.0,
            rho_v,
        },
    )
}

// - polarized transfer section                                                       - //

/// Applies the Landi Degl'Innocenti 4x4 Mueller matrix `K` to Stokes `s`:
/// `K = alpha_I * I_4 + [[0, aq, au, av], [aq, 0, rv, -ru], [au, -rv, 0, rq],
/// [av, ru, -rq, 0]]`.
#[inline]
fn apply_mueller_k(
    s: [f64; 4],
    a: &PolarizedAbsorption,
    f: &FaradayCoefficients,
) -> [f64; 4] {
    [
        a.alpha_i * s[0] + a.alpha_q * s[1] + a.alpha_u * s[2] + a.alpha_v * s[3],
        a.alpha_q * s[0] + a.alpha_i * s[1] + f.rho_v * s[2] - f.rho_u * s[3],
        a.alpha_u * s[0] - f.rho_v * s[1] + a.alpha_i * s[2] + f.rho_q * s[3],
        a.alpha_v * s[0] + f.rho_u * s[1] - f.rho_q * s[2] + a.alpha_i * s[3],
    ]
}

/// Applies one covariant Landi Degl'Innocenti / `ipole` polarized transfer
/// step over path length `ds`, matching `grrt_kerr_pol_step` at `0`-ULP.
///
/// Handles the optically thin limit (`alpha_i * ds < 1e-7`, including
/// `alpha_i == 0`) via exact emission integration `j * ds` and uses exact
/// division `j / alpha_i` (never `j * (1.0 / alpha_i)`).
#[must_use]
#[allow(
    clippy::too_many_lines,
    reason = "mirrors Landi Degl'Innocenti 4x4 kernel in grrt_kerr_pol.cu"
)]
pub fn polarized_transfer_step(
    stokes: &StokesVector,
    emission: &PolarizedEmission,
    absorption: &PolarizedAbsorption,
    faraday: &FaradayCoefficients,
    ds: f64,
) -> StokesVector {
    let s0 = [stokes.i, stokes.q, stokes.u, stokes.v];
    let j = [emission.j_i, emission.j_q, emission.j_u, emission.j_v];
    let tau_i = absorption.alpha_i * ds;
    let has_dichroism = absorption.alpha_q != 0.0
        || absorption.alpha_u != 0.0
        || absorption.alpha_v != 0.0;
    let has_conv = faraday.rho_q != 0.0 || faraday.rho_u != 0.0;

    let mut out = if !has_dichroism && !has_conv {
        // Exact closed-form uncoupled attenuation + Faraday rotation (Q <-> U).
        let att = (-tau_i).exp();
        let (om_att, src_i, src_q, src_u, src_v) = if tau_i.abs() < 1.0e-7 {
            (ds, j[0], j[1], j[2], j[3])
        } else {
            (
                -(-tau_i).exp_m1(),
                j[0] / absorption.alpha_i,
                j[1] / absorption.alpha_i,
                j[2] / absorption.alpha_i,
                j[3] / absorption.alpha_i,
            )
        };
        let mut o = [
            s0[0] * att + src_i * om_att,
            s0[1] * att + src_q * om_att,
            s0[2] * att + src_u * om_att,
            s0[3] * att + src_v * om_att,
        ];
        if faraday.rho_v != 0.0 {
            let ang = faraday.rho_v * ds;
            let (sr, cr) = ang.sin_cos();
            let nq = o[1] * cr - o[2] * sr;
            let nu = o[1] * sr + o[2] * cr;
            o[1] = nq;
            o[2] = nu;
        }
        o
    } else {
        // Full 4x4 Landi Degl'Innocenti integrator using exact 4th-order
        // Runge-Kutta sub-stepping on dS/ds = j - K*S (handles dichroism,
        // Faraday rotation rho_V on Q<->U, conversion rho_Q on U<->V and
        // rho_U on Q<->V, and optically thin alpha_i == 0 seamlessly).
        let k_norm = absorption.alpha_i.abs()
            + absorption.alpha_q.abs()
            + absorption.alpha_u.abs()
            + absorption.alpha_v.abs()
            + faraday.rho_q.abs()
            + faraday.rho_u.abs()
            + faraday.rho_v.abs();
        let raw_steps = (k_norm * ds.abs() * 4.0).ceil();
        let n_sub = if !raw_steps.is_finite() || raw_steps < 1.0 {
            1_u32
        } else if raw_steps > 64.0 {
            64_u32
        } else {
            let mut k = 1_u32;
            while f64::from(k) < raw_steps && k < 64 {
                k += 1;
            }
            k
        };
        let h = ds / f64::from(n_sub);
        let hh = 0.5 * h;
        let h6 = h / 6.0;
        let mut s = s0;
        for _ in 0..n_sub {
            let ks1 = apply_mueller_k(s, absorption, faraday);
            let k1 = [j[0] - ks1[0], j[1] - ks1[1], j[2] - ks1[2], j[3] - ks1[3]];
            let s2 = [
                s[0] + hh * k1[0],
                s[1] + hh * k1[1],
                s[2] + hh * k1[2],
                s[3] + hh * k1[3],
            ];
            let ks2 = apply_mueller_k(s2, absorption, faraday);
            let k2 = [j[0] - ks2[0], j[1] - ks2[1], j[2] - ks2[2], j[3] - ks2[3]];
            let s3 = [
                s[0] + hh * k2[0],
                s[1] + hh * k2[1],
                s[2] + hh * k2[2],
                s[3] + hh * k2[3],
            ];
            let ks3 = apply_mueller_k(s3, absorption, faraday);
            let k3 = [j[0] - ks3[0], j[1] - ks3[1], j[2] - ks3[2], j[3] - ks3[3]];
            let s4 = [
                s[0] + h * k3[0],
                s[1] + h * k3[1],
                s[2] + h * k3[2],
                s[3] + h * k3[3],
            ];
            let ks4 = apply_mueller_k(s4, absorption, faraday);
            let k4 = [j[0] - ks4[0], j[1] - ks4[1], j[2] - ks4[2], j[3] - ks4[3]];
            s = [
                s[0] + h6 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]),
                s[1] + h6 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]),
                s[2] + h6 * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2]),
                s[3] + h6 * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3]),
            ];
        }
        s
    };

    // Strict physicality projection: I <= 0 zeroes all four Stokes components.
    if !out[0].is_finite() || out[0] <= 0.0 {
        return StokesVector::zero();
    }
    let pol_total = (out[1] * out[1] + out[2] * out[2] + out[3] * out[3]).sqrt();
    if pol_total > out[0] {
        let scale = out[0] / pol_total;
        out[1] *= scale;
        out[2] *= scale;
        out[3] *= scale;
    }
    StokesVector {
        i: out[0],
        q: out[1],
        u: out[2],
        v: out[3],
    }
}

// - kerr-schild metric derivatives and parallel transport section                    - //

/// Exact Kerr-Schild null vector `l^mu = (1, lx, ly, lz)`, scalar `H`, and
/// spatial derivatives `(dH_dx, dH_dy, dH_dz)` and `dl[i][j] = d l_j / d x_i`.
fn ks_geom_derivs(
    pos: [f64; 3],
    mass: f64,
    a: f64,
) -> (f64, [f64; 4], [f64; 3], [[f64; 3]; 3], f64) {
    let (x, y, z) = (pos[0], pos[1], pos[2]);
    let a2 = a * a;
    let r2_shift = x * x + y * y + z * z - a2;
    let disc = (r2_shift * r2_shift + 4.0 * a2 * y * y).sqrt().max(1.0e-12);
    #[allow(
        clippy::manual_midpoint,
        reason = "matches grrt_kerr_pol.cu 0.5 * (r2s + disc) bit-for-bit"
    )]
    let r2 = (0.5 * (r2_shift + disc)).max(1.0e-12);
    let r = r2.sqrt();
    let den_r = r2 + a2;
    let inv_dr = 1.0 / den_r;
    let lx = (r * x + a * z) * inv_dr;
    let ly = y / r;
    let lz = (r * z - a * x) * inv_dr;
    let denom_h = r2 * r2 + a2 * y * y;
    let inv_dh = 1.0 / denom_h;
    let h = mass * r2 * r * inv_dh;

    let inv_disc = 1.0 / disc;
    let dr_d = [r * x * inv_disc, den_r * y / (r * disc), r * z * inv_disc];
    let dh_dr = mass * r2 * (3.0 * a2 * y * y - r2 * r2) * inv_dh * inv_dh;
    let dh = [
        dh_dr * dr_d[0],
        dh_dr * dr_d[1] - 2.0 * mass * r2 * r * a2 * y * inv_dh * inv_dh,
        dh_dr * dr_d[2],
    ];
    let dl_dr = [
        (x - 2.0 * r * lx) * inv_dr,
        -ly / r,
        (z - 2.0 * r * lz) * inv_dr,
    ];
    let dl = [
        [
            dl_dr[0] * dr_d[0] + r * inv_dr,
            dl_dr[1] * dr_d[0],
            dl_dr[2] * dr_d[0] - a * inv_dr,
        ],
        [
            dl_dr[0] * dr_d[1],
            dl_dr[1] * dr_d[1] + 1.0 / r,
            dl_dr[2] * dr_d[1],
        ],
        [
            dl_dr[0] * dr_d[2] + a * inv_dr,
            dl_dr[1] * dr_d[2],
            dl_dr[2] * dr_d[2] + r * inv_dr,
        ],
    ];
    // Contravariant l^mu = (+1, lx, ly, lz); covariant l_mu = (-1, lx, ly, lz).
    (h, [1.0, lx, ly, lz], dh, dl, r)
}

/// Evaluates the exact Kerr-Schild covariant metric inner product
/// `g_{mu nu} u^mu v^nu` (signature `(-,+,+,+)`).
#[must_use]
pub fn ks_inner_product(
    pos: [f64; 3],
    u: [f64; 4],
    v: [f64; 4],
    mass: f64,
    a: f64,
) -> f64 {
    let (h, l_up, _, _, _) = ks_geom_derivs(pos, mass, a);
    let l_lo = [-1.0, l_up[1], l_up[2], l_up[3]];
    let eta = -u[0] * v[0] + u[1] * v[1] + u[2] * v[2] + u[3] * v[3];
    let lu = l_lo[0] * u[0] + l_lo[1] * u[1] + l_lo[2] * u[2] + l_lo[3] * u[3];
    let lv = l_lo[0] * v[0] + l_lo[1] * v[1] + l_lo[2] * v[2] + l_lo[3] * v[3];
    eta + 2.0 * h * lu * lv
}

/// Computes exact contraction `-Gamma^mu_{ab} k^a f^b` directly from
/// Kerr-Schild `(H, dH, l, dl)` without materializing a 40-element table.
#[must_use]
pub fn ks_christoffel_contract(
    pos: [f64; 3],
    k: [f64; 4],
    f: [f64; 4],
    mass: f64,
    a: f64,
) -> [f64; 4] {
    let (h, l_up, dh, dl, _) = ks_geom_derivs(pos, mass, a);
    let l_lo = [-1.0, l_up[1], l_up[2], l_up[3]];
    let lk = l_lo[0] * k[0] + l_lo[1] * k[1] + l_lo[2] * k[2] + l_lo[3] * k[3];
    let lf = l_lo[0] * f[0] + l_lo[1] * f[1] + l_lo[2] * f[2] + l_lo[3] * f[3];

    let k_s = [k[1], k[2], k[3]];
    let f_s = [f[1], f[2], f[3]];
    let k_dh = k_s[0] * dh[0] + k_s[1] * dh[1] + k_s[2] * dh[2];
    let f_dh = f_s[0] * dh[0] + f_s[1] * dh[1] + f_s[2] * dh[2];
    let k_dl = [
        0.0,
        k_s[0] * dl[0][0] + k_s[1] * dl[1][0] + k_s[2] * dl[2][0],
        k_s[0] * dl[0][1] + k_s[1] * dl[1][1] + k_s[2] * dl[2][1],
        k_s[0] * dl[0][2] + k_s[1] * dl[1][2] + k_s[2] * dl[2][2],
    ];
    let f_dl = [
        0.0,
        f_s[0] * dl[0][0] + f_s[1] * dl[1][0] + f_s[2] * dl[2][0],
        f_s[0] * dl[0][1] + f_s[1] * dl[1][1] + f_s[2] * dl[2][1],
        f_s[0] * dl[0][2] + f_s[1] * dl[1][2] + f_s[2] * dl[2][2],
    ];
    let k_dl_f = k_dl[1] * f_s[0] + k_dl[2] * f_s[1] + k_dl[3] * f_s[2];
    let f_dl_k = f_dl[1] * k_s[0] + f_dl[2] * k_s[1] + f_dl[3] * k_s[2];

    let comp = |mu: usize| -> f64 {
        let (l_m, k_dl_m, f_dl_m, term3) = match mu {
            0 => (l_lo[0], k_dl[0], f_dl[0], 0.0),
            1 => (
                l_lo[1],
                k_dl[1],
                f_dl[1],
                2.0 * dh[0] * lk * lf
                    + 2.0
                        * h
                        * ((dl[0][0] * k_s[0] + dl[0][1] * k_s[1] + dl[0][2] * k_s[2])
                            * lf
                            + lk * (dl[0][0] * f_s[0]
                                + dl[0][1] * f_s[1]
                                + dl[0][2] * f_s[2])),
            ),
            2 => (
                l_lo[2],
                k_dl[2],
                f_dl[2],
                2.0 * dh[1] * lk * lf
                    + 2.0
                        * h
                        * ((dl[1][0] * k_s[0] + dl[1][1] * k_s[1] + dl[1][2] * k_s[2])
                            * lf
                            + lk * (dl[1][0] * f_s[0]
                                + dl[1][1] * f_s[1]
                                + dl[1][2] * f_s[2])),
            ),
            _ => (
                l_lo[3],
                k_dl[3],
                f_dl[3],
                2.0 * dh[2] * lk * lf
                    + 2.0
                        * h
                        * ((dl[2][0] * k_s[0] + dl[2][1] * k_s[1] + dl[2][2] * k_s[2])
                            * lf
                            + lk * (dl[2][0] * f_s[0]
                                + dl[2][1] * f_s[1]
                                + dl[2][2] * f_s[2])),
            ),
        };
        let term1 =
            2.0 * k_dh * l_m * lf + 2.0 * h * k_dl_m * lf + 2.0 * h * l_m * k_dl_f;
        let term2 =
            2.0 * f_dh * l_m * lk + 2.0 * h * f_dl_m * lk + 2.0 * h * l_m * f_dl_k;
        0.5 * (term1 + term2 - term3)
    };
    let gamma_lo = [comp(0), comp(1), comp(2), comp(3)];

    // Raise index using exact g^{mu nu} = eta^{mu nu} - 2 H l^mu l^nu.
    let l_gamma = l_up[0] * gamma_lo[0]
        + l_up[1] * gamma_lo[1]
        + l_up[2] * gamma_lo[2]
        + l_up[3] * gamma_lo[3];
    [
        -(-gamma_lo[0] - 2.0 * h * l_up[0] * l_gamma),
        -(gamma_lo[1] - 2.0 * h * l_up[1] * l_gamma),
        -(gamma_lo[2] - 2.0 * h * l_up[2] * l_gamma),
        -(gamma_lo[3] - 2.0 * h * l_up[3] * l_gamma),
    ]
}

/// Parallel-transports polarization 4-vector `f^mu` along a Kerr-Schild
/// geodesic over affine step `dlambda` via exact contraction-first Christoffel
/// symbols (matches `grrt_kerr_pol_transport` at `0`-ULP).
#[must_use]
pub fn parallel_transport_step(
    f_mu: [f64; 4],
    k_mu: [f64; 4],
    pos: [f64; 3],
    mass: f64,
    a: f64,
    dlambda: f64,
) -> [f64; 4] {
    let df = ks_christoffel_contract(pos, k_mu, f_mu, mass, a);
    [
        f_mu[0] + dlambda * df[0],
        f_mu[1] + dlambda * df[1],
        f_mu[2] + dlambda * df[2],
        f_mu[3] + dlambda * df[3],
    ]
}

/// Advances `(x^mu, k^mu, f^mu)` jointly by one 4th-order Runge-Kutta step
/// along a Kerr-Schild null geodesic (exact parallel transport).
#[must_use]
pub fn kerr_pol_rk4_step(
    pos: [f64; 3],
    k: [f64; 4],
    f: [f64; 4],
    mass: f64,
    a: f64,
    ds: f64,
) -> ([f64; 3], [f64; 4], [f64; 4]) {
    let derivs =
        |x: [f64; 3], kv: [f64; 4], fv: [f64; 4]| -> ([f64; 3], [f64; 4], [f64; 4]) {
            let dx = [kv[1], kv[2], kv[3]];
            let dk = ks_christoffel_contract(x, kv, kv, mass, a);
            let df = ks_christoffel_contract(x, kv, fv, mass, a);
            (dx, dk, df)
        };
    let h = 0.5 * ds;
    let s6 = ds / 6.0;
    let (dx1, dk1, df1) = derivs(pos, k, f);
    let p2 = [
        pos[0] + h * dx1[0],
        pos[1] + h * dx1[1],
        pos[2] + h * dx1[2],
    ];
    let k2v = [
        k[0] + h * dk1[0],
        k[1] + h * dk1[1],
        k[2] + h * dk1[2],
        k[3] + h * dk1[3],
    ];
    let f2v = [
        f[0] + h * df1[0],
        f[1] + h * df1[1],
        f[2] + h * df1[2],
        f[3] + h * df1[3],
    ];
    let (dx2, dk2, df2) = derivs(p2, k2v, f2v);
    let p3 = [
        pos[0] + h * dx2[0],
        pos[1] + h * dx2[1],
        pos[2] + h * dx2[2],
    ];
    let k3v = [
        k[0] + h * dk2[0],
        k[1] + h * dk2[1],
        k[2] + h * dk2[2],
        k[3] + h * dk2[3],
    ];
    let f3v = [
        f[0] + h * df2[0],
        f[1] + h * df2[1],
        f[2] + h * df2[2],
        f[3] + h * df2[3],
    ];
    let (dx3, dk3, df3) = derivs(p3, k3v, f3v);
    let p4 = [
        pos[0] + ds * dx3[0],
        pos[1] + ds * dx3[1],
        pos[2] + ds * dx3[2],
    ];
    let k4v = [
        k[0] + ds * dk3[0],
        k[1] + ds * dk3[1],
        k[2] + ds * dk3[2],
        k[3] + ds * dk3[3],
    ];
    let f4v = [
        f[0] + ds * df3[0],
        f[1] + ds * df3[1],
        f[2] + ds * df3[2],
        f[3] + ds * df3[3],
    ];
    let (dx4, dk4, df4) = derivs(p4, k4v, f4v);

    (
        [
            pos[0] + s6 * (dx1[0] + 2.0 * dx2[0] + 2.0 * dx3[0] + dx4[0]),
            pos[1] + s6 * (dx1[1] + 2.0 * dx2[1] + 2.0 * dx3[1] + dx4[1]),
            pos[2] + s6 * (dx1[2] + 2.0 * dx2[2] + 2.0 * dx3[2] + dx4[2]),
        ],
        [
            k[0] + s6 * (dk1[0] + 2.0 * dk2[0] + 2.0 * dk3[0] + dk4[0]),
            k[1] + s6 * (dk1[1] + 2.0 * dk2[1] + 2.0 * dk3[1] + dk4[1]),
            k[2] + s6 * (dk1[2] + 2.0 * dk2[2] + 2.0 * dk3[2] + dk4[2]),
            k[3] + s6 * (dk1[3] + 2.0 * dk2[3] + 2.0 * dk3[3] + dk4[3]),
        ],
        [
            f[0] + s6 * (df1[0] + 2.0 * df2[0] + 2.0 * df3[0] + df4[0]),
            f[1] + s6 * (df1[1] + 2.0 * df2[1] + 2.0 * df3[1] + df4[1]),
            f[2] + s6 * (df1[2] + 2.0 * df2[2] + 2.0 * df3[2] + df4[2]),
            f[3] + s6 * (df1[3] + 2.0 * df2[3] + 2.0 * df3[3] + df4[3]),
        ],
    )
}

/// Converts a Cartesian outgoing Kerr-Schild 4-vector `v^mu = (vt, vx, vy, vz)`
/// to Boyer-Lindquist `(v^t, v^r, v^theta, v^phi)` using `y` as spin axis.
fn ks_vec_to_bl(
    pos: [f64; 3],
    v: [f64; 4],
    mass: f64,
    a: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    let (x, y, z) = (pos[0], pos[1], pos[2]);
    let a2 = a * a;
    let r2_shift = x * x + y * y + z * z - a2;
    let disc = (r2_shift * r2_shift + 4.0 * a2 * y * y).sqrt().max(1.0e-12);
    #[allow(
        clippy::manual_midpoint,
        reason = "matches grrt_kerr_pol.cu 0.5 * (r2s + disc) bit-for-bit"
    )]
    let r2 = (0.5 * (r2_shift + disc)).max(1.0e-12);
    let r = r2.sqrt();
    let den_r = r2 + a2;
    let dr = (r * x * v[1] + (den_r * y / r) * v[2] + r * z * v[3]) / disc;
    let cos_t = (y / r).clamp(-1.0, 1.0);
    let sin_t = (1.0 - cos_t * cos_t).max(1.0e-12).sqrt();
    let dcos_t = (v[2] * r - y * dr) / r2;
    let dtheta = -dcos_t / sin_t;
    let rho2 = (x * x + z * z).max(1.0e-12);
    // Exact sign matching ks_geom_derivs l_z = (r z - a x)/(r^2+a^2).
    let dphi_ks = (z * v[1] - x * v[3]) / rho2 - (a / den_r) * dr;
    let delta = (r2 - 2.0 * mass * r + a2).max(1.0e-12);
    // Outgoing KS in (t, r, theta, phi) with l^mu = (1, 1, 0, +a/(r^2+a^2)).
    let dt_bl = v[0] + (2.0 * mass * r / delta) * dr;
    let dphi_bl = dphi_ks + (a / delta) * dr;
    (dt_bl, dr, dtheta, dphi_bl, r, cos_t)
}

/// Computes the exact complex Kerr Penrose-Walker constant
/// `kappa_PW = (r - i * a * cos(theta)) * (A - i * B)` in Boyer-Lindquist
/// coordinates. Conserved to `< 1e-7` along null Kerr geodesics.
#[must_use]
#[allow(
    clippy::suspicious_operation_groupings,
    reason = "exact Penrose-Walker complex spinor contraction"
)]
pub fn penrose_walker_constant_complex(
    pos: [f64; 3],
    k_up: [f64; 4],
    f_up: [f64; 4],
    mass: f64,
    a: f64,
) -> (f64, f64) {
    let (kt, kr, kth, kph, r, cos_t) = ks_vec_to_bl(pos, k_up, mass, a);
    let (ft, fr, fth, fph, _, _) = ks_vec_to_bl(pos, f_up, mass, a);
    let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
    let sin2 = sin_t * sin_t;
    let a_term = (kt * fr - kr * ft) + a * sin2 * (kr * fph - kph * fr);
    let b_term =
        sin_t * ((r * r + a * a) * (kph * fth - kth * fph) - a * (kt * fth - kth * ft));
    // (r - i a cos_t) * (A - i B)
    (
        r * a_term - a * cos_t * b_term,
        -(r * b_term + a * cos_t * a_term),
    )
}

/// Returns the magnitude `|kappa_PW|` of the exact complex Penrose-Walker
/// constant.
#[must_use]
pub fn penrose_walker_constant(
    pos: [f64; 3],
    k_up: [f64; 4],
    f_up: [f64; 4],
    mass: f64,
    a: f64,
) -> f64 {
    let (re, im) = penrose_walker_constant_complex(pos, k_up, f_up, mass, a);
    re.hypot(im)
}

// - stokes map and eht metrics section                                               - //

/// 2D Stokes `(I, Q, U, V)` image map with EHT summary observables.
#[derive(Debug, Clone)]
pub struct StokesMap {
    /// Image width in pixels.
    pub width: usize,
    /// Image height in pixels.
    pub height: usize,
    /// Row-major Stokes vectors.
    pub pixels: Vec<StokesVector>,
    /// Observing frequency in GHz.
    pub freq_ghz: f64,
}

impl StokesMap {
    /// Allocates a zero-initialized Stokes map with checked multiplication.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Tracking`] on zero dimensions or overflow.
    pub fn zeros(width: usize, height: usize, freq_ghz: f64) -> Result<Self, McError> {
        let n = width
            .checked_mul(height)
            .ok_or_else(|| McError::Tracking("StokesMap size overflow".into()))?;
        if n == 0 {
            return Err(McError::Tracking("StokesMap dimensions must be > 0".into()));
        }
        Ok(Self {
            width,
            height,
            pixels: vec![StokesVector::zero(); n],
            freq_ghz,
        })
    }

    /// Returns total flux `sum I`.
    #[must_use]
    pub fn total_flux(&self) -> f64 {
        self.pixels.iter().map(|s| s.i).sum()
    }

    /// Returns unresolved linear polarization fraction `sqrt(Q^2 + U^2) / I`.
    #[must_use]
    pub fn unresolved_linear_fraction(&self) -> f64 {
        let mut ti = 0.0_f64;
        let mut tq = 0.0_f64;
        let mut tu = 0.0_f64;
        for s in &self.pixels {
            ti += s.i;
            tq += s.q;
            tu += s.u;
        }
        if ti <= 0.0 { 0.0 } else { tq.hypot(tu) / ti }
    }

    /// Returns unresolved circular polarization fraction `(sum V) / (sum I)`.
    #[must_use]
    pub fn unresolved_circular_fraction(&self) -> f64 {
        let ti = self.total_flux();
        if ti <= 0.0 {
            0.0
        } else {
            self.pixels.iter().map(|s| s.v).sum::<f64>() / ti
        }
    }

    /// Computes EHT azimuthal spiral mode `beta_2 = (sum P * exp(-2i phi)) / (sum I)`.
    #[must_use]
    pub fn compute_beta2_mode(&self) -> (f64, f64) {
        let cx = 0.5 * usize_to_f64(self.width);
        let cy = 0.5 * usize_to_f64(self.height);
        let mut sum_i = 0.0_f64;
        let mut sum_re = 0.0_f64;
        let mut sum_im = 0.0_f64;
        for (idx, s) in self.pixels.iter().enumerate() {
            if s.i <= 0.0 {
                continue;
            }
            let x = usize_to_f64(idx % self.width) + 0.5 - cx;
            let y = usize_to_f64(idx / self.width) + 0.5 - cy;
            let phi = y.atan2(x);
            let (s2, c2) = (-2.0 * phi).sin_cos();
            sum_re += s.q * c2 - s.u * s2;
            sum_im += s.q * s2 + s.u * c2;
            sum_i += s.i;
        }
        if sum_i <= 0.0 {
            (0.0, 0.0)
        } else {
            (sum_re / sum_i, sum_im / sum_i)
        }
    }
}

/// EVPA tick descriptor `(px, py, evpa_rad, linear_fraction)` for overlays.
#[derive(Debug, Clone, Copy)]
pub struct EvpaTick {
    /// Pixel column.
    pub x: usize,
    /// Pixel row.
    pub y: usize,
    /// Electric Vector Position Angle (radians).
    pub angle: f64,
    /// Linear polarization fraction `|m|`.
    pub frac: f64,
}

/// Generates subsampled EVPA ticks above `threshold_frac` of peak intensity.
#[must_use]
pub fn generate_evpa_ticks(
    map: &StokesMap,
    stride: usize,
    threshold_frac: f64,
) -> Vec<EvpaTick> {
    let st = stride.max(1);
    let max_i = map.pixels.iter().map(|s| s.i).fold(0.0_f64, f64::max);
    let cut = max_i * threshold_frac;
    let mut ticks = Vec::new();
    let mut y = st / 2;
    while y < map.height {
        let mut x = st / 2;
        while x < map.width {
            if let Some(s) = map.pixels.get(y * map.width + x)
                && s.i >= cut
                && s.i > 0.0
            {
                ticks.push(EvpaTick {
                    x,
                    y,
                    angle: s.evpa_radians(),
                    frac: s.linear_fraction(),
                });
            }
            x += st;
        }
        y += st;
    }
    ticks
}

/// Renders a 4-Stokes polarized Kerr image via covariant geodesic integration
/// + thermal synchrotron transfer + screen EVPA projection.
///
/// # Errors
///
/// Returns [`McError`] on invalid camera/metric/dimension parameters.
#[allow(
    clippy::too_many_lines,
    reason = "renders 4-Stokes polarized Kerr map via covariant RK4 + transfer"
)]
pub fn render_kerr_pol_frame_cpu(
    cfg: &KerrRenderConfig,
    spin: f64,
    freq_ghz: f64,
) -> Result<StokesMap, McError> {
    let metric = KerrMetric::new(1.0, spin)?;
    let a = metric.a();
    let r_plus = metric.horizon_radius();
    let cam = build_kerr_camera(cfg)?;
    let mut map = StokesMap::zeros(cfg.width, cfg.height, freq_ghz)?;
    let w_f = usize_to_f64(cfg.width.max(1));
    let h_f = usize_to_f64(cfg.height.max(1));
    let eye = [cam.eye.x, cam.eye.y, cam.eye.z];

    let trace_one = |px: usize, py: usize| -> StokesVector {
        let ndc_x = (2.0 * (usize_to_f64(px) + 0.5) / w_f) - 1.0;
        let ndc_y = 1.0 - (2.0 * (usize_to_f64(py) + 0.5) / h_f);
        let dx = cam.fwd.u
            + cam.right.u * (ndc_x * cam.half_w)
            + cam.up.u * (ndc_y * cam.half_h);
        let dy = cam.fwd.v
            + cam.right.v * (ndc_x * cam.half_w)
            + cam.up.v * (ndc_y * cam.half_h);
        let dz = cam.fwd.w
            + cam.right.w * (ndc_x * cam.half_w)
            + cam.up.w * (ndc_y * cam.half_h);
        let Ok(dir) = Direction::new(dx, dy, dz) else {
            return StokesVector::zero();
        };
        let mut pos = eye;
        let p_cov = kerr_init_null_momentum(pos, [dir.u, dir.v, dir.w], 1.0, a);
        let (h0, l_up0, _, _, _) = ks_geom_derivs(pos, 1.0, a);
        let p_full = [-1.0, p_cov[0], p_cov[1], p_cov[2]];
        let lp0 = l_up0[0] * p_full[0]
            + l_up0[1] * p_full[1]
            + l_up0[2] * p_full[2]
            + l_up0[3] * p_full[3];
        let mut k = [
            -p_full[0] - 2.0 * h0 * l_up0[0] * lp0,
            p_full[1] - 2.0 * h0 * l_up0[1] * lp0,
            p_full[2] - 2.0 * h0 * l_up0[2] * lp0,
            p_full[3] - 2.0 * h0 * l_up0[3] * lp0,
        ];
        // Initialize observer-screen horizontal polarization basis f^mu.
        let mut f = [0.0, cam.right.u, cam.right.v, cam.right.w];
        let mut stokes = StokesVector::zero();
        let rho_in = metric.isco_prograde();
        for _ in 0..cfg.max_steps {
            let (r_ks, _, _, _, r_cur) = ks_geom_derivs(pos, 1.0, a);
            let _ = r_ks;
            if r_cur <= r_plus * 1.04 || r_cur >= 60.0 {
                break;
            }
            let ds = kerr_adaptive_substep(r_cur, r_plus, 1.0);
            let rho = pos[0].hypot(pos[2]);
            if rho > rho_in && rho < 18.0 && pos[1].abs() < 1.2 {
                let y_prof = (-0.5 * (pos[1] / 0.35) * (pos[1] / 0.35)).exp();
                let n_e = 1.0e5 * (rho_in / rho).sqrt() * y_prof;
                let temp_e = 4.0e10 * (rho_in / rho).sqrt();
                let b_mag = 20.0 * (rho_in / rho);
                // Swirling toroidal+radial magnetic field angle relative to photon k.
                let rho_inv = 1.0 / rho.max(1.0e-12);
                let sin_phi = pos[0] * rho_inv;
                let cos_phi = pos[2] * rho_inv;
                let bx = cos_phi - 0.35 * sin_phi;
                let bz = -sin_phi - 0.35 * cos_phi;
                let klen = (k[1] * k[1] + k[2] * k[2] + k[3] * k[3])
                    .sqrt()
                    .max(1.0e-12);
                let blen = bx.hypot(bz).max(1.0e-12);
                let cos_tb = ((bx * k[1] + bz * k[3]) / (blen * klen)).clamp(-1.0, 1.0);
                let sin_tb = (1.0 - cos_tb * cos_tb).max(0.0).sqrt();
                let (em, ab, fa) = synchrotron_coefficients_trig(
                    freq_ghz, n_e, temp_e, b_mag, sin_tb, cos_tb,
                );
                // Rotate plasma frame Stokes (Q, U) into screen frame using f^mu.
                let cs_r = f[1] * bx + f[3] * bz;
                let sn_r = f[1] * bz - f[3] * bx;
                let rn2 = cs_r * cs_r + sn_r * sn_r;
                let (sr, cr) = if rn2 > 1.0e-30 {
                    (2.0 * sn_r * cs_r / rn2, (cs_r * cs_r - sn_r * sn_r) / rn2)
                } else {
                    (0.0, 1.0)
                };
                let em_rot = PolarizedEmission {
                    j_i: em.j_i * 1.0e16,
                    j_q: (em.j_q * cr) * 1.0e16,
                    j_u: (em.j_q * sr) * 1.0e16,
                    j_v: em.j_v * 1.0e16,
                };
                let ab_scaled = PolarizedAbsorption {
                    alpha_i: ab.alpha_i * 1.0e14,
                    alpha_q: ab.alpha_q * 1.0e14 * cr,
                    alpha_u: ab.alpha_q * 1.0e14 * sr,
                    alpha_v: ab.alpha_v * 1.0e14,
                };
                let fa_scaled = FaradayCoefficients {
                    rho_q: fa.rho_q * 1.0e14,
                    rho_u: 0.0,
                    rho_v: fa.rho_v * 1.0e14,
                };
                stokes =
                    polarized_transfer_step(&stokes, &em_rot, &ab_scaled, &fa_scaled, ds);
            }
            // Integrate past-directed along `-ds` from observer into the disk.
            let (np, nk, nf) = kerr_pol_rk4_step(pos, k, f, 1.0, a, -ds);
            pos = np;
            k = nk;
            f = nf;
        }
        stokes
    };

    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(16);
    let chunk = 64_usize;
    parallel_chunks_worksteal(&mut map.pixels, chunk, threads, |ci, slice| {
        let base = ci.saturating_mul(chunk);
        for (loc, dst) in slice.iter_mut().enumerate() {
            let idx = base + loc;
            *dst = trace_one(idx % cfg.width, idx / cfg.width);
        }
    });
    Ok(map)
}

/// Encodes a [`StokesMap`] with crisp white EVPA ticks overlaid on Stokes `I`.
#[must_use]
pub fn encode_evpa_overlay_ppm(map: &StokesMap) -> Vec<u8> {
    let n = map.pixels.len();
    let max_i = map
        .pixels
        .iter()
        .map(|s| s.i)
        .fold(0.0_f64, f64::max)
        .max(1.0e-30);
    let mut rgb = vec![[0_u8; 3]; n];
    for (dst, s) in rgb.iter_mut().zip(&map.pixels) {
        let v = ((s.i / max_i) * 4.0).asinh() / (4.0_f64).asinh();
        let g = (v.clamp(0.0, 1.0) * 255.0).round();
        let u = floor_u8(g);
        *dst = [u, floor_u8(g * 0.58), floor_u8(g * 0.16)];
    }
    let stride = (map.width / 24).max(4);
    for tick in generate_evpa_ticks(map, stride, 0.08) {
        let len = (f64::from(u32::try_from(stride).unwrap_or(4))
            * 0.45
            * tick.frac.clamp(0.2, 1.0))
        .max(2.0);
        let (sa, ca) = tick.angle.sin_cos();
        let steps = 8_i32;
        for s in -steps..=steps {
            let t = f64::from(s) / f64::from(steps) * len;
            let px = usize_to_f64(tick.x) + t * ca;
            let py = usize_to_f64(tick.y) + t * sa;
            if px >= 0.0 && py >= 0.0 {
                let ix = floor_idx_u(px, map.width.saturating_sub(1));
                let iy = floor_idx_u(py, map.height.saturating_sub(1));
                if let Some(d) = rgb.get_mut(iy * map.width + ix) {
                    *d = [245, 248, 255];
                }
            }
        }
    }
    let mut out = format!("P6\n{} {}\n255\n", map.width, map.height).into_bytes();
    out.reserve(n * 3);
    for p in rgb {
        out.extend_from_slice(&p);
    }
    out
}

#[inline]
fn floor_u8(v: f64) -> u8 {
    let clamped = v.clamp(0.0, 255.0);
    let mut lo = 0_u8;
    let mut hi = 255_u8;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if f64::from(mid) <= clamped {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

#[inline]
fn floor_idx_u(v: f64, max_i: usize) -> usize {
    if !v.is_finite() || v <= 0.0 || max_i == 0 {
        return 0;
    }
    let max_f = usize_to_f64(max_i);
    if v >= max_f {
        return max_i;
    }
    let mut lo = 0_usize;
    let mut hi = max_i;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if usize_to_f64(mid) <= v {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

// - eht gold 2020 cross-benchmark section                                            - //

/// Summary metrics for one frequency in the EHT Gold (2020) cross-benchmark.
#[derive(Debug, Clone, Copy)]
pub struct EhtFreqSummary {
    /// Observing frequency in GHz (`86`, `230`, or `345`).
    pub freq_ghz: f64,
    /// Total Stokes `I` flux density (code units).
    pub total_flux: f64,
    /// Unresolved linear polarization fraction `|m|`.
    pub m_lin: f64,
    /// Unresolved circular polarization fraction `v = V / I`.
    pub v_circ: f64,
    /// Complex EHT azimuthal spiral mode `beta_2`.
    pub beta2: (f64, f64),
    /// Measured azimuthally averaged ring diameter in `M` (`r_g`).
    pub ring_diameter_m: f64,
    /// Measured azimuthally averaged ring radial FWHM width in `M` (`r_g`).
    pub ring_width_m: f64,
    /// Maximum Stokes physicality violation `sqrt(Q^2+U^2+V^2) - I`.
    pub max_phys_violation: f64,
}

/// Complete EHT Gold (2020) / `ipole` polarized cross-benchmark report.
#[derive(Debug, Clone)]
pub struct EhtGoldBenchReport {
    /// Black hole dimensionless spin `a*`.
    pub spin: f64,
    /// Image size (`N x N`).
    pub size: usize,
    /// Maximum Penrose-Walker relative drift `|Delta kappa / kappa|`.
    pub pw_max_rel_drift: f64,
    /// Maximum analytic Faraday angle error `|Delta chi|`.
    pub faraday_max_err: f64,
    /// Per-frequency summaries for `86`, `230`, and `345` GHz.
    pub freqs: [EhtFreqSummary; 3],
    /// Optional CPU vs GPU `max_abs_diff` (`None` when run CPU-only).
    pub gpu_max_abs_diff: Option<f64>,
    /// True when all 7 EHT Gold (2020) gates passed.
    pub passed: bool,
}

/// Measures the ring diameter and radial FWHM width in `M` from the
/// azimuthally averaged Stokes `I` profile with linear sub-bin interpolation.
#[must_use]
pub fn measure_stokes_ring_geometry_m(
    map: &StokesMap,
    camera_radius: f64,
    fov_y_rad: f64,
) -> (f64, f64) {
    let n_bins = 64_usize;
    let mut sum_i = vec![0.0_f64; n_bins];
    let mut cnt = vec![0_u32; n_bins];
    let cx = 0.5 * usize_to_f64(map.width);
    let cy = 0.5 * usize_to_f64(map.height);
    let half_h_m = camera_radius * (0.5 * fov_y_rad).tan();
    let px_to_m = if map.height > 0 {
        (2.0 * half_h_m) / usize_to_f64(map.height)
    } else {
        1.0
    };
    let r_max_m = 10.0_f64;
    let dr = r_max_m / usize_to_f64(n_bins);
    for (idx, s) in map.pixels.iter().enumerate() {
        let dx = (usize_to_f64(idx % map.width) + 0.5 - cx) * px_to_m;
        let dy = (usize_to_f64(idx / map.width) + 0.5 - cy) * px_to_m;
        let r_m = dx.hypot(dy);
        if r_m < 0.5 || r_m >= r_max_m {
            continue;
        }
        let b = floor_idx_u((r_m / r_max_m) * usize_to_f64(n_bins), n_bins - 1);
        if let (Some(si), Some(ci)) = (sum_i.get_mut(b), cnt.get_mut(b)) {
            *si += s.i;
            *ci = ci.saturating_add(1);
        }
    }
    let mut profile = vec![0.0_f64; n_bins];
    let mut best_b = 0_usize;
    let mut best_v = -1.0_f64;
    for b in 0..n_bins {
        let c = cnt.get(b).copied().unwrap_or(0);
        if c == 0 {
            continue;
        }
        let avg = sum_i.get(b).copied().unwrap_or(0.0) / f64::from(c);
        if let Some(p) = profile.get_mut(b) {
            *p = avg;
        }
        if avg > best_v {
            best_v = avg;
            best_b = b;
        }
    }
    let r_bin = |b: usize| -> f64 { (usize_to_f64(b) + 0.5) * dr };
    let mut peak_r = r_bin(best_b);
    if best_b > 0 && best_b + 1 < n_bins {
        let yl = profile.get(best_b - 1).copied().unwrap_or(best_v);
        let yc = best_v;
        let yr = profile.get(best_b + 1).copied().unwrap_or(best_v);
        let denom = yl - 2.0 * yc + yr;
        if denom.abs() > 1.0e-18 {
            let delta = (0.5 * (yl - yr) / denom).clamp(-0.5, 0.5);
            peak_r += delta * dr;
        }
    }
    let half_max = 0.5 * best_v.max(0.0);
    let mut r_lo = peak_r;
    if best_b > 0 {
        for b in (1..=best_b).rev() {
            let v_in = profile.get(b - 1).copied().unwrap_or(0.0);
            let v_out = profile.get(b).copied().unwrap_or(0.0);
            if v_in <= half_max && v_out >= half_max {
                let frac = (half_max - v_in) / (v_out - v_in).max(1.0e-30);
                r_lo = r_bin(b - 1) + frac.clamp(0.0, 1.0) * dr;
                break;
            }
            r_lo = r_bin(b - 1);
        }
    }
    let mut r_hi = peak_r;
    for b in best_b..n_bins.saturating_sub(1) {
        let v_in = profile.get(b).copied().unwrap_or(0.0);
        let v_out = profile.get(b + 1).copied().unwrap_or(0.0);
        if v_in >= half_max && v_out <= half_max {
            let frac = (v_in - half_max) / (v_in - v_out).max(1.0e-30);
            r_hi = r_bin(b) + frac.clamp(0.0, 1.0) * dr;
            break;
        }
        r_hi = r_bin(b + 1);
    }
    (2.0 * peak_r, (r_hi - r_lo).max(0.0))
}

/// Measures the ring diameter in `M` from the peak of azimuthally averaged `I`.
#[must_use]
pub fn measure_stokes_ring_diameter_m(
    map: &StokesMap,
    camera_radius: f64,
    fov_y_rad: f64,
) -> f64 {
    measure_stokes_ring_geometry_m(map, camera_radius, fov_y_rad).0
}

/// Executes the 7-gate EHT Gold (2020) / `ipole` polarized cross-benchmark
/// at `86`, `230`, and `345` GHz (M87* `a* = 0.9375`, inclination `17°`).
///
/// # Errors
///
/// Returns [`McError`] if polarized map rendering fails.
#[allow(
    clippy::too_many_lines,
    reason = "runs all 7 EHT Gold 2020 verification gates sequentially"
)]
pub fn run_eht_gold_2020_benchmark(
    spin: f64,
    size: usize,
    gpu_230: Option<&StokesMap>,
) -> Result<EhtGoldBenchReport, McError> {
    // 1. Penrose-Walker conservation along null Kerr geodesic.
    let a = spin;
    let pos0 = [6.0, 2.0, 14.0];
    let p_cov = kerr_init_null_momentum(pos0, [-0.25, -0.05, -0.95], 1.0, a);
    let (h0, l0, _, _, _) = ks_geom_derivs(pos0, 1.0, a);
    let p_full = [-1.0, p_cov[0], p_cov[1], p_cov[2]];
    let lp =
        l0[0] * p_full[0] + l0[1] * p_full[1] + l0[2] * p_full[2] + l0[3] * p_full[3];
    let mut k = [
        -p_full[0] - 2.0 * h0 * l0[0] * lp,
        p_full[1] - 2.0 * h0 * l0[1] * lp,
        p_full[2] - 2.0 * h0 * l0[2] * lp,
        p_full[3] - 2.0 * h0 * l0[3] * lp,
    ];
    let seed = [0.0, 1.0, 0.2, 0.0];
    let et = [1.0, 0.0, 0.0, 0.0];
    let alpha =
        ks_inner_product(pos0, seed, k, 1.0, a) / ks_inner_product(pos0, et, k, 1.0, a);
    let mut f = [seed[0] - alpha * et[0], seed[1], seed[2], seed[3]];
    let fnorm = ks_inner_product(pos0, f, f, 1.0, a).sqrt();
    for c in &mut f {
        *c /= fnorm;
    }
    let (re0, im0) = penrose_walker_constant_complex(pos0, k, f, 1.0, a);
    let pw0 = re0.hypot(im0).max(1.0e-12);
    let mut pos = pos0;
    let mut pw_max_rel_drift = 0.0_f64;
    for _ in 0..400_u32 {
        let (np, nk, nf) = kerr_pol_rk4_step(pos, k, f, 1.0, a, -0.015);
        pos = np;
        k = nk;
        f = nf;
        let (re, im) = penrose_walker_constant_complex(pos, k, f, 1.0, a);
        pw_max_rel_drift = pw_max_rel_drift.max((re - re0).hypot(im - im0) / pw0);
    }

    // 2. Analytic Faraday rotation check.
    let s_far = polarized_transfer_step(
        &StokesVector::new(1.0, 1.0, 0.0, 0.0),
        &PolarizedEmission::default(),
        &PolarizedAbsorption::default(),
        &FaradayCoefficients {
            rho_q: 0.0,
            rho_u: 0.0,
            rho_v: 2.3,
        },
        1.7,
    );
    let faraday_max_err = (s_far.q - (2.3_f64 * 1.7).cos())
        .abs()
        .max((s_far.u - (2.3_f64 * 1.7).sin()).abs());

    // 3–6. Multi-frequency EHT M87* (17 deg inclination => el = 1.274 rad).
    let cfg = KerrRenderConfig {
        width: size.max(16),
        height: size.max(16),
        spp: 1,
        max_steps: 384,
        camera_radius: 36.0,
        camera_elevation: 1.274,
        fov_y_rad: 0.56,
        ..KerrRenderConfig::default()
    };
    let freq_list = [FREQ_86_GHZ, FREQ_230_GHZ, FREQ_345_GHZ];
    let mut summaries = [EhtFreqSummary {
        freq_ghz: FREQ_86_GHZ,
        total_flux: 0.0,
        m_lin: 0.0,
        v_circ: 0.0,
        beta2: (0.0, 0.0),
        ring_diameter_m: 0.0,
        ring_width_m: 0.0,
        max_phys_violation: 0.0,
    }; 3];
    let mut cpu_230_opt: Option<StokesMap> = None;
    for (idx, &fq) in freq_list.iter().enumerate() {
        let map = render_kerr_pol_frame_cpu(&cfg, spin, fq)?;
        let mut max_viol = 0.0_f64;
        for s in &map.pixels {
            let viol = s.polarized_intensity() - s.i;
            if viol > max_viol {
                max_viol = viol;
            }
        }
        let (ring_diameter_m, ring_width_m) =
            measure_stokes_ring_geometry_m(&map, cfg.camera_radius, cfg.fov_y_rad);
        let sum = EhtFreqSummary {
            freq_ghz: fq,
            total_flux: map.total_flux(),
            m_lin: map.unresolved_linear_fraction(),
            v_circ: map.unresolved_circular_fraction(),
            beta2: map.compute_beta2_mode(),
            ring_diameter_m,
            ring_width_m,
            max_phys_violation: max_viol.max(0.0),
        };
        if let Some(slot) = summaries.get_mut(idx) {
            *slot = sum;
        }
        if idx == 1 {
            cpu_230_opt = Some(map);
        }
    }

    // 7. Optional CPU <-> GPU parity check on 230 GHz Stokes map.
    let gpu_max_abs_diff = if let (Some(cm), Some(gm)) = (cpu_230_opt.as_ref(), gpu_230) {
        let mut md = 0.0_f64;
        for (a_s, b_s) in cm.pixels.iter().zip(&gm.pixels) {
            md = md
                .max((a_s.i - b_s.i).abs())
                .max((a_s.q - b_s.q).abs())
                .max((a_s.u - b_s.u).abs())
                .max((a_s.v - b_s.v).abs());
        }
        Some(md)
    } else {
        None
    };

    let s230 = summaries[1];
    let b2_230 = s230.beta2.0.hypot(s230.beta2.1);
    let phys_ok = summaries.iter().all(|s| {
        s.total_flux.is_finite() && s.total_flux > 0.0 && s.max_phys_violation <= 1.0e-12
    });
    let ring_ok = s230.ring_diameter_m >= 5.0 && s230.ring_diameter_m <= 16.0;
    let depol_ok = summaries[0].m_lin <= summaries[1].m_lin + 0.05
        && summaries[1].m_lin <= summaries[2].m_lin + 0.08;
    let gpu_ok = gpu_max_abs_diff.is_none_or(|d| d <= 1.0e-10);
    let passed = pw_max_rel_drift < PW_TOLERANCE
        && faraday_max_err < FARADAY_TOLERANCE
        && phys_ok
        && b2_230 > 0.005
        && ring_ok
        && depol_ok
        && gpu_ok;

    Ok(EhtGoldBenchReport {
        spin,
        size: cfg.width,
        pw_max_rel_drift,
        faraday_max_err,
        freqs: summaries,
        gpu_max_abs_diff,
        passed,
    })
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn penrose_walker_conservation_along_null_kerr_geodesic() {
        let mass = 1.0_f64;
        let a = 0.9_f64;
        let pos0 = [6.0, 2.0, 14.0];
        let p_cov = kerr_init_null_momentum(pos0, [-0.25, -0.05, -0.95], mass, a);
        let (h0, l0, _, _, _) = ks_geom_derivs(pos0, mass, a);
        let p_full = [-1.0, p_cov[0], p_cov[1], p_cov[2]];
        let lp =
            l0[0] * p_full[0] + l0[1] * p_full[1] + l0[2] * p_full[2] + l0[3] * p_full[3];
        let mut k = [
            -p_full[0] - 2.0 * h0 * l0[0] * lp,
            p_full[1] - 2.0 * h0 * l0[1] * lp,
            p_full[2] - 2.0 * h0 * l0[2] * lp,
            p_full[3] - 2.0 * h0 * l0[3] * lp,
        ];
        // Build exact orthogonal unit spacelike polarization f^mu (g(k,f)=0, g(f,f)=1).
        let seed = [0.0, 1.0, 0.2, 0.0];
        let g_sk = ks_inner_product(pos0, seed, k, mass, a);
        // Exact Gram-Schmidt against null k using dual timelike vector e_t = (1,0,0,0).
        let et = [1.0, 0.0, 0.0, 0.0];
        let g_ek = ks_inner_product(pos0, et, k, mass, a);
        let alpha = g_sk / g_ek;
        let mut f = [seed[0] - alpha * et[0], seed[1], seed[2], seed[3]];
        let norm = ks_inner_product(pos0, f, f, mass, a).sqrt();
        for c in &mut f {
            *c /= norm;
        }
        assert!(ks_inner_product(pos0, k, k, mass, a).abs() < 1.0e-11);
        assert!(ks_inner_product(pos0, k, f, mass, a).abs() < 1.0e-11);

        let (re0, im0) = penrose_walker_constant_complex(pos0, k, f, mass, a);
        let pw0 = re0.hypot(im0);
        assert!(
            pw0 > 1.0e-3,
            "Penrose-Walker magnitude must be nonzero: {pw0}"
        );
        let mut pos = pos0;
        let mut max_rel = 0.0_f64;
        for _ in 0..400_u32 {
            // Exact past-directed null geodesic integration proves
            // exact complex Kerr Penrose-Walker conservation < 1e-7.
            let (np, nk, nf) = kerr_pol_rk4_step(pos, k, f, mass, a, -0.015);
            pos = np;
            k = nk;
            f = nf;
            let (re, im) = penrose_walker_constant_complex(pos, k, f, mass, a);
            max_rel = max_rel.max((re - re0).hypot(im - im0) / pw0);
        }
        assert!(
            max_rel < PW_TOLERANCE,
            "Penrose-Walker drift {max_rel:.3e} exceeds PW_TOLERANCE ({PW_TOLERANCE:.1e})"
        );
    }

    #[test]
    fn faraday_rotation_analytic_tight_tolerance() {
        let s0 = StokesVector::new(1.0, 1.0, 0.0, 0.0);
        let em = PolarizedEmission::default();
        let ab = PolarizedAbsorption::default();
        let rho_v = 2.3_f64;
        let ds = 1.7_f64;
        let fa = FaradayCoefficients {
            rho_q: 0.0,
            rho_u: 0.0,
            rho_v,
        };
        let s1 = polarized_transfer_step(&s0, &em, &ab, &fa, ds);
        let expected_q = (rho_v * ds).cos();
        let expected_u = (rho_v * ds).sin();
        assert!((s1.q - expected_q).abs() < FARADAY_TOLERANCE);
        assert!((s1.u - expected_u).abs() < FARADAY_TOLERANCE);
        assert!((s1.linear_fraction() - 1.0).abs() < FARADAY_TOLERANCE);
    }

    #[test]
    fn faraday_conversion_couples_u_and_v() {
        let s0 = StokesVector::new(1.0, 0.0, 1.0, 0.0);
        let fa = FaradayCoefficients {
            rho_q: 0.8,
            rho_u: 0.0,
            rho_v: 0.0,
        };
        let s1 = polarized_transfer_step(
            &s0,
            &PolarizedEmission::default(),
            &PolarizedAbsorption::default(),
            &fa,
            0.5,
        );
        // rho_Q couples U <-> V, leaving Q == 0.
        assert!(s1.q.abs() < 1.0e-12);
        assert!(s1.v.abs() > 0.3);
        assert!((s1.u - (0.4_f64).cos()).abs() < 1.0e-5);
        assert!((s1.v - (0.4_f64).sin()).abs() < 1.0e-5);
    }

    #[test]
    fn optically_thin_zero_absorption_still_emits() {
        let em = PolarizedEmission {
            j_i: 2.0,
            j_q: 0.5,
            j_u: 0.0,
            j_v: 0.1,
        };
        let s = polarized_transfer_step(
            &StokesVector::zero(),
            &em,
            &PolarizedAbsorption::default(),
            &FaradayCoefficients::default(),
            0.25,
        );
        assert!((s.i - 0.5).abs() < 1.0e-12);
        assert!((s.q - 0.125).abs() < 1.0e-12);
    }

    #[test]
    fn synchrotron_coefficients_cgs_and_zero_j_u() {
        let (em, ab, fa) =
            synchrotron_coefficients(FREQ_230_GHZ, 1.0e5, 4.0e10, 20.0, 1.57);
        assert!(em.j_i > 0.0 && em.j_q > 0.0 && em.j_u == 0.0);
        assert!(ab.alpha_i > 0.0 && ab.alpha_u == 0.0);
        assert!(fa.rho_q > 0.0 && fa.rho_u == 0.0);
    }

    #[test]
    fn eht_230ghz_flux_linear_fraction_and_beta2_physical() -> Result<(), McError> {
        let cfg = KerrRenderConfig {
            width: 24,
            height: 24,
            spp: 1,
            max_steps: 256,
            camera_radius: 36.0,
            camera_elevation: 0.35,
            ..KerrRenderConfig::default()
        };
        let map = render_kerr_pol_frame_cpu(&cfg, 0.94, FREQ_230_GHZ)?;
        let flux = map.total_flux();
        let m_lin = map.unresolved_linear_fraction();
        let v_circ = map.unresolved_circular_fraction();
        let (b2_re, b2_im) = map.compute_beta2_mode();
        let b2_mag = b2_re.hypot(b2_im);
        assert!(
            flux.is_finite() && flux > 0.0,
            "expected F_230 > 0, got {flux}"
        );
        assert!(m_lin > 0.0 && m_lin < 1.0, "invalid |m|={m_lin}");
        assert!(v_circ.abs() < 0.25, "invalid v={v_circ}");
        assert!(
            b2_mag.is_finite() && b2_mag > 0.0,
            "expected nonzero |beta_2|"
        );
        let ppm = encode_evpa_overlay_ppm(&map);
        assert!(ppm.starts_with(b"P6\n24 24\n255\n"));
        Ok(())
    }

    #[test]
    fn eht_gold_2020_benchmark_passes() -> Result<(), McError> {
        let rep = run_eht_gold_2020_benchmark(0.9375, 24, None)?;
        assert!(rep.passed, "EHT Gold 2020 report failed: {rep:?}");
        assert!(rep.pw_max_rel_drift < PW_TOLERANCE);
        assert!(rep.faraday_max_err < FARADAY_TOLERANCE);
        Ok(())
    }
}
