// SPDX-License-Identifier: MIT

//! # Rotating Kerr black hole engine (outgoing Kerr-Schild coordinates)
//!
//! Integrates exact 6D Hamiltonian null geodesics with 4th-order Runge-Kutta
//! in horizon-penetrating outgoing Kerr-Schild coordinates (`spin` axis `+y`,
//! equatorial accretion disk in `x-z`, approaching prograde plasma on the
//! left when viewed from `+z`). Pairs with `kernels/grrt_kerr.cu` for exact
//! `0`-ULP CPU <-> CUDA parity.
//!
//! Emission uses exact Liouville-invariant unclamped Planck spectral radiance
//! [`planck_blackbody_rgb`] evaluated at observed temperature `g * T_emit`
//! where `g` is the exact covariant redshift/Doppler factor.

use crate::medium::{disk_texture_at, planck_blackbody_rgb};
use crate::metric::{background_sky_rgb, sample_henyey_greenstein};
use crate::ppm::parallel_chunks_worksteal;
use crate::reduce::{REDUCTION_BLOCK_SIZE, canonical_reduce_f64, scheduled_reduce_f64};
use crate::render::{CameraBasis, FrameBuffer};
use atome_mc_kernel::compact::{Compact, Compactor};
use atome_mc_kernel::error::McError;
use atome_mc_kernel::estimator::{
    Estimator, EstimatorKind, TallyId, TallyKey, TallyStore,
};
use atome_mc_kernel::geometry::{Direction, Point};
use atome_mc_kernel::rng::{Allocate, CounterRng, SplitMix64, StreamAllocator};
use atome_mc_kernel::woodcock::{DeltaStep, DeltaTracker, TotalXs};
use std::f64::consts::FRAC_PI_2;

// - constants section                                                                - //

/// Peak value of the Novikov-Thorne dimensionless flux `(1 - x^{-1/2}) / x^3`.
const NOVIKOV_THORNE_PEAK: f64 = 0.056_652_765_4;

/// Safety margin applied to analytic majorants for IEEE-754 rounding headroom.
const MAJORANT_SAFETY: f64 = 1.000_001;

/// Strict positive floor on every local majorant so Woodcock steps stay finite.
const MAJORANT_FLOOR: f64 = 1.0e-4;

/// Minimum denominator guard for outgoing Kerr-Schild discriminant / radius.
const KS_EPS: f64 = 1.0e-12;

// - metric section                                                                   - //

/// Rotating Kerr spacetime parameterized by mass `M` and dimensionless spin
/// `a* = a / M in [0.0, 1.0)`.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use atome_astro_rt::kerr::KerrMetric;
///
/// let schw = KerrMetric::new(1.0, 0.0)?;
/// assert_eq!(schw.horizon_radius(), 2.0);
/// assert!((schw.isco_prograde() - 6.0).abs() < 1.0e-12);
///
/// let ext = KerrMetric::extremal();
/// assert!(ext.horizon_radius() < schw.horizon_radius());
/// assert!(ext.isco_prograde() < 2.0);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Copy)]
pub struct KerrMetric {
    /// Geometric mass `M` (`G = c = 1`, Schwarzschild radius `r_s = 2M`).
    pub mass: f64,
    /// Dimensionless spin parameter `a* in [0.0, 1.0)`.
    pub spin: f64,
}

impl KerrMetric {
    /// Constructs a validated Kerr metric with `mass > 0` and `0 <= spin < 1`.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Geometry`] on non-finite or out-of-range inputs.
    pub fn new(mass: f64, spin: f64) -> Result<Self, McError> {
        if !mass.is_finite() || mass <= 0.0 {
            return Err(McError::Geometry(
                "Kerr mass must be finite and positive".into(),
            ));
        }
        if !spin.is_finite() || !(0.0..1.0).contains(&spin) {
            return Err(McError::Geometry(
                "Kerr dimensionless spin must lie in [0.0, 1.0)".into(),
            ));
        }
        Ok(Self { mass, spin })
    }

    /// Extremal astrophysical Kerr preset (`M = 1.0, a* = 0.998`, Thorne limit).
    #[must_use]
    pub fn extremal() -> Self {
        Self {
            mass: 1.0,
            spin: 0.998,
        }
    }

    /// *Interstellar* Gargantua film-preset spin (`M = 1.0, a* = 0.6`).
    #[must_use]
    pub fn gargantua_movie() -> Self {
        Self {
            mass: 1.0,
            spin: 0.6,
        }
    }

    /// Spin length parameter `a = spin * mass`.
    #[inline]
    #[must_use]
    pub fn a(&self) -> f64 {
        self.spin * self.mass
    }

    /// Outer event-horizon radius `r_+ = M + sqrt(M^2 - a^2)`.
    #[inline]
    #[must_use]
    pub fn horizon_radius(&self) -> f64 {
        let a = self.a();
        self.mass + (self.mass * self.mass - a * a).max(0.0).sqrt()
    }

    /// Equatorial static-limit (ergosphere) radius `2M`.
    #[inline]
    #[must_use]
    pub fn ergosphere_equator(&self) -> f64 {
        2.0 * self.mass
    }

    /// Prograde equatorial ISCO radius in Boyer-Lindquist coordinates using
    /// the exact Bardeen-Press-Teukolsky (1972) expression.
    #[must_use]
    pub fn isco_prograde(&self) -> f64 {
        let s = self.spin.clamp(0.0, 0.999_999);
        let one_minus_s2 = (1.0 - s * s).max(0.0);
        let cbrt_1ms2 = one_minus_s2.cbrt();
        let z1 = 1.0 + cbrt_1ms2 * ((1.0 + s).cbrt() + (1.0 - s).cbrt());
        let z2 = (3.0 * s * s + z1 * z1).sqrt();
        let term = ((3.0 - z1) * (3.0 + z1 + 2.0 * z2)).max(0.0).sqrt();
        self.mass * (3.0 + z2 - term)
    }

    /// Evaluates the outgoing Kerr-Schild Boyer-Lindquist radius `r`.
    #[inline]
    #[must_use]
    pub fn kerr_schild_radius(&self, x: f64, y: f64, z: f64) -> f64 {
        kerr_fields(x, y, z, self.mass, self.a()).0
    }
}

/// Evaluates outgoing Kerr-Schild fields `(r, H, lx, ly, lz)` with spin along
/// `+y` (`l_mu = (-1, lx, ly, lz)`).
#[inline]
#[must_use]
#[allow(
    clippy::manual_midpoint,
    reason = "matches CUDA 0.5 * (r2_shift + disc) bit-for-bit for 0-ULP parity"
)]
pub(crate) fn kerr_fields(
    x: f64,
    y: f64,
    z: f64,
    mass: f64,
    a: f64,
) -> (f64, f64, f64, f64, f64) {
    let a2 = a * a;
    let r2_shift = x * x + y * y + z * z - a2;
    let disc_raw = (r2_shift * r2_shift + 4.0 * a2 * y * y).sqrt();
    let disc = if disc_raw > KS_EPS { disc_raw } else { KS_EPS };
    let r2_raw = 0.5 * (r2_shift + disc);
    let r2 = if r2_raw > KS_EPS { r2_raw } else { KS_EPS };
    let r = r2.sqrt();
    let inv_den_r = 1.0 / (r2 + a2);
    let lx = (r * x + a * z) * inv_den_r;
    let ly = y / r;
    let lz = (r * z - a * x) * inv_den_r;
    let h = mass * r2 * r / (r2 * r2 + a2 * y * y);
    (r, h, lx, ly, lz)
}

/// Initializes future-directed covariant null momentum `p_i` (with `p_t = -1`)
/// for a photon arriving at `pos` from past-directed camera ray `dir_past`.
#[inline]
#[must_use]
pub fn kerr_init_null_momentum(
    pos: [f64; 3],
    dir_past: [f64; 3],
    mass: f64,
    a: f64,
) -> [f64; 3] {
    let (_, h, lx, ly, lz) = kerr_fields(pos[0], pos[1], pos[2], mass, a);
    let kx = -dir_past[0];
    let ky = -dir_past[1];
    let kz = -dir_past[2];
    let lk = lx * kx + ly * ky + lz * kz;
    let ca = -1.0 + 2.0 * h;
    let cb = -4.0 * h * lk;
    let cc = (kx * kx + ky * ky + kz * kz) + 2.0 * h * lk * lk;
    let disc = (cb * cb - 4.0 * ca * cc).max(0.0).sqrt();
    let kt = if ca.abs() >= 1.0e-12 {
        (-cb - disc) / (2.0 * ca)
    } else if cb < -1.0e-12 {
        -cc / cb
    } else {
        f64::NAN
    };
    let l_dot_k = -kt + lk;
    let pt = -kt - 2.0 * h * l_dot_k;
    let px = kx + 2.0 * h * l_dot_k * lx;
    let py = ky + 2.0 * h * l_dot_k * ly;
    let pz = kz + 2.0 * h * l_dot_k * lz;
    let neg_pt = -pt;
    if !neg_pt.is_finite() || neg_pt.abs() < 1.0e-12 {
        return [f64::NAN; 3];
    }
    let inv_e = 1.0 / neg_pt;
    [px * inv_e, py * inv_e, pz * inv_e]
}

/// Evaluates the exact null Hamiltonian `H = 0.5 * g^{mu nu} p_mu p_nu` with
/// `p_t = -1` (identically `0` along exact null geodesics).
#[inline]
#[must_use]
pub fn kerr_hamiltonian(pos: [f64; 3], p: [f64; 3], mass: f64, a: f64) -> f64 {
    let (_, h, lx, ly, lz) = kerr_fields(pos[0], pos[1], pos[2], mass, a);
    let lp = -1.0 + lx * p[0] + ly * p[1] + lz * p[2];
    0.5 * (-1.0 + p[0] * p[0] + p[1] * p[1] + p[2] * p[2] - 2.0 * h * lp * lp)
}

/// Exact past-directed Hamiltonian derivatives `(dx/ds, dp/ds)` in outgoing
/// Kerr-Schild coordinates with spin along `+y` (matches `grrt_kerr.cu`).
#[inline]
#[must_use]
#[allow(
    clippy::manual_midpoint,
    reason = "matches CUDA 0.5 * (r2_shift + disc) bit-for-bit for 0-ULP parity"
)]
pub fn kerr_derivs(
    pos: [f64; 3],
    p: [f64; 3],
    mass: f64,
    a: f64,
) -> ([f64; 3], [f64; 3]) {
    let (x, y, z) = (pos[0], pos[1], pos[2]);
    let (px, py, pz) = (p[0], p[1], p[2]);
    let a2 = a * a;
    let r2_shift = x * x + y * y + z * z - a2;
    let disc_raw = (r2_shift * r2_shift + 4.0 * a2 * y * y).sqrt();
    let disc = if disc_raw > KS_EPS { disc_raw } else { KS_EPS };
    let r2_raw = 0.5 * (r2_shift + disc);
    let r2 = if r2_raw > KS_EPS { r2_raw } else { KS_EPS };
    let r = r2.sqrt();
    let den_r = r2 + a2;
    let inv_den_r = 1.0 / den_r;
    let lx = (r * x + a * z) * inv_den_r;
    let ly = y / r;
    let lz = (r * z - a * x) * inv_den_r;
    let denom_h = r2 * r2 + a2 * y * y;
    let inv_dh = 1.0 / denom_h;
    let h = mass * r2 * r * inv_dh;

    let inv_disc = 1.0 / disc;
    let dr_dx = r * x * inv_disc;
    let dr_dy = den_r * y / (r * disc);
    let dr_dz = r * z * inv_disc;

    let dh_dr = mass * r2 * (3.0 * a2 * y * y - r2 * r2) * inv_dh * inv_dh;
    let dh_dx = dh_dr * dr_dx;
    let dh_dy = dh_dr * dr_dy - 2.0 * mass * r2 * r * a2 * y * inv_dh * inv_dh;
    let dh_dz = dh_dr * dr_dz;

    let dlx_dr = (x - 2.0 * r * lx) * inv_den_r;
    let dly_dr = -ly / r;
    let dlz_dr = (z - 2.0 * r * lz) * inv_den_r;

    let p_dl_dr = px * dlx_dr + py * dly_dr + pz * dlz_dr;
    let p_dl_dx = p_dl_dr * dr_dx + (px * r - pz * a) * inv_den_r;
    let p_dl_dy = p_dl_dr * dr_dy + py / r;
    let p_dl_dz = p_dl_dr * dr_dz + (px * a + pz * r) * inv_den_r;

    let lp = -1.0 + lx * px + ly * py + lz * pz;
    let vx = px - 2.0 * h * lp * lx;
    let vy = py - 2.0 * h * lp * ly;
    let vz = pz - 2.0 * h * lp * lz;
    let fpx = lp * lp * dh_dx + 2.0 * h * lp * p_dl_dx;
    let fpy = lp * lp * dh_dy + 2.0 * h * lp * p_dl_dy;
    let fpz = lp * lp * dh_dz + 2.0 * h * lp * p_dl_dz;
    ([-vx, -vy, -vz], [-fpx, -fpy, -fpz])
}

/// Advances one exact 4th-order Runge-Kutta step along a Kerr null geodesic
/// using in-place stage accumulation (exact left-to-right IEEE-754 order).
#[inline]
#[must_use]
pub fn kerr_rk4_step(
    pos: [f64; 3],
    p: [f64; 3],
    mass: f64,
    a: f64,
    ds: f64,
) -> ([f64; 3], [f64; 3]) {
    let h = 0.5 * ds;
    let (v, f) = kerr_derivs(pos, p, mass, a);
    let mut acc_v = v;
    let mut acc_f = f;

    let p2 = [pos[0] + h * v[0], pos[1] + h * v[1], pos[2] + h * v[2]];
    let m2 = [p[0] + h * f[0], p[1] + h * f[1], p[2] + h * f[2]];
    let (v, f) = kerr_derivs(p2, m2, mass, a);
    acc_v = [
        acc_v[0] + 2.0 * v[0],
        acc_v[1] + 2.0 * v[1],
        acc_v[2] + 2.0 * v[2],
    ];
    acc_f = [
        acc_f[0] + 2.0 * f[0],
        acc_f[1] + 2.0 * f[1],
        acc_f[2] + 2.0 * f[2],
    ];

    let p3 = [pos[0] + h * v[0], pos[1] + h * v[1], pos[2] + h * v[2]];
    let m3 = [p[0] + h * f[0], p[1] + h * f[1], p[2] + h * f[2]];
    let (v, f) = kerr_derivs(p3, m3, mass, a);
    acc_v = [
        acc_v[0] + 2.0 * v[0],
        acc_v[1] + 2.0 * v[1],
        acc_v[2] + 2.0 * v[2],
    ];
    acc_f = [
        acc_f[0] + 2.0 * f[0],
        acc_f[1] + 2.0 * f[1],
        acc_f[2] + 2.0 * f[2],
    ];

    let p4 = [pos[0] + ds * v[0], pos[1] + ds * v[1], pos[2] + ds * v[2]];
    let m4 = [p[0] + ds * f[0], p[1] + ds * f[1], p[2] + ds * f[2]];
    let (v, f) = kerr_derivs(p4, m4, mass, a);
    let s6 = ds / 6.0;
    (
        [
            pos[0] + s6 * (acc_v[0] + v[0]),
            pos[1] + s6 * (acc_v[1] + v[1]),
            pos[2] + s6 * (acc_v[2] + v[2]),
        ],
        [
            p[0] + s6 * (acc_f[0] + f[0]),
            p[1] + s6 * (acc_f[1] + f[1]),
            p[2] + s6 * (acc_f[2] + f[2]),
        ],
    )
}

/// Six-component `SoA` `[f64; 4]` tuple `(x, y, z, px, py, pz)` for 4-ray Kerr stepping.
type SoaVec6 = ([f64; 4], [f64; 4], [f64; 4], [f64; 4], [f64; 4], [f64; 4]);

/// Pure `SoA` `[f64; 4]` evaluation of `kerr_derivs` across 4 independent rays.
/// Preserves exact IEEE-754 operation order (`0`-ULP identical to scalar
/// [`kerr_derivs`]) while staying strictly in registers with zero `AoS` stack
/// straddling.
#[inline(always)]
#[allow(
    clippy::inline_always,
    clippy::manual_midpoint,
    clippy::indexing_slicing,
    clippy::too_many_arguments,
    reason = "inlined SoA [f64; 4] kernel eliminates AoS stack STLF stalls"
)]
fn kerr_derivs_batch4_soa(
    x: [f64; 4],
    y: [f64; 4],
    z: [f64; 4],
    px: [f64; 4],
    py: [f64; 4],
    pz: [f64; 4],
    mass: f64,
    a: f64,
) -> SoaVec6 {
    let a2 = a * a;
    let mut disc = [0.0_f64; 4];
    let mut r2 = [0.0_f64; 4];
    let mut r = [0.0_f64; 4];
    for l in 0..4_usize {
        let rs = x[l] * x[l] + y[l] * y[l] + z[l] * z[l] - a2;
        let dr = (rs * rs + 4.0 * a2 * y[l] * y[l]).sqrt();
        disc[l] = if dr > KS_EPS { dr } else { KS_EPS };
        let r2r = 0.5 * (rs + disc[l]);
        r2[l] = if r2r > KS_EPS { r2r } else { KS_EPS };
        r[l] = r2[l].sqrt();
    }

    let mut vx_o = [0.0_f64; 4];
    let mut vy_o = [0.0_f64; 4];
    let mut vz_o = [0.0_f64; 4];
    let mut fx_o = [0.0_f64; 4];
    let mut fy_o = [0.0_f64; 4];
    let mut fz_o = [0.0_f64; 4];
    for l in 0..4_usize {
        let den_r = r2[l] + a2;
        let inv_den_r = 1.0 / den_r;
        let lx = (r[l] * x[l] + a * z[l]) * inv_den_r;
        let ly = y[l] / r[l];
        let lz = (r[l] * z[l] - a * x[l]) * inv_den_r;
        let denom_h = r2[l] * r2[l] + a2 * y[l] * y[l];
        let inv_dh = 1.0 / denom_h;
        let h = mass * r2[l] * r[l] * inv_dh;

        let inv_disc = 1.0 / disc[l];
        let dr_dx = r[l] * x[l] * inv_disc;
        let dr_dy = den_r * y[l] / (r[l] * disc[l]);
        let dr_dz = r[l] * z[l] * inv_disc;

        let dh_dr =
            mass * r2[l] * (3.0 * a2 * y[l] * y[l] - r2[l] * r2[l]) * inv_dh * inv_dh;
        let dh_dx = dh_dr * dr_dx;
        let dh_dy =
            dh_dr * dr_dy - 2.0 * mass * r2[l] * r[l] * a2 * y[l] * inv_dh * inv_dh;
        let dh_dz = dh_dr * dr_dz;

        let dlx_dr = (x[l] - 2.0 * r[l] * lx) * inv_den_r;
        let dly_dr = -ly / r[l];
        let dlz_dr = (z[l] - 2.0 * r[l] * lz) * inv_den_r;

        let p_dl_dr = px[l] * dlx_dr + py[l] * dly_dr + pz[l] * dlz_dr;
        let p_dl_dx = p_dl_dr * dr_dx + (px[l] * r[l] - pz[l] * a) * inv_den_r;
        let p_dl_dy = p_dl_dr * dr_dy + py[l] / r[l];
        let p_dl_dz = p_dl_dr * dr_dz + (px[l] * a + pz[l] * r[l]) * inv_den_r;

        let lp = -1.0 + lx * px[l] + ly * py[l] + lz * pz[l];
        vx_o[l] = -(px[l] - 2.0 * h * lp * lx);
        vy_o[l] = -(py[l] - 2.0 * h * lp * ly);
        vz_o[l] = -(pz[l] - 2.0 * h * lp * lz);
        fx_o[l] = -(lp * lp * dh_dx + 2.0 * h * lp * p_dl_dx);
        fy_o[l] = -(lp * lp * dh_dy + 2.0 * h * lp * p_dl_dy);
        fz_o[l] = -(lp * lp * dh_dz + 2.0 * h * lp * p_dl_dz);
    }
    (vx_o, vy_o, vz_o, fx_o, fy_o, fz_o)
}

/// Pure `SoA` `[f64; 4]` RK4 step across 4 independent Kerr null geodesics
/// (`0`-ULP bitwise identical to 4 scalar [`kerr_rk4_step`] calls).
#[inline(always)]
#[allow(
    clippy::inline_always,
    clippy::indexing_slicing,
    clippy::too_many_arguments,
    reason = "inlined SoA [f64; 4] RK4 keeps all stages in NEON registers"
)]
fn kerr_rk4_step_batch4_soa(
    x: [f64; 4],
    y: [f64; 4],
    z: [f64; 4],
    px: [f64; 4],
    py: [f64; 4],
    pz: [f64; 4],
    mass: f64,
    a: f64,
    ds: [f64; 4],
) -> SoaVec6 {
    let h = [0.5 * ds[0], 0.5 * ds[1], 0.5 * ds[2], 0.5 * ds[3]];
    let (mut avx, mut avy, mut avz, mut afx, mut afy, mut afz) =
        kerr_derivs_batch4_soa(x, y, z, px, py, pz, mass, a);

    let mut tx = [0.0_f64; 4];
    let mut ty = [0.0_f64; 4];
    let mut tz = [0.0_f64; 4];
    let mut tpx = [0.0_f64; 4];
    let mut tpy = [0.0_f64; 4];
    let mut tpz = [0.0_f64; 4];
    for l in 0..4_usize {
        tx[l] = x[l] + h[l] * avx[l];
        ty[l] = y[l] + h[l] * avy[l];
        tz[l] = z[l] + h[l] * avz[l];
        tpx[l] = px[l] + h[l] * afx[l];
        tpy[l] = py[l] + h[l] * afy[l];
        tpz[l] = pz[l] + h[l] * afz[l];
    }
    let (vx, vy, vz, fx, fy, fz) =
        kerr_derivs_batch4_soa(tx, ty, tz, tpx, tpy, tpz, mass, a);
    for l in 0..4_usize {
        avx[l] += 2.0 * vx[l];
        avy[l] += 2.0 * vy[l];
        avz[l] += 2.0 * vz[l];
        afx[l] += 2.0 * fx[l];
        afy[l] += 2.0 * fy[l];
        afz[l] += 2.0 * fz[l];
        tx[l] = x[l] + h[l] * vx[l];
        ty[l] = y[l] + h[l] * vy[l];
        tz[l] = z[l] + h[l] * vz[l];
        tpx[l] = px[l] + h[l] * fx[l];
        tpy[l] = py[l] + h[l] * fy[l];
        tpz[l] = pz[l] + h[l] * fz[l];
    }
    let (vx, vy, vz, fx, fy, fz) =
        kerr_derivs_batch4_soa(tx, ty, tz, tpx, tpy, tpz, mass, a);
    for l in 0..4_usize {
        avx[l] += 2.0 * vx[l];
        avy[l] += 2.0 * vy[l];
        avz[l] += 2.0 * vz[l];
        afx[l] += 2.0 * fx[l];
        afy[l] += 2.0 * fy[l];
        afz[l] += 2.0 * fz[l];
        tx[l] = x[l] + ds[l] * vx[l];
        ty[l] = y[l] + ds[l] * vy[l];
        tz[l] = z[l] + ds[l] * vz[l];
        tpx[l] = px[l] + ds[l] * fx[l];
        tpy[l] = py[l] + ds[l] * fy[l];
        tpz[l] = pz[l] + ds[l] * fz[l];
    }
    let (vx, vy, vz, fx, fy, fz) =
        kerr_derivs_batch4_soa(tx, ty, tz, tpx, tpy, tpz, mass, a);
    let mut ox = [0.0_f64; 4];
    let mut oy = [0.0_f64; 4];
    let mut oz = [0.0_f64; 4];
    let mut opx = [0.0_f64; 4];
    let mut opy = [0.0_f64; 4];
    let mut opz = [0.0_f64; 4];
    for l in 0..4_usize {
        let s6 = ds[l] / 6.0;
        ox[l] = x[l] + s6 * (avx[l] + vx[l]);
        oy[l] = y[l] + s6 * (avy[l] + vy[l]);
        oz[l] = z[l] + s6 * (avz[l] + vz[l]);
        opx[l] = px[l] + s6 * (afx[l] + fx[l]);
        opy[l] = py[l] + s6 * (afy[l] + fy[l]);
        opz[l] = pz[l] + s6 * (afz[l] + fz[l]);
    }
    (ox, oy, oz, opx, opy, opz)
}

/// Advances 4 independent Kerr null geodesics by one exact RK4 step (`0`-ULP
/// bitwise identical to 4 calls to [`kerr_rk4_step`]).
#[inline]
#[must_use]
#[allow(
    clippy::indexing_slicing,
    reason = "fixed 4-lane [_; 4] and [_; 3] arrays indexed strictly by 0..4"
)]
pub fn kerr_rk4_step_batch4(
    pos: [[f64; 3]; 4],
    p: [[f64; 3]; 4],
    mass: f64,
    a: f64,
    ds: [f64; 4],
) -> ([[f64; 3]; 4], [[f64; 3]; 4]) {
    let x = [pos[0][0], pos[1][0], pos[2][0], pos[3][0]];
    let y = [pos[0][1], pos[1][1], pos[2][1], pos[3][1]];
    let z = [pos[0][2], pos[1][2], pos[2][2], pos[3][2]];
    let px = [p[0][0], p[1][0], p[2][0], p[3][0]];
    let py = [p[0][1], p[1][1], p[2][1], p[3][1]];
    let pz = [p[0][2], p[1][2], p[2][2], p[3][2]];
    let (ox, oy, oz, opx, opy, opz) =
        kerr_rk4_step_batch4_soa(x, y, z, px, py, pz, mass, a, ds);
    (
        [
            [ox[0], oy[0], oz[0]],
            [ox[1], oy[1], oz[1]],
            [ox[2], oy[2], oz[2]],
            [ox[3], oy[3], oz[3]],
        ],
        [
            [opx[0], opy[0], opz[0]],
            [opx[1], opy[1], opz[1]],
            [opx[2], opy[2], opz[2]],
            [opx[3], opy[3], opz[3]],
        ],
    )
}

/// Computes the Kerr-Schild coordinate time derivative `dt_ks/ds` along a
/// null geodesic.
///
/// From the Hamiltonian formulation in outgoing Kerr-Schild coordinates:
/// `dt_ks/ds = -(p_t + 2*H*(l·p))` with `p_t = -1` for null geodesics
/// normalized at infinity. Here `lp = l·p = -1 + lx*px + ly*py + lz*pz`
/// already includes the `p_t = -1` contribution, so:
/// `dt_ks/ds = 1 - 2*H*lp`.
#[inline]
#[must_use]
#[allow(
    clippy::manual_midpoint,
    reason = "matches kerr_derivs bit-for-bit for 0-ULP parity"
)]
pub fn kerr_dt_ks(pos: [f64; 3], p: [f64; 3], mass: f64, a: f64) -> f64 {
    let (x, y, z) = (pos[0], pos[1], pos[2]);
    let (px, py, pz) = (p[0], p[1], p[2]);
    let a2 = a * a;
    let r2_shift = x * x + y * y + z * z - a2;
    let disc_raw = (r2_shift * r2_shift + 4.0 * a2 * y * y).sqrt();
    let disc = if disc_raw > KS_EPS { disc_raw } else { KS_EPS };
    let r2_raw = 0.5 * (r2_shift + disc);
    let r2 = if r2_raw > KS_EPS { r2_raw } else { KS_EPS };
    let r = r2.sqrt();
    let den_r = r2 + a2;
    let inv_den_r = 1.0 / den_r;
    let lx = (r * x + a * z) * inv_den_r;
    let ly = y / r;
    let lz = (r * z - a * x) * inv_den_r;
    let denom_h = r2 * r2 + a2 * y * y;
    let inv_dh = 1.0 / denom_h;
    let h = mass * r2 * r * inv_dh;
    let lp = -1.0 + lx * px + ly * py + lz * pz;
    1.0 - 2.0 * h * lp
}

/// Advances one exact 4th-order Runge-Kutta step along a Kerr null geodesic,
/// simultaneously integrating retarded Kerr-Schild coordinate time `dt_ks > 0`
/// in a single 4-stage pass (no redundant derivative evaluations).
#[inline]
#[must_use]
pub fn kerr_rk4_step_with_time(
    pos: [f64; 3],
    p: [f64; 3],
    mass: f64,
    a: f64,
    ds: f64,
) -> ([f64; 3], [f64; 3], f64) {
    let h = 0.5 * ds;
    let (v, f) = kerr_derivs(pos, p, mass, a);
    let mut acc_v = v;
    let mut acc_f = f;
    let mut acc_t = kerr_dt_ks(pos, p, mass, a);

    let p2 = [pos[0] + h * v[0], pos[1] + h * v[1], pos[2] + h * v[2]];
    let m2 = [p[0] + h * f[0], p[1] + h * f[1], p[2] + h * f[2]];
    let (v, f) = kerr_derivs(p2, m2, mass, a);
    acc_v = [
        acc_v[0] + 2.0 * v[0],
        acc_v[1] + 2.0 * v[1],
        acc_v[2] + 2.0 * v[2],
    ];
    acc_f = [
        acc_f[0] + 2.0 * f[0],
        acc_f[1] + 2.0 * f[1],
        acc_f[2] + 2.0 * f[2],
    ];
    acc_t += 2.0 * kerr_dt_ks(p2, m2, mass, a);

    let p3 = [pos[0] + h * v[0], pos[1] + h * v[1], pos[2] + h * v[2]];
    let m3 = [p[0] + h * f[0], p[1] + h * f[1], p[2] + h * f[2]];
    let (v, f) = kerr_derivs(p3, m3, mass, a);
    acc_v = [
        acc_v[0] + 2.0 * v[0],
        acc_v[1] + 2.0 * v[1],
        acc_v[2] + 2.0 * v[2],
    ];
    acc_f = [
        acc_f[0] + 2.0 * f[0],
        acc_f[1] + 2.0 * f[1],
        acc_f[2] + 2.0 * f[2],
    ];
    acc_t += 2.0 * kerr_dt_ks(p3, m3, mass, a);

    let p4 = [pos[0] + ds * v[0], pos[1] + ds * v[1], pos[2] + ds * v[2]];
    let m4 = [p[0] + ds * f[0], p[1] + ds * f[1], p[2] + ds * f[2]];
    let (v, f) = kerr_derivs(p4, m4, mass, a);
    let kt4 = kerr_dt_ks(p4, m4, mass, a);
    let s6 = ds / 6.0;
    (
        [
            pos[0] + s6 * (acc_v[0] + v[0]),
            pos[1] + s6 * (acc_v[1] + v[1]),
            pos[2] + s6 * (acc_v[2] + v[2]),
        ],
        [
            p[0] + s6 * (acc_f[0] + f[0]),
            p[1] + s6 * (acc_f[1] + f[1]),
            p[2] + s6 * (acc_f[2] + f[2]),
        ],
        s6 * (acc_t + kt4),
    )
}

/// Computes the exact prograde Keplerian orbital angular frequency at radius `r`
/// around a Kerr black hole of mass `M` and spin parameter `a`:
/// `Omega_K = sqrt(M) / (r^(3/2) + a * sqrt(M))`.
#[inline]
#[must_use]
pub fn kerr_keplerian_omega(r: f64, mass: f64, a: f64) -> f64 {
    let sqrt_m = mass.sqrt();
    let r32 = r * r.sqrt();
    sqrt_m / (r32 + a * sqrt_m)
}

/// Evaluates the prograde orbiting ISCO flare hotspot emission at position `pos`,
/// covariant photon momentum `p`, and retarded coordinate time `t_emit`.
///
/// Uses prograde phase `phi = flare_phase - Omega_K * t_emit` matching
/// [`kerr_redshift_factor`] and includes relativistic Doppler/gravitational
/// beaming `g = kerr_redshift_factor(...)`.
#[inline]
#[must_use]
#[allow(
    clippy::too_many_arguments,
    clippy::imprecise_flops,
    reason = "flare params are independent and sqrt matches CUDA 0-ULP"
)]
pub fn kerr_flare_emission(
    pos: [f64; 3],
    p: [f64; 3],
    t_emit: f64,
    mass: f64,
    a: f64,
    r_cam: f64,
    flare_radius: f64,
    flare_phase: f64,
    flare_width: f64,
    flare_temp_k: f64,
) -> ([f64; 3], f64) {
    let rho = (pos[0] * pos[0] + pos[2] * pos[2]).sqrt();
    if pos[1].abs() > 15.0 * flare_width
        || (rho - flare_radius).abs() > 30.0 * flare_width
    {
        return ([0.0; 3], 0.0);
    }
    let omega = kerr_keplerian_omega(flare_radius, mass, a);
    // Prograde sign matches disk velocity (vx = +omega*z, vz = -omega*x).
    let phi_flare = flare_phase - omega * t_emit;
    let cos_phi = phi_flare.cos();
    let sin_phi = phi_flare.sin();

    let fx = flare_radius * cos_phi;
    let fz = flare_radius * sin_phi;

    let dx = pos[0] - fx;
    let dy = pos[1];
    let dz = pos[2] - fz;
    let dr = dx * cos_phi + dz * sin_phi;
    let dt = -dx * sin_phi + dz * cos_phi;
    let qr = dr / flare_width;
    let qy = dy / (0.85 * flare_width);
    let qt = dt / (1.8 * flare_width);
    let q2 = qr * qr + qy * qy + qt * qt;
    if q2 > 140.0 {
        return ([0.0; 3], 0.0);
    }
    let g_core = (-0.5 * q2).exp();
    let g_halo = (-0.5 * q2 / 4.84).exp();
    let profile = g_core + 0.22 * g_halo;

    let g_raw = kerr_redshift_factor(pos, p, mass, a, r_cam);
    let g = if g_raw.is_finite() && g_raw > 0.0 {
        g_raw.clamp(0.15, 2.5)
    } else {
        1.0
    };
    let bb = planck_blackbody_rgb(flare_temp_k * g);
    let j_em = 1.65 * profile * g;
    ([j_em * bb[0], j_em * bb[1], j_em * bb[2]], profile)
}

/// Computes the gravitational light-echo delay between direct (`n=0`) and
/// first photon-ring (`n=1`) images on Schwarzschild.
///
/// Returns `Delta_t_echo ~ pi * b_c` where `b_c = 3*sqrt(3)*M` is the
/// critical impact parameter.
#[inline]
#[must_use]
pub fn schwarzschild_echo_delay(mass: f64) -> f64 {
    let b_c = 3.0 * 3.0_f64.sqrt() * mass;
    std::f64::consts::PI * b_c
}

/// Adaptive geodesic step length tightening smoothly toward the outer horizon.
#[inline]
#[must_use]
pub fn kerr_adaptive_substep(r_ks: f64, r_plus: f64, mass: f64) -> f64 {
    let raw = 0.035 * (r_ks - r_plus);
    let lo = 0.008 * mass;
    let hi = 0.75 * mass;
    if raw < lo {
        lo
    } else if raw > hi {
        hi
    } else {
        raw
    }
}

/// Exact covariant redshift/Doppler factor `g = E_obs / E_emit` for a prograde
/// Keplerian equatorial emitter in outgoing Kerr-Schild coordinates.
///
/// With spin along `+y`, `v_x = +Omega_K * z`, `v_z = -Omega_K * x`, so the
/// left side of the screen (`x < 0` viewed from `+z`) approaches the observer.
#[inline]
#[must_use]
pub fn kerr_redshift_factor(
    pos: [f64; 3],
    p: [f64; 3],
    mass: f64,
    a: f64,
    r_cam: f64,
) -> f64 {
    let (r, h, lx, ly, lz) = kerr_fields(pos[0], pos[1], pos[2], mass, a);
    let sqrt_m = mass.sqrt();
    let omega = sqrt_m / (r * r.sqrt() + a * sqrt_m);
    let vx = omega * pos[2];
    let vz = -omega * pos[0];
    let l_dot_v = -1.0 + lx * vx + lz * vz;
    let g_uu = -1.0 + vx * vx + vz * vz + 2.0 * h * l_dot_v * l_dot_v;
    let u_t = if g_uu < -1.0e-6 {
        1.0 / (-g_uu).sqrt()
    } else {
        // Inside the plunging/sub-ISCO region fall back to a static-like cap.
        let _ = ly;
        return 0.05;
    };
    let e_emit = u_t * (1.0 - vx * p[0] - vz * p[2]);
    let obs_rad = if r_cam > 2.05 * mass {
        r_cam
    } else {
        2.05 * mass
    };
    let e_obs = 1.0 / (1.0 - 2.0 * mass / obs_rad).sqrt();
    if e_emit > 1.0e-4 {
        let g = e_obs / e_emit;
        if g < 0.01 { 0.01 } else { g }
    } else {
        0.01
    }
}

// - disk-corona medium section                                                       - //

/// 3D heterogeneous relativistic accretion disk and hot corona around a
/// rotating Kerr black hole with exact triangle-inequality majorant bounds.
#[derive(Debug, Clone)]
pub struct KerrDiskCorona {
    /// Geometric mass `M` (`G = c = 1`).
    pub mass: f64,
    /// Dimensionless spin `a* in [0.0, 1.0)`.
    pub spin: f64,
    /// Outer spherical escape boundary radius.
    pub r_outer: f64,
    /// Inner disk Euclidean cylindrical radius `rho_in = sqrt(r_isco^2 + a^2)`.
    pub rho_in: f64,
    /// Outer disk Euclidean cylindrical radius `rho_out = sqrt(r_out^2 + a^2)`.
    pub rho_out: f64,
    /// Peak disk extinction coefficient.
    pub disk_sigma0: f64,
    /// Peak coronal extinction coefficient.
    pub corona_sigma0: f64,
    /// Single-scattering albedo in `[0, 1)`.
    pub albedo: f64,
    /// Henyey-Greenstein scattering asymmetry parameter `g`.
    pub hg_asymmetry: f64,
    /// Peak rest-frame Novikov-Thorne disk temperature (Kelvin).
    pub t_peak_k: f64,
    /// Coordinate time `t` (in units of `M`) driving prograde Keplerian
    /// plasma advection (`0.0` matches the static hero/IMAX reference).
    pub disk_time: f64,
}

impl Default for KerrDiskCorona {
    fn default() -> Self {
        Self::from_metric(&KerrMetric::extremal())
    }
}

impl KerrDiskCorona {
    /// Builds a physically scaled Kerr accretion disk anchored at the prograde
    /// ISCO of `metric`.
    #[must_use]
    #[allow(
        clippy::imprecise_flops,
        reason = "matches C++20 std::sqrt(r^2 + a^2) bit-for-bit for 0-ULP parity"
    )]
    pub fn from_metric(metric: &KerrMetric) -> Self {
        let m = metric.mass;
        let a = metric.a();
        let r_isco = metric.isco_prograde();
        let r_out_bl = 24.0 * m;
        let rho_in = (r_isco * r_isco + a * a).sqrt();
        let rho_out = (r_out_bl * r_out_bl + a * a).sqrt();
        let t_peak_k = 6_500.0 + 4_000.0 * metric.spin;
        Self {
            mass: m,
            spin: metric.spin,
            r_outer: 60.0 * m,
            rho_in,
            rho_out,
            disk_sigma0: 14.0,
            corona_sigma0: 0.0014,
            albedo: 0.08,
            hg_asymmetry: 0.48,
            t_peak_k,
            disk_time: 0.0,
        }
    }

    /// Prograde Keplerian pullback phase `Omega_K(rho) * disk_time` (radians)
    /// matching the covariant emitter velocity `v_x = +Omega*z, v_z = -Omega*x`.
    #[inline]
    #[must_use]
    pub fn disk_phase_shift(&self, rho: f64) -> f64 {
        if self.disk_time == 0.0 {
            return 0.0;
        }
        let sqrt_m = self.mass.sqrt();
        let omega = sqrt_m / (rho * rho.sqrt() + self.a() * sqrt_m);
        omega * self.disk_time
    }

    /// Spin length `a = spin * mass`.
    #[inline]
    #[must_use]
    pub fn a(&self) -> f64 {
        self.spin * self.mass
    }

    /// Outer event-horizon radius `r_+ = M + sqrt(M^2 - a^2)`.
    #[inline]
    #[must_use]
    pub fn horizon_radius(&self) -> f64 {
        let a = self.a();
        self.mass + (self.mass * self.mass - a * a).max(0.0).sqrt()
    }

    /// Evaluates `(sigma_disk, sigma_corona, emit_tex, fbm)` at `pos` for
    /// explicit coordinate time `t_emit` (zero-copy cached tuple avoiding
    /// redundant `disk_texture_at` calls during Woodcock emission).
    #[inline]
    #[must_use]
    pub fn extinction_components_at_time(
        &self,
        pos: [f64; 3],
        t_emit: f64,
    ) -> (f64, f64, f64, f64) {
        let r_s = 2.0 * self.mass;
        let rho2 = pos[0] * pos[0] + pos[2] * pos[2];
        let rho = rho2.sqrt();
        let r_eucl = (rho2 + pos[1] * pos[1]).sqrt();

        let (sigma_disk, emit_tex, fbm) =
            if rho > self.rho_in && rho < self.rho_out && rho2 > 0.0 {
                let h = 0.010 * rho + 0.009 * r_s;
                let v_ratio = pos[1] / h;
                let v_prof = (-0.5 * v_ratio * v_ratio).exp();
                let t_in = ((rho - self.rho_in) / (0.65 * r_s)).clamp(0.0, 1.0);
                let s_in = t_in * t_in * (3.0 - 2.0 * t_in);
                let t_out = ((self.rho_out - rho) / (2.0 * r_s)).clamp(0.0, 1.0);
                let s_out = t_out * t_out * (3.0 - 2.0 * t_out);
                let inv_rho = self.rho_in / rho;
                let inv_rho_s = inv_rho.sqrt();
                let r_decay = inv_rho_s * inv_rho_s.sqrt();
                let phase = if t_emit == 0.0 {
                    0.0
                } else {
                    let sqrt_m = self.mass.sqrt();
                    let omega = sqrt_m / (rho * rho.sqrt() + self.a() * sqrt_m);
                    omega * t_emit
                };
                let (d_tex, e_tex, f_tex) =
                    disk_texture_at(pos[0], pos[2], rho, r_s, phase);
                (
                    self.disk_sigma0 * s_in * s_out * r_decay * v_prof * d_tex,
                    e_tex,
                    f_tex,
                )
            } else {
                (0.0, 0.0, 0.0)
            };

        let sigma_corona = if r_eucl > 1.05 * self.mass && r_eucl < 6.0 * self.mass {
            let rc = r_eucl / (2.5 * self.mass);
            let rc2 = rc * rc;
            self.corona_sigma0 / (1.0 + rc2 * rc2)
        } else {
            0.0
        };
        (sigma_disk, sigma_corona, emit_tex, fbm)
    }

    /// Evaluates `(sigma_disk, sigma_corona)` at Euclidean coordinate `pos`.
    #[inline]
    #[must_use]
    pub fn extinction_components(&self, pos: [f64; 3]) -> (f64, f64) {
        let (sd, sc, _, _) = self.extinction_components_at_time(pos, self.disk_time);
        (sd, sc)
    }

    /// Evaluates local RGB emission reusing cached `(sd, sc, emit_tex, fbm)`
    /// (eliminates 2 redundant `disk_texture_at` noise calls per collision).
    #[inline]
    #[must_use]
    #[allow(
        clippy::too_many_arguments,
        clippy::imprecise_flops,
        reason = "mirrors CUDA kernel cached texture handoff at 0-ULP"
    )]
    pub fn local_emission_rgb_cached(
        &self,
        pos: [f64; 3],
        p: [f64; 3],
        r_cam: f64,
        sigma_disk: f64,
        sigma_corona: f64,
        emit_tex: f64,
        fbm: f64,
    ) -> [f64; 3] {
        let sigma_tot = sigma_disk + sigma_corona;
        if sigma_tot <= 0.0 {
            return [0.0, 0.0, 0.0];
        }
        let disk_frac = sigma_disk / sigma_tot;
        let corona_frac = sigma_corona / sigma_tot;
        let r_s = 2.0 * self.mass;
        let rho = (pos[0] * pos[0] + pos[2] * pos[2]).sqrt();

        let disk_rgb = if disk_frac > 0.0 && rho > self.rho_in {
            let x_r = rho / self.rho_in;
            let f_nt_raw = (1.0 - (1.0 / x_r).sqrt()) / (x_r * x_r * x_r);
            let f_nt = if f_nt_raw > 0.0 { f_nt_raw } else { 0.0 };
            let t_norm = (f_nt / NOVIKOV_THORNE_PEAK).clamp(0.0, 1.0).sqrt().sqrt();
            let g = kerr_redshift_factor(pos, p, self.mass, self.a(), r_cam);
            let t_emit = self.t_peak_k * (0.20 + 0.80 * t_norm) * (0.76 + 0.34 * fbm);
            let t_obs = t_emit * g;
            let bb = planck_blackbody_rgb(t_obs);
            let t_in = ((rho - self.rho_in) / (0.65 * r_s)).clamp(0.0, 1.0);
            let s_in = t_in * t_in * (3.0 - 2.0 * t_in);
            let t_out = ((self.rho_out - rho) / (2.0 * r_s)).clamp(0.0, 1.0);
            let s_out = t_out * t_out * (3.0 - 2.0 * t_out);
            let scale = 0.72 * emit_tex * (s_in * s_out);
            [scale * bb[0], scale * bb[1], scale * bb[2]]
        } else {
            [0.0, 0.0, 0.0]
        };

        let corona_rgb = [0.18, 0.16, 0.12];
        [
            disk_frac * disk_rgb[0] + corona_frac * corona_rgb[0],
            disk_frac * disk_rgb[1] + corona_frac * corona_rgb[1],
            disk_frac * disk_rgb[2] + corona_frac * corona_rgb[2],
        ]
    }

    /// Analytic local majorant over any Euclidean chord of length `seg_len`
    /// starting at `pos` (provably `>= total(q)` everywhere on the chord).
    #[inline]
    #[must_use]
    pub fn segment_majorant(&self, pos: [f64; 3], seg_len: f64) -> f64 {
        let r_s = 2.0 * self.mass;
        let rho2 = pos[0] * pos[0] + pos[2] * pos[2];
        let rho = rho2.sqrt();
        let r_eucl = (rho2 + pos[1] * pos[1]).sqrt();

        let r_min_raw = r_eucl - seg_len;
        let c_in = 1.05 * self.mass;
        let r_min = if r_min_raw > c_in { r_min_raw } else { c_in };
        let maj_corona = if r_min < 6.0 * self.mass {
            let rc = r_min / (2.5 * self.mass);
            let rc2 = rc * rc;
            self.corona_sigma0 / (1.0 + rc2 * rc2)
        } else {
            0.0
        };

        let rho_lo = if rho > seg_len { rho - seg_len } else { 0.0 };
        let rho_hi = rho + seg_len;
        let maj_disk = if rho_hi <= self.rho_in || rho_lo >= self.rho_out {
            0.0
        } else {
            let rho_eff = if rho_lo > self.rho_in {
                rho_lo
            } else {
                self.rho_in
            };
            let inv_rho = self.rho_in / rho_eff;
            let inv_rho_s = inv_rho.sqrt();
            let r_decay_max = inv_rho_s * inv_rho_s.sqrt();
            let rho_cap = if rho_hi < self.rho_out {
                rho_hi
            } else {
                self.rho_out
            };
            let h_max = 0.010 * rho_cap + 0.009 * r_s;
            let abs_y = pos[1].abs();
            let y_min = if abs_y > seg_len {
                abs_y - seg_len
            } else {
                0.0
            };
            let v_ratio = y_min / h_max;
            let v_max = (-0.5 * v_ratio * v_ratio).exp();
            self.disk_sigma0 * r_decay_max * v_max
        };

        let raw = (maj_disk + maj_corona) * MAJORANT_SAFETY;
        if raw > MAJORANT_FLOOR {
            raw
        } else {
            MAJORANT_FLOOR
        }
    }

    /// Evaluates unclamped Liouville-invariant Planck RGB emission at `pos`
    /// along photon covariant momentum `p` for observer radius `r_cam`.
    #[inline]
    #[must_use]
    #[allow(
        clippy::imprecise_flops,
        reason = "matches CUDA astro_sqrt(px*px + pz*pz) bit-for-bit for 0-ULP parity"
    )]
    pub fn local_emission_rgb(&self, pos: [f64; 3], p: [f64; 3], r_cam: f64) -> [f64; 3] {
        let (sigma_disk, sigma_corona) = self.extinction_components(pos);
        let sigma_tot = sigma_disk + sigma_corona;
        if sigma_tot <= 0.0 {
            return [0.0, 0.0, 0.0];
        }
        let disk_frac = sigma_disk / sigma_tot;
        let corona_frac = sigma_corona / sigma_tot;
        let r_s = 2.0 * self.mass;
        let rho = (pos[0] * pos[0] + pos[2] * pos[2]).sqrt();

        let disk_rgb = if disk_frac > 0.0 && rho > self.rho_in {
            let x_r = rho / self.rho_in;
            let f_nt_raw = (1.0 - (1.0 / x_r).sqrt()) / (x_r * x_r * x_r);
            let f_nt = if f_nt_raw > 0.0 { f_nt_raw } else { 0.0 };
            let t_norm = (f_nt / NOVIKOV_THORNE_PEAK).clamp(0.0, 1.0).sqrt().sqrt();
            let g = kerr_redshift_factor(pos, p, self.mass, self.a(), r_cam);
            let (_, emit_tex, fbm) =
                disk_texture_at(pos[0], pos[2], rho, r_s, self.disk_phase_shift(rho));
            let t_emit = self.t_peak_k * (0.20 + 0.80 * t_norm) * (0.76 + 0.34 * fbm);
            let t_obs = t_emit * g;
            let bb = planck_blackbody_rgb(t_obs);
            let t_in = ((rho - self.rho_in) / (0.65 * r_s)).clamp(0.0, 1.0);
            let s_in = t_in * t_in * (3.0 - 2.0 * t_in);
            let t_out = ((self.rho_out - rho) / (2.0 * r_s)).clamp(0.0, 1.0);
            let s_out = t_out * t_out * (3.0 - 2.0 * t_out);
            let scale = 0.72 * emit_tex * (s_in * s_out);
            [scale * bb[0], scale * bb[1], scale * bb[2]]
        } else {
            [0.0, 0.0, 0.0]
        };

        let corona_rgb = [0.18, 0.16, 0.12];
        [
            disk_frac * disk_rgb[0] + corona_frac * corona_rgb[0],
            disk_frac * disk_rgb[1] + corona_frac * corona_rgb[1],
            disk_frac * disk_rgb[2] + corona_frac * corona_rgb[2],
        ]
    }
}

impl TotalXs for KerrDiskCorona {
    #[inline]
    fn total(&self, position: &Point, _energy: f64) -> Result<f64, McError> {
        let (disk, corona) =
            self.extinction_components([position.x, position.y, position.z]);
        let tot = disk + corona;
        if !tot.is_finite() || tot < 0.0 {
            return Err(McError::Tracking(
                "non-finite or negative Kerr disk-corona extinction".into(),
            ));
        }
        Ok(tot)
    }
}

// - renderer section                                                                 - //

/// Camera and sampling configuration for rotating Kerr rendering.
#[derive(Debug, Clone)]
pub struct KerrRenderConfig {
    /// Output image width in pixels.
    pub width: usize,
    /// Output image height in pixels.
    pub height: usize,
    /// Monte Carlo samples per pixel.
    pub spp: u32,
    /// Maximum Hamiltonian RK4 + Woodcock steps per ray.
    pub max_steps: u32,
    /// Master counter-PRNG seed.
    pub seed: u64,
    /// Frame batch index for disjoint RNG stream allocation.
    pub frame_index: u64,
    /// Camera orbital radius in units of `M`.
    pub camera_radius: f64,
    /// Camera azimuth angle (`pi/2` = `+z`, prograde approaching side on left).
    pub camera_azimuth: f64,
    /// Camera elevation above the equatorial disk plane (radians).
    pub camera_elevation: f64,
    /// Vertical field of view (radians).
    pub fov_y_rad: f64,
    /// Enable exact slow-light retardation (default off for bit-exact `t=0`).
    pub slow_light: bool,
    /// Enable orbiting ISCO magnetic flare hotspot.
    pub flare: bool,
    /// Flare orbital radius in units of `M` (default: ISCO prograde).
    pub flare_radius: f64,
    /// Flare azimuthal phase at `t=0` (radians).
    pub flare_phase: f64,
    /// Flare Gaussian width in units of `M`.
    pub flare_width: f64,
    /// Flare peak temperature in Kelvin.
    pub flare_temp_k: f64,
}

impl Default for KerrRenderConfig {
    fn default() -> Self {
        Self {
            width: 32,
            height: 24,
            spp: 2,
            max_steps: 1536,
            seed: 0x4E45_5252,
            frame_index: 0,
            camera_radius: 36.0,
            camera_azimuth: FRAC_PI_2,
            camera_elevation: 0.045,
            fov_y_rad: 0.72,
            slow_light: false,
            flare: false,
            flare_radius: 2.2,
            flare_phase: 0.0,
            flare_width: 0.35,
            flare_temp_k: 14_000.0,
        }
    }
}

/// Per-ray mutable `SoA` wave-front state for Kerr geodesics.
struct KerrRayState {
    pos: [f64; 3],
    mom: [f64; 3],
    t_ks: f64,
    rng: SplitMix64,
    throughput: [f64; 3],
    radiance: [f64; 3],
    active: bool,
}

/// Validates Kerr render dimensions and numeric parameters.
pub(crate) fn validate_kerr_config(cfg: &KerrRenderConfig) -> Result<usize, McError> {
    if cfg.width == 0 || cfg.height == 0 || cfg.spp == 0 || cfg.max_steps == 0 {
        return Err(McError::Tracking(
            "width, height, spp, and max_steps must be positive".into(),
        ));
    }
    let pixels = cfg
        .width
        .checked_mul(cfg.height)
        .ok_or_else(|| McError::Tracking("pixel count overflow".into()))?;
    let spp_usize = usize::try_from(cfg.spp)
        .map_err(|_| McError::Tracking("spp conversion overflow".into()))?;
    pixels
        .checked_mul(spp_usize)
        .ok_or_else(|| McError::Tracking("ray count overflow".into()))
}

/// Builds a deterministic pinhole camera basis for [`KerrRenderConfig`].
///
/// # Errors
///
/// Returns [`McError::Geometry`] if the camera vectors cannot be normalized.
pub fn build_kerr_camera(cfg: &KerrRenderConfig) -> Result<CameraBasis, McError> {
    let cos_el = cfg.camera_elevation.cos();
    let sin_el = cfg.camera_elevation.sin();
    let cos_az = cfg.camera_azimuth.cos();
    let sin_az = cfg.camera_azimuth.sin();
    let eye = Point::new(
        cfg.camera_radius * cos_el * cos_az,
        cfg.camera_radius * sin_el,
        cfg.camera_radius * cos_el * sin_az,
    );
    let fwd = Direction::new(-eye.x, -eye.y, -eye.z)?;
    let right = Direction::new(-fwd.w, 0.0, fwd.u)?;
    let up = Direction::new(
        right.v * fwd.w - right.w * fwd.v,
        right.w * fwd.u - right.u * fwd.w,
        right.u * fwd.v - right.v * fwd.u,
    )?;
    let w_f = f64::from(u32::try_from(cfg.width).unwrap_or(1));
    let h_f = f64::from(u32::try_from(cfg.height).unwrap_or(1));
    let half_h = (cfg.fov_y_rad * 0.5).tan();
    let half_w = half_h * (w_f / h_f);
    Ok(CameraBasis {
        eye,
        fwd,
        right,
        up,
        half_w,
        half_h,
    })
}

fn init_kerr_wavefront_tile(
    cfg: &KerrRenderConfig,
    medium: &KerrDiskCorona,
    cam: &CameraBasis,
    row_start: usize,
    tile_height: usize,
) -> Result<Vec<KerrRayState>, McError> {
    let total_rays = validate_kerr_config(cfg)?;
    if tile_height == 0 || row_start.saturating_add(tile_height) > cfg.height {
        return Err(McError::Tracking(
            "Kerr tile strip out of bounds for frame height".into(),
        ));
    }
    let stride = u64::from(cfg.max_steps) * 4 + 16;
    let total_u64 = u64::try_from(total_rays)
        .map_err(|_| McError::Rng("ray count exceeds u64".into()))?;
    let allocator = StreamAllocator::new(stride, total_u64)?;
    let w_f = f64::from(u32::try_from(cfg.width).unwrap_or(1));
    let h_f = f64::from(u32::try_from(cfg.height).unwrap_or(1));
    let spp_usize = usize::try_from(cfg.spp).unwrap_or(1);
    let tile_rays = cfg
        .width
        .checked_mul(tile_height)
        .and_then(|p| p.checked_mul(spp_usize))
        .ok_or_else(|| McError::Tracking("tile ray count overflow".into()))?;
    let eye = [cam.eye.x, cam.eye.y, cam.eye.z];
    let a = medium.a();

    let mut rays = Vec::with_capacity(tile_rays);
    for py in row_start..(row_start + tile_height) {
        let py_f = f64::from(u32::try_from(py).unwrap_or(0));
        for px in 0..cfg.width {
            let px_f = f64::from(u32::try_from(px).unwrap_or(0));
            for s in 0..spp_usize {
                let hist = (py * cfg.width + px) * spp_usize + s;
                let range = allocator
                    .allocate(cfg.frame_index, u64::try_from(hist).unwrap_or(0))?;
                let mut rng = SplitMix64::from_range(cfg.seed, &range)?;
                let jx = rng.next_f64()?;
                let jy = rng.next_f64()?;
                let ndc_x = (2.0 * (px_f + jx) / w_f) - 1.0;
                let ndc_y = 1.0 - (2.0 * (py_f + jy) / h_f);
                let dx = cam.fwd.u
                    + cam.right.u * (ndc_x * cam.half_w)
                    + cam.up.u * (ndc_y * cam.half_h);
                let dy = cam.fwd.v
                    + cam.right.v * (ndc_x * cam.half_w)
                    + cam.up.v * (ndc_y * cam.half_h);
                let dz = cam.fwd.w
                    + cam.right.w * (ndc_x * cam.half_w)
                    + cam.up.w * (ndc_y * cam.half_h);
                let dir = Direction::new(dx, dy, dz)?;
                let mom =
                    kerr_init_null_momentum(eye, [dir.u, dir.v, dir.w], medium.mass, a);
                rays.push(KerrRayState {
                    pos: eye,
                    mom,
                    t_ks: 0.0,
                    rng,
                    throughput: [1.0, 1.0, 1.0],
                    radiance: [0.0, 0.0, 0.0],
                    active: true,
                });
            }
        }
    }
    Ok(rays)
}

#[allow(
    clippy::too_many_lines,
    reason = "single Woodcock delta-tracking step mirrors grrt_kerr.cu"
)]
fn step_kerr_ray(
    ray: &mut KerrRayState,
    medium: &KerrDiskCorona,
    r_plus: f64,
    r_cam: f64,
    cfg: &KerrRenderConfig,
    tracker: &mut DeltaTracker,
    horizon_absorptions: &mut u64,
) -> Result<(), McError> {
    let a = medium.a();
    if !ray.pos.iter().all(|v| v.is_finite())
        || !ray.mom.iter().all(|v| v.is_finite())
        || !ray.t_ks.is_finite()
    {
        ray.active = false;
        return Ok(());
    }
    let (r_ks, _, _, _, _) =
        kerr_fields(ray.pos[0], ray.pos[1], ray.pos[2], medium.mass, a);
    if r_ks <= r_plus * 1.02 {
        ray.active = false;
        *horizon_absorptions += 1;
        return Ok(());
    }
    if r_ks >= medium.r_outer {
        let (v, _) = kerr_derivs(ray.pos, ray.mom, medium.mass, a);
        if let Ok(dir) = Direction::new(v[0], v[1], v[2]) {
            let sky = background_sky_rgb(&dir);
            ray.radiance[0] += ray.throughput[0] * sky[0];
            ray.radiance[1] += ray.throughput[1] * sky[1];
            ray.radiance[2] += ray.throughput[2] * sky[2];
        }
        ray.active = false;
        return Ok(());
    }

    let ds = kerr_adaptive_substep(r_ks, r_plus, medium.mass);
    let (next_pos, next_mom, dt_ks) = if cfg.slow_light || cfg.flare {
        kerr_rk4_step_with_time(ray.pos, ray.mom, medium.mass, a, ds)
    } else {
        let (np, nm) = kerr_rk4_step(ray.pos, ray.mom, medium.mass, a, ds);
        (np, nm, 0.0)
    };
    finish_kerr_ray_step(
        ray, medium, a, r_cam, cfg, ds, next_pos, next_mom, dt_ks, tracker,
    )
}

#[inline(always)]
#[allow(
    clippy::inline_always,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "inlined post-RK4 Woodcock step avoids AoS stack STLF stalls"
)]
fn finish_kerr_ray_step(
    ray: &mut KerrRayState,
    medium: &KerrDiskCorona,
    a: f64,
    r_cam: f64,
    cfg: &KerrRenderConfig,
    ds: f64,
    next_pos: [f64; 3],
    next_mom: [f64; 3],
    dt_ks: f64,
    tracker: &mut DeltaTracker,
) -> Result<(), McError> {
    let cx = next_pos[0] - ray.pos[0];
    let cy = next_pos[1] - ray.pos[1];
    let cz = next_pos[2] - ray.pos[2];
    let chord_len = (cx * cx + cy * cy + cz * cz).sqrt();
    if chord_len <= 1.0e-12 {
        ray.pos = next_pos;
        ray.mom = next_mom;
        ray.t_ks += dt_ks;
        tracker.record_boundary();
        return Ok(());
    }

    let sigma_maj = medium.segment_majorant(ray.pos, chord_len);
    let draw = ray.rng.next_f64()?;
    let dist = -(1.0 - draw).ln() / sigma_maj;
    if chord_len <= dist {
        if cfg.flare {
            let mid = [
                ray.pos[0] + 0.5 * cx,
                ray.pos[1] + 0.5 * cy,
                ray.pos[2] + 0.5 * cz,
            ];
            let t_mid = ray.t_ks + 0.5 * dt_ks;
            let t_em_f = if cfg.slow_light {
                medium.disk_time - t_mid
            } else {
                medium.disk_time
            };
            let (fl_j, _) = kerr_flare_emission(
                mid,
                ray.mom,
                t_em_f,
                medium.mass,
                a,
                r_cam,
                cfg.flare_radius,
                cfg.flare_phase,
                cfg.flare_width,
                cfg.flare_temp_k,
            );
            ray.radiance[0] += ray.throughput[0] * fl_j[0] * chord_len;
            ray.radiance[1] += ray.throughput[1] * fl_j[1] * chord_len;
            ray.radiance[2] += ray.throughput[2] * fl_j[2] * chord_len;
        }
        tracker.record_boundary();
        ray.pos = next_pos;
        ray.mom = next_mom;
        ray.t_ks += dt_ks;
        return Ok(());
    }

    let frac = dist / chord_len;
    if cfg.flare {
        let hfrac = 0.5 * frac;
        let mid = [
            ray.pos[0] + hfrac * cx,
            ray.pos[1] + hfrac * cy,
            ray.pos[2] + hfrac * cz,
        ];
        let t_mid = ray.t_ks + hfrac * dt_ks;
        let t_em_f = if cfg.slow_light {
            medium.disk_time - t_mid
        } else {
            medium.disk_time
        };
        let (fl_j, _) = kerr_flare_emission(
            mid,
            ray.mom,
            t_em_f,
            medium.mass,
            a,
            r_cam,
            cfg.flare_radius,
            cfg.flare_phase,
            cfg.flare_width,
            cfg.flare_temp_k,
        );
        ray.radiance[0] += ray.throughput[0] * fl_j[0] * dist;
        ray.radiance[1] += ray.throughput[1] * fl_j[1] * dist;
        ray.radiance[2] += ray.throughput[2] * fl_j[2] * dist;
    }
    let cand = [
        ray.pos[0] + frac * cx,
        ray.pos[1] + frac * cy,
        ray.pos[2] + frac * cz,
    ];
    let t_cand = ray.t_ks + frac * dt_ks;
    let t_emit = if cfg.slow_light {
        medium.disk_time - t_cand
    } else {
        medium.disk_time
    };
    let (sd, sc, emit_tex, fbm) = medium.extinction_components_at_time(cand, t_emit);
    let sig_t = sd + sc;
    if !sig_t.is_finite() || sig_t < 0.0 || sig_t > sigma_maj {
        return Err(McError::Tracking(format!(
            "Kerr majorant violated: sig_t={sig_t} > maj={sigma_maj} (sd={sd} sc={sc})"
        )));
    }
    let u_acc = ray.rng.next_f64()?;
    let (_, cand_mom) = kerr_rk4_step(ray.pos, ray.mom, medium.mass, a, ds * frac);
    ray.pos = cand;
    ray.mom = cand_mom;
    ray.t_ks = t_cand;
    if u_acc < sig_t / sigma_maj {
        tracker.record_real();
        let emit = medium
            .local_emission_rgb_cached(ray.pos, ray.mom, r_cam, sd, sc, emit_tex, fbm);
        let em_w = 1.0 - medium.albedo;
        ray.radiance[0] += ray.throughput[0] * em_w * emit[0];
        ray.radiance[1] += ray.throughput[1] * em_w * emit[1];
        ray.radiance[2] += ray.throughput[2] * em_w * emit[2];
        ray.throughput[0] *= medium.albedo;
        ray.throughput[1] *= medium.albedo;
        ray.throughput[2] *= medium.albedo;
        let xi1 = ray.rng.next_f64()?;
        let xi2 = ray.rng.next_f64()?;
        let (v_tan, _) = kerr_derivs(ray.pos, ray.mom, medium.mass, a);
        let cur_dir = Direction::new(v_tan[0], v_tan[1], v_tan[2])?;
        let new_dir = sample_henyey_greenstein(&cur_dir, medium.hg_asymmetry, xi1, xi2)?;
        let new_mom = kerr_init_null_momentum(
            ray.pos,
            [new_dir.u, new_dir.v, new_dir.w],
            medium.mass,
            a,
        );
        if !new_mom.iter().all(|v| v.is_finite())
            || (cfg.flare
                && kerr_hamiltonian(ray.pos, new_mom, medium.mass, a).abs() > 1.0e-2)
        {
            ray.active = false;
        } else {
            ray.mom = new_mom;
        }
        let max_th = ray.throughput[0]
            .max(ray.throughput[1])
            .max(ray.throughput[2]);
        if max_th < 1.0e-3 {
            ray.active = false;
        }
    } else {
        tracker.record_virtual();
    }
    let _ = DeltaStep::Boundary {
        distance: chord_len,
    };
    Ok(())
}

fn finalize_kerr_frame(
    width: usize,
    height: usize,
    spp: u32,
    rays: &[KerrRayState],
    tracker: &DeltaTracker,
    horizon_absorptions: u64,
    reverse_cta_schedule: bool,
) -> Result<FrameBuffer, McError> {
    let n_pixels = width * height;
    let spp_usize = usize::try_from(spp).unwrap_or(1);
    let inv_spp = 1.0 / f64::from(spp);
    let mut rgb = Vec::with_capacity(n_pixels);
    let mut red_channel = Vec::with_capacity(n_pixels);
    let mut store = TallyStore::with_capacity(3);
    let red_id = TallyId {
        cell: 0,
        reaction: 0,
        energy_bin: 0,
    };
    let mut ch_r = Vec::with_capacity(spp_usize);
    let mut ch_g = Vec::with_capacity(spp_usize);
    let mut ch_b = Vec::with_capacity(spp_usize);

    for p in 0..n_pixels {
        ch_r.clear();
        ch_g.clear();
        ch_b.clear();
        let base = p * spp_usize;
        for s in 0..spp_usize {
            let rad = rays.get(base + s).map_or([0.0; 3], |ray| ray.radiance);
            ch_r.push(rad[0]);
            ch_g.push(rad[1]);
            ch_b.push(rad[2]);
        }
        let r = canonical_reduce_f64(&ch_r)? * inv_spp;
        let g = canonical_reduce_f64(&ch_g)? * inv_spp;
        let b = canonical_reduce_f64(&ch_b)? * inv_spp;
        rgb.push([r, g, b]);
        red_channel.push(r);
        store.track_length(&red_id, r, 1.0, 1.0);
    }

    let red_channel_sum = if reverse_cta_schedule {
        let n_blocks = red_channel.len().div_ceil(REDUCTION_BLOCK_SIZE);
        let sched: Vec<usize> = (0..n_blocks).rev().collect();
        scheduled_reduce_f64(&red_channel, &sched)?
    } else {
        canonical_reduce_f64(&red_channel)?
    };
    let global_red_tally = store
        .score(&TallyKey::new(red_id, EstimatorKind::TrackLength))
        .map_or(0.0, |s| s.value);

    Ok(FrameBuffer {
        width,
        height,
        rgb,
        real_collisions: u64::from(tracker.real_collisions()),
        virtual_collisions: u64::from(tracker.virtual_collisions()),
        boundary_events: u64::from(tracker.boundary_events()),
        horizon_absorptions,
        red_channel_sum,
        global_red_tally,
    })
}

fn render_kerr_wavefront_tile(
    cfg: &KerrRenderConfig,
    medium: &KerrDiskCorona,
    row_start: usize,
    tile_height: usize,
    reverse_cta_schedule: bool,
) -> Result<FrameBuffer, McError> {
    let cam = build_kerr_camera(cfg)?;
    let mut rays = init_kerr_wavefront_tile(cfg, medium, &cam, row_start, tile_height)?;
    let mut active_indices: Vec<usize> = (0..rays.len()).collect();
    let mut keep_flags = Vec::with_capacity(rays.len());
    let compactor = Compactor;
    let mut tracker = DeltaTracker::new();
    let mut horizon_absorptions = 0_u64;
    let r_plus = medium.horizon_radius();
    let r_cam = cfg.camera_radius;

    for _step in 0..cfg.max_steps {
        if active_indices.is_empty() {
            break;
        }
        keep_flags.clear();
        for &idx in &active_indices {
            if let Some(ray) = rays.get_mut(idx) {
                step_kerr_ray(
                    ray,
                    medium,
                    r_plus,
                    r_cam,
                    cfg,
                    &mut tracker,
                    &mut horizon_absorptions,
                )?;
                keep_flags.push(ray.active);
            }
        }
        let plan = compactor.plan(&keep_flags)?;
        active_indices = compactor.apply(&plan, &active_indices)?;
    }

    finalize_kerr_frame(
        cfg.width,
        tile_height,
        cfg.spp,
        &rays,
        &tracker,
        horizon_absorptions,
        reverse_cta_schedule,
    )
}

#[allow(
    clippy::too_many_lines,
    clippy::cognitive_complexity,
    clippy::indexing_slicing,
    reason = "fixed 4-lane packet driver over disjoint ray slices"
)]
fn render_kerr_parallel_tile(
    cfg: &KerrRenderConfig,
    medium: &KerrDiskCorona,
    row_start: usize,
    tile_height: usize,
) -> Result<FrameBuffer, McError> {
    let cam = build_kerr_camera(cfg)?;
    let mut rays = init_kerr_wavefront_tile(cfg, medium, &cam, row_start, tile_height)?;
    let r_plus = medium.horizon_radius();
    let r_cam = cfg.camera_radius;
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(16);
    let max_steps = cfg.max_steps;
    let totals =
        std::sync::Mutex::new((0_u64, 0_u64, 0_u64, 0_u64, Option::<McError>::None));

    parallel_chunks_worksteal(&mut rays, 64, threads, |_ci, slice| {
        let mut tr = DeltaTracker::new();
        let mut horiz = 0_u64;
        let mut local_err = None;
        let use_batch4 = !(cfg.slow_light || cfg.flare) && slice.len() >= 4;
        if use_batch4 {
            let a = medium.a();
            let mut lanes = [0_usize, 1, 2, 3];
            let mut steps = [0_u32; 4];
            let mut next_ray = 4_usize;
            'outer: loop {
                let mut x4 = [0.0_f64; 4];
                let mut y4 = [0.0_f64; 4];
                let mut z4 = [0.0_f64; 4];
                let mut px4 = [0.0_f64; 4];
                let mut py4 = [0.0_f64; 4];
                let mut pz4 = [0.0_f64; 4];
                let mut ds4 = [0.0_f64; 4];
                for l in 0..4_usize {
                    loop {
                        let idx = lanes[l];
                        let Some(ray) = slice.get_mut(idx) else {
                            break 'outer;
                        };
                        if !ray.active || steps[l] >= max_steps {
                            if next_ray >= slice.len() {
                                break 'outer;
                            }
                            lanes[l] = next_ray;
                            steps[l] = 0;
                            next_ray += 1;
                            continue;
                        }
                        if !ray.pos.iter().all(|v| v.is_finite())
                            || !ray.mom.iter().all(|v| v.is_finite())
                            || !ray.t_ks.is_finite()
                        {
                            ray.active = false;
                            continue;
                        }
                        let (r_ks, _, _, _, _) = kerr_fields(
                            ray.pos[0],
                            ray.pos[1],
                            ray.pos[2],
                            medium.mass,
                            a,
                        );
                        if r_ks <= r_plus * 1.02 {
                            ray.active = false;
                            horiz += 1;
                            continue;
                        }
                        if r_ks >= medium.r_outer {
                            let (v, _) = kerr_derivs(ray.pos, ray.mom, medium.mass, a);
                            if let Ok(dir) = Direction::new(v[0], v[1], v[2]) {
                                let sky = background_sky_rgb(&dir);
                                ray.radiance[0] += ray.throughput[0] * sky[0];
                                ray.radiance[1] += ray.throughput[1] * sky[1];
                                ray.radiance[2] += ray.throughput[2] * sky[2];
                            }
                            ray.active = false;
                            continue;
                        }
                        x4[l] = ray.pos[0];
                        y4[l] = ray.pos[1];
                        z4[l] = ray.pos[2];
                        px4[l] = ray.mom[0];
                        py4[l] = ray.mom[1];
                        pz4[l] = ray.mom[2];
                        ds4[l] = kerr_adaptive_substep(r_ks, r_plus, medium.mass);
                        break;
                    }
                }
                let (nx4, ny4, nz4, nmx4, nmy4, nmz4) = kerr_rk4_step_batch4_soa(
                    x4,
                    y4,
                    z4,
                    px4,
                    py4,
                    pz4,
                    medium.mass,
                    a,
                    ds4,
                );
                for l in 0..4_usize {
                    if let Some(ray) = slice.get_mut(lanes[l]) {
                        if let Err(e) = finish_kerr_ray_step(
                            ray,
                            medium,
                            a,
                            r_cam,
                            cfg,
                            ds4[l],
                            [nx4[l], ny4[l], nz4[l]],
                            [nmx4[l], nmy4[l], nmz4[l]],
                            0.0,
                            &mut tr,
                        ) {
                            local_err = Some(e);
                            break 'outer;
                        }
                        steps[l] += 1;
                    }
                }
            }
            if local_err.is_none() {
                for l in 0..4_usize {
                    if let Some(ray) = slice.get_mut(lanes[l]) {
                        for _step in steps[l]..max_steps {
                            if !ray.active {
                                break;
                            }
                            if let Err(e) = step_kerr_ray(
                                ray, medium, r_plus, r_cam, cfg, &mut tr, &mut horiz,
                            ) {
                                local_err = Some(e);
                                break;
                            }
                        }
                    }
                    if local_err.is_some() {
                        break;
                    }
                }
            }
        } else {
            for ray in slice.iter_mut() {
                for _step in 0..max_steps {
                    if !ray.active {
                        break;
                    }
                    if let Err(e) = step_kerr_ray(
                        ray, medium, r_plus, r_cam, cfg, &mut tr, &mut horiz,
                    ) {
                        local_err = Some(e);
                        break;
                    }
                }
                if local_err.is_some() {
                    break;
                }
            }
        }
        let mut g = match totals.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        g.0 += u64::from(tr.real_collisions());
        g.1 += u64::from(tr.virtual_collisions());
        g.2 += u64::from(tr.boundary_events());
        g.3 += horiz;
        if g.4.is_none() {
            g.4 = local_err;
        }
    });

    let (real_c, virt_c, bound_c, horizon_absorptions, first_err) =
        match totals.into_inner() {
            Ok(v) => v,
            Err(poisoned) => poisoned.into_inner(),
        };
    if let Some(err) = first_err {
        return Err(err);
    }

    let mut frame = finalize_kerr_frame(
        cfg.width,
        tile_height,
        cfg.spp,
        &rays,
        &DeltaTracker::new(),
        horizon_absorptions,
        false,
    )?;
    frame.real_collisions = real_c;
    frame.virtual_collisions = virt_c;
    frame.boundary_events = bound_c;
    Ok(frame)
}

/// Renders one rotating Kerr frame on CPU using multi-threaded ray-at-a-time
/// integration and canonical two-pass tally reduction (`0`-ULP identical to
/// wave-front GPU emulation).
///
/// # Errors
///
/// Returns [`McError`] on invalid configuration or transport failure.
pub fn render_kerr_frame_cpu(
    cfg: &KerrRenderConfig,
    medium: &KerrDiskCorona,
) -> Result<FrameBuffer, McError> {
    render_kerr_parallel_tile(cfg, medium, 0, cfg.height)
}

/// Renders horizontal strip `[row_start, row_start + tile_height)` on CPU
/// with exact global RNG indexing (`0`-ULP identical to [`render_kerr_frame_cpu`]).
///
/// # Errors
///
/// Returns [`McError`] on invalid strip bounds or transport failure.
pub fn render_kerr_tile_cpu(
    cfg: &KerrRenderConfig,
    medium: &KerrDiskCorona,
    row_start: usize,
    tile_height: usize,
) -> Result<FrameBuffer, McError> {
    render_kerr_parallel_tile(cfg, medium, row_start, tile_height)
}

/// Renders one rotating Kerr frame through the GPU wave-front emulation path
/// (reversed CTA reduction schedule), mirroring `kernels/grrt_kerr.cu`.
///
/// # Errors
///
/// Returns [`McError`] on invalid configuration or transport failure.
pub fn render_kerr_frame_cuda_emulated(
    cfg: &KerrRenderConfig,
    medium: &KerrDiskCorona,
) -> Result<FrameBuffer, McError> {
    render_kerr_wavefront_tile(cfg, medium, 0, cfg.height, true)
}

/// Traces one equatorial impact parameter `(alpha, beta)` in outgoing
/// Kerr-Schild coordinates and returns `(captured, max_abs_H, max_abs_dLy)`.
#[must_use]
pub fn trace_kerr_shadow_ray(
    metric: &KerrMetric,
    alpha: f64,
    beta: f64,
) -> (bool, f64, f64) {
    let m = metric.mass;
    let a = metric.a();
    let r_plus = metric.horizon_radius();
    let cam_z = 50.0 * m;
    let dn = (alpha * alpha + beta * beta + cam_z * cam_z).sqrt();
    let dir = [alpha / dn, beta / dn, -cam_z / dn];
    let mut pos = [0.0, 0.0, cam_z];
    let mut mom = kerr_init_null_momentum(pos, dir, m, a);
    let l0 = pos[2] * mom[0] - pos[0] * mom[2];
    let mut max_h = kerr_hamiltonian(pos, mom, m, a).abs();
    let mut max_dl = 0.0_f64;

    for _ in 0..2500 {
        let (r, _, _, _, _) = kerr_fields(pos[0], pos[1], pos[2], m, a);
        if r <= r_plus * 1.02 {
            return (true, max_h, max_dl);
        }
        if r >= 65.0 * m {
            return (false, max_h, max_dl);
        }
        let ds = kerr_adaptive_substep(r, r_plus, m);
        let (np, nm) = kerr_rk4_step(pos, mom, m, a, ds);
        pos = np;
        mom = nm;
        max_h = max_h.max(kerr_hamiltonian(pos, mom, m, a).abs());
        max_dl = max_dl.max((pos[2] * mom[0] - pos[0] * mom[2] - l0).abs());
    }
    (false, max_h, max_dl)
}

/// Binary-searches the equatorial Kerr shadow boundary on side `sign_a` (`-1` or `+1`).
#[must_use]
pub fn find_kerr_shadow_edge(metric: &KerrMetric, sign_a: f64, beta: f64) -> f64 {
    let mut lo = 0.0_f64;
    let mut hi = 9.0 * metric.mass;
    for _ in 0..20 {
        let mid = f64::midpoint(lo, hi);
        if trace_kerr_shadow_ray(metric, sign_a * mid, beta).0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    sign_a * f64::midpoint(lo, hi)
}

/// Evaluates the exact analytic Bardeen (1973) black-hole shadow contour
/// `(alpha, beta)` in units of `M` for dimensionless spin `a*`, inclination
/// `inclination_rad`, and `n_samples` critical photon-orbit radii.
///
/// For Schwarzschild (`|a*| < 1e-12`), returns the exact circle of radius
/// `3 sqrt(3) M`. For rotating Kerr black holes, samples `r_p in [r_1, r_2]`
/// where `beta^2(r_p) >= 0` across both upper and lower hemispheres.
#[must_use]
pub fn bardeen_shadow_contour(
    spin: f64,
    inclination_rad: f64,
    n_samples: usize,
) -> Vec<(f64, f64)> {
    let a = spin.clamp(-0.999_999, 0.999_999);
    let n = n_samples.max(8);
    if a.abs() < 1.0e-12 {
        let rc = 3.0 * 3.0_f64.sqrt();
        let mut pts = Vec::with_capacity(n);
        for i in 0..n {
            let ang = std::f64::consts::TAU * u32::try_from(i).map_or(0.0, f64::from)
                / u32::try_from(n).map_or(1.0, f64::from);
            pts.push((rc * ang.cos(), rc * ang.sin()));
        }
        return pts;
    }

    let sin_i = inclination_rad.sin().abs().max(1.0e-6);
    let cos_i = inclination_rad.cos();
    let cot2 = (cos_i * cos_i) / (sin_i * sin_i);

    let xi_eta = |r: f64| -> (f64, f64) {
        let r2 = r * r;
        let a2 = a * a;
        let denom = a * (r - 1.0);
        let xi = -(r2 * (r - 3.0) + a2 * (r + 1.0)) / denom;
        let eta = -(r2 * r * (r * (r - 3.0) * (r - 3.0) - 4.0 * a2)) / (denom * denom);
        (xi, eta)
    };
    let beta2_of = |r: f64| -> f64 {
        let (xi, eta) = xi_eta(r);
        eta + a * a * cos_i * cos_i - xi * xi * cot2
    };

    // Prograde & retrograde equatorial photon radii.
    let r1_eq = 2.0 * (1.0 + ((2.0 / 3.0) * (-a).acos()).cos());
    let r2_eq = 2.0 * (1.0 + ((2.0 / 3.0) * a.acos()).cos());

    // Refine exact roots where beta^2(r) crosses zero for the chosen inclination.
    let mut r_lo = r1_eq;
    let mut r_hi = r2_eq;
    let mut lo_a = r1_eq;
    let mut lo_b = f64::midpoint(r1_eq, r2_eq);
    if beta2_of(lo_a) < 0.0 && beta2_of(lo_b) > 0.0 {
        for _ in 0..64_u32 {
            let mid = f64::midpoint(lo_a, lo_b);
            if beta2_of(mid) >= 0.0 {
                lo_b = mid;
            } else {
                lo_a = mid;
            }
        }
        r_lo = lo_b;
    }
    let mut hi_a = f64::midpoint(r1_eq, r2_eq);
    let mut hi_b = r2_eq;
    if beta2_of(hi_a) > 0.0 && beta2_of(hi_b) < 0.0 {
        for _ in 0..64_u32 {
            let mid = f64::midpoint(hi_a, hi_b);
            if beta2_of(mid) >= 0.0 {
                hi_a = mid;
            } else {
                hi_b = mid;
            }
        }
        r_hi = hi_a;
    }

    let half = n.div_ceil(2);
    let mut upper = Vec::with_capacity(half);
    let mut lower = Vec::with_capacity(half);
    for i in 0..half {
        let u = if half > 1 {
            u32::try_from(i).map_or(0.0, f64::from)
                / u32::try_from(half - 1).map_or(1.0, f64::from)
        } else {
            0.5
        };
        // Cosine clustering concentrates points smoothly near the vertical cusps.
        let t = 0.5 * (1.0 - (std::f64::consts::PI * u).cos());
        let r = r_lo + t * (r_hi - r_lo);
        let (xi, eta) = xi_eta(r);
        let alpha = -xi / sin_i;
        let b2 = (eta + a * a * cos_i * cos_i - xi * xi * cot2).max(0.0);
        let beta = b2.sqrt();
        upper.push((alpha, beta));
        lower.push((alpha, -beta));
    }
    lower.reverse();
    upper.extend(lower);
    upper
}

/// Evaluates the exact asymptotic Bardeen shadow radius along polar angle
/// `phi` (`alpha = R cos phi`, `beta = R sin phi`) via high-precision ray
/// shooting (`r_cam = 1e5 M`) vs. the analytic Bardeen (1973) contour.
#[must_use]
pub fn trace_kerr_shadow_asymptotic(
    metric: &KerrMetric,
    alpha: f64,
    beta: f64,
    inclination_rad: f64,
) -> bool {
    let m = metric.mass;
    let a = metric.a();
    let r_plus = metric.horizon_radius();
    let r_cam = 1.0e5 * m;
    let sin_i = inclination_rad.sin();
    let cos_i = inclination_rad.cos();
    // Outgoing Kerr-Schild spin axis is +y; camera sits in the (y, z) plane.
    let pos0 = [alpha, r_cam * cos_i, r_cam * sin_i];
    let dir = [0.0, -cos_i, -sin_i];
    let mut pos = [pos0[0], pos0[1] + beta * sin_i, pos0[2] - beta * cos_i];
    let mut mom = kerr_init_null_momentum(pos, dir, m, a);
    let r_escape = 1.01 * r_cam;
    for _ in 0..16_000_u32 {
        let (r, _, _, _, _) = kerr_fields(pos[0], pos[1], pos[2], m, a);
        if r <= r_plus + 1.0e-4 * m {
            return true;
        }
        if r >= r_escape {
            return false;
        }
        // Logarithmic step scaling keeps accuracy near the photon sphere and
        // speed across the asymptotic 1e5 M approach.
        let ds = if r > 20.0 * m {
            (0.08 * r).min(0.45 * (r - 15.0 * m).max(m))
        } else {
            let near_h = (0.04 * (r - r_plus)).max(1.0e-4 * m);
            (kerr_adaptive_substep(r, r_plus, m) * 0.5).min(near_h)
        };
        let (np, nm) = kerr_rk4_step(pos, mom, m, a, ds);
        pos = np;
        mom = nm;
    }
    false
}

/// Binary-searches the asymptotic Kerr shadow boundary at polar angle `phi`
/// (`alpha = r cos phi`, `beta = r sin phi`) to `~1e-13 M`.
#[must_use]
pub fn find_kerr_shadow_radius_asymptotic(
    metric: &KerrMetric,
    phi_rad: f64,
    inclination_rad: f64,
) -> f64 {
    let cp = phi_rad.cos();
    let sp = phi_rad.sin();
    let mut lo = 0.5 * metric.mass;
    let mut hi = 9.0 * metric.mass;
    for _ in 0..48_u32 {
        let mid = f64::midpoint(lo, hi);
        if trace_kerr_shadow_asymptotic(metric, mid * cp, mid * sp, inclination_rad) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    f64::midpoint(lo, hi)
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ppm::{encode_ppm_p6, sha256_hex};
    use crate::render::compare_frames_ulp;

    #[test]
    fn kerr_metric_matches_bardeen_d_shadow_and_schwarzschild_limit() {
        let kerr = KerrMetric::extremal();
        assert!((kerr.isco_prograde() - 1.236_97).abs() < 0.01);
        let left = find_kerr_shadow_edge(&kerr, -1.0, 0.0);
        let right = find_kerr_shadow_edge(&kerr, 1.0, 0.0);
        assert!(
            (-2.20..=-2.00).contains(&left),
            "unexpected Kerr left shadow edge: {left}"
        );
        assert!(
            (6.90..=7.25).contains(&right),
            "unexpected Kerr right shadow edge: {right}"
        );
        let (_, max_h, max_dl) = trace_kerr_shadow_ray(&kerr, 7.5, 0.0);
        assert!(max_h < 1.0e-3, "Hamiltonian drift too large: {max_h}");
        assert!(max_dl < 1.0e-3, "L_y drift too large: {max_dl}");

        let schw = KerrMetric::new(1.0, 0.0).unwrap_or_else(|_| KerrMetric::extremal());
        assert!((schw.isco_prograde() - 6.0).abs() < 1.0e-9);
        let sl = find_kerr_shadow_edge(&schw, -1.0, 0.0);
        let sr = find_kerr_shadow_edge(&schw, 1.0, 0.0);
        assert!((sl + sr).abs() < 0.05);
        assert!((sr - 5.20).abs() < 0.08);
    }

    #[test]
    fn kerr_segment_majorant_dominates_random_chords() -> Result<(), McError> {
        let medium = KerrDiskCorona::default();
        let mut rng = SplitMix64::from_state(0x4E45_2026);
        for _ in 0..10_000_u32 {
            let rad =
                medium.rho_in + (medium.rho_out - medium.rho_in) * rng.next_f64()?;
            let theta = std::f64::consts::TAU * rng.next_f64()?;
            let y = (rng.next_f64()? - 0.5) * 2.0;
            let p = [rad * theta.cos(), y, rad * theta.sin()];
            let dir = Direction::new(
                rng.next_f64()? - 0.5,
                rng.next_f64()? - 0.5,
                rng.next_f64()? - 0.5,
            )?;
            let seg = 0.02 + 2.0 * rng.next_f64()?;
            let maj = medium.segment_majorant(p, seg);
            for k in 0..=8_u32 {
                let f = f64::from(k) / 8.0;
                let q = Point::new(
                    p[0] + dir.u * seg * f,
                    p[1] + dir.v * seg * f,
                    p[2] + dir.w * seg * f,
                );
                let sig = medium.total(&q, 1.0)?;
                assert!(sig <= maj, "Kerr majorant violated: {sig} > {maj}");
            }
        }
        Ok(())
    }

    #[test]
    #[allow(
        clippy::indexing_slicing,
        reason = "fixed 4-lane test arrays indexed by 0..4 and 0..3"
    )]
    fn kerr_batch4_rk4_matches_scalar_bitwise() {
        let pos = [
            [12.0, 1.5, -3.2],
            [6.4, -0.8, 4.1],
            [18.0, 3.0, 2.5],
            [4.8, 0.3, -1.7],
        ];
        let p = [
            [-0.9, 0.1, 0.25],
            [-0.7, -0.2, -0.4],
            [-0.95, -0.05, 0.1],
            [-0.6, 0.3, 0.5],
        ];
        let ds = [0.12, 0.08, 0.2, 0.05];
        let (np4, nm4) = kerr_rk4_step_batch4(pos, p, 1.0, 0.998, ds);
        for l in 0..4_usize {
            let (nps, nms) = kerr_rk4_step(pos[l], p[l], 1.0, 0.998, ds[l]);
            for k in 0..3_usize {
                assert_eq!(np4[l][k].to_bits(), nps[k].to_bits());
                assert_eq!(nm4[l][k].to_bits(), nms[k].to_bits());
            }
        }
    }

    #[test]
    fn kerr_cpu_cuda_emulated_and_tiled_achieve_zero_ulp_parity() -> Result<(), McError> {
        let medium = KerrDiskCorona::default();
        let cfg = KerrRenderConfig {
            width: 16,
            height: 12,
            spp: 2,
            max_steps: 512,
            ..KerrRenderConfig::default()
        };
        let cpu = render_kerr_frame_cpu(&cfg, &medium)?;
        let gpu = render_kerr_frame_cuda_emulated(&cfg, &medium)?;
        let cmp = compare_frames_ulp(&cpu, &gpu)?;
        assert_eq!(cmp.max_ulp_diff, 0);
        assert_eq!(cmp.mismatched_channels, 0);
        assert_eq!(
            sha256_hex(&encode_ppm_p6(&cpu)),
            sha256_hex(&encode_ppm_p6(&gpu))
        );
        assert!(cpu.horizon_absorptions > 0);
        assert!(cpu.real_collisions > 0);

        let mut stitched_rgb = Vec::with_capacity(cfg.width * cfg.height);
        let mut row = 0_usize;
        while row < cfg.height {
            let th = 5_usize.min(cfg.height - row);
            let tile = render_kerr_tile_cpu(&cfg, &medium, row, th)?;
            stitched_rgb.extend_from_slice(&tile.rgb);
            row += th;
        }
        let stitched = FrameBuffer {
            rgb: stitched_rgb,
            ..cpu.clone()
        };
        let tcmp = compare_frames_ulp(&cpu, &stitched)?;
        assert_eq!(tcmp.max_ulp_diff, 0);
        Ok(())
    }

    #[test]
    fn kerr_disk_time_advects_prograde_and_preserves_majorant() -> Result<(), McError> {
        let mut medium = KerrDiskCorona::default();
        assert!(medium.disk_phase_shift(6.0).abs() <= 1.0e-15);
        let rho = 6.0_f64;
        let phi0 = 0.7_f64;
        let r_s = 2.0 * medium.mass;
        medium.disk_time = 25.0;
        let dphi = medium.disk_phase_shift(rho);
        assert!(dphi > 0.0);
        let base = disk_texture_at(rho * phi0.cos(), rho * phi0.sin(), rho, r_s, 0.0);
        let adv = disk_texture_at(
            rho * (phi0 - dphi).cos(),
            rho * (phi0 - dphi).sin(),
            rho,
            r_s,
            dphi,
        );
        assert!((base.0 - adv.0).abs() < 1.0e-12);
        assert!((base.1 - adv.1).abs() < 1.0e-12);
        assert!((base.2 - adv.2).abs() < 1.0e-12);

        let p = [rho, 0.01, 0.5];
        let sig = medium.total(&Point::new(p[0], p[1], p[2]), 1.0)?;
        let maj = medium.segment_majorant(p, 0.5);
        assert!(sig <= maj, "advected Kerr majorant violated: {sig} > {maj}");

        let cfg = KerrRenderConfig {
            width: 16,
            height: 12,
            spp: 2,
            max_steps: 512,
            ..KerrRenderConfig::default()
        };
        let f0 = render_kerr_frame_cpu(&cfg, &KerrDiskCorona::default())?;
        let f1 = render_kerr_frame_cpu(&cfg, &medium)?;
        assert_ne!(
            sha256_hex(&encode_ppm_p6(&f0)),
            sha256_hex(&encode_ppm_p6(&f1))
        );
        Ok(())
    }

    #[test]
    fn kerr_slow_light_echo_delay_and_flare_physics() -> Result<(), McError> {
        let m = 1.0_f64;
        // Direct (n=0) vs first photon-ring half-orbit (n=1) delay on Schwarzschild
        // satisfies Delta t_echo ~ pi * b_c = pi * 3 * sqrt(3) * M ~ 16.324 M.
        let expected = schwarzschild_echo_delay(m);
        assert!((expected - 16.324_186).abs() < 1.0e-3);

        // Trace two equatorial Schwarzschild rays just outside b_c:
        // compare coordinate time accumulated over a half-orbit vs direct pass.
        let trace_half_orbit_time = |spin: f64, alpha: f64| -> f64 {
            let metric =
                KerrMetric::new(m, spin).unwrap_or_else(|_| KerrMetric::extremal());
            let a = metric.a();
            let r_plus = metric.horizon_radius();
            let r_cam = 40.0 * m;
            let mut pos = [alpha, 0.0, r_cam];
            let mut p = kerr_init_null_momentum(pos, [0.0, 0.0, -1.0], m, a);
            let mut t_acc = 0.0_f64;
            let mut phi_prev = pos[0].atan2(pos[2]);
            let mut total_dphi = 0.0_f64;
            let mut t_at_half = 0.0_f64;
            let mut t_at_full = 0.0_f64;
            for _ in 0..8_000_u32 {
                let (r_ks, _, _, _, _) = kerr_fields(pos[0], pos[1], pos[2], m, a);
                if r_ks <= r_plus * 1.02 || r_ks >= 50.0 * m {
                    break;
                }
                let ds = kerr_adaptive_substep(r_ks, r_plus, m);
                let (np, nm, dt) = kerr_rk4_step_with_time(pos, p, m, a, ds);
                pos = np;
                p = nm;
                t_acc += dt;
                let phi = pos[0].atan2(pos[2]);
                let mut dphi = phi - phi_prev;
                if dphi > std::f64::consts::PI {
                    dphi -= std::f64::consts::TAU;
                } else if dphi < -std::f64::consts::PI {
                    dphi += std::f64::consts::TAU;
                }
                total_dphi += dphi.abs();
                phi_prev = phi;
                if t_at_half == 0.0 && total_dphi >= std::f64::consts::PI {
                    t_at_half = t_acc;
                }
                if t_at_full == 0.0 && total_dphi >= std::f64::consts::TAU {
                    t_at_full = t_acc;
                    break;
                }
            }
            if t_at_full > t_at_half && t_at_half > 0.0 {
                t_at_full - t_at_half
            } else {
                0.0
            }
        };
        let dt_schw = trace_half_orbit_time(0.0, 5.205);
        assert!(
            dt_schw > 0.0 && (dt_schw - expected).abs() / expected < 0.15,
            "Schwarzschild half-orbit echo={dt_schw}, expected~{expected}"
        );
        // Prograde Kerr ray loops at smaller critical b_c (~2.0M) than
        // retrograde ray (~7.0M). Scan tightly around each side to find a ray
        // executing >= 1 full orbit (robust against coordinate sign convention).
        let find_echo = |spin: f64, alphas: &[f64]| -> f64 {
            for &al in alphas {
                let t = trace_half_orbit_time(spin, al);
                if t > 0.0 {
                    return t;
                }
            }
            0.0
        };
        let dt_pro =
            find_echo(0.998, &[-2.05, -2.10, -2.20, 2.05, 2.10, 2.20, -2.35, 2.35]);
        let dt_retro =
            find_echo(0.998, &[7.01, 7.02, 7.05, -7.01, -7.02, -7.05, 7.10, -7.10]);
        assert!(
            dt_pro > 0.0 && dt_retro > 0.0 && dt_pro < dt_retro,
            "expected prograde echo ({dt_pro}) < retrograde ({dt_retro})"
        );

        // Verify slow-light + flare runs without majorant violation and alters image.
        let medium = KerrDiskCorona::default();
        let base_cfg = KerrRenderConfig {
            width: 16,
            height: 12,
            spp: 2,
            max_steps: 512,
            ..KerrRenderConfig::default()
        };
        let fl_cfg = KerrRenderConfig {
            slow_light: true,
            flare: true,
            flare_radius: 2.2,
            flare_phase: 1.5,
            flare_width: 0.45,
            flare_temp_k: 14_000.0,
            ..base_cfg.clone()
        };
        let f_base = render_kerr_frame_cpu(&base_cfg, &medium)?;
        let f_fl = render_kerr_frame_cpu(&fl_cfg, &medium)?;
        assert_ne!(
            sha256_hex(&encode_ppm_p6(&f_base)),
            sha256_hex(&encode_ppm_p6(&f_fl))
        );
        Ok(())
    }
}
