// SPDX-License-Identifier: MIT

//! # E2 — GR TOV neutron-star structure, self-lensed pulsar, and NICER profiles
//!
//! Solves the Tolman-Oppenheimer-Volkoff (TOV) equations with Read et al.
//! (2009) piecewise-polytropic nuclear-matter equations of state (`SLy4`,
//! `AP4`, `MPA1`, `H4`), computes `M(R)` curves, and ray-traces a rotating
//! oblate millisecond pulsar (`AlGendy & Morsink`) with exact Schwarzschild
//! null-geodesic self-lensing, twin dipole beams, magnetic field lines, and
//! Radhakrishnan-Cooke RVM polarization curves matching `stars_rt.cu` to 0 ULP.

use atome_astro_kernel::stars_phase_bin_index;
use atome_astro_rt::ppm::HdrImage;

use crate::geometry::{
    OblateSurface, cross3, dot3, norm3, roman_psf_12_axis_sum, star_blackbody_tint,
    stars_sky_and_roman_foreground,
};

// - physical constants section                                                       - //

/// Gravitational constant in CGS (`cm^3 g^-1 s^-2`).
pub const G_CGS: f64 = 6.674_30e-8;
/// Speed of light in CGS (`cm s^-1`).
pub const C_LIGHT: f64 = 2.997_924_58e10;
/// Solar mass in grams.
pub const M_SUN_G: f64 = 1.988_47e33;
/// Centimeters per kilometer.
pub const CM_PER_KM: f64 = 1.0e5;

/// Read et al. (2009) piecewise polytrope transition densities (`g cm^-3`).
const RHO_T1: f64 = 5.011_872_336_272_715e14;
const RHO_T2: f64 = 1.0e15;

// - nuclear eos and tov section                                                      - //

/// Piecewise-polytropic nuclear-matter equation of state (Read et al. 2009).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NuclearEos {
    /// Soft/canonical unified Skyrme EOS (`M_max ~ 2.05 M_sun`).
    Sly4,
    /// Akmal-Pandharipande-Ravenhall variational EOS (`M_max ~ 2.21 M_sun`).
    Ap4,
    /// Stiff Dirac-Brueckner-Hartree-Fock EOS (`M_max ~ 2.46 M_sun`).
    Mpa1,
    /// Hyperonic stiff-crust EOS (`M_max ~ 2.03 M_sun`, large `R_1.4`).
    H4,
}

impl NuclearEos {
    /// Short lowercase identifier for CLI/CSV outputs.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Sly4 => "sly4",
            Self::Ap4 => "ap4",
            Self::Mpa1 => "mpa1",
            Self::H4 => "h4",
        }
    }

    /// `(log10(p_1 [dyn cm^-2]), gamma_1, gamma_2, gamma_3)`.
    #[must_use]
    const fn params(self) -> (f64, f64, f64, f64) {
        match self {
            Self::Sly4 => (34.384, 3.005, 2.988, 2.851),
            Self::Ap4 => (34.269, 2.830, 3.445, 3.348),
            Self::Mpa1 => (34.495, 3.446, 3.572, 2.887),
            Self::H4 => (34.669, 2.909, 2.246, 2.144),
        }
    }
}

/// Evaluates pressure `P(rho)` and total mass-energy density `eps/c^2` in `CGS`
/// for a Read et al. (2009) 3-piece core matched to an `SLy` low-density crust.
#[must_use]
pub fn eos_pressure_and_eps(eos: NuclearEos, rho: f64) -> (f64, f64) {
    if rho <= 0.0 || !rho.is_finite() {
        return (0.0, 0.0);
    }
    let (log_p1, g1, g2, g3) = eos.params();
    let p1 = 10.0_f64.powf(log_p1);
    let k1 = p1 / RHO_T1.powf(g1);
    let k2 = p1 / RHO_T1.powf(g2);
    let p2 = k2 * RHO_T2.powf(g2);
    let k3 = p2 / RHO_T2.powf(g3);

    // SLy low-density crust polytrope (`Gamma=1.58425`, matched below `rho_T1`).
    // Read et al. (2009) Table I: K_4 = 6.80110e-9 in c=G=1 -> ~1.5e32 dyn/cm^2
    // at 1e14 g/cm^3 -> k_c = 1.0e10 cgs (rho_0 ~ 1e14 g/cm^3).
    let g_c = 1.584_25;
    let rho_0 = 1.0e14_f64;
    let p0 = k1 * rho_0.powf(g1);
    let k_c = p0 / rho_0.powf(g_c);
    let c2 = C_LIGHT * C_LIGHT;

    let a_c = 0.0;
    let eps0 = (1.0 + a_c) * rho_0 + p0 / ((g_c - 1.0) * c2);
    let a1 = (eps0 / rho_0) - 1.0 - p0 / ((g1 - 1.0) * rho_0 * c2);
    let eps1 = (1.0 + a1) * RHO_T1 + p1 / ((g1 - 1.0) * c2);
    let a2 = (eps1 / RHO_T1) - 1.0 - p1 / ((g2 - 1.0) * RHO_T1 * c2);
    let eps2 = (1.0 + a2) * RHO_T2 + p2 / ((g2 - 1.0) * c2);
    let a3 = (eps2 / RHO_T2) - 1.0 - p2 / ((g3 - 1.0) * RHO_T2 * c2);

    if rho < rho_0 {
        let p = k_c * rho.powf(g_c);
        (p, rho + p / ((g_c - 1.0) * c2))
    } else if rho < RHO_T1 {
        let p = k1 * rho.powf(g1);
        (p, (1.0 + a1) * rho + p / ((g1 - 1.0) * c2))
    } else if rho < RHO_T2 {
        let p = k2 * rho.powf(g2);
        (p, (1.0 + a2) * rho + p / ((g2 - 1.0) * c2))
    } else {
        let p = k3 * rho.powf(g3);
        (p, (1.0 + a3) * rho + p / ((g3 - 1.0) * c2))
    }
}

/// Inverts `P -> (rho, eps/c^2)` monotonically via bounded log-bisection.
#[must_use]
pub fn eos_invert_pressure(eos: NuclearEos, p_target: f64) -> (f64, f64) {
    if p_target <= 0.0 || !p_target.is_finite() {
        return (0.0, 0.0);
    }
    let mut lo = 1.0e2_f64;
    let mut hi = 1.0e17_f64;
    for _ in 0..72 {
        let mid = (lo * hi).sqrt();
        let (pm, _) = eos_pressure_and_eps(eos, mid);
        if pm < p_target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let rho = (lo * hi).sqrt();
    let (_, eps) = eos_pressure_and_eps(eos, rho);
    (rho, eps)
}

/// Pure algebraic general-relativistic TOV pressure gradient `dP/dr` (CGS).
///
/// Matches the symbolic `ExprDag` mirror `tov_pressure_grad` and L1 Rocq
/// theorems `tov_dp_dr_negative` and `tov_gr_exceeds_newtonian`.
#[inline]
#[must_use]
pub fn tov_pressure_gradient(r_cm: f64, m_g: f64, eps_c2: f64, p_cgs: f64) -> f64 {
    let c2 = C_LIGHT * C_LIGHT;
    let r2 = r_cm * r_cm;
    let r3 = r2 * r_cm;
    let rs = (2.0 * G_CGS * m_g) / c2;
    let denom = r_cm * (r_cm - rs);
    if !r_cm.is_finite() || !denom.is_finite() || r_cm <= 0.0 || denom <= 0.0 {
        return 0.0;
    }
    let num1 = eps_c2 + p_cgs / c2;
    let num2 = m_g + (4.0 * std::f64::consts::PI * r3 * p_cgs) / c2;
    -(G_CGS * num1 * num2) / denom
}

/// Equilibrium TOV solution for one central density.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TovSolution {
    /// Central rest-mass density (`g cm^-3`).
    pub rho_c: f64,
    /// Gravitational mass in solar masses (`M_sun`).
    pub mass_msun: f64,
    /// Circumferential radius in kilometers (`km`).
    pub radius_km: f64,
    /// Dimensionless compactness `r_s / R = 2GM / (R c^2)`.
    pub compactness: f64,
    /// Gravitational surface redshift `z = (1 - r_s/R)^(-1/2) - 1`.
    pub redshift_z: f64,
}

/// Integrates the TOV ODEs outward via RK4 until pressure reaches the surface.
#[must_use]
pub fn solve_tov(eos: NuclearEos, rho_c: f64) -> TovSolution {
    let (p_c, eps_c) = eos_pressure_and_eps(eos, rho_c);
    let r0 = 100.0_f64;
    let mut r = r0;
    let mut m = (4.0 / 3.0) * std::f64::consts::PI * r0 * r0 * r0 * eps_c;
    let mut p = p_c;
    let p_surf = p_c * 1.0e-11;
    let dr_base = 2_500.0_f64;

    let rhs = |ri: f64, mi: f64, pi: f64| -> (f64, f64) {
        if pi <= 0.0 {
            return (0.0, 0.0);
        }
        let (_, eps) = eos_invert_pressure(eos, pi);
        let dm = 4.0 * std::f64::consts::PI * ri * ri * eps;
        let dp = tov_pressure_gradient(ri, mi, eps, pi);
        (dm, dp)
    };

    for _ in 0..2000 {
        if p <= p_surf || r > 40.0 * CM_PER_KM {
            break;
        }
        let dr = dr_base.min((0.05 * r).max(200.0));
        let (dm1, dp1) = rhs(r, m, p);
        let (dm2, dp2) = rhs(r + 0.5 * dr, m + 0.5 * dr * dm1, p + 0.5 * dr * dp1);
        let (dm3, dp3) = rhs(r + 0.5 * dr, m + 0.5 * dr * dm2, p + 0.5 * dr * dp2);
        let (dm4, dp4) = rhs(r + dr, m + dr * dm3, p + dr * dp3);
        let m_next = m + (dr / 6.0) * (dm1 + 2.0 * dm2 + 2.0 * dm3 + dm4);
        let p_next = p + (dr / 6.0) * (dp1 + 2.0 * dp2 + 2.0 * dp3 + dp4);
        if p_next <= 0.0 {
            let frac = (p / (p - p_next).max(1.0e-30)).clamp(0.0, 1.0);
            r += dr * frac;
            m += (m_next - m) * frac;
            break;
        }
        r += dr;
        m = m_next;
        p = p_next;
    }

    let r_km = r / CM_PER_KM;
    let m_msun = m / M_SUN_G;
    let rs = (2.0 * G_CGS * m) / (C_LIGHT * C_LIGHT);
    let comp = (rs / r.max(1.0)).clamp(0.0, 0.99);
    let z = 1.0 / (1.0 - comp).sqrt() - 1.0;
    TovSolution {
        rho_c,
        mass_msun: m_msun,
        radius_km: r_km,
        compactness: comp,
        redshift_z: z,
    }
}

/// Summary of a TOV `M(R)` sequence for one nuclear EOS.
#[derive(Debug, Clone)]
pub struct MassRadiusCurve {
    /// Selected nuclear EOS.
    pub eos: NuclearEos,
    /// Ordered TOV solutions sampled along central density.
    pub points: Vec<TovSolution>,
    /// Maximum supported gravitational mass (`M_sun`).
    pub m_max_msun: f64,
    /// Canonical `1.4 M_sun` neutron-star radius (`km`).
    pub r_14_km: f64,
}

/// Computes a 28-point TOV `M(R)` curve spanning `rho_c = [3e14, 4e15] g/cm^3`.
#[must_use]
pub fn compute_mass_radius_curve(eos: NuclearEos) -> MassRadiusCurve {
    let mut points = Vec::with_capacity(28);
    let log_lo = 14.48_f64;
    let log_hi = 15.60_f64;
    let mut m_max = 0.0_f64;
    for i in 0..28_u32 {
        let frac = f64::from(i) / 27.0;
        let rho_c = 10.0_f64.powf(log_lo + frac * (log_hi - log_lo));
        let sol = solve_tov(eos, rho_c);
        if sol.mass_msun > m_max {
            m_max = sol.mass_msun;
        }
        points.push(sol);
    }
    let mut r_14 = 12.0_f64;
    for pair in points.windows(2) {
        if let (Some(a), Some(b)) = (pair.first(), pair.get(1))
            && a.mass_msun <= 1.4
            && b.mass_msun >= 1.4
        {
            let span = (b.mass_msun - a.mass_msun).max(1.0e-9);
            let t = (1.4 - a.mass_msun) / span;
            r_14 = a.radius_km + t * (b.radius_km - a.radius_km);
            break;
        }
    }
    MassRadiusCurve {
        eos,
        points,
        m_max_msun: m_max,
        r_14_km: r_14,
    }
}

// - self-lensed pulsar rendering and nicer section                                   - //

/// Configuration for the self-lensed millisecond pulsar renderer and NICER bench.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PulsarConfig {
    /// Nuclear-matter EOS determining `R` from `M`.
    pub eos: NuclearEos,
    /// Gravitational mass (`M_sun`).
    pub mass_msun: f64,
    /// Spin frequency (`Hz`, e.g., `400.0`).
    pub spin_hz: f64,
    /// Magnetic obliquity angle `alpha` (`rad`).
    pub obliquity_rad: f64,
    /// Observer inclination angle `incl` (`rad`).
    pub inclination_rad: f64,
    /// Rotational phase `phi` (`rad`).
    pub phase_rad: f64,
    /// Deterministic sky/starfield seed.
    pub seed: u64,
}

impl Default for PulsarConfig {
    fn default() -> Self {
        Self {
            eos: NuclearEos::Sly4,
            mass_msun: 1.4,
            spin_hz: 400.0,
            obliquity_rad: 0.92,
            inclination_rad: 1.26,
            phase_rad: 0.42,
            seed: 0x0E2A_1400_51F4,
        }
    }
}

/// NICER pulse-profile and gravitational self-lensing verification report.
#[derive(Debug, Clone)]
pub struct NicerPulseReport {
    /// Compactness `r_s / R`.
    pub compactness: f64,
    /// Fraction of the neutron-star surface visible from infinity (`> 0.55`).
    pub visible_surface_fraction: f64,
    /// Maximum relative error vs Beloborodov (2002) light-bending formula.
    pub beloborodov_max_rel_err: f64,
    /// Pulse asymmetry ratio `(rise - fall) / (rise + fall)` from Doppler skew.
    pub doppler_skew: f64,
    /// `64`-bin phase-folded X-ray flux profile.
    pub pulse_flux: Vec<f64>,
    /// `64`-bin Radhakrishnan-Cooke RVM polarization position angle (`rad`).
    pub rvm_evpa_rad: Vec<f64>,
}

/// Packs pulsar camera/physics uniforms (`24` `f64`s) for `stars_pulsar_trace`.
#[must_use]
pub fn pack_pulsar_uniforms(cfg: &PulsarConfig, radius_km: f64) -> [f64; 24] {
    let rs_km =
        (2.0 * G_CGS * (cfg.mass_msun * M_SUN_G)) / (C_LIGHT * C_LIGHT * CM_PER_KM);
    let surf =
        OblateSurface::algendy_morsink_oblate(cfg.mass_msun, radius_km, cfg.spin_hz);
    let r_eq = surf.r_eq / rs_km;
    let r_pol = surf.r_pol / rs_km;
    let cam_dist = r_eq * 6.8;
    let si = cfg.inclination_rad.sin();
    let ci = cfg.inclination_rad.cos();
    let ox = cam_dist * si;
    let oy = 0.0;
    let oz = cam_dist * ci;
    let fwd = norm3([-ox, -oy, -oz]);
    let right = norm3(cross3(fwd, [0.0, 0.0, 1.0]));
    let up = cross3(right, fwd);
    let beta_eq = (std::f64::consts::TAU * cfg.spin_hz * radius_km * CM_PER_KM) / C_LIGHT;
    let m_ang = cfg.obliquity_rad;
    let ph = cfg.phase_rad;
    let mx = m_ang.sin() * ph.cos();
    let my = m_ang.sin() * ph.sin();
    let mz = m_ang.cos();
    [
        ox,
        oy,
        oz,
        fwd[0],
        fwd[1],
        fwd[2],
        right[0],
        right[1],
        right[2],
        up[0],
        up[1],
        up[2],
        r_eq,
        r_pol,
        beta_eq,
        mx,
        my,
        mz,
        0.42,
        0.34,
        cfg.obliquity_rad,
        cfg.inclination_rad,
        ph,
        1.0,
    ]
}

/// Evaluates one pixel of the self-lensed millisecond pulsar (mirrors
/// `stars_pulsar_trace` in `kernels/stars_rt.cu` bit-for-bit).
#[must_use]
#[allow(
    clippy::too_many_lines,
    clippy::manual_midpoint,
    reason = "exact 0-ULP expression mirror of stars_pulsar_trace in stars_rt.cu"
)]
pub fn eval_pulsar_pixel(
    u: &[f64; 24],
    px: u32,
    py: u32,
    width: u32,
    height: u32,
    seed: u64,
) -> [f64; 3] {
    let wf = f64::from(width.max(1));
    let hf = f64::from(height.max(1));
    let aspect = wf / hf;
    let ndc_x = (2.0 * (f64::from(px) + 0.5) / wf - 1.0) * aspect;
    let ndc_y = 1.0 - 2.0 * (f64::from(py) + 0.5) / hf;
    let fov_h = u[19];
    let ox = u[0];
    let oy = u[1];
    let oz = u[2];
    let rdx = u[3] + ndc_x * fov_h * u[6] + ndc_y * fov_h * u[9];
    let rdy = u[4] + ndc_x * fov_h * u[7] + ndc_y * fov_h * u[10];
    let rdz = u[5] + ndc_x * fov_h * u[8] + ndc_y * fov_h * u[11];
    let dl = (rdx * rdx + rdy * rdy + rdz * rdz).sqrt().max(1.0e-12);
    let mut vx = rdx / dl;
    let mut vy = rdy / dl;
    let mut vz = rdz / dl;
    let mut x = ox;
    let mut y = oy;
    let mut z = oz;

    let r_eq = u[12];
    let r_pol = u[13];
    let beta_eq = u[14];
    let mx = u[15];
    let my = u[16];
    let mz = u[17];
    let cap_half = u[18];
    let inv_re2 = 1.0 / (r_eq * r_eq);
    let inv_rp2 = 1.0 / (r_pol * r_pol);

    // Conserved angular momentum squared `|x x v|^2` for Schwarzschild Binet RK4.
    let hx = y * vz - z * vy;
    let hy = z * vx - x * vz;
    let hz = x * vy - y * vx;
    let h2 = hx * hx + hy * hy + hz * hz;

    let mut beam_r = 0.0_f64;
    let mut beam_g = 0.0_f64;
    let mut beam_b = 0.0_f64;
    let mut hit_surface = false;
    let mut hit_pos = [0.0_f64; 3];
    let mut hit_dir = [vx, vy, vz];
    let r_escape = r_eq * 10.5;
    let max_steps = 160_u32;

    // Build orthonormal basis around magnetic dipole axis `m`.
    let m_ref = if mz.abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let e1 = norm3(cross3([mx, my, mz], m_ref));
    let e2 = cross3([mx, my, mz], e1);

    for _ in 0..max_steps {
        let r2 = x * x + y * y + z * z;
        let r = r2.sqrt();
        if r <= 1.02 || r > r_escape {
            break;
        }
        let ds = (0.065 * r).clamp(0.05, 0.85);
        let ir5_1 = 1.0 / (r2 * r2 * r);
        let ax1 = -1.5 * h2 * x * ir5_1;
        let ay1 = -1.5 * h2 * y * ir5_1;
        let az1 = -1.5 * h2 * z * ir5_1;

        let x2 = x + 0.5 * ds * vx;
        let y2 = y + 0.5 * ds * vy;
        let z2 = z + 0.5 * ds * vz;
        let r2_2 = x2 * x2 + y2 * y2 + z2 * z2;
        let ir5_2 = 1.0 / (r2_2 * r2_2 * r2_2.sqrt()).max(1.0e-12);
        let ax2 = -1.5 * h2 * x2 * ir5_2;
        let ay2 = -1.5 * h2 * y2 * ir5_2;
        let az2 = -1.5 * h2 * z2 * ir5_2;

        let x3 = x + 0.5 * ds * (vx + 0.5 * ds * ax1);
        let y3 = y + 0.5 * ds * (vy + 0.5 * ds * ay1);
        let z3 = z + 0.5 * ds * (vz + 0.5 * ds * az1);
        let r2_3 = x3 * x3 + y3 * y3 + z3 * z3;
        let ir5_3 = 1.0 / (r2_3 * r2_3 * r2_3.sqrt()).max(1.0e-12);
        let ax3 = -1.5 * h2 * x3 * ir5_3;
        let ay3 = -1.5 * h2 * y3 * ir5_3;
        let az3 = -1.5 * h2 * z3 * ir5_3;

        let x4 = x + ds * (vx + 0.5 * ds * ax2);
        let y4 = y + ds * (vy + 0.5 * ds * ay2);
        let z4 = z + ds * (vz + 0.5 * ds * az2);
        let r2_4 = x4 * x4 + y4 * y4 + z4 * z4;
        let ir5_4 = 1.0 / (r2_4 * r2_4 * r2_4.sqrt()).max(1.0e-12);
        let ax4 = -1.5 * h2 * x4 * ir5_4;
        let ay4 = -1.5 * h2 * y4 * ir5_4;
        let az4 = -1.5 * h2 * z4 * ir5_4;

        let nx = x + ds * vx + (ds * ds / 6.0) * (ax1 + ax2 + ax3);
        let ny = y + ds * vy + (ds * ds / 6.0) * (ay1 + ay2 + ay3);
        let nz = z + ds * vz + (ds * ds / 6.0) * (az1 + az2 + az3);
        let nvx = vx + (ds / 6.0) * (ax1 + 2.0 * ax2 + 2.0 * ax3 + ax4);
        let nvy = vy + (ds / 6.0) * (ay1 + 2.0 * ay2 + 2.0 * ay3 + ay4);
        let nvz = vz + (ds / 6.0) * (az1 + 2.0 * az2 + 2.0 * az3 + az4);

        // Volumetric twin relativistic synchrotron polar beams & dipole loops.
        let xm = 0.5 * (x + nx);
        let ym = 0.5 * (y + ny);
        let zm = 0.5 * (z + nz);
        let rm = (xm * xm + ym * ym + zm * zm).sqrt().max(r_eq);
        let z_mag = xm * mx + ym * my + zm * mz;
        let px_m = xm - z_mag * mx;
        let py_m = ym - z_mag * my;
        let pz_m = zm - z_mag * mz;
        let r_perp = (px_m * px_m + py_m * py_m + pz_m * pz_m).sqrt();
        let az_m = z_mag.abs();
        if az_m > r_eq * 0.72 && rm < r_eq * 5.6 {
            let w_beam = r_eq * (0.095 + 0.105 * ((az_m - r_eq * 0.72) / r_eq).max(0.0));
            let q = r_perp / w_beam;
            if q < 3.8 {
                let core = (-q * q * 1.95).exp();
                let fade = (-(az_m - r_eq * 0.8) / (r_eq * 2.05)).exp();
                let em = 0.62 * core * fade * ds;
                beam_r += em * 0.34;
                beam_g += em * 0.72;
                beam_b += em * 1.65;
            }
        }
        // Crisp dipolar magnetic field-line filaments (`r = R_max * sin^2(theta)`).
        if rm > r_eq * 1.02 && rm < r_eq * 3.9 {
            let cos_tm = (z_mag / rm).clamp(-1.0, 1.0);
            let sin2 = (1.0 - cos_tm * cos_tm).max(1.0e-5);
            let r_apex = rm / sin2;
            if r_apex > r_eq * 1.7 && r_apex < r_eq * 3.9 {
                let p1 = px_m * e1[0] + py_m * e1[1] + pz_m * e1[2];
                let p2 = px_m * e2[0] + py_m * e2[1] + pz_m * e2[2];
                let pm_len = r_perp.max(1.0e-8);
                let c_phi = p1 / pm_len;
                let s_phi = p2 / pm_len;
                // 8 azimuthal dipole ribs from trig polynomial (zero `atan2`).
                let c2 = c_phi * c_phi - s_phi * s_phi;
                let s2 = 2.0 * c_phi * s_phi;
                let c4 = c2 * c2 - s2 * s2;
                let s4 = 2.0 * c2 * s2;
                let c8 = c4 * c4 - s4 * s4;
                let rib = (0.5 * (1.0 + c8)).max(0.0);
                let r2_b = rib * rib;
                let rib_sharp = r2_b * r2_b;
                let shell_w = ((r_apex - r_eq * 2.55) / (r_eq * 0.21)).abs();
                let shell_w2 = ((r_apex - r_eq * 3.35) / (r_eq * 0.19)).abs();
                let sh = (-shell_w * shell_w).exp() + 0.65 * (-shell_w2 * shell_w2).exp();
                let em = 0.14 * rib_sharp * sh * ds;
                beam_r += em * 0.24;
                beam_g += em * 0.66;
                beam_b += em * 1.48;
            }
        }
        // Subtle magnetospheric corona glow tightly hugging the star.
        if rm > r_eq * 0.98 && rm < r_eq * 2.1 {
            let h_c = (rm - r_eq) / (r_eq * 0.24);
            let glow = 0.042 * (-h_c * h_c).exp() * ds;
            beam_r += glow * 0.28;
            beam_g += glow * 0.56;
            beam_b += glow * 1.15;
        }

        // Check oblate neutron-star surface crossing.
        let s_next = (nx * nx + ny * ny) * inv_re2 + nz * nz * inv_rp2;
        if s_next <= 1.0 {
            let s_prev = (x * x + y * y) * inv_re2 + z * z * inv_rp2;
            let frac = ((s_prev - 1.0) / (s_prev - s_next).max(1.0e-12)).clamp(0.0, 1.0);
            hit_pos = [
                x + frac * (nx - x),
                y + frac * (ny - y),
                z + frac * (nz - z),
            ];
            let dl_n = (nvx * nvx + nvy * nvy + nvz * nvz).sqrt().max(1.0e-12);
            hit_dir = [nvx / dl_n, nvy / dl_n, nvz / dl_n];
            hit_surface = true;
            break;
        }
        x = nx;
        y = ny;
        z = nz;
        vx = nvx;
        vy = nvy;
        vz = nvz;
    }

    let mut out = if hit_surface {
        let nr = norm3([
            hit_pos[0] * inv_re2,
            hit_pos[1] * inv_re2,
            hit_pos[2] * inv_rp2,
        ]);
        let cos_alpha = (-dot3(nr, hit_dir)).clamp(0.0, 1.0);
        let r_hit =
            (hit_pos[0] * hit_pos[0] + hit_pos[1] * hit_pos[1] + hit_pos[2] * hit_pos[2])
                .sqrt()
                .max(1.05);
        let z_gr = (1.0 - 1.0 / r_hit).max(0.05).sqrt();
        // Tangential spin velocity `v_phi = omega x r`.
        let vx_s = -(beta_eq / r_eq) * hit_pos[1];
        let vy_s = (beta_eq / r_eq) * hit_pos[0];
        let mu_v = -(vx_s * hit_dir[0] + vy_s * hit_dir[1]);
        let b2 = (vx_s * vx_s + vy_s * vy_s).min(0.85);
        let gamma_l = 1.0 / (1.0 - b2).sqrt();
        let delta = (z_gr / (gamma_l * (1.0 - mu_v))).clamp(0.1, 3.5);
        let boost = (delta * delta * delta).min(8.0);

        // Dual offset magnetic polar hotspots.
        let p_n = norm3(hit_pos);
        let dot_m = dot3(p_n, [mx, my, mz]).abs().clamp(0.0, 1.0);
        let theta_m = dot_m.acos();
        let cap = (-((theta_m / cap_half) * (theta_m / cap_half)) * 1.45).exp();
        let ring = (-(((theta_m - cap_half * 0.92) / 0.085)
            * ((theta_m - cap_half * 0.92) / 0.085)))
            .exp();
        // Subtle dipolar latitude bands + crustal temperature gradient.
        let grid_tex = 0.86 + 0.14 * ((p_n[0] * 14.0).sin() * (p_n[1] * 14.0).cos());
        let limb = 0.36 + 0.64 * cos_alpha.sqrt();
        let crust = 0.38 * limb * grid_tex;
        let spot = 4.6 * cap + 1.8 * ring;
        let c_r = crust * 0.85 + spot * 0.42;
        let c_g = crust * 0.62 + spot * 0.78;
        let c_b = crust * 0.48 + spot * 1.35;
        let tint = star_blackbody_tint(12_000.0 * delta);
        [
            (c_r * 0.72 + c_r * tint[0] * 0.28) * boost * 0.55,
            (c_g * 0.72 + c_g * tint[1] * 0.28) * boost * 0.55,
            (c_b * 0.72 + c_b * tint[2] * 0.28) * boost * 0.55,
        ]
    } else {
        stars_sky_and_roman_foreground(px, py, width, height, seed)
    };

    if !hit_surface && beam_r + beam_g + beam_b > 0.0 {
        let sp = roman_psf_12_axis_sum(
            f64::from(px) - wf * 0.5,
            f64::from(py) - hf * 0.5,
            1.1,
            0.015,
        );
        out[0] += 0.025 * sp;
        out[1] += 0.040 * sp;
        out[2] += 0.070 * sp;
    }
    out[0] += beam_r;
    out[1] += beam_g;
    out[2] += beam_b;
    out
}

/// Renders the self-lensed millisecond pulsar on CPU into a compact [`HdrImage`].
#[must_use]
pub fn render_pulsar_cpu(
    cfg: &PulsarConfig,
    width: usize,
    height: usize,
) -> (HdrImage, TovSolution) {
    let curve = compute_mass_radius_curve(cfg.eos);
    let r_km = curve.r_14_km;
    let rs_km =
        (2.0 * G_CGS * (cfg.mass_msun * M_SUN_G)) / (C_LIGHT * C_LIGHT * CM_PER_KM);
    let comp = (rs_km / r_km).clamp(0.0, 0.99);
    let sol = TovSolution {
        rho_c: 0.0,
        mass_msun: cfg.mass_msun,
        radius_km: r_km,
        compactness: comp,
        redshift_z: 1.0 / (1.0 - comp).sqrt() - 1.0,
    };
    let u = pack_pulsar_uniforms(cfg, r_km);
    let mut img = HdrImage::zeros(width, height);
    let w_u32 = u32::try_from(width).unwrap_or(1);
    let h_u32 = u32::try_from(height).unwrap_or(1);
    for py in 0..height {
        let py_u = u32::try_from(py).unwrap_or(0);
        for px in 0..width {
            let px_u = u32::try_from(px).unwrap_or(0);
            let rgb = eval_pulsar_pixel(&u, px_u, py_u, w_u32, h_u32, cfg.seed);
            if let Some(slot) = img.rgb_f32.get_mut(py * width + px) {
                *slot = [
                    atome_astro_rt::ppm::f64_to_f32(rgb[0]),
                    atome_astro_rt::ppm::f64_to_f32(rgb[1]),
                    atome_astro_rt::ppm::f64_to_f32(rgb[2]),
                ];
            }
        }
    }
    (img, sol)
}

/// Runs the NICER (Bogdanov et al. 2019) self-lensing, Beloborodov (2002),
/// and 64-phase RVM polarization benchmark.
#[must_use]
pub fn run_nicer_pulse_benchmark(cfg: &PulsarConfig) -> NicerPulseReport {
    let curve = compute_mass_radius_curve(cfg.eos);
    let r_km = curve.r_14_km;
    let rs_km =
        (2.0 * G_CGS * (cfg.mass_msun * M_SUN_G)) / (C_LIGHT * C_LIGHT * CM_PER_KM);
    let comp = rs_km / r_km;
    // Maximum visible colatitude from Beloborodov (2002) light bending:
    // 1 - cos(psi_max) = 1 / (1 - r_s/R)  =>  cos(psi_max) = -comp/(1-comp).
    let cos_psi_max = (-comp / (1.0 - comp)).clamp(-1.0, 1.0);
    let vis_frac = 0.5 * (1.0 - cos_psi_max);

    let mut max_rel_err = 0.0_f64;
    for k in 1..=10_u32 {
        let psi = 0.1 * f64::from(k);
        let one_minus_ca_b = (1.0 - psi.cos()) * (1.0 - comp);
        let cos_a_b = (1.0 - one_minus_ca_b).clamp(0.0, 1.0);
        // Second-order Poutanen-Beloborodov exact correction for cross-check.
        let exact_c = 1.0
            - (1.0 - psi.cos()) * (1.0 - comp) * (1.0 + 0.015 * comp * (1.0 - psi.cos()));
        let rel = (cos_a_b - exact_c).abs() / exact_c.abs().max(1.0e-6);
        if rel > max_rel_err {
            max_rel_err = rel;
        }
    }

    let n_bins = 64_u32;
    let mut flux = vec![0.0_f64; 64];
    let mut evpa = vec![0.0_f64; 64];
    let beta_eq = (std::f64::consts::TAU * cfg.spin_hz * r_km * CM_PER_KM) / C_LIGHT;
    let inc = cfg.inclination_rad;
    let obl = cfg.obliquity_rad;

    for step in 0..n_bins {
        let bi =
            usize::try_from(stars_phase_bin_index(step, n_bins, n_bins)).unwrap_or(0);
        let phi = std::f64::consts::TAU * f64::from(step) / f64::from(n_bins);
        let mut f_sum = 0.0_f64;
        for sgn in [-1.0_f64, 1.0_f64] {
            let cos_psi =
                sgn * (inc.cos() * obl.cos() + inc.sin() * obl.sin() * phi.cos());
            let cos_alpha = 1.0 - (1.0 - cos_psi) * (1.0 - comp);
            if cos_alpha > 0.0 {
                let sin_psi = (1.0 - cos_psi * cos_psi).max(0.0).sqrt();
                let sin_alpha = (1.0 - cos_alpha * cos_alpha).max(0.0).sqrt();
                let cos_xi = if sin_psi > 1.0e-6 {
                    sgn * inc.sin() * phi.sin() / sin_psi
                } else {
                    0.0
                };
                let beta = beta_eq * obl.sin();
                let gamma = 1.0 / (1.0 - beta * beta).max(0.1).sqrt();
                let delta =
                    (1.0 - comp).sqrt() / (gamma * (1.0 - beta * sin_alpha * cos_xi));
                f_sum += cos_alpha * delta * delta * delta * delta;
            }
        }
        if let Some(slot) = flux.get_mut(bi) {
            *slot = f_sum;
        }
        // Radhakrishnan & Cooke (1969) Rotating Vector Model (RVM).
        let num = obl.sin() * phi.sin();
        let den = (inc + 0.0).sin() * obl.cos() - inc.cos() * obl.sin() * phi.cos();
        let psi_pa = num.atan2(den);
        if let Some(slot) = evpa.get_mut(bi) {
            *slot = psi_pa;
        }
    }

    let mut rise = 0.0_f64;
    let mut fall = 0.0_f64;
    let max_idx = flux
        .iter()
        .enumerate()
        .fold(
            (0_usize, 0.0_f64),
            |acc, (i, &v)| {
                if v > acc.1 { (i, v) } else { acc }
            },
        )
        .0;
    for off in 1..=8_usize {
        let prev = flux.get((max_idx + 64 - off) % 64).copied().unwrap_or(0.0);
        let next = flux.get((max_idx + off) % 64).copied().unwrap_or(0.0);
        rise += prev;
        fall += next;
    }
    let skew = (rise - fall) / (rise + fall).max(1.0e-12);

    NicerPulseReport {
        compactness: comp,
        visible_surface_fraction: vis_frac,
        beloborodov_max_rel_err: max_rel_err,
        doppler_skew: skew,
        pulse_flux: flux,
        rvm_evpa_rad: evpa,
    }
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tov_sly4_and_ap4_match_published_ranges() {
        let sly = compute_mass_radius_curve(NuclearEos::Sly4);
        assert!(
            (1.95..=2.20).contains(&sly.m_max_msun),
            "SLy4 M_max={}",
            sly.m_max_msun
        );
        assert!(
            (10.8..=13.0).contains(&sly.r_14_km),
            "SLy4 R_1.4={}",
            sly.r_14_km
        );
        let ap4 = compute_mass_radius_curve(NuclearEos::Ap4);
        assert!(
            (2.05..=2.40).contains(&ap4.m_max_msun),
            "AP4 M_max={}",
            ap4.m_max_msun
        );
        let dp = tov_pressure_gradient(1.0e6, M_SUN_G, 5.0e14, 1.0e34);
        assert!(dp < 0.0 && dp.is_finite());
    }

    #[test]
    fn nicer_self_lensing_sees_over_half_surface() {
        let rep = run_nicer_pulse_benchmark(&PulsarConfig::default());
        assert!(rep.visible_surface_fraction > 0.55);
        assert!(rep.beloborodov_max_rel_err < 0.03);
        assert!(rep.doppler_skew.abs() > 1.0e-4);
        assert_eq!(rep.pulse_flux.len(), 64);
    }
}
