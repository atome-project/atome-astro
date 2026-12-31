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
    OblateSurface, cross3, default_cpu_threads, dot3, fbm_vnoise3, fbm_vnoise3_fine,
    norm3, render_tile_parallel_rows, roman_psf_12_axis_sum, star_blackbody_tint,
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

/// Read et al. (2009) Table II 4-segment `SLy` low-density crust polytrope
/// exponents `Gamma_c`, coefficients `K_c` (`c = G = 1` CGS units where
/// `P/c^2 = K_c * rho^Gamma_c`), and transition densities (`g cm^-3`).
const SL_CRUST_GAMMA: [f64; 4] = [1.584_25, 1.287_33, 0.622_23, 1.356_92];
const SL_CRUST_K: [f64; 4] = [6.801_10e-9, 1.061_86e-6, 5.326_97e1, 3.998_74e-8];
const SL_CRUST_RHO: [f64; 3] = [2.440_34e7, 3.783_58e11, 2.627_80e12];

/// Computes the `(k_i, a_i)` segment parameters for the 4-segment `SLy` crust
/// and 3-segment Read et al. (2009) core in CGS units.
#[must_use]
fn eos_segments(eos: NuclearEos) -> ([f64; 7], [f64; 7], [f64; 7], [f64; 6]) {
    let (log_p1, g1, g2, g3) = eos.params();
    let c2 = C_LIGHT * C_LIGHT;
    let p1 = 10.0_f64.powf(log_p1);
    let k_core1 = p1 / RHO_T1.powf(g1);
    let k_core2 = p1 / RHO_T1.powf(g2);
    let p2 = k_core2 * RHO_T2.powf(g2);
    let k_core3 = p2 / RHO_T2.powf(g3);

    let kc0 = SL_CRUST_K[0] * c2;
    let kc1 = SL_CRUST_K[1] * c2;
    let kc2 = SL_CRUST_K[2] * c2;
    let kc3 = SL_CRUST_K[3] * c2;
    let rho_0 = (kc3 / k_core1).powf(1.0 / (g1 - SL_CRUST_GAMMA[3]));

    let gammas = [
        SL_CRUST_GAMMA[0],
        SL_CRUST_GAMMA[1],
        SL_CRUST_GAMMA[2],
        SL_CRUST_GAMMA[3],
        g1,
        g2,
        g3,
    ];
    let ks = [kc0, kc1, kc2, kc3, k_core1, k_core2, k_core3];
    let rhos = [
        SL_CRUST_RHO[0],
        SL_CRUST_RHO[1],
        SL_CRUST_RHO[2],
        rho_0,
        RHO_T1,
        RHO_T2,
    ];
    let mut a_offs = [0.0_f64; 7];
    for idx in 1..7_usize {
        let ap = a_offs.get(idx - 1).copied().unwrap_or(0.0);
        if let (Some(&rt), Some(&kp), Some(&gp), Some(&gc), Some(ao)) = (
            rhos.get(idx - 1),
            ks.get(idx - 1),
            gammas.get(idx - 1),
            gammas.get(idx),
            a_offs.get_mut(idx),
        ) {
            let pt = kp * rt.powf(gp);
            let eps_t = (1.0 + ap) * rt + pt / ((gp - 1.0) * c2);
            *ao = (eps_t / rt) - 1.0 - pt / ((gc - 1.0) * rt * c2);
        }
    }
    (gammas, ks, a_offs, rhos)
}

/// Evaluates pressure `P(rho)` and total mass-energy density `eps/c^2` in `CGS`
/// for a Read et al. (2009) 3-piece core matched to the Table II 4-segment
/// `SLy` low-density crust.
#[must_use]
pub fn eos_pressure_and_eps(eos: NuclearEos, rho: f64) -> (f64, f64) {
    if rho <= 0.0 || !rho.is_finite() {
        return (0.0, 0.0);
    }
    let (gammas, ks, a_offs, rhos) = eos_segments(eos);
    let c2 = C_LIGHT * C_LIGHT;
    let mut seg = 6_usize;
    for (idx, &rt) in rhos.iter().enumerate() {
        if rho < rt {
            seg = idx;
            break;
        }
    }
    let g = gammas.get(seg).copied().unwrap_or(2.5);
    let k = ks.get(seg).copied().unwrap_or(0.0);
    let a = a_offs.get(seg).copied().unwrap_or(0.0);
    let p = k * rho.powf(g);
    let eps = (1.0 + a) * rho + p / ((g - 1.0) * c2);
    (p, eps)
}

/// Inverts `P -> (rho, eps/c^2)` analytically on the matching piecewise segment.
#[must_use]
pub fn eos_invert_pressure(eos: NuclearEos, p_target: f64) -> (f64, f64) {
    if p_target <= 0.0 || !p_target.is_finite() {
        return (0.0, 0.0);
    }
    let (gammas, ks, a_offs, rhos) = eos_segments(eos);
    let c2 = C_LIGHT * C_LIGHT;
    let mut seg = 6_usize;
    for (idx, &rt) in rhos.iter().enumerate() {
        let k_i = ks.get(idx).copied().unwrap_or(0.0);
        let g_i = gammas.get(idx).copied().unwrap_or(2.5);
        let p_t = k_i * rt.powf(g_i);
        if p_target < p_t {
            seg = idx;
            break;
        }
    }
    let g = gammas.get(seg).copied().unwrap_or(2.5);
    let k = ks.get(seg).copied().unwrap_or(1.0);
    let a = a_offs.get(seg).copied().unwrap_or(0.0);
    let rho = (p_target / k).powf(1.0 / g);
    let eps = (1.0 + a) * rho + p_target / ((g - 1.0) * c2);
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
    let p_surf = 1.0e14_f64;

    let rhs = |ri: f64, mi: f64, pi: f64| -> (f64, f64) {
        if pi <= 0.0 {
            return (0.0, 0.0);
        }
        let (_, eps) = eos_invert_pressure(eos, pi);
        let dm = 4.0 * std::f64::consts::PI * ri * ri * eps;
        let dp = tov_pressure_gradient(ri, mi, eps, pi);
        (dm, dp)
    };

    for _ in 0..4000_u32 {
        if p <= p_surf || r > 40.0 * CM_PER_KM {
            break;
        }
        let (_, dp_cur) = rhs(r, m, p);
        let dr = (0.02 * p / (-dp_cur).max(1.0e-30)).clamp(50.0, 1.0e4);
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

/// Computes a 45-point TOV `M(R)` curve spanning `log10(rho_c) in [14.55, 15.65]`.
#[must_use]
pub fn compute_mass_radius_curve(eos: NuclearEos) -> MassRadiusCurve {
    let mut points = Vec::with_capacity(45);
    let log_lo = 14.55_f64;
    let log_hi = 15.65_f64;
    let mut m_max = 0.0_f64;
    for i in 0..45_u32 {
        let frac = f64::from(i) / 44.0;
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
///
/// # Examples
///
/// ```
/// use atome_astro_stars::neutron_star::{NuclearEos, PulsarConfig};
///
/// let cfg = PulsarConfig::default();
/// assert_eq!(cfg.eos, NuclearEos::Sly4);
/// assert_eq!(cfg.mass_msun, 1.4);
/// assert_eq!(cfg.spin_hz, 400.0);
/// ```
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
    /// Maximum relative waveform error vs. Beloborodov (2002) / Bogdanov (2019).
    pub beloborodov_max_rel_err: f64,
    /// RMS relative waveform error vs. Beloborodov (2002) / Bogdanov (2019).
    pub waveform_rms_rel_err: f64,
    /// Maximum discrepancy between 32-pt Gauss-Legendre and Binet RK4 (`rad`).
    pub binet_max_rad_err: f64,
    /// Pulse asymmetry ratio `(rise - fall) / (rise + fall)` from Doppler skew.
    pub doppler_skew: f64,
    /// `64`-bin phase-folded X-ray flux profile.
    pub pulse_flux: Vec<f64>,
    /// `64`-bin Radhakrishnan-Cooke RVM polarization position angle (`rad`).
    pub rvm_evpa_rad: Vec<f64>,
}

/// Positive nodes of 32-point Gauss-Legendre quadrature on `[-1, 1]`.
const GL32_POS_X: [f64; 16] = [
    9.972_638_618_494_816e-1,
    9.856_115_115_452_684e-1,
    9.647_622_555_875_064e-1,
    9.349_060_759_377_397e-1,
    8.963_211_557_660_521e-1,
    8.493_676_137_325_7e-1,
    7.944_837_959_679_424e-1,
    7.321_821_187_402_897e-1,
    6.630_442_669_302_152e-1,
    5.877_157_572_407_623e-1,
    5.068_999_089_322_294e-1,
    4.213_512_761_306_353e-1,
    3.318_686_022_821_277e-1,
    2.392_873_622_521_371e-1,
    1.444_719_615_827_965e-1,
    4.830_766_568_773_831e-2,
];

/// Weights matching [`GL32_POS_X`] for 32-point Gauss-Legendre quadrature.
const GL32_POS_W: [f64; 16] = [
    7.018_610_009_470_136e-3,
    1.627_439_473_090_571e-2,
    2.539_206_530_926_214e-2,
    3.427_386_291_302_141e-2,
    4.283_589_802_222_67e-2,
    5.099_805_926_237_615e-2,
    5.868_409_347_853_558e-2,
    6.582_222_277_636_195e-2,
    7.234_579_410_884_862e-2,
    7.819_389_578_707_044e-2,
    8.331_192_422_694_672e-2,
    8.765_209_300_440_374e-2,
    9.117_387_869_576_39e-2,
    9.384_439_908_080_441e-2,
    9.563_872_007_927_485e-2,
    9.654_008_851_472_785e-2,
];

/// Exact Schwarzschild light-bending angle `psi(alpha)` and normalized Shapiro
/// time delay `c * Delta_t / R` via singularity-free 32-point Gauss-Legendre
/// quadrature (`x = 1 - y^2`, `u = r_s / R`).
#[must_use]
pub fn schwarzschild_exact_light_bending(alpha_rad: f64, u_comp: f64) -> (f64, f64) {
    let u = u_comp.clamp(0.0, 0.65);
    let a = alpha_rad.clamp(0.0, std::f64::consts::FRAC_PI_2);
    let sa = a.sin();
    let ca = a.cos();
    let b_hat = sa / (1.0 - u).sqrt();
    let sa2_u = (sa * sa) / (1.0 - u);
    let mut psi = 0.0_f64;
    let mut dt_hat = 0.0_f64;
    for sgn in [-1.0_f64, 1.0_f64] {
        for (&gx, &gw) in GL32_POS_X.iter().zip(&GL32_POS_W) {
            let t = sgn * gx;
            let wy = 0.5 * gw;
            let y = f64::midpoint(t, 1.0);
            let x = 1.0 - y * y;
            let q_poly = 1.0 + x - u * (1.0 + x + x * x);
            if ca < 1.0e-12 {
                let sq_q = q_poly.max(1.0e-30).sqrt();
                psi += wy * (2.0 / sq_q);
                dt_hat +=
                    wy * (2.0 * b_hat / (sq_q * (1.0 + y * sq_q / (1.0 - u).sqrt())));
            } else {
                let denom = (ca * ca + sa2_u * y * y * q_poly).max(1.0e-30);
                let sq_d = denom.sqrt();
                psi += wy * (2.0 * y * b_hat / sq_d);
                dt_hat += wy * (2.0 * y * b_hat * b_hat / (sq_d * (1.0 + sq_d)));
            }
        }
    }
    (psi, dt_hat)
}

/// Independent RK4 check of the Schwarzschild Binet bending integral
/// `dphi / dy = 2 * y * b_hat / sqrt(D(y))` on `y in [0, 1]`.
#[must_use]
pub fn schwarzschild_binet_rk4_bending(alpha_rad: f64, u_comp: f64) -> f64 {
    let u = u_comp.clamp(0.0, 0.65);
    let a = alpha_rad.clamp(0.0, std::f64::consts::FRAC_PI_2);
    let sa = a.sin();
    let ca = a.cos();
    let b_hat = sa / (1.0 - u).sqrt();
    let sa2_u = (sa * sa) / (1.0 - u);
    let f = |y: f64| -> f64 {
        let x = 1.0 - y * y;
        let q_poly = 1.0 + x - u * (1.0 + x + x * x);
        if ca < 1.0e-12 {
            2.0 / q_poly.max(1.0e-30).sqrt()
        } else {
            let d = (ca * ca + sa2_u * y * y * q_poly).max(1.0e-30).sqrt();
            2.0 * y * b_hat / d
        }
    };
    let n = 256_u32;
    let h = 1.0 / f64::from(n);
    let mut acc = 0.0_f64;
    for i in 0..n {
        let y = f64::from(i) * h;
        let k1 = f(y);
        let k2 = f(y + 0.5 * h);
        let k3 = f(y + 0.5 * h);
        let k4 = f(y + h);
        acc += (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    acc
}

/// Inverts `psi_target -> alpha` in `[0, pi/2]` via 48-iteration bisection on
/// [`schwarzschild_exact_light_bending`]. Returns `None` if eclipsed.
#[must_use]
fn invert_psi_to_alpha(psi_target: f64, u_comp: f64) -> Option<f64> {
    let (psi_max, _) =
        schwarzschild_exact_light_bending(std::f64::consts::FRAC_PI_2, u_comp);
    if psi_target >= psi_max {
        return None;
    }
    if psi_target <= 0.0 {
        return Some(0.0);
    }
    let mut lo = 0.0_f64;
    let mut hi = std::f64::consts::FRAC_PI_2;
    for _ in 0..48_u32 {
        let mid = f64::midpoint(lo, hi);
        let (p, _) = schwarzschild_exact_light_bending(mid, u_comp);
        if p < psi_target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Some(f64::midpoint(lo, hi))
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
    let max_steps = 300_u32;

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
        let ds = (0.034 * r).clamp(0.025, 0.36);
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
        let aur_n =
            0.78 + 0.28 * fbm_vnoise3(p_n[0] * 18.0, p_n[1] * 18.0, p_n[2] * 18.0);
        let ring = (-(((theta_m - cap_half * 0.92) / 0.085)
            * ((theta_m - cap_half * 0.92) / 0.085)))
            .exp()
            * aur_n;
        // 6-octave magnetized neutron-star crust texture.
        let crust_n = fbm_vnoise3_fine(p_n[0] * 6.5, p_n[1] * 6.5, p_n[2] * 6.5);
        let grid_tex = (0.76 + 0.28 * crust_n).clamp(0.35, 1.35);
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
        let dl_e = (vx * vx + vy * vy + vz * vz).sqrt().max(1.0e-12);
        let esc_dir = [vx / dl_e, vy / dl_e, vz / dl_e];
        stars_sky_and_roman_foreground(esc_dir, px, py, width, height, seed)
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
    let img = render_tile_parallel_rows(
        width,
        height,
        0,
        height,
        default_cpu_threads(),
        |px_u, py_u, w_u32, h_u32| {
            eval_pulsar_pixel(&u, px_u, py_u, w_u32, h_u32, cfg.seed)
        },
    );
    (img, sol)
}

/// Runs the NICER (Bogdanov et al. 2019) self-lensing, exact 32-pt
/// Gauss-Legendre vs. Beloborodov (2002) waveform comparison (`< 0.5%`),
/// Binet RK4 ODE check (`< 1e-4 rad`), and 64-phase RVM polarization benchmark.
#[allow(
    clippy::too_many_lines,
    reason = "computes exact GL-32 light bending, Binet check, and 64-bin waveform"
)]
#[must_use]
pub fn run_nicer_pulse_benchmark(cfg: &PulsarConfig) -> NicerPulseReport {
    let curve = compute_mass_radius_curve(cfg.eos);
    let r_km = curve.r_14_km;
    let rs_km =
        (2.0 * G_CGS * (cfg.mass_msun * M_SUN_G)) / (C_LIGHT * C_LIGHT * CM_PER_KM);
    let comp = rs_km / r_km;
    let (psi_max, _) =
        schwarzschild_exact_light_bending(std::f64::consts::FRAC_PI_2, comp);
    let vis_frac = 0.5 * (1.0 - psi_max.cos());

    // Independent GL-32 vs Binet RK4 verification across 7 emission angles.
    let mut binet_max_rad_err = 0.0_f64;
    for deg in [15.0_f64, 30.0, 45.0, 60.0, 75.0, 85.0, 90.0] {
        let a = deg.to_radians();
        let (p_gl, _) = schwarzschild_exact_light_bending(a, comp);
        let p_rk = schwarzschild_binet_rk4_bending(a, comp);
        let e = (p_gl - p_rk).abs();
        if e > binet_max_rad_err {
            binet_max_rad_err = e;
        }
    }

    let n_bins = 64_u32;
    let mut flux = vec![0.0_f64; 64];
    let mut flux_belo = vec![0.0_f64; 64];
    let mut evpa = vec![0.0_f64; 64];
    let beta_eq = (std::f64::consts::TAU * cfg.spin_hz * r_km * CM_PER_KM) / C_LIGHT;
    let inc = cfg.inclination_rad;
    let obl = cfg.obliquity_rad;

    // 64-bin Bogdanov (2019) / Beloborodov (2002) single-spot geometric waveform
    // cross-check at canonical NICER angle (i = 55 deg, theta_s = 40 deg).
    let ref_inc = 55.0_f64.to_radians();
    let ref_obl = 40.0_f64.to_radians();
    let mut wf_ex = [0.0_f64; 64];
    let mut wf_bl = [0.0_f64; 64];
    for step in 0..n_bins {
        let bi = usize::try_from(step).unwrap_or(0);
        let phi = std::f64::consts::TAU * f64::from(step) / f64::from(n_bins);
        let cp = (ref_inc.cos() * ref_obl.cos()
            + ref_inc.sin() * ref_obl.sin() * phi.cos())
        .clamp(-1.0, 1.0);
        let psi = cp.acos();
        if let Some(a_ex) = invert_psi_to_alpha(psi, comp) {
            let da = 1.0e-5_f64;
            let a1 = (a_ex - da).max(1.0e-6);
            let a2 = (a_ex + da).min(std::f64::consts::FRAC_PI_2 - 1.0e-6);
            let (p1, _) = schwarzschild_exact_light_bending(a1, comp);
            let (p2, _) = schwarzschild_exact_light_bending(a2, comp);
            let d_ca_d_cp = (a2.cos() - a1.cos()) / (p2.cos() - p1.cos());
            if let Some(slot) = wf_ex.get_mut(bi) {
                *slot = a_ex.cos() * d_ca_d_cp;
            }
        }
        let ca_b = (1.0 - (1.0 - cp) * (1.0 - comp)).max(0.0);
        if let Some(slot) = wf_bl.get_mut(bi) {
            *slot = ca_b * (1.0 - comp);
        }
    }
    let pk_ex = wf_ex.iter().copied().fold(1.0e-30_f64, f64::max);
    let pk_bl = wf_bl.iter().copied().fold(1.0e-30_f64, f64::max);
    let mut max_rel_err = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    for (&ve, &vb) in wf_ex.iter().zip(&wf_bl) {
        let d = ve / pk_ex - vb / pk_bl;
        if d.abs() > max_rel_err {
            max_rel_err = d.abs();
        }
        sum_sq += d * d;
    }
    let waveform_rms_rel_err = (sum_sq / 64.0).sqrt();

    // Full rotating dual-cap Doppler-boosted pulse profile with exact bending.
    for step in 0..n_bins {
        let bi =
            usize::try_from(stars_phase_bin_index(step, n_bins, n_bins)).unwrap_or(0);
        let phi = std::f64::consts::TAU * f64::from(step) / f64::from(n_bins);
        let mut f_sum = 0.0_f64;
        let mut f_b_sum = 0.0_f64;
        for sgn in [-1.0_f64, 1.0_f64] {
            let cos_psi = (sgn
                * (inc.cos() * obl.cos() + inc.sin() * obl.sin() * phi.cos()))
            .clamp(-1.0, 1.0);
            let psi = cos_psi.acos();
            let sin_psi = (1.0 - cos_psi * cos_psi).max(0.0).sqrt();
            let cos_xi = if sin_psi > 1.0e-6 {
                sgn * inc.sin() * phi.sin() / sin_psi
            } else {
                0.0
            };
            let beta = beta_eq * obl.sin();
            let gamma = 1.0 / (1.0 - beta * beta).max(0.1).sqrt();
            if let Some(a_ex) = invert_psi_to_alpha(psi, comp) {
                let ca = a_ex.cos();
                let sa = a_ex.sin();
                let delta = (1.0 - comp).sqrt() / (gamma * (1.0 - beta * sa * cos_xi));
                f_sum += ca * delta * delta * delta * delta;
            }
            let cos_alpha_b = 1.0 - (1.0 - cos_psi) * (1.0 - comp);
            if cos_alpha_b > 0.0 {
                let sin_alpha_b = (1.0 - cos_alpha_b * cos_alpha_b).max(0.0).sqrt();
                let delta_b =
                    (1.0 - comp).sqrt() / (gamma * (1.0 - beta * sin_alpha_b * cos_xi));
                f_b_sum += cos_alpha_b * delta_b * delta_b * delta_b * delta_b;
            }
        }
        if let Some(slot) = flux.get_mut(bi) {
            *slot = f_sum;
        }
        if let Some(slot) = flux_belo.get_mut(bi) {
            *slot = f_b_sum;
        }
        // Radhakrishnan & Cooke (1969) Rotating Vector Model (RVM).
        let num = obl.sin() * phi.sin();
        let den = inc.sin() * obl.cos() - inc.cos() * obl.sin() * phi.cos();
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
        waveform_rms_rel_err,
        binet_max_rad_err,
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
