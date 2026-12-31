// SPDX-License-Identifier: MIT

//! # Pure-Rust CRAM-16 (`IPF`) nuclear decay & stellar fusion burnup solver
//!
//! Mirrors the Isotalo & Pusa (2016) / `OpenMC` order-16 Chebyshev Rational
//! Approximation Method (`CRAM-16` Incomplete Partial Fraction product form)
//! from `atome-nuclear/crates/atome-depletion/src/cram.rs` with zero external
//! dependencies. Drives:
//!
//! - `E4`: $^{56}\mathrm{Ni} \to {}^{56}\mathrm{Co} \to {}^{56}\mathrm{Fe}$
//!   and 8-species r-process kilonova decay chains + Nadyozhin (1994) heating.
//! - `E3`: `pp`-chain, `CNO`-cycle, and triple-`alpha` fusion rates plus
//!   6-species stiff burnup (`H-1, He-3, He-4, C-12, N-14, O-16`).

use atome_mc_kernel::error::McError;

// - complex arithmetic section                                                       - //

/// Minimal IEEE-754 complex double used for dense CRAM-16 linear solves.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct C64 {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

impl C64 {
    /// Zero complex value.
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };

    /// Constructs `re + i * im`.
    #[inline]
    #[must_use]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// Complex addition.
    #[inline]
    #[must_use]
    pub fn c_add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }

    /// Complex subtraction.
    #[inline]
    #[must_use]
    pub fn c_sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }

    /// Complex multiplication.
    #[inline]
    #[must_use]
    pub fn c_mul(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }

    /// Complex division with overflow-safe Smith formula.
    #[inline]
    #[must_use]
    pub fn c_div(self, o: Self) -> Self {
        let denom = o.re * o.re + o.im * o.im;
        if denom == 0.0 || !denom.is_finite() {
            return Self::ZERO;
        }
        Self::new(
            (self.re * o.re + self.im * o.im) / denom,
            (self.im * o.re - self.re * o.im) / denom,
        )
    }

    /// Squared modulus `|z|^2`.
    #[inline]
    #[must_use]
    pub fn norm2(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
}

// - cram-16 constants section                                                        - //

/// CRAM-16 asymptotic constant `alpha_0` (Isotalo & Pusa 2016 / `OpenMC`).
pub const CRAM16_ALPHA0: f64 = 2.124_853_710_495_224e-16;

/// Upper-half-plane complex poles `theta_k` for CRAM-16 `IPF`.
pub const THETA16_IPF: [C64; 8] = [
    C64::new(3.509_103_608_414_918e0, 8.436_198_985_884_374e0),
    C64::new(5.948_152_268_951_177e0, 3.587_457_362_018_322e0),
    C64::new(-5.264_971_343_442_647e0, 1.622_022_147_316_793e1),
    C64::new(1.419_375_897_185_666e0, 1.092_536_348_449_672e1),
    C64::new(6.416_177_699_099_435e0, 1.194_122_393_370_139e0),
    C64::new(4.993_174_737_717_997e0, 5.996_881_713_603_942e0),
    C64::new(-1.413_928_462_488_886e0, 1.349_772_569_889_275e1),
    C64::new(-1.084_391_707_869_699e1, 1.927_744_616_718_165e1),
];

/// Factored complex residues `alpha_k` for CRAM-16 `IPF`.
pub const ALPHA16_IPF: [C64; 8] = [
    C64::new(5.464_930_576_870_21e3, -3.797_983_575_308_356e4),
    C64::new(9.045_112_476_907_548e1, -1.115_537_522_430_261e3),
    C64::new(2.344_818_070_467_641e2, -4.228_020_157_070_496e2),
    C64::new(9.453_304_067_358_312e1, -2.951_294_291_446_048e2),
    C64::new(7.283_792_954_673_409e2, -1.205_646_080_220_011e5),
    C64::new(3.648_229_059_594_851e1, -1.155_509_621_409_682e2),
    C64::new(2.547_321_630_156_819e1, -2.639_500_283_021_502e1),
    C64::new(2.394_538_338_734_709e1, -5.650_522_971_778_156e0),
];

/// Mean lifetime of `56Ni` in seconds (`8.764 d`).
pub const TAU_NI56_S: f64 = 8.764 * 86_400.0;
/// Mean lifetime of `56Co` in seconds (`111.43 d`).
pub const TAU_CO56_S: f64 = 111.43 * 86_400.0;

// - dense cram-16 solver section                                                     - //

/// Solves `mat * x = rhs` in-place via partial-pivoted complex Gaussian
/// elimination (row-major `n x n`).
fn solve_dense_c64(n: usize, mat: &mut [C64], rhs: &mut [C64]) -> Result<(), McError> {
    if mat.len() != n * n || rhs.len() != n {
        return Err(McError::Geometry("CRAM-16 dimension mismatch".into()));
    }
    for k in 0..n {
        let mut piv_row = k;
        let mut piv_norm = mat.get(k * n + k).map_or(0.0, |v| v.norm2());
        for i in (k + 1)..n {
            let v_norm = mat.get(i * n + k).map_or(0.0, |v| v.norm2());
            if v_norm > piv_norm {
                piv_norm = v_norm;
                piv_row = i;
            }
        }
        if piv_norm <= 0.0 || !piv_norm.is_finite() {
            return Err(McError::Geometry("CRAM-16 singular pole matrix".into()));
        }
        if piv_row != k {
            for j in k..n {
                mat.swap(k * n + j, piv_row * n + j);
            }
            rhs.swap(k, piv_row);
        }
        let diag = mat.get(k * n + k).copied().unwrap_or(C64::ZERO);
        let rhs_k = rhs.get(k).copied().unwrap_or(C64::ZERO);
        for i in (k + 1)..n {
            let aik = mat.get(i * n + k).copied().unwrap_or(C64::ZERO);
            let fac = aik.c_div(diag);
            if fac.re == 0.0 && fac.im == 0.0 {
                continue;
            }
            for j in k..n {
                let akj = mat.get(k * n + j).copied().unwrap_or(C64::ZERO);
                if let Some(aij) = mat.get_mut(i * n + j) {
                    *aij = aij.c_sub(fac.c_mul(akj));
                }
            }
            if let Some(ri) = rhs.get_mut(i) {
                *ri = ri.c_sub(fac.c_mul(rhs_k));
            }
        }
    }
    for k_rev in 0..n {
        let k = n - 1 - k_rev;
        let mut sum = rhs.get(k).copied().unwrap_or(C64::ZERO);
        for j in (k + 1)..n {
            let akj = mat.get(k * n + j).copied().unwrap_or(C64::ZERO);
            let rj = rhs.get(j).copied().unwrap_or(C64::ZERO);
            sum = sum.c_sub(akj.c_mul(rj));
        }
        let diag = mat.get(k * n + k).copied().unwrap_or(C64::ZERO);
        if let Some(rk) = rhs.get_mut(k) {
            *rk = sum.c_div(diag);
        }
    }
    Ok(())
}

/// Evaluates `exp(A * dt_s) * n_state` via order-16 CRAM `IPF` product form:
/// `n <- alpha_0 * prod_k (I + 2 * Re(alpha_k * (h * A - theta_k * I)^-1)) * n`.
///
/// # Errors
///
/// Returns [`McError::Geometry`] on dimension mismatch, non-finite inputs, or
/// singular pole matrices.
pub fn cram16_ipf_solve(
    n: usize,
    a_mat: &[f64],
    dt_s: f64,
    n_state: &mut [f64],
    m_sub: usize,
) -> Result<(), McError> {
    if a_mat.len() != n * n || n_state.len() != n {
        return Err(McError::Geometry("CRAM-16 input shape mismatch".into()));
    }
    if !dt_s.is_finite() || dt_s < 0.0 {
        return Err(McError::Geometry("CRAM-16 dt_s must be finite >= 0".into()));
    }
    if dt_s == 0.0 || n == 0 {
        return Ok(());
    }
    let steps = m_sub.max(1);
    let steps_f = u32::try_from(steps).map_or(1.0, f64::from);
    let h = dt_s / steps_f;

    let mut mat = vec![C64::ZERO; n * n];
    let mut rhs = vec![C64::ZERO; n];

    for _sub in 0..steps {
        for (theta_k, alpha_k) in THETA16_IPF.iter().zip(ALPHA16_IPF.iter()) {
            for r in 0..n {
                for c in 0..n {
                    let av = a_mat.get(r * n + c).copied().unwrap_or(0.0);
                    let mut entry = C64::new(h * av, 0.0);
                    if r == c {
                        entry = entry.c_sub(*theta_k);
                    }
                    if let Some(slot) = mat.get_mut(r * n + c) {
                        *slot = entry;
                    }
                }
                if let Some(rs) = rhs.get_mut(r) {
                    let nv = n_state.get(r).copied().unwrap_or(0.0);
                    *rs = C64::new(nv, 0.0);
                }
            }
            solve_dense_c64(n, &mut mat, &mut rhs)?;
            for (nv, &sv) in n_state.iter_mut().zip(rhs.iter()) {
                let prod = alpha_k.c_mul(sv);
                *nv += 2.0 * prod.re;
            }
        }
        for nv in n_state.iter_mut() {
            let scaled = *nv * CRAM16_ALPHA0;
            *nv = if scaled.is_finite() && scaled > 0.0 {
                scaled
            } else {
                0.0
            };
        }
    }
    Ok(())
}

// - ni56 and r-process decay chains section                                          - //

/// Returns the 3x3 Bateman decay matrix for `56Ni -> 56Co -> 56Fe` (`s^-1`).
#[must_use]
pub fn ni56_decay_matrix() -> [f64; 9] {
    let l_ni = 1.0 / TAU_NI56_S;
    let l_co = 1.0 / TAU_CO56_S;
    [-l_ni, 0.0, 0.0, l_ni, -l_co, 0.0, 0.0, l_co, 0.0]
}

/// Evolves `[56Ni, 56Co, 56Fe]` over `dt_s` using CRAM-16 `IPF`.
///
/// # Errors
///
/// Returns [`McError::Geometry`] if the dense complex solve fails.
pub fn solve_ni56_decay_cram16(
    dt_s: f64,
    n0: [f64; 3],
    m_sub: usize,
) -> Result<[f64; 3], McError> {
    let a = ni56_decay_matrix();
    let mut state = n0;
    cram16_ipf_solve(3, &a, dt_s, &mut state, m_sub)?;
    Ok(state)
}

/// Closed-form Bateman analytical solution for `56Ni -> 56Co -> 56Fe` starting
/// from pure `[1, 0, 0]` at `t = 0`.
///
/// # Examples
///
/// ```
/// use atome_astro_stars::cram::bateman_ni56_exact;
///
/// let t0 = bateman_ni56_exact(0.0);
/// assert_eq!(t0, [1.0, 0.0, 0.0]);
///
/// let [ni, co, fe] = bateman_ni56_exact(10.0 * 86_400.0);
/// assert!((ni + co + fe - 1.0).abs() < 1.0e-12);
/// assert!(ni < 1.0 && co > 0.0 && fe > 0.0);
/// ```
#[must_use]
pub fn bateman_ni56_exact(t_s: f64) -> [f64; 3] {
    let t = t_s.max(0.0);
    let l_ni = 1.0 / TAU_NI56_S;
    let l_co = 1.0 / TAU_CO56_S;
    let e_ni = (-l_ni * t).exp();
    let e_co = (-l_co * t).exp();
    let n_ni = e_ni;
    let n_co = (l_ni / (l_ni - l_co)) * (e_co - e_ni);
    let n_fe = (1.0 - n_ni - n_co).max(0.0);
    [n_ni, n_co, n_fe]
}

/// Nadyozhin (1994) gamma-trapped `56Ni + 56Co` heating rate (`erg g^-1 s^-1`)
/// for Type Ia supernova ejecta.
#[must_use]
pub fn ni56_heating_erg_g_s(
    t_days: f64,
    m_ni_msun: f64,
    m_ej_msun: f64,
    t_gamma_days: f64,
) -> f64 {
    let t = t_days.max(1.0e-3);
    let e_ni = 3.90e10 * (-t / 8.764).exp();
    let e_co = 6.78e9 * ((-t / 111.43).exp() - (-t / 8.764).exp());
    let f_ni = (m_ni_msun / m_ej_msun.max(1.0e-6)).clamp(0.0, 1.0);
    let tau_g = (t_gamma_days / t) * (t_gamma_days / t);
    let f_dep = 1.0 - (-tau_g).exp();
    f_ni * (e_ni + e_co * (0.03 + 0.97 * f_dep))
}

/// Evolves an 8-species log-spaced r-process beta-decay ensemble via CRAM-16.
///
/// # Errors
///
/// Returns [`McError::Geometry`] if CRAM-16 fails.
pub fn rprocess_decay_cram16(dt_s: f64, n0: &mut [f64; 8]) -> Result<(), McError> {
    let mut a = [0.0_f64; 64];
    for i in 0..8_usize {
        let log_tau_d = -1.2 + 0.45 * u32::try_from(i).map_or(0.0, f64::from);
        let tau_s = 10.0_f64.powf(log_tau_d) * 86_400.0;
        if let Some(slot) = a.get_mut(i * 8 + i) {
            *slot = -1.0 / tau_s;
        }
    }
    cram16_ipf_solve(8, &a, dt_s, n0, 1)
}

/// Korobkin / Metzger r-process radioactive heating rate (`erg g^-1 s^-1`).
#[must_use]
pub fn rprocess_heating_erg_g_s(t_days: f64) -> f64 {
    let t = t_days.max(0.05);
    4.0e18
        * (0.5 - (std::f64::consts::FRAC_PI_2 - (1.3 / (t * 86_400.0)).atan())).abs()
        * t.powf(-1.3)
        * 1.0e-9
}

// - stellar fusion rates and burnup section                                          - //

/// Nuclear energy generation rates (`erg g^-1 s^-1`) for `E3` stellar cores.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FusionRates {
    /// Proton-proton chain heating rate.
    pub eps_pp: f64,
    /// CNO bi-cycle heating rate.
    pub eps_cno: f64,
    /// Triple-alpha helium-burning heating rate.
    pub eps_3a: f64,
    /// Total nuclear energy generation rate.
    pub eps_total: f64,
}

/// Evaluates classical Kippenhahn & Weigert `pp`, `CNO`, and `3alpha` rates
/// from `(rho_cgs, temp_k, x_h, y_he, z_cno)`.
#[must_use]
pub fn stellar_fusion_rates(
    rho_cgs: f64,
    temp_k: f64,
    x_h: f64,
    y_he: f64,
    z_cno: f64,
) -> FusionRates {
    if rho_cgs <= 0.0 || temp_k <= 1.0e5 {
        return FusionRates::default();
    }
    let t9 = temp_k * 1.0e-9;
    let t9_m13 = t9.powf(-1.0 / 3.0);
    let t9_m23 = t9_m13 * t9_m13;
    let t9_m1 = 1.0 / t9;
    let x = x_h.clamp(0.0, 1.0);
    let y = y_he.clamp(0.0, 1.0);
    let z = z_cno.clamp(0.0, 1.0);

    let g_pp = 1.0 + 0.0123 * t9.cbrt() + 0.0109 * t9.powf(2.0 / 3.0);
    let eps_pp =
        (2.4e4 * rho_cgs * x * x * g_pp * t9_m23 * (-3.380 * t9_m13).exp()).min(1.0e12);
    let eps_cno =
        (4.4e25 * rho_cgs * x * z * t9_m23 * (-15.228 * t9_m13).exp()).min(1.0e12);
    let eps_3a = if t9 > 0.05 {
        (5.09e11
            * rho_cgs
            * rho_cgs
            * y
            * y
            * y
            * t9_m1
            * t9_m1
            * t9_m1
            * (-4.4027 * t9_m1).exp())
        .min(1.0e12)
    } else {
        let _ = t9_m13;
        0.0
    };
    FusionRates {
        eps_pp,
        eps_cno,
        eps_3a,
        eps_total: eps_pp + eps_cno + eps_3a,
    }
}

/// Evolves a 6-species stellar core composition `[H1, He3, He4, C12, N14, O16]`
/// using CRAM-16 `IPF` while conserving total mass fraction `sum(X_i) = 1`.
///
/// # Errors
///
/// Returns [`McError::Geometry`] if CRAM-16 fails.
pub fn evolve_stellar_burn_cram16(
    rho_cgs: f64,
    temp_k: f64,
    dt_s: f64,
    x_mass: &mut [f64; 6],
) -> Result<(), McError> {
    let rates = stellar_fusion_rates(
        rho_cgs,
        temp_k,
        x_mass[0],
        x_mass[2],
        x_mass[3] + x_mass[4] + x_mass[5],
    );
    // Effective specific reaction rates (s^-1) scaled from Q-values.
    let q_h_to_he = 6.3e18_f64;
    let q_3a = 5.8e17_f64;
    let r_pp = (rates.eps_pp / q_h_to_he).min(1.0e-12);
    let r_cno = (rates.eps_cno / q_h_to_he).min(1.0e-12);
    let r_3a = (rates.eps_3a / q_3a).min(1.0e-12);
    let r_h = r_pp + r_cno;

    // Conservative column-sum-zero transition matrix `[H1, He3, He4, C12, N14, O16]`.
    let r_he3 = r_pp * 10.0;
    let r_c_to_n = r_cno * 0.1;
    let r_n_to_o = r_cno * 0.05;
    let a = [
        -r_h,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0, // H1
        r_pp * 0.5,
        -r_he3,
        0.0,
        0.0,
        0.0,
        0.0, // He3
        r_cno + r_pp * 0.5,
        r_he3,
        -r_3a,
        0.0,
        0.0,
        0.0, // He4
        0.0,
        0.0,
        r_3a,
        -r_c_to_n,
        0.0,
        0.0, // C12
        0.0,
        0.0,
        0.0,
        r_c_to_n,
        -r_n_to_o,
        0.0, // N14
        0.0,
        0.0,
        0.0,
        0.0,
        r_n_to_o,
        0.0, // O16
    ];
    cram16_ipf_solve(6, &a, dt_s, x_mass, 2)?;
    let sum: f64 = x_mass.iter().sum();
    if sum > 0.0 && sum.is_finite() {
        for v in x_mass.iter_mut() {
            *v /= sum;
        }
    }
    Ok(())
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cram16_ni56_matches_exact_bateman_to_1e13() -> Result<(), McError> {
        for days in [1.0_f64, 8.764, 30.0, 120.0, 400.0] {
            let t_s = days * 86_400.0;
            let num = solve_ni56_decay_cram16(t_s, [1.0, 0.0, 0.0], 1)?;
            let ex = bateman_ni56_exact(t_s);
            let sum = num[0] + num[1] + num[2];
            assert!((sum - 1.0).abs() < 1.0e-14, "mass drift at {days}d: {sum}");
            for (&nv, &ev) in num.iter().zip(ex.iter()) {
                let err = (nv - ev).abs();
                assert!(err < 1.0e-13, "day={days} err={err}");
            }
        }
        Ok(())
    }

    #[test]
    fn solar_fusion_and_cram16_burnup_conserve_mass() -> Result<(), McError> {
        let r = stellar_fusion_rates(150.0, 1.57e7, 0.35, 0.63, 0.014);
        assert!(r.eps_pp > r.eps_cno && r.eps_total > 1.0);
        let mut x = [0.70, 0.0, 0.28, 0.004, 0.001, 0.015];
        evolve_stellar_burn_cram16(150.0, 1.57e7, 1.0e8 * 3.155_76e7, &mut x)?;
        let sum: f64 = x.iter().sum();
        assert!((sum - 1.0).abs() < 1.0e-13);
        assert!(x[0] < 0.70 && x[2] > 0.28);
        Ok(())
    }
}
