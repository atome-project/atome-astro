// SPDX-License-Identifier: MIT

//! # Black-hole quantitative external oracles (Phase 2.2)
//!
//! Runs the two pre-registered black-hole validation oracles defined in
//! `doc/VALIDATION-THRESHOLDS.md`:
//!
//! 1. **Bardeen (1973) D-shaped shadow contour** (`a* = 0.0, 0.5, 0.9, 0.998`,
//!    32 polar angles, `r_cam = 1e5 M`, target `max_rel_err < 1e-4`).
//! 2. **EHT Gold (2020) / `ipole` polarized cross-benchmark** (`86, 230, 345`
//!    GHz flux, ring diameter & FWHM width, `|m|_net`, `v_net`, complex `beta_2`,
//!    Penrose-Walker conservation `< 1e-7`, analytic Faraday rotation).

use crate::kerr::{
    KerrMetric, bardeen_shadow_contour, find_kerr_shadow_radius_asymptotic,
};
use crate::pol::{EhtGoldBenchReport, run_eht_gold_2020_benchmark};
use atome_mc_kernel::error::McError;

// - bardeen shadow oracle section                                                    - //

/// Summary for one spin in the Bardeen (1973) shadow-contour oracle.
#[derive(Debug, Clone, Copy)]
pub struct BardeenSpinSummary {
    /// Dimensionless Kerr spin `a*`.
    pub spin: f64,
    /// Number of polar angles checked.
    pub n_angles: usize,
    /// Maximum relative radial discrepancy `|R_num - R_exact| / R_exact`.
    pub max_rel_err: f64,
    /// RMS relative radial discrepancy.
    pub rms_rel_err: f64,
    /// Prograde equatorial edge `(alpha_min)` in `M`.
    pub alpha_left_m: f64,
    /// Retrograde equatorial edge `(alpha_max)` in `M`.
    pub alpha_right_m: f64,
    /// `true` when `max_rel_err < 1e-4`.
    pub passed: bool,
}

/// Interpolates the exact analytic Bardeen shadow radius along polar angle
/// `phi` (around the origin) from a densely sampled contour.
#[must_use]
fn bardeen_exact_radius_at_angle(contour: &[(f64, f64)], phi: f64) -> f64 {
    let dir_x = phi.cos();
    let dir_y = phi.sin();
    let mut best_dot = -2.0_f64;
    let mut best_r = 0.0_f64;
    let n = contour.len();
    for i in 0..n {
        let (x0, y0) = contour.get(i).copied().unwrap_or((0.0, 0.0));
        let (x1, y1) = contour.get((i + 1) % n).copied().unwrap_or((0.0, 0.0));
        let dx = x1 - x0;
        let dy = y1 - y0;
        // Solve p0 + t*(p1 - p0) = r * d with r >= 0, t in [0, 1].
        let det = dx * (-dir_y) - dy * (-dir_x);
        if det.abs() > 1.0e-15 {
            let rhs_x = -x0;
            let rhs_y = -y0;
            let t = (rhs_x * (-dir_y) - rhs_y * (-dir_x)) / det;
            let r = (dx * rhs_y - dy * rhs_x) / det;
            if (-1.0e-9..=1.0 + 1.0e-9).contains(&t) && r > 0.0 {
                return r;
            }
        }
        let r0 = x0.hypot(y0);
        if r0 > 1.0e-12 {
            let dp = (x0 * dir_x + y0 * dir_y) / r0;
            if dp > best_dot {
                best_dot = dp;
                best_r = r0;
            }
        }
    }
    best_r
}

/// Runs the Bardeen (1973) equatorial shadow oracle across
/// `a* = [0.0, 0.5, 0.9, 0.998]`.
#[must_use]
pub fn run_bardeen_shadow_oracle(n_angles: usize) -> Vec<BardeenSpinSummary> {
    let spins = [0.0_f64, 0.5, 0.9, 0.998];
    let inc = std::f64::consts::FRAC_PI_2;
    let na = n_angles.max(8);
    let mut out = Vec::with_capacity(spins.len());
    for &spin in &spins {
        let Ok(metric) = KerrMetric::new(1.0, spin) else {
            continue;
        };
        let contour = bardeen_shadow_contour(spin, inc, 4096);
        let mut max_rel = 0.0_f64;
        let mut sum_sq = 0.0_f64;
        let mut alpha_left = 0.0_f64;
        let mut alpha_right = 0.0_f64;
        for k in 0..na {
            let phi = std::f64::consts::TAU * u32::try_from(k).map_or(0.0, f64::from)
                / u32::try_from(na).map_or(1.0, f64::from);
            let r_num = find_kerr_shadow_radius_asymptotic(&metric, phi, inc);
            let r_ex = bardeen_exact_radius_at_angle(&contour, phi);
            let rel = (r_num - r_ex).abs() / r_ex.max(1.0e-12);
            if rel > max_rel {
                max_rel = rel;
            }
            sum_sq += rel * rel;
            if k == 0 {
                alpha_right = r_num;
            }
            if k * 2 == na {
                alpha_left = -r_num;
            }
        }
        let rms = (sum_sq / u32::try_from(na).map_or(1.0, f64::from)).sqrt();
        out.push(BardeenSpinSummary {
            spin,
            n_angles: na,
            max_rel_err: max_rel,
            rms_rel_err: rms,
            alpha_left_m: alpha_left,
            alpha_right_m: alpha_right,
            passed: max_rel < 1.0e-4,
        });
    }
    out
}

// - combined black-hole oracle suite section                                         - //

/// Combined result of the black-hole external oracle suite.
#[derive(Debug, Clone)]
pub struct BlackHoleOraclesReport {
    /// Bardeen (1973) shadow results across `a* = 0, 0.5, 0.9, 0.998`.
    pub bardeen: Vec<BardeenSpinSummary>,
    /// EHT Gold (2020) / `ipole` polarized benchmark report.
    pub eht_gold: EhtGoldBenchReport,
    /// `true` when every oracle passed its pre-registered gate.
    pub passed: bool,
}

/// Runs both black-hole quantitative oracles (Bardeen 1973 + EHT Gold 2020).
///
/// # Errors
///
/// Returns [`McError`] if the EHT polarized trace fails.
pub fn run_black_hole_oracles(size: usize) -> Result<BlackHoleOraclesReport, McError> {
    let bardeen = run_bardeen_shadow_oracle(32);
    let eht_gold = run_eht_gold_2020_benchmark(0.9375, size.max(32), None)?;
    let bardeen_ok = bardeen.len() == 4 && bardeen.iter().all(|s| s.passed);
    let passed = bardeen_ok && eht_gold.passed;
    Ok(BlackHoleOraclesReport {
        bardeen,
        eht_gold,
        passed,
    })
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bardeen_oracle_passes_all_four_spins() {
        let res = run_bardeen_shadow_oracle(16);
        assert_eq!(res.len(), 4);
        for s in &res {
            assert!(
                s.passed,
                "Bardeen spin {} failed: max_rel_err={:.3e} rms={:.3e} \
                 edges=({:.4}, {:.4})",
                s.spin, s.max_rel_err, s.rms_rel_err, s.alpha_left_m, s.alpha_right_m
            );
        }
    }
}
