// SPDX-License-Identifier: MIT

//! # Galaxy quantitative external oracles (Phase 2.2)
//!
//! Runs the four pre-registered galaxy validation oracles defined in
//! `doc/VALIDATION-THRESHOLDS.md`:
//!
//! 3. **3D Sod shock tube convergence sweep** vs. exact Toro Riemann solution.
//! 4. **3D Sedov-Taylor point blast convergence sweep** vs. exact self-similar
//!    Landau & Lifshitz §106 / Kamm & Timmes (2007) solution.
//! 5. **Quadrupole vs. monopole tree gravity CDF** vs. direct `O(N^2)` sum
//!    at `theta = 0.3, 0.5, 0.7` (`N = 1024` Plummer sphere).
//! 6. **Cardelli (1989) & Pascucci et al. (2004) dust RT** optical/NIR
//!    extinction and Henyey-Greenstein scattering oracle.

use atome_mc_kernel::error::McError;

use crate::gravity::compute_direct_accel;
use crate::ic::{GalaxyIcConfig, GalaxyPreset, generate_galaxy};
use crate::lbvh::{CompactParticlesF32, CompactQuadLbvh, FlatLbvH};
use crate::periodic_hydro::{
    SedovResolutionPoint, SodResolutionPoint, run_periodic_sedov_3d_detailed,
    run_periodic_sod_3d_at_res,
};
use crate::types::SimParams;
use crate::volrt::{
    PascucciPoint, cardelli_1989_a_lambda_over_av, run_pascucci_2004_dust_benchmark,
};

// - gravity error cdf section                                                        - //

/// Force-error CDF quantiles comparing a tree solver against direct `O(N^2)`.
#[derive(Debug, Clone, Copy)]
pub struct GravityCdfRow {
    /// Solver name (`"monopole_f64"` or `"quadrupole_f32"`).
    pub solver: &'static str,
    /// Opening angle parameter `theta`.
    pub theta: f64,
    /// Number of particles evaluated.
    pub n_particles: usize,
    /// 50th percentile relative force error.
    pub p50: f64,
    /// 90th percentile relative force error.
    pub p90: f64,
    /// 95th percentile relative force error.
    pub p95: f64,
    /// 99th percentile relative force error.
    pub p99: f64,
    /// Maximum relative force error.
    pub max_err: f64,
    /// RMS relative force error.
    pub rms_err: f64,
}

/// Computes sorted percentile & RMS statistics from relative force errors.
#[must_use]
fn summarize_errors(solver: &'static str, theta: f64, errs: &mut [f64]) -> GravityCdfRow {
    errs.sort_by(f64::total_cmp);
    let n = errs.len();
    let pick = |q: f64| -> f64 {
        if n == 0 {
            return 0.0;
        }
        let max_idx = n - 1;
        let target = q * u32::try_from(max_idx).map_or(0.0, f64::from);
        let mut idx = 0_usize;
        while idx < max_idx
            && f64::from(u32::try_from(idx + 1).unwrap_or(0)) <= target + 1.0e-12
        {
            idx += 1;
        }
        errs.get(idx).copied().unwrap_or(0.0)
    };
    let mut sum_sq = 0.0_f64;
    for &e in errs.iter() {
        sum_sq += e * e;
    }
    let rms = if n > 0 {
        (sum_sq / u32::try_from(n).map_or(1.0, f64::from)).sqrt()
    } else {
        0.0
    };
    GravityCdfRow {
        solver,
        theta,
        n_particles: n,
        p50: pick(0.50),
        p90: pick(0.90),
        p95: pick(0.95),
        p99: pick(0.99),
        max_err: errs.last().copied().unwrap_or(0.0),
        rms_err: rms,
    }
}

/// Evaluates Oracle 5 (`N = 1024` Plummer sphere, `theta = [0.3, 0.5, 0.7]`)
/// comparing `FlatLbvH` monopole and `CompactQuadLbvh` quadrupole vs direct sum.
///
/// # Errors
///
/// Returns [`McError`] if IC generation, direct gravity, or LBVH build fails.
pub fn run_gravity_cdf_oracle() -> Result<(Vec<GravityCdfRow>, bool), McError> {
    let cfg = GalaxyIcConfig {
        preset: GalaxyPreset::PlummerSphere,
        n_particles: 1024,
        seed: 0x5011_0005,
    };
    let mut ref_state = generate_galaxy(&cfg)?;
    let params = SimParams {
        g_const: 1.0,
        softening: 0.05,
        ..SimParams::default()
    };
    let eps2 = params.softening * params.softening;
    compute_direct_accel(&mut ref_state, &params)?;

    let tree = FlatLbvH::build(&ref_state)?;
    let quad_tree = CompactQuadLbvh::from_flat_lbvh(&tree);
    let compact_p = CompactParticlesF32::from_state(&ref_state);
    let n = ref_state.len();
    let thetas = [0.3_f64, 0.5_f64, 0.7_f64];
    let mut rows = Vec::with_capacity(6);
    let mut mono_rows = Vec::with_capacity(3);
    let mut quad_rows = Vec::with_capacity(3);

    for &theta in &thetas {
        let mut mono_state = ref_state.clone();
        tree.compute_accel(&mut mono_state, params.g_const, eps2, theta);
        let mut m_errs = Vec::with_capacity(n);
        for i in 0..n {
            let axd = ref_state.ax.get(i).copied().unwrap_or(0.0);
            let ayd = ref_state.ay.get(i).copied().unwrap_or(0.0);
            let azd = ref_state.az.get(i).copied().unwrap_or(0.0);
            let mag = (axd * axd + ayd * ayd + azd * azd).sqrt().max(1.0e-12);
            let dx = mono_state.ax.get(i).copied().unwrap_or(0.0) - axd;
            let dy = mono_state.ay.get(i).copied().unwrap_or(0.0) - ayd;
            let dz = mono_state.az.get(i).copied().unwrap_or(0.0) - azd;
            m_errs.push((dx * dx + dy * dy + dz * dz).sqrt() / mag);
        }
        let mr = summarize_errors("monopole_f64", theta, &mut m_errs);
        mono_rows.push(mr);
        rows.push(mr);

        let (qax, qay, qaz, _, _) =
            quad_tree.eval_gravity_quad_f32(&compact_p, params.g_const, eps2, theta);
        let mut q_errs = Vec::with_capacity(n);
        for i in 0..n {
            let axd = ref_state.ax.get(i).copied().unwrap_or(0.0);
            let ayd = ref_state.ay.get(i).copied().unwrap_or(0.0);
            let azd = ref_state.az.get(i).copied().unwrap_or(0.0);
            let mag = (axd * axd + ayd * ayd + azd * azd).sqrt().max(1.0e-12);
            let dx = qax.get(i).copied().unwrap_or(0.0) - axd;
            let dy = qay.get(i).copied().unwrap_or(0.0) - ayd;
            let dz = qaz.get(i).copied().unwrap_or(0.0) - azd;
            q_errs.push((dx * dx + dy * dy + dz * dz).sqrt() / mag);
        }
        let qr = summarize_errors("quadrupole_f32", theta, &mut q_errs);
        quad_rows.push(qr);
        rows.push(qr);
    }

    let (mono_inc, quad_inc, quad_beats, tight_ok) =
        if let (Some(m0), Some(m1), Some(m2), Some(q0), Some(q1), Some(q2)) = (
            mono_rows.first(),
            mono_rows.get(1),
            mono_rows.get(2),
            quad_rows.first(),
            quad_rows.get(1),
            quad_rows.get(2),
        ) {
            (
                m0.p90 <= m1.p90
                    && m1.p90 <= m2.p90
                    && m0.rms_err <= m1.rms_err
                    && m1.rms_err <= m2.rms_err,
                q0.p90 <= q1.p90
                    && q1.p90 <= q2.p90
                    && q0.rms_err <= q1.rms_err
                    && q1.rms_err <= q2.rms_err,
                q1.p90 < m1.p90 && q2.p90 < m2.p90,
                q0.p90 < 1.0e-3 && q0.p90 < 0.5 * m0.p90,
            )
        } else {
            (false, false, false, false)
        };
    Ok((rows, mono_inc && quad_inc && quad_beats && tight_ok))
}

// - ccm89 band table section                                                         - //

/// One band comparison row for Cardelli, Clayton & Mathis (1989).
#[derive(Debug, Clone, Copy)]
pub struct Ccm89BandRow {
    /// Standard photometric band label (`U, B, V, R, I, J, H, K`).
    pub band: &'static str,
    /// Effective wavelength in micrometers.
    pub lambda_um: f64,
    /// Computed `A(lambda) / A(V)` (`R_V = 3.1`).
    pub a_over_av: f64,
    /// Published CCM89 `A(lambda) / A(V)` reference value.
    pub ref_a_over_av: f64,
    /// Absolute difference vs. reference.
    pub abs_err: f64,
}

/// Evaluates the 8-band Cardelli (1989) extinction law check (`R_V = 3.1`).
#[must_use]
pub fn run_ccm89_band_oracle() -> (Vec<Ccm89BandRow>, bool) {
    let refs: [(&str, f64, f64); 8] = [
        ("U", 0.365, 1.5569),
        ("B", 0.445, 1.3062),
        ("V", 0.551, 0.9968),
        ("R", 0.658, 0.8151),
        ("I", 0.806, 0.5889),
        ("J", 1.220, 0.2933),
        ("H", 1.630, 0.1840),
        ("K", 2.190, 0.1144),
    ];
    let mut rows = Vec::with_capacity(refs.len());
    let mut ok = true;
    for (band, lam, ref_v) in refs {
        let got = cardelli_1989_a_lambda_over_av(lam, 3.1);
        let err = (got - ref_v).abs();
        if err >= 1.0e-3 {
            ok = false;
        }
        rows.push(Ccm89BandRow {
            band,
            lambda_um: lam,
            a_over_av: got,
            ref_a_over_av: ref_v,
            abs_err: err,
        });
    }
    (rows, ok)
}

// - combined galaxy oracle suite section                                             - //

/// Combined result of all 4 galaxy external oracles (Oracles 3–6).
#[derive(Debug, Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "tracks independent pass/fail gates for Oracles 3, 4, 5, 6 and overall"
)]
pub struct GalaxyOraclesReport {
    /// Oracle 3: 3D Sod shock tube convergence sweep.
    pub sod: Vec<SodResolutionPoint>,
    /// Empirical Sod density convergence order `ln(L1_coarse/L1_fine) / ln(2)`.
    pub sod_order_rho: f64,
    /// `true` when Oracle 3 passed.
    pub sod_ok: bool,
    /// Oracle 4: 3D Sedov-Taylor convergence sweep.
    pub sedov: Vec<SedovResolutionPoint>,
    /// `true` when Oracle 4 passed.
    pub sedov_ok: bool,
    /// Oracle 5: Quadrupole vs. monopole tree gravity error CDF.
    pub gravity_cdf: Vec<GravityCdfRow>,
    /// `true` when Oracle 5 passed.
    pub gravity_ok: bool,
    /// Oracle 6a: Cardelli (1989) 8-band extinction law table.
    pub ccm89: Vec<Ccm89BandRow>,
    /// Oracle 6b: Pascucci et al. (2004) flared-disk dust RT table.
    pub pascucci: Vec<PascucciPoint>,
    /// `true` when Oracle 6 passed.
    pub dust_ok: bool,
    /// `true` when every galaxy oracle passed.
    pub passed: bool,
}

/// Executes all 4 galaxy quantitative oracles (Oracles 3–6).
///
/// # Errors
///
/// Returns [`McError`] if tree gravity or dust RT execution fails.
pub fn run_galaxy_oracles() -> Result<GalaxyOraclesReport, McError> {
    let sod = vec![
        run_periodic_sod_3d_at_res(3, 6),
        run_periodic_sod_3d_at_res(4, 8),
        run_periodic_sod_3d_at_res(6, 12),
    ];
    let (sod_order_rho, sod_ok) = if let (Some(s0), Some(s2)) = (sod.first(), sod.get(2))
    {
        (
            (s0.l1_rho / s2.l1_rho.max(1.0e-12)).ln() / std::f64::consts::LN_2,
            s2.passed && s2.l1_rho < s0.l1_rho,
        )
    } else {
        (0.0, false)
    };

    let sedov = vec![
        run_periodic_sedov_3d_detailed(12),
        run_periodic_sedov_3d_detailed(16),
        run_periodic_sedov_3d_detailed(20),
    ];
    let sedov_ok = if let (Some(e0), Some(e2)) = (sedov.first(), sedov.get(2)) {
        e2.passed && e2.l1_rho_profile <= e0.l1_rho_profile
    } else {
        false
    };

    let (gravity_cdf, gravity_ok) = run_gravity_cdf_oracle()?;
    let (ccm89, ccm_ok) = run_ccm89_band_oracle();
    let pascucci = run_pascucci_2004_dust_benchmark()?;
    let mono_tau = if let (Some(p0), Some(p3), Some(p6)) =
        (pascucci.first(), pascucci.get(3), pascucci.get(6))
    {
        p0.tau_analytic_v < p3.tau_analytic_v && p3.tau_analytic_v < p6.tau_analytic_v
    } else {
        false
    };
    let pasc_ok = pascucci.len() == 9
        && pascucci.iter().all(|r| {
            r.tau_analytic_v.is_finite()
                && r.tau_grid_v.is_finite()
                && r.abs_trans_err < 0.025
        })
        && mono_tau;
    let dust_ok = ccm_ok && pasc_ok;
    let passed = sod_ok && sedov_ok && gravity_ok && dust_ok;
    Ok(GalaxyOraclesReport {
        sod,
        sod_order_rho,
        sod_ok,
        sedov,
        sedov_ok,
        gravity_cdf,
        gravity_ok,
        ccm89,
        pascucci,
        dust_ok,
        passed,
    })
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gravity_cdf_and_dust_oracles_pass() -> Result<(), McError> {
        let (rows, grav_ok) = run_gravity_cdf_oracle()?;
        assert_eq!(rows.len(), 6);
        assert!(grav_ok, "gravity CDF oracle failed: {rows:?}");
        let (ccm, ccm_ok) = run_ccm89_band_oracle();
        assert_eq!(ccm.len(), 8);
        assert!(ccm_ok, "CCM89 oracle failed: {ccm:?}");
        let pasc = run_pascucci_2004_dust_benchmark()?;
        assert_eq!(pasc.len(), 9);
        assert!(pasc.iter().all(|r| r.abs_trans_err < 0.025));
        Ok(())
    }
}
