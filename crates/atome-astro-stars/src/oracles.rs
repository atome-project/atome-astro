// SPDX-License-Identifier: MIT

//! # Stars & transients quantitative external oracles (Phase 2.2)
//!
//! Runs the five pre-registered Track E validation oracles defined in
//! `doc/VALIDATION-THRESHOLDS.md`:
//!
//! 7. **Read et al. (2009) piecewise-polytropic TOV** (`SLy4, AP4, MPA1, H4`).
//! 8. **NICER Bogdanov (2019) / Beloborodov (2002) self-lensed pulsar waveform**
//!    with 32-pt Gauss-Legendre elliptic integral & Binet RK4 ODE cross-check.
//! 9. **Neckel & Labs (1994) 5-wavelength solar limb darkening** via 1D LTE RT.
//! 10. **Nomoto et al. (1984) Type Ia `W7` light curve & `Si II 6355 Å`**.
//! 11. **CRAM-16 `56Ni -> 56Co -> 56Fe` & r-process vs. exact Bateman**.

use atome_mc_kernel::error::McError;

use crate::cram::{bateman_ni56_exact, rprocess_decay_cram16, solve_ni56_decay_cram16};
use crate::neutron_star::{
    NicerPulseReport, NuclearEos, PulsarConfig, compute_mass_radius_curve,
    run_nicer_pulse_benchmark,
};
use crate::stellar::{
    LimbDarkeningReport, StarPreset, run_neckel_labs_benchmark, solve_stellar_structure,
};
use crate::supernova::{
    LightCurveReport, SupernovaPreset, compute_supernova_lightcurve_mc,
    synthesize_pcygni_spectrum,
};

// - tov oracle section                                                               - //

/// Residual summary for one nuclear EOS against Read et al. (2009) Table III.
#[derive(Debug, Clone, Copy)]
pub struct TovEosRow {
    /// Nuclear EOS identifier.
    pub eos: &'static str,
    /// Computed maximum mass (`M_sun`).
    pub m_max_msun: f64,
    /// Published Read et al. (2009) `M_max` (`M_sun`).
    pub ref_m_max_msun: f64,
    /// Relative `M_max` error (`< 1.5%`).
    pub m_max_rel_err: f64,
    /// Computed canonical `1.4 M_sun` radius (`km`).
    pub r_14_km: f64,
    /// Published Read et al. (2009) `R_1.4` (`km`).
    pub ref_r_14_km: f64,
    /// Relative `R_1.4` error (`< 2.0%`).
    pub r_14_rel_err: f64,
    /// `true` when both residuals pass their pre-registered thresholds.
    pub passed: bool,
}

/// Evaluates Oracle 7 across `SLy4, AP4, MPA1, H4`.
#[must_use]
pub fn run_tov_eos_oracle() -> Vec<TovEosRow> {
    let refs: [(NuclearEos, f64, f64); 4] = [
        (NuclearEos::Sly4, 2.049, 11.736),
        (NuclearEos::Ap4, 2.213, 11.428),
        (NuclearEos::Mpa1, 2.469, 12.473),
        (NuclearEos::H4, 2.032, 13.759),
    ];
    let mut rows = Vec::with_capacity(refs.len());
    for (eos, ref_m, ref_r) in refs {
        let curve = compute_mass_radius_curve(eos);
        let dm = (curve.m_max_msun - ref_m).abs() / ref_m;
        let dr = (curve.r_14_km - ref_r).abs() / ref_r;
        rows.push(TovEosRow {
            eos: eos.name(),
            m_max_msun: curve.m_max_msun,
            ref_m_max_msun: ref_m,
            m_max_rel_err: dm,
            r_14_km: curve.r_14_km,
            ref_r_14_km: ref_r,
            r_14_rel_err: dr,
            passed: dm < 0.015 && dr < 0.020,
        });
    }
    rows
}

// - cram16 bateman oracle section                                                    - //

/// One epoch comparison between CRAM-16 and exact Bateman `56Ni` decay.
#[derive(Debug, Clone, Copy)]
pub struct Cram16BatemanRow {
    /// Epoch in days.
    pub day: f64,
    /// Maximum absolute error across `[56Ni, 56Co, 56Fe]`.
    pub max_abs_err: f64,
    /// Relative `L_inf` error `||num - ex||_inf / ||ex||_inf`.
    pub rel_inf_err: f64,
    /// Maximum relative error across active dominant species (`ex >= 0.01`).
    pub max_rel_err: f64,
    /// Mass-conservation error `|sum(N) - 1|`.
    pub mass_cons_err: f64,
    /// `true` when `rel_inf_err < 1e-13`, `max_rel_err < 1e-13`, `mass_cons < 1e-14`.
    pub passed: bool,
}

/// Evaluates Oracle 11 (`56Ni -> 56Co -> 56Fe` + 8-species r-process CRAM-16).
///
/// # Errors
///
/// Returns [`McError`] if CRAM-16 fails.
pub fn run_cram16_oracle() -> Result<(Vec<Cram16BatemanRow>, f64, bool), McError> {
    let days = [0.5_f64, 2.0, 8.764, 18.0, 40.0, 111.43, 300.0];
    let mut rows = Vec::with_capacity(days.len());
    let mut ok = true;
    for &d in &days {
        let t_s = d * 86_400.0;
        let num = solve_ni56_decay_cram16(t_s, [1.0, 0.0, 0.0], 2)?;
        let ex = bateman_ni56_exact(t_s);
        let mut max_abs = 0.0_f64;
        let mut max_rel = 0.0_f64;
        let mut ex_inf = 0.0_f64;
        for (&n_v, &e_v) in num.iter().zip(&ex) {
            let ae = (n_v - e_v).abs();
            if ae > max_abs {
                max_abs = ae;
            }
            if e_v > ex_inf {
                ex_inf = e_v;
            }
            if e_v >= 0.01 {
                let re = ae / e_v;
                if re > max_rel {
                    max_rel = re;
                }
            }
        }
        let rel_inf = max_abs / ex_inf.max(1.0e-30);
        let mc = (num[0] + num[1] + num[2] - 1.0).abs();
        let row_ok = rel_inf < 1.0e-13 && max_rel < 1.0e-13 && mc < 1.0e-14;
        if !row_ok {
            ok = false;
        }
        rows.push(Cram16BatemanRow {
            day: d,
            max_abs_err: max_abs,
            rel_inf_err: rel_inf,
            max_rel_err: max_rel,
            mass_cons_err: mc,
            passed: row_ok,
        });
    }

    // 8-species log-spaced r-process beta-decay check at t = 10 d.
    let mut rp = [0.125_f64; 8];
    let dt_rp = 10.0 * 86_400.0;
    rprocess_decay_cram16(dt_rp, &mut rp)?;
    let mut rp_max_abs = 0.0_f64;
    let mut rp_ex_inf = 0.0_f64;
    let mut rp_max_rel = 0.0_f64;
    for (i, &got) in rp.iter().enumerate() {
        let log_tau_d = -1.2 + 0.45 * u32::try_from(i).map_or(0.0, f64::from);
        let tau_s = 10.0_f64.powf(log_tau_d) * 86_400.0;
        let ex = 0.125 * (-dt_rp / tau_s).exp();
        let ae = (got - ex).abs();
        if ae > rp_max_abs {
            rp_max_abs = ae;
        }
        if ex > rp_ex_inf {
            rp_ex_inf = ex;
        }
        if ex >= 1.0e-3 {
            let re = ae / ex;
            if re > rp_max_rel {
                rp_max_rel = re;
            }
        }
    }
    let rp_rel_inf = rp_max_abs / rp_ex_inf.max(1.0e-30);
    if rp_rel_inf >= 1.0e-13 || rp_max_rel >= 1.0e-13 {
        ok = false;
    }
    Ok((rows, rp_rel_inf.max(rp_max_rel), ok))
}

// - combined stars oracle suite section                                              - //

/// Combined result of all 5 Track E external oracles (Oracles 7–11).
#[derive(Debug, Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "tracks independent pass/fail gates for Oracles 7-11 and overall"
)]
pub struct StarsOraclesReport {
    /// Oracle 7: Read et al. (2009) piecewise-polytropic TOV table.
    pub tov: Vec<TovEosRow>,
    /// `true` when Oracle 7 passed.
    pub tov_ok: bool,
    /// Oracle 8: NICER Bogdanov (2019) / Beloborodov (2002) benchmark.
    pub nicer: NicerPulseReport,
    /// `true` when Oracle 8 passed.
    pub nicer_ok: bool,
    /// Oracle 9: Neckel & Labs (1994) 5-wavelength 1D LTE RT report.
    pub limb: LimbDarkeningReport,
    /// `true` when Oracle 9 passed.
    pub limb_ok: bool,
    /// Oracle 10a: Nomoto W7 light curve report.
    pub sn_lc: LightCurveReport,
    /// Oracle 10b: Measured `Si II 6355 Å` blueshift velocity (`km/s`).
    pub si_ii_vel_km_s: f64,
    /// Oracle 10c: Late `56Co` tail decay ratio `L(60d) / L(40d)`.
    pub co56_tail_ratio: f64,
    /// `true` when Oracle 10 passed.
    pub sn_ok: bool,
    /// Oracle 11a: CRAM-16 `56Ni` decay table vs. exact Bateman.
    pub cram_ni56: Vec<Cram16BatemanRow>,
    /// Oracle 11b: 8-species r-process CRAM-16 max relative error.
    pub cram_rprocess_max_rel: f64,
    /// `true` when Oracle 11 passed.
    pub cram_ok: bool,
    /// `true` when every Track E oracle passed.
    pub passed: bool,
}

/// Executes all 5 Track E quantitative external oracles (Oracles 7–11).
///
/// # Errors
///
/// Returns [`McError`] if stellar structure, supernova, or CRAM-16 fails.
pub fn run_stars_oracles() -> Result<StarsOraclesReport, McError> {
    let tov = run_tov_eos_oracle();
    let tov_ok = tov.len() == 4 && tov.iter().all(|r| r.passed);

    let nicer = run_nicer_pulse_benchmark(&PulsarConfig::default());
    let nicer_ok = nicer.beloborodov_max_rel_err < 0.005
        && nicer.binet_max_rad_err < 1.0e-4
        && nicer.visible_surface_fraction > 0.55;

    let solar = solve_stellar_structure(StarPreset::Solar)?;
    let limb = run_neckel_labs_benchmark(&solar);
    let limb_ok = limb.max_rms < 0.025;

    let sn_lc = compute_supernova_lightcurve_mc(SupernovaPreset::SnIaW7, 0x57A4_2026)?;
    let spec = synthesize_pcygni_spectrum(SupernovaPreset::SnIaW7, 18.0);
    let si_ii_vel_km_s = 299_792.458 * (6_355.0 - spec.si_ii_trough_ang) / 6_355.0;
    let l_at = |target_d: f64| -> f64 {
        sn_lc
            .points
            .iter()
            .min_by(|a, b| {
                (a.day - target_d)
                    .abs()
                    .total_cmp(&(b.day - target_d).abs())
            })
            .map_or(0.0, |p| p.l_bol_erg_s)
    };
    let l40 = l_at(40.0);
    let l60 = l_at(60.0);
    let co56_tail_ratio = l60 / l40.max(1.0e-30);
    let sn_ok = (17.0..=20.5).contains(&sn_lc.t_peak_days)
        && (1.15e43..=1.65e43).contains(&sn_lc.l_peak_erg_s)
        && (0.90..=1.12).contains(&sn_lc.arnett_ratio)
        && co56_tail_ratio > 0.2
        && co56_tail_ratio < 0.65
        && (si_ii_vel_km_s - 11_500.0).abs() < 1_000.0;

    let (cram_ni56, cram_rprocess_max_rel, cram_ok) = run_cram16_oracle()?;
    let passed = tov_ok && nicer_ok && limb_ok && sn_ok && cram_ok;

    Ok(StarsOraclesReport {
        tov,
        tov_ok,
        nicer,
        nicer_ok,
        limb,
        limb_ok,
        sn_lc,
        si_ii_vel_km_s,
        co56_tail_ratio,
        sn_ok,
        cram_ni56,
        cram_rprocess_max_rel,
        cram_ok,
        passed,
    })
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_five_stars_oracles_pass() -> Result<(), McError> {
        let rep = run_stars_oracles()?;
        assert!(
            rep.passed,
            "stars oracles failed: tov={} nicer={} limb={} sn={} cram={}",
            rep.tov_ok, rep.nicer_ok, rep.limb_ok, rep.sn_ok, rep.cram_ok
        );
        Ok(())
    }
}
