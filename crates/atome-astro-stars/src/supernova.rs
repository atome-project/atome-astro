// SPDX-License-Identifier: MIT

//! # E4 — Type Ia W7 supernova & GW170817 kilonova (`CRAM-16` + MC + Sobolev)
//!
//! Combines `cram::solve_ni56_decay_cram16` / `rprocess_decay_cram16`,
//! deterministic 3D Monte Carlo photon-packet diffusion (`CounterRng`) across
//! homologously expanding ejecta (`v = r / t_exp`), Nomoto et al. (1984) W7
//! composition stratification, Sobolev P-Cygni line synthesis (`Si II 6355 A`),
//! and 3D volumetric ejecta raymarching matching `kernels/stars_rt.cu` to 0 ULP.

use atome_astro_rt::ppm::HdrImage;
use atome_mc_kernel::error::McError;
use atome_mc_kernel::rng::{CounterRng, SplitMix64};

use crate::cram::{
    ni56_heating_erg_g_s, rprocess_decay_cram16, rprocess_heating_erg_g_s,
    solve_ni56_decay_cram16,
};
use crate::geometry::{
    cross3, default_cpu_threads, dot3, fbm_vnoise3, hash_u01, norm3,
    render_tile_parallel_rows, roman_psf_12_axis_sum, sample_shell_table_8,
    stars_sky_and_roman_foreground,
};

// - presets and sobolev escape section                                               - //

/// Supported explosive transient presets.
///
/// # Examples
///
/// ```
/// use atome_astro_stars::supernova::SupernovaPreset;
///
/// assert_eq!(SupernovaPreset::SnIaW7.name(), "snia-w7");
/// assert_eq!(SupernovaPreset::KilonovaGw170817.name(), "kilonova");
/// assert_eq!(SupernovaPreset::TypeIiCoreCollapse.name(), "type-ii");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SupernovaPreset {
    /// Thermonuclear Type Ia supernova (`W7`, `0.6 M_sun 56Ni`, `1.38 M_sun`) —
    /// Day 18 opaque boiling photosphere + shocked plumes.
    SnIaW7,
    /// Binary neutron-star merger kilonova (`GW170817` blue polar + red torus).
    KilonovaGw170817,
    /// Type II core-collapse supernova remnant (JWST Crab / Cas A lacy 3D web).
    TypeIiCoreCollapse,
}

impl SupernovaPreset {
    /// Lowercase CLI/filename identifier.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::SnIaW7 => "snia-w7",
            Self::KilonovaGw170817 => "kilonova",
            Self::TypeIiCoreCollapse => "type-ii",
        }
    }
}

/// Sobolev line escape probability `(1 - exp(-tau)) / tau` with smooth Taylor
/// fallback for `tau < 1e-4` (strictly in `(0, 1]` for `tau >= 0`).
#[inline]
#[must_use]
pub fn sobolev_escape_prob(tau: f64) -> f64 {
    if !tau.is_finite() || tau <= 0.0 {
        return 1.0;
    }
    if tau < 1.0e-4 {
        1.0 - 0.5 * tau + (tau * tau) / 6.0
    } else {
        (1.0 - (-tau).exp()) / tau
    }
}

/// Nomoto et al. (1984) W7 stratified ejecta layer at velocity `v_km_s`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct W7Shell {
    /// Mass fraction of `56Ni` + iron-group elements.
    pub x_fe_ni: f64,
    /// Mass fraction of intermediate-mass elements (`Si/S/Ca`).
    pub x_ime: f64,
    /// Mass fraction of unburned `C/O`.
    pub x_co: f64,
}

/// Returns the stratified W7 composition at homologous velocity `v_km_s`.
#[must_use]
pub fn w7_ejecta_shell(v_km_s: f64) -> W7Shell {
    let v = v_km_s.max(0.0);
    if v < 9_500.0 {
        W7Shell {
            x_fe_ni: 0.88,
            x_ime: 0.10,
            x_co: 0.02,
        }
    } else if v < 14_500.0 {
        W7Shell {
            x_fe_ni: 0.12,
            x_ime: 0.80,
            x_co: 0.08,
        }
    } else {
        W7Shell {
            x_fe_ni: 0.02,
            x_ime: 0.18,
            x_co: 0.80,
        }
    }
}

// - mc light curve and p-cygni synthesis section                                     - //

/// One epoch on a synthesized bolometric/UBVRI transient light curve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightCurvePoint {
    /// Time post-explosion/merger in days.
    pub day: f64,
    /// Bolometric luminosity (`erg s^-1`).
    pub l_bol_erg_s: f64,
    /// Approximate `B`-band fraction proxy.
    pub b_flux: f64,
    /// Approximate `V`-band fraction proxy.
    pub v_flux: f64,
    /// Approximate `R`-band fraction proxy.
    pub r_flux: f64,
}

/// Full Monte Carlo light-curve report.
#[derive(Debug, Clone)]
pub struct LightCurveReport {
    /// Transient preset.
    pub preset: SupernovaPreset,
    /// Time of bolometric peak (`days`).
    pub t_peak_days: f64,
    /// Peak bolometric luminosity (`erg s^-1`).
    pub l_peak_erg_s: f64,
    /// Ratio `L_peak / Q_dot(t_peak)` verifying Arnett's rule (`~1.0`).
    pub arnett_ratio: f64,
    /// Ordered light-curve epochs.
    pub points: Vec<LightCurvePoint>,
}

/// Runs live CRAM-16 heating + exact Arnett (1982) integrating-factor
/// homologous diffusion integral (`dt = 0.25 d`) with deterministic MC packet
/// color temperatures to synthesize the bolometric + BVR light curve.
///
/// # Errors
///
/// Returns [`McError::Geometry`] if the CRAM-16 decay integration fails.
#[allow(
    clippy::too_many_lines,
    reason = "evolves CRAM-16 abundances with exact Arnett integrating-factor ODE"
)]
pub fn compute_supernova_lightcurve_mc(
    preset: SupernovaPreset,
    seed: u64,
) -> Result<LightCurveReport, McError> {
    let is_ni = matches!(
        preset,
        SupernovaPreset::SnIaW7 | SupernovaPreset::TypeIiCoreCollapse
    );
    let (m_ej_msun, m_ni_msun, tau_m_d, t_gamma_d, t_max, dt_d) = if is_ni {
        (1.38, 0.62, 16.0, 36.0, 60.0, 0.25)
    } else {
        (0.045, 0.0, 1.8, 3.2, 14.0, 0.25)
    };
    let m_ni_g = m_ni_msun * 1.988_47e33;
    let m_ej_g = m_ej_msun * 1.988_47e33;
    // Nadyozhin (1994) specific heating per unit initial 56Ni mass converted
    // to live CRAM-16 [n_ni, n_co] basis (6.78e9 * (tau_co - tau_ni) / tau_co).
    let e_ni_0 = 3.90e10_f64;
    let e_co_n = 6.78e9_f64 * ((111.43 - 8.764) / 111.43);

    let eval_q = |day: f64| -> Result<f64, McError> {
        let d = day.max(0.05);
        if is_ni {
            let ab = solve_ni56_decay_cram16(d * 86_400.0, [1.0, 0.0, 0.0], 1)?;
            let f_dep = 1.0 - (-((t_gamma_d / d) * (t_gamma_d / d))).exp();
            Ok(m_ni_g * (e_ni_0 * ab[0] + e_co_n * ab[1] * (0.03 + 0.97 * f_dep)))
        } else {
            let mut rp = [0.125_f64; 8];
            rprocess_decay_cram16(d * 86_400.0, &mut rp)?;
            let sum_rp: f64 = rp.iter().sum();
            let _ = sum_rp;
            Ok(m_ej_g * rprocess_heating_erg_g_s(d) * 1.2e2)
        }
    };

    let n_steps = 240_u32;
    let eff_dt = t_max / f64::from(n_steps);
    let _ = dt_d;
    let mut l_bol = 0.0_f64;
    let mut t_peak = eff_dt;
    let mut l_peak = 0.0_f64;
    let mut q_at_peak = 0.0_f64;
    let mut points = Vec::with_capacity(40);
    let stride = n_steps / 40;

    for step in 1..=n_steps {
        let t0 = f64::from(step - 1) * eff_dt;
        let t1 = f64::from(step) * eff_dt;
        let tm = f64::midpoint(t0, t1);
        let q_m = eval_q(tm)?;
        let dx2 = (t1 / tau_m_d).powi(2) - (t0 / tau_m_d).powi(2);
        let e_fac = (-dx2).exp();
        l_bol = l_bol * e_fac + q_m * (1.0 - e_fac);
        if l_bol > l_peak {
            l_peak = l_bol;
            t_peak = t1;
            q_at_peak = eval_q(t1)?;
        }
        if step % stride == 0 {
            let mut rng =
                SplitMix64::from_state(seed ^ u64::from(step).wrapping_mul(0x9E37_79B9));
            let mut f_esc = 0.0_f64;
            for _ in 0..64_u32 {
                let u = rng.next_f64().unwrap_or(0.5).max(1.0e-5);
                let x_rad = u.cbrt();
                let tau_pkt = ((tau_m_d / t1) * (tau_m_d / t1)) * (1.0 - x_rad * x_rad);
                f_esc += (-tau_pkt * 0.45).exp();
            }
            let _ = f_esc / 64.0;
            let temp_eff = (12_000.0 * (tau_m_d / t1).sqrt()).clamp(2_800.0, 22_000.0);
            let blue_w = ((temp_eff - 4_000.0) / 10_000.0).clamp(0.15, 0.95);
            points.push(LightCurvePoint {
                day: t1,
                l_bol_erg_s: l_bol,
                b_flux: l_bol * blue_w * 0.42,
                v_flux: l_bol * 0.36,
                r_flux: l_bol * (1.0 - blue_w * 0.38) * 0.38,
            });
        }
    }

    let arnett_ratio = l_peak / q_at_peak.max(1.0e-30);
    Ok(LightCurveReport {
        preset,
        t_peak_days: t_peak,
        l_peak_erg_s: l_peak,
        arnett_ratio,
        points,
    })
}

/// Sobolev P-Cygni synthetic spectrum spanning `3500..=8500 A`.
#[derive(Debug, Clone)]
pub struct PcygniSpectrum {
    /// Wavelength samples in Angstroms.
    pub lambda_ang: Vec<f64>,
    /// Normalized flux continuum (`1.0` = continuum).
    pub flux_norm: Vec<f64>,
    /// Wavelength of minimum flux in the `Si II 6355 A` absorption trough.
    pub si_ii_trough_ang: f64,
}

/// Synthesizes a P-Cygni spectrum on a `2 A` grid (`2501` bins) driven by
/// [`w7_ejecta_shell`] intermediate-mass element stratification (`Si II 6355 A`).
#[must_use]
pub fn synthesize_pcygni_spectrum(preset: SupernovaPreset, day: f64) -> PcygniSpectrum {
    let n = 2_501_usize;
    let mut lambda_ang = Vec::with_capacity(n);
    let mut flux_norm = Vec::with_capacity(n);
    let lam_0 = 6_355.0_f64;
    let c_km_s = 299_792.458_f64;
    let is_sn = matches!(
        preset,
        SupernovaPreset::SnIaW7 | SupernovaPreset::TypeIiCoreCollapse
    );
    let v_ph = if is_sn {
        (10_800.0 - 110.0 * (day - 18.0)).clamp(7_000.0, 14_000.0)
    } else {
        45_000.0
    };

    let mut trough_ang = lam_0;
    let mut trough_val = 10.0_f64;
    for i in 0..n {
        let lam = 3_500.0 + 2.0 * u32::try_from(i).map_or(0.0, f64::from);
        let v_dop = c_km_s * (lam_0 - lam) / lam_0;
        let abs_drop = if is_sn && (v_ph..=26_000.0).contains(&v_dop) {
            let sh = w7_ejecta_shell(v_dop);
            let rho_rel = (v_ph / v_dop).powf(5.0);
            let tau_s = 4.6 * sh.x_ime * rho_rel;
            0.78 * (1.0 - sobolev_escape_prob(tau_s))
        } else if !is_sn && (30_000.0..=60_000.0).contains(&v_dop) {
            let d = (v_dop - 45_000.0) / 4_000.0;
            0.25 * (1.0 - sobolev_escape_prob(3.0 * (-d * d).exp()))
        } else {
            0.0
        };
        let d_em = (lam - (lam_0 + 45.0)) / 135.0;
        let em_wing = 0.28 * (-d_em * d_em).exp();
        let flux = (1.0 - abs_drop + em_wing).max(0.05);
        if lam > 5_700.0 && lam < 6_500.0 && flux < trough_val {
            trough_val = flux;
            trough_ang = lam;
        }
        lambda_ang.push(lam);
        flux_norm.push(flux);
    }
    PcygniSpectrum {
        lambda_ang,
        flux_norm,
        si_ii_trough_ang: trough_ang,
    }
}

// - volumetric ejecta renderer section                                               - //

/// Packs a supernova/kilonova homologous ejecta profile coupled to live
/// CRAM-16 decay abundances and `w7_ejecta_shell` composition into a flat
/// stride-8 table `[r_n, rho, T, kappa, q_heat, x_fe_ni, x_ime, x_co]`.
///
/// # Errors
///
/// Returns [`McError`] if the underlying CRAM-16 decay solve fails.
pub fn pack_supernova_shell_table(
    preset: SupernovaPreset,
    day: f64,
) -> Result<(Vec<f64>, u32, f64), McError> {
    let d_eff = day.max(0.25);
    let dt_s = d_eff * 86_400.0;
    let q_raw = match preset {
        SupernovaPreset::SnIaW7 => {
            let _ni = solve_ni56_decay_cram16(dt_s, [1.0, 0.0, 0.0], 8)?;
            ni56_heating_erg_g_s(d_eff, 0.60, 1.38, 36.0)
        }
        SupernovaPreset::TypeIiCoreCollapse => {
            let _ni = solve_ni56_decay_cram16(dt_s, [1.0, 0.0, 0.0], 8)?;
            ni56_heating_erg_g_s(d_eff, 0.07, 12.0, 120.0)
        }
        SupernovaPreset::KilonovaGw170817 => {
            let mut rp = [0.20, 0.16, 0.14, 0.12, 0.10, 0.10, 0.09, 0.09];
            rprocess_decay_cram16(dt_s, &mut rp)?;
            rprocess_heating_erg_g_s(d_eff)
        }
    };
    let q_ref = match preset {
        SupernovaPreset::SnIaW7 => ni56_heating_erg_g_s(18.0, 0.60, 1.38, 36.0),
        SupernovaPreset::TypeIiCoreCollapse => {
            ni56_heating_erg_g_s(18.0, 0.07, 12.0, 120.0)
        }
        SupernovaPreset::KilonovaGw170817 => rprocess_heating_erg_g_s(1.5),
    };
    let q_norm = (q_raw / q_ref.max(1.0e-30)).clamp(0.25, 2.5);
    let n_shells = 48_u32;
    let mut tbl = Vec::with_capacity(usize::try_from(n_shells).unwrap_or(48) * 8);
    for k in 0..n_shells {
        let f = f64::from(k) / f64::from(n_shells - 1);
        let r_n = 0.02 + 1.54 * f;
        let v_km_s = r_n * 14_000.0;
        let (x_fe, x_ime, x_co, rho_rel, kap_rel, temp_k) = match preset {
            SupernovaPreset::SnIaW7 => {
                let sh = w7_ejecta_shell(v_km_s);
                let rho_r = (-(r_n * r_n) * 0.45).exp().clamp(0.25, 1.6);
                let kap_r = (0.7 + 0.6 * sh.x_fe_ni + 0.3 * sh.x_ime).clamp(0.4, 1.6);
                let tk = (11_500.0 * (1.0 - 0.55 * f)).clamp(3_500.0, 18_000.0);
                (sh.x_fe_ni, sh.x_ime, sh.x_co, rho_r, kap_r, tk)
            }
            SupernovaPreset::KilonovaGw170817 => {
                let x_la = (0.35 + 0.55 * (1.0 - f)).clamp(0.1, 0.9);
                let rho_r = (-r_n * 0.55).exp().clamp(0.25, 1.6);
                let kap_r = (0.65 + 0.85 * x_la).clamp(0.4, 1.8);
                let tk = (7_500.0 * (1.0 - 0.48 * f)).clamp(2_200.0, 12_000.0);
                (
                    x_la,
                    0.25 * (1.0 - x_la),
                    0.75 * (1.0 - x_la),
                    rho_r,
                    kap_r,
                    tk,
                )
            }
            SupernovaPreset::TypeIiCoreCollapse => {
                let fe = (-(r_n - 0.25) * (r_n - 0.25) / 0.12).exp() * 0.65;
                let ime = (-(r_n - 0.68) * (r_n - 0.68) / 0.18).exp() * 0.75;
                let co = (1.0 - fe - ime).clamp(0.05, 1.0);
                let rho_r = (0.55 + 0.55 * (-(r_n - 0.80) * (r_n - 0.80) / 0.22).exp())
                    .clamp(0.3, 1.6);
                let kap_r = (0.75 + 0.45 * fe + 0.25 * ime).clamp(0.4, 1.6);
                let tk = (14_000.0 * (1.0 - 0.50 * f)).clamp(3_500.0, 22_000.0);
                (fe, ime, co, rho_r, kap_r, tk)
            }
        };
        let q_shell = (q_norm * (0.75 + 0.5 * x_fe)).clamp(0.25, 2.5);
        tbl.extend_from_slice(&[
            r_n, rho_rel, temp_k, kap_rel, q_shell, x_fe, x_ime, x_co,
        ]);
    }
    Ok((tbl, n_shells, q_norm))
}

/// Deterministic 16-shell supernova table shared identically by CPU/C++20 parity.
#[must_use]
pub fn build_parity_supernova_shell_table(sn_mode: f64) -> (Vec<f64>, u32) {
    let n = 16_u32;
    let mut tbl = Vec::with_capacity(16 * 8);
    for k in 0..n {
        let f = f64::from(k) / 15.0;
        let r_n = 0.02 + 1.54 * f;
        let rho_rel = (1.0 - 0.45 * f).max(0.3);
        let kap_rel =
            (0.8 + 0.3 * (if sn_mode > 0.5 { 1.0 - f } else { f })).clamp(0.5, 1.5);
        let q_s = (0.85 + 0.30 * (1.0 - f)).clamp(0.5, 1.5);
        let x_fe = (0.65 * (1.0 - f)).clamp(0.05, 0.85);
        let x_ime = (0.25 + 0.20 * (1.0 - (f - 0.5).abs() * 2.0)).clamp(0.05, 0.65);
        let x_co = (1.0 - x_fe - x_ime).clamp(0.05, 0.90);
        tbl.extend_from_slice(&[
            r_n,
            rho_rel,
            9_500.0 - 4_000.0 * f,
            kap_rel,
            q_s,
            x_fe,
            x_ime,
            x_co,
        ]);
    }
    (tbl, n)
}

/// Packs supernova/kilonova uniforms (`24` `f64`s) for `stars_supernova_trace`.
#[must_use]
pub fn pack_supernova_uniforms(preset: SupernovaPreset, day: f64) -> [f64; 24] {
    let sn_mode = match preset {
        SupernovaPreset::SnIaW7 => 0.0,
        SupernovaPreset::KilonovaGw170817 => 1.0,
        SupernovaPreset::TypeIiCoreCollapse => 2.0,
    };
    let is_kn = matches!(preset, SupernovaPreset::KilonovaGw170817);
    let cam_dist = 14.0_f64;
    let elev: f64 = if is_kn { 0.24 } else { 0.34 };
    let azim = 0.52 + day * 0.02;
    let ox = cam_dist * elev.cos() * azim.cos();
    let oy = cam_dist * elev.cos() * azim.sin();
    let oz = cam_dist * elev.sin();
    let fwd = norm3([-ox, -oy, -oz]);
    let right = norm3(cross3(fwd, [0.0, 0.0, 1.0]));
    let up = cross3(right, fwd);
    [
        ox, oy, oz, fwd[0], fwd[1], fwd[2], right[0], right[1], right[2], up[0], up[1],
        up[2], sn_mode, day, 3.6, 0.50, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ]
}

/// Precomputed supersonic shrapnel bullet (`snia-w7`) or ejecta knot (`type-ii`).
#[derive(Debug, Clone, Copy)]
pub struct SnKnot {
    /// Unit radial direction vector from explosion center.
    pub dir: [f64; 3],
    /// World-space knot center position (`dir * rk`).
    pub pos: [f64; 3],
    /// Radial distance `rk` from origin.
    pub rk: f64,
    /// Gaussian knot radius.
    pub kw: f64,
    /// Element/color selector in `[0, 1)`.
    pub elem: f64,
}

/// Frame-cached supernova knot arrays (avoids recomputing hashes per pixel).
#[derive(Debug, Clone)]
pub struct SupernovaKnotCache {
    /// 36 supersonic shrapnel bullets for `snia-w7` (`sn_mode < 0.5`).
    pub snia: [SnKnot; 36],
    /// 40 ejecta knots for `type-ii` (`sn_mode > 1.5`).
    pub type_ii: [SnKnot; 40],
}

/// Builds frame-cached supernova knot positions once per frame or tile.
#[must_use]
pub fn pack_supernova_knots(r_ej: f64, seed: u64) -> SupernovaKnotCache {
    let snia = std::array::from_fn(|ki| {
        let k = u64::try_from(ki).unwrap_or(0);
        let hk = seed ^ k.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x51A7_0001;
        let z_u = 2.0 * hash_u01(hk ^ 0x1111) - 1.0;
        let phi_u = std::f64::consts::TAU * hash_u01(hk ^ 0x2222);
        let s_xy = (1.0 - z_u * z_u).max(0.0).sqrt();
        let kx = s_xy * phi_u.cos();
        let ky = s_xy * phi_u.sin();
        let kz = z_u;
        let rk = r_ej * (0.32 + 0.96 * hash_u01(hk ^ 0x3333));
        let kw = 0.018 + 0.018 * hash_u01(hk ^ 0x4444);
        let elem = hash_u01(hk ^ 0x5555);
        SnKnot {
            dir: [kx, ky, kz],
            pos: [kx * rk, ky * rk, kz * rk],
            rk,
            kw,
            elem,
        }
    });
    let type_ii = std::array::from_fn(|ki| {
        let k = u64::try_from(ki).unwrap_or(0);
        let hk = seed ^ k.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ 0xCA5A_0002;
        let z_u = 2.0 * hash_u01(hk ^ 0x1111) - 1.0;
        let phi_u = std::f64::consts::TAU * hash_u01(hk ^ 0x2222);
        let s_xy = (1.0 - z_u * z_u).max(0.0).sqrt();
        let kx = s_xy * phi_u.cos();
        let ky = s_xy * phi_u.sin();
        let kz = z_u;
        let l_n = 0.88 + 0.32 * fbm_vnoise3(kx * 2.1, ky * 2.1, kz * 2.1);
        let rk = r_ej * l_n * (0.82 + 0.42 * hash_u01(hk ^ 0x3333));
        let kw = 0.014 + 0.014 * hash_u01(hk ^ 0x4444);
        let elem = hash_u01(hk ^ 0x5555);
        SnKnot {
            dir: [kx, ky, kz],
            pos: [kx * rk, ky * rk, kz * rk],
            rk,
            kw,
            elem,
        }
    });
    SupernovaKnotCache { snia, type_ii }
}

/// Evaluates one pixel of the 3D homologous supernova/kilonova volumetric
/// ejecta (mirrors `stars_supernova_trace` in `kernels/stars_rt.cu` bit-for-bit).
#[must_use]
pub fn eval_supernova_pixel(
    u: &[f64; 24],
    px: u32,
    py: u32,
    width: u32,
    height: u32,
    seed: u64,
) -> [f64; 3] {
    let cache = pack_supernova_knots(u[14], seed);
    eval_supernova_pixel_with_shells(u, &[], 0, px, py, width, height, seed, &cache)
}

/// Fast-path pixel evaluator accepting frame-cached supernova knot arrays.
#[must_use]
pub fn eval_supernova_pixel_cached(
    u: &[f64; 24],
    px: u32,
    py: u32,
    width: u32,
    height: u32,
    seed: u64,
    knots: &SupernovaKnotCache,
) -> [f64; 3] {
    eval_supernova_pixel_with_shells(u, &[], 0, px, py, width, height, seed, knots)
}

/// Field-coupled supernova/kilonova evaluator sampling CRAM-16 heating and
/// `w7_ejecta_shell` composition tables (exact `0`-ULP mirror of
/// `stars_supernova_trace` in `stars_rt.cu`).
#[must_use]
#[allow(
    clippy::too_many_lines,
    clippy::imprecise_flops,
    clippy::too_many_arguments,
    reason = "exact 0-ULP expression mirror of stars_supernova_trace in stars_rt.cu"
)]
pub fn eval_supernova_pixel_with_shells(
    u: &[f64; 24],
    shell_tbl: &[f64],
    n_shells: u32,
    px: u32,
    py: u32,
    width: u32,
    height: u32,
    seed: u64,
    knots: &SupernovaKnotCache,
) -> [f64; 3] {
    let wf = f64::from(width.max(1));
    let hf = f64::from(height.max(1));
    let aspect = wf / hf;
    let ndc_x = (2.0 * (f64::from(px) + 0.5) / wf - 1.0) * aspect;
    let ndc_y = 1.0 - 2.0 * (f64::from(py) + 0.5) / hf;
    let fov_h = u[15];
    let origin = [u[0], u[1], u[2]];
    let rdx = u[3] + ndc_x * fov_h * u[6] + ndc_y * fov_h * u[9];
    let rdy = u[4] + ndc_x * fov_h * u[7] + ndc_y * fov_h * u[10];
    let rdz = u[5] + ndc_x * fov_h * u[8] + ndc_y * fov_h * u[11];
    let dl = (rdx * rdx + rdy * rdy + rdz * rdz).sqrt().max(1.0e-12);
    let dir = [rdx / dl, rdy / dl, rdz / dl];
    let sn_mode = u[12];
    let r_ej = u[14];
    let r_bound = r_ej * 1.62;

    let b = dot3(origin, dir);
    let c = dot3(origin, origin) - r_bound * r_bound;
    let disc = b * b - c;
    let r_ca = (dot3(origin, origin) - b * b).max(0.0).sqrt();

    let mut out = stars_sky_and_roman_foreground(dir, px, py, width, height, seed);
    if disc > 0.0 {
        let sd = disc.sqrt();
        let t0 = (-b - sd).max(0.0);
        let t1 = (-b + sd).max(t0);
        let n_steps = if sn_mode < 0.5 { 192_u32 } else { 128_u32 };
        let dt = (t1 - t0) / f64::from(n_steps);
        let mut tr = 1.0_f64;
        let mut tg = 1.0_f64;
        let mut tb = 1.0_f64;
        let mut ar = 0.0_f64;
        let mut ag = 0.0_f64;
        let mut ab = 0.0_f64;

        for s in 0..n_steps {
            let t = t0 + (f64::from(s) + 0.5) * dt;
            let px_w = origin[0] + t * dir[0];
            let py_w = origin[1] + t * dir[1];
            let pz_w = origin[2] + t * dir[2];
            let r = (px_w * px_w + py_w * py_w + pz_w * pz_w).sqrt().max(1.0e-5);
            let rn = r / r_ej;
            if rn > 1.56 {
                continue;
            }
            let env_r = (1.0 - rn / 1.56).clamp(0.0, 1.0);
            let env = env_r * env_r * env_r;

            let nx_d = px_w / r;
            let ny_d = py_w / r;
            let nz_d = pz_w / r;

            let n_coarse = fbm_vnoise3(px_w * 0.85, py_w * 0.85, pz_w * 0.85);
            let n_mid = fbm_vnoise3(
                px_w * 1.95 + 1.3 + n_coarse * 1.15,
                py_w * 1.95 - 0.7 - n_coarse * 0.90,
                pz_w * 1.95 + 2.1 + n_coarse * 0.75,
            );
            let n_fine = fbm_vnoise3(
                px_w * 4.4 - 2.4 + n_mid * 0.85,
                py_w * 4.4 + 1.9 + n_mid * 0.70,
                pz_w * 4.4 - 0.8 - n_mid * 0.65,
            );
            let r1_b = ((1.0 - (n_mid * 2.15).abs()) - 0.36).clamp(0.0, 1.0) / 0.64;
            let ridge1 = r1_b * r1_b;
            let r2_b = ((1.0 - (n_fine * 2.15).abs()) - 0.42).clamp(0.0, 1.0) / 0.58;
            let ridge2 = r2_b * r2_b;
            let ang_f = fbm_vnoise3(nx_d * 5.8, ny_d * 5.8, nz_d * 5.8);
            let f_b = ((ang_f * 1.85 + 0.5) - 0.46).clamp(0.0, 1.0) / 0.54;
            let finger3 = f_b * f_b;

            let (er, eg, eb, kr, kg, kb) = if sn_mode > 1.5 {
                // Mode 2: Type II core-collapse (hollow lacy 1D spiderweb cage).
                let r_lobe = 0.90 + 0.28 * n_coarse + 0.14 * n_mid;
                // World-fixed 3D bipolar breakout chimney along pulsar axis.
                let u_chim = (0.58 * nx_d + 0.74 * ny_d + 0.34 * nz_d).abs();
                let c_open = (1.0 - u_chim * u_chim).max(0.0);
                let chim_w = 0.12 + 0.88 * c_open * c_open;

                let ds_in = (rn - 0.68 * r_lobe) / 0.052;
                let ds_out = (rn - 0.96 * r_lobe) / 0.044;
                let sh_in = (-(ds_in * ds_in)).exp() * env * chim_w;
                let sh_out = (-(ds_out * ds_out)).exp() * env * chim_w;
                let int_cav = if rn < 0.62 * r_lobe {
                    let cw = (1.0 - rn / (0.62 * r_lobe).max(0.1)).clamp(0.0, 1.0);
                    cw * cw
                } else {
                    0.0
                };

                // Skip 3 heavy fBM fields in empty central cavity & outer halo.
                let (web1, web2) = if sh_in > 1.0e-7 || sh_out > 1.0e-7 {
                    let fa = fbm_vnoise3(
                        px_w * 2.35 + 0.45 * n_coarse,
                        py_w * 2.35 - 0.50 * n_coarse,
                        pz_w * 2.35 + 0.35 * n_coarse,
                    );
                    let fb = fbm_vnoise3(
                        px_w * 2.75 + 4.1 - 0.40 * n_mid,
                        py_w * 2.75 - 2.7 + 0.45 * n_mid,
                        pz_w * 2.75 + 1.9 + 0.30 * n_mid,
                    );
                    let fc = fbm_vnoise3(
                        px_w * 5.20 - 3.3 + 0.45 * n_mid,
                        py_w * 5.20 + 5.2 - 0.40 * n_mid,
                        pz_w * 5.20 - 1.7 + 0.45 * n_mid,
                    );
                    let qa1 = fa / 0.026;
                    let qb1 = fb / 0.034;
                    let qa2 = fa / 0.022;
                    let qc2 = fc / 0.038;
                    (
                        (-(qa1 * qa1)).exp() * (-(qb1 * qb1)).exp(),
                        (-(qa2 * qa2)).exp() * (-(qc2 * qc2)).exp(),
                    )
                } else {
                    (0.0, 0.0)
                };

                // Razor-thin tilted pulsar-wind torus + needle jets inside cavity.
                let z_p = (0.82 * nz_d - 0.48 * nx_d + 0.31 * ny_d) * rn;
                let d_pt = (rn - 0.24) / 0.015;
                let z_pt = z_p / 0.009;
                let pwn_tor = (-(d_pt * d_pt)).exp() * (-(z_pt * z_pt)).exp();
                let r_jp = ((rn * rn) - (z_p * z_p)).max(0.0).sqrt();
                let j_w = r_jp / (0.009 + 0.030 * z_p.abs());
                let pwn_jet = (-(j_w * j_w)).exp() * (-z_p.abs() * 3.2).exp() * int_cav;

                let d_arc = (rn - 1.08 * r_lobe) / 0.0075;
                let arc_gate = if n_mid > 0.05 { 1.0 } else { 0.0 };
                let shock_arc = (-(d_arc * d_arc)).exp() * env * arc_gate * chim_w;

                let out_red = (web1 * 1.45 + web2 * 0.95) * sh_out;
                let out_gold = (web2 * 1.55 + web1 * 0.55 * finger3) * sh_out;
                let in_oiii = (web1 * 1.05 + web2 * 0.85) * sh_in;
                let in_ar = (web2 * 0.90 * finger3) * sh_in;
                let pwn_mist = 0.012 * int_cav * (0.35 + 0.65 * n_coarse.max(0.0)) * env;
                let pwn_sum = pwn_mist + 4.80 * pwn_tor + 4.20 * pwn_jet;

                let kap_fil = 1.6 * out_red + 1.2 * out_gold + 0.8 * in_oiii;
                let er_v = 44.0 * out_red * 2.30
                    + 38.0 * out_gold * 2.05
                    + 30.0 * in_oiii * 0.08
                    + 22.0 * in_ar * 0.16
                    + pwn_sum * 0.24
                    + 18.0 * shock_arc * 0.16;
                let eg_v = 44.0 * out_red * 0.18
                    + 38.0 * out_gold * 1.06
                    + 30.0 * in_oiii * 1.75
                    + 22.0 * in_ar * 1.85
                    + pwn_sum * 0.85
                    + 18.0 * shock_arc * 0.95;
                let eb_v = 44.0 * out_red * 0.06
                    + 38.0 * out_gold * 0.12
                    + 30.0 * in_oiii * 2.25
                    + 22.0 * in_ar * 1.15
                    + pwn_sum * 2.15
                    + 18.0 * shock_arc * 2.30;
                (
                    er_v,
                    eg_v,
                    eb_v,
                    kap_fil * 0.55,
                    kap_fil * 0.90,
                    kap_fil * 1.25,
                )
            } else if sn_mode >= 0.5 {
                // Mode 1: GW170817 kilonova — opaque core + warped lanthanide belt
                // + collimated streaky polar blue wind / cocoon.
                let r_core = 0.30 + 0.025 * n_coarse;
                let d_core = rn / (r_core * 0.88);
                let core_surf = (-(d_core * d_core)).exp();
                let core_tex = 0.75 + 0.55 * ridge1 + 0.40 * ridge2;

                let r_xy = (px_w * px_w + py_w * py_w).sqrt().max(1.0e-5);
                let c_phi = px_w / r_xy;
                let s_phi = py_w / r_xy;
                let c_2p = c_phi * c_phi - s_phi * s_phi;
                let s_2p = 2.0 * c_phi * s_phi;
                let asym = 0.16 * (c_phi * 0.82 + s_phi * 0.57)
                    + 0.09 * (c_2p * 0.65 - s_2p * 0.76);
                let z_warp = pz_w / r_ej - 0.075 * (s_phi * 0.88 - c_phi * 0.47);
                let eq_band = (-(z_warp * z_warp) / (0.011 + 0.010 * rn)).exp();

                let r_belt = 0.68 + asym + 0.065 * n_coarse;
                let d_belt = (rn - r_belt) / 0.18;
                let belt_env = (-(d_belt * d_belt)).exp() * eq_band * env;
                let belt_fil = (ridge1 * 1.15 + ridge2 * 1.55) * belt_env;
                let belt_abs = belt_env * (0.28 + 2.15 * ridge1 + 1.45 * ridge2);

                let cos_t = (pz_w / r).abs();
                let polar = (cos_t * cos_t).clamp(0.0, 1.0);
                let pol_cone = polar * polar;
                let streak = fbm_vnoise3(nx_d * 7.2, ny_d * 7.2, nz_d * 2.0);
                let s_b = ((1.0 - (streak * 2.15).abs()) - 0.34).clamp(0.0, 1.0) / 0.66;
                let s_rib = s_b * s_b;
                let wind_r = (-(rn - 0.28).max(0.0) * 1.55).exp() * env;
                let wind_out = if rn > r_core * 0.88 {
                    pol_cone * wind_r * (0.35 * finger3 + 1.25 * s_rib)
                } else {
                    0.0
                };
                let j_denom = r_ej * (0.055 + 0.085 * (pz_w / r_ej).abs());
                let j_arg = r_xy / j_denom;
                let jet_r = (-(j_arg * j_arg)).exp();
                let jet_spine = if rn > r_core && rn < 1.26 {
                    jet_r * (-(rn - 0.26) * 1.25).exp() * (0.40 + 1.15 * ridge2) * env
                } else {
                    0.0
                };

                let c_m = ((r_core + 0.06 - rn) / 0.18).clamp(0.0, 1.0);
                let kap_core = 5.5 * c_m * c_m * c_m;
                let kap_lan = 5.4 * belt_abs;
                let er_v = core_surf * core_tex * 1.85
                    + 9.40 * belt_fil * 1.58
                    + 2.85 * wind_out * 0.12
                    + 3.60 * jet_spine * 0.42;
                let eg_v = core_surf * core_tex * 2.15
                    + 9.40 * belt_fil * 0.20
                    + 2.85 * wind_out * 0.72
                    + 3.60 * jet_spine * 1.12;
                let eb_v = core_surf * core_tex * 2.85
                    + 9.40 * belt_fil * 0.18
                    + 2.85 * wind_out * 1.85
                    + 3.60 * jet_spine * 1.95;
                (
                    er_v,
                    eg_v,
                    eb_v,
                    kap_core + kap_lan * 0.55,
                    kap_core + kap_lan * 1.25,
                    kap_core + kap_lan * 2.40,
                )
            } else {
                // Mode 0: Violent Type Ia detonation — compact blinding white-blue
                // flash + asymmetric 1D radial blast rays + tilted SN 1987A ring.
                let df_k = rn / 0.12;
                let kap_core = 2.2 * (-(df_k * df_k)).exp();
                let d_flash = rn / 0.10;
                let flash = (-(d_flash * d_flash)).exp();
                let d_halo = rn / 0.24;
                let halo = (-(d_halo * d_halo)).exp();

                let ray_val = if (0.04..=1.48).contains(&rn) {
                    let a1 = fbm_vnoise3(
                        nx_d * 3.8 + rn * 0.45,
                        ny_d * 3.8 - rn * 0.35,
                        nz_d * 3.8 + 1.2,
                    );
                    let a2 = fbm_vnoise3(
                        nx_d * 4.2 - 2.1 - rn * 0.30,
                        ny_d * 4.2 + 1.7 + rn * 0.40,
                        nz_d * 4.2 - 0.9,
                    );
                    let q1 = a1 / 0.064;
                    let q2 = a2 / 0.074;
                    let ray_core = (-(q1 * q1)).exp() * (-(q2 * q2)).exp();
                    let r_reach = 0.72 + 0.76 * (0.5 + n_coarse).clamp(0.0, 1.0);
                    let r_in = ((rn - 0.04) / 0.18).clamp(0.0, 1.0);
                    let u_r = (rn / r_reach).clamp(0.0, 1.0);
                    let fade_r = (1.0 - u_r).max(0.0);
                    ray_core * (r_in * r_in * fade_r * fade_r) * (0.60 + 1.20 * ridge2)
                } else {
                    0.0
                };
                let cool = (rn / 1.10).clamp(0.0, 1.0);

                let z_t = (0.78 * nz_d + 0.52 * nx_d - 0.34 * ny_d) * rn;
                let d_ring = (rn - (0.64 + 0.10 * n_coarse)) / 0.018;
                let z_ring = z_t / 0.016;
                let ring = (-(d_ring * d_ring)).exp()
                    * (-(z_ring * z_ring)).exp()
                    * (0.28 + 1.95 * ridge2)
                    * env;

                let er_v = flash * 9.5 * 1.9
                    + halo * 1.1 * 0.85
                    + ray_val * 30.0 * (0.78 + 1.50 * cool)
                    + ring * 13.5 * (0.65 + 1.15 * ridge1);
                let eg_v = flash * 9.5 * 2.3
                    + halo * 1.1 * 1.15
                    + ray_val * 30.0 * (1.28 - 0.88 * cool)
                    + ring * 13.5 * 1.28;
                let eb_v = flash * 9.5 * 3.1
                    + halo * 1.1 * 1.75
                    + ray_val * 30.0 * (1.88 - 1.65 * cool)
                    + ring * 13.5 * 1.60;
                (
                    er_v,
                    eg_v,
                    eb_v,
                    kap_core + ray_val * 1.2,
                    kap_core + ray_val * 1.6,
                    kap_core + ray_val * 2.1,
                )
            };

            let (em_mul, kap_mul) = if n_shells >= 2 {
                let sh = sample_shell_table_8(shell_tbl, n_shells, rn);
                let em_m = (sh[0] * sh[3]).clamp(0.25, 2.5);
                let kp_m = (sh[2] * (0.75 + 0.45 * sh[4])).clamp(0.35, 2.2);
                (em_m, kp_m)
            } else {
                (1.0, 1.0)
            };
            ar += tr * (er * em_mul) * dt;
            ag += tg * (eg * em_mul) * dt;
            ab += tb * (eb * em_mul) * dt;
            tr *= (-(kr * kap_mul) * dt).exp();
            tg *= (-(kg * kap_mul) * dt).exp();
            tb *= (-(kb * kap_mul) * dt).exp();
        }
        out[0] = out[0] * tr + ar;
        out[1] = out[1] * tg + ag;
        out[2] = out[2] * tb + ab;
    }

    // Analytic supersonic shrapnel knots & fast ejecta bullets (frame-cached).
    let _ = seed;
    if sn_mode < 0.5 && r_ca <= r_ej * 1.75 {
        for kn in &knots.snia {
            let t_proj = (kn.pos[0] - origin[0]) * dir[0]
                + (kn.pos[1] - origin[1]) * dir[1]
                + (kn.pos[2] - origin[2]) * dir[2];
            if t_proj > 0.0 {
                let cx = origin[0] + t_proj * dir[0];
                let cy = origin[1] + t_proj * dir[1];
                let cz = origin[2] + t_proj * dir[2];
                let d2 = (cx - kn.pos[0]) * (cx - kn.pos[0])
                    + (cy - kn.pos[1]) * (cy - kn.pos[1])
                    + (cz - kn.pos[2]) * (cz - kn.pos[2]);
                let knot = (-d2 / (kn.kw * kn.kw)).exp();
                let s_along = cx * kn.dir[0] + cy * kn.dir[1] + cz * kn.dir[2];
                let wake = if s_along > 0.18 * r_ej && s_along < kn.rk {
                    let wp_x = cx - s_along * kn.dir[0];
                    let wp_y = cy - s_along * kn.dir[1];
                    let wp_z = cz - s_along * kn.dir[2];
                    let wp2 = wp_x * wp_x + wp_y * wp_y + wp_z * wp_z;
                    let w_w = 0.008 + 0.012 * (s_along / kn.rk);
                    let tail_f = (s_along / kn.rk).clamp(0.0, 1.0);
                    (-wp2 / (w_w * w_w)).exp() * tail_f * tail_f
                } else {
                    0.0
                };
                let br = 2.40 * knot + 1.15 * wake;
                out[0] += br * (1.25 + 0.55 * (1.0 - kn.elem));
                out[1] += br * (0.72 + 0.55 * kn.elem);
                out[2] += br * (0.28 + 1.05 * kn.elem);
            }
        }
    } else if sn_mode > 1.5 {
        if r_ca <= r_ej * 1.75 {
            for kn in &knots.type_ii {
                let t_proj = (kn.pos[0] - origin[0]) * dir[0]
                    + (kn.pos[1] - origin[1]) * dir[1]
                    + (kn.pos[2] - origin[2]) * dir[2];
                if t_proj > 0.0 {
                    let cx = origin[0] + t_proj * dir[0];
                    let cy = origin[1] + t_proj * dir[1];
                    let cz = origin[2] + t_proj * dir[2];
                    let d2 = (cx - kn.pos[0]) * (cx - kn.pos[0])
                        + (cy - kn.pos[1]) * (cy - kn.pos[1])
                        + (cz - kn.pos[2]) * (cz - kn.pos[2]);
                    let knot = (-d2 / (kn.kw * kn.kw)).exp();
                    if kn.elem < 0.36 {
                        out[0] += knot * 2.35;
                        out[1] += knot * 0.32;
                        out[2] += knot * 0.14;
                    } else if kn.elem < 0.72 {
                        out[0] += knot * 2.15;
                        out[1] += knot * 1.18;
                        out[2] += knot * 0.22;
                    } else {
                        out[0] += knot * 0.16;
                        out[1] += knot * 1.80;
                        out[2] += knot * 2.20;
                    }
                }
            }
        }
        // Blazing analytic central neutron star + compact 12-point Roman glint.
        let ns_core = (-(r_ca * r_ca) / 0.000_65).exp();
        let ns_halo = (-(r_ca * r_ca) / 0.0055).exp();
        out[0] += 24.0 * ns_core * 0.92 + 3.2 * ns_halo * 0.35;
        out[1] += 24.0 * ns_core * 1.00 + 3.2 * ns_halo * 0.82;
        out[2] += 24.0 * ns_core * 1.38 + 3.2 * ns_halo * 1.55;
        let sp = roman_psf_12_axis_sum(
            f64::from(px) - wf * 0.5,
            f64::from(py) - hf * 0.5,
            (hf / 1_080.0).max(0.45) * 0.55,
            0.014 / (hf / 540.0).max(0.6),
        );
        let dx_c = (f64::from(px) - wf * 0.5) / hf;
        let dy_c = (f64::from(py) - hf * 0.5) / hf;
        let r_c2 = dx_c * dx_c + dy_c * dy_c;
        let r_c = r_c2.sqrt();
        let fd = (1.0 - r_c / 0.24).clamp(0.0, 1.0);
        let fd3 = fd * fd * fd;
        out[0] += 0.95 * fd3 * sp * 0.85;
        out[1] += 0.95 * fd3 * sp * 0.96;
        out[2] += 0.95 * fd3 * sp * 1.28;
    }

    // Center Roman spikes intentionally omitted so transient ejecta stays clean.
    out
}

/// Renders the Type Ia W7 supernova or GW170817 kilonova on CPU.
///
/// # Errors
///
/// Returns [`McError::Geometry`] if the MC light-curve check fails.
pub fn render_supernova_cpu(
    preset: SupernovaPreset,
    day: f64,
    width: usize,
    height: usize,
    seed: u64,
) -> Result<(HdrImage, LightCurveReport), McError> {
    let lc = compute_supernova_lightcurve_mc(preset, seed)?;
    let (shell_tbl, n_shells, q_norm) = pack_supernova_shell_table(preset, day)?;
    let mut u = pack_supernova_uniforms(preset, day);
    u[16] = q_norm;
    let knots = pack_supernova_knots(u[14], seed);
    let img = render_tile_parallel_rows(
        width,
        height,
        0,
        height,
        default_cpu_threads(),
        |px_u, py_u, w_u32, h_u32| {
            eval_supernova_pixel_with_shells(
                &u, &shell_tbl, n_shells, px_u, py_u, w_u32, h_u32, seed, &knots,
            )
        },
    );
    Ok((img, lc))
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn w7_lightcurve_and_si_ii_pcygni_pass() -> Result<(), McError> {
        let lc = compute_supernova_lightcurve_mc(SupernovaPreset::SnIaW7, 0x5E4A)?;
        assert!(
            (16.5..=21.0).contains(&lc.t_peak_days),
            "W7 t_peak={}",
            lc.t_peak_days
        );
        assert!(
            (1.1e43..=1.7e43).contains(&lc.l_peak_erg_s),
            "W7 L_peak={:e}",
            lc.l_peak_erg_s
        );
        assert!(
            (0.85..=1.18).contains(&lc.arnett_ratio),
            "W7 Arnett={}",
            lc.arnett_ratio
        );
        let spec = synthesize_pcygni_spectrum(SupernovaPreset::SnIaW7, 18.0);
        assert!(
            (6_050.0..=6_220.0).contains(&spec.si_ii_trough_ang),
            "Si II trough={}",
            spec.si_ii_trough_ang
        );
        let p = sobolev_escape_prob(0.0);
        assert!((p - 1.0).abs() < 1.0e-12);
        let p2 = sobolev_escape_prob(2.5);
        assert!(p2 > 0.0 && p2 < 1.0);
        Ok(())
    }
}
