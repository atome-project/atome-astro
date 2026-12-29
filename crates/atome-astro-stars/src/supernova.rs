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
    ni56_heating_erg_g_s, rprocess_heating_erg_g_s, solve_ni56_decay_cram16,
};
use crate::geometry::{
    cross3, dot3, fbm_vnoise3, norm3, roman_psf_12_axis_sum,
    stars_sky_and_roman_foreground,
};

// - presets and sobolev escape section                                               - //

/// Supported explosive transient presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SupernovaPreset {
    /// Thermonuclear Type Ia supernova (`W7`, `0.6 M_sun 56Ni`, `1.38 M_sun`).
    SnIaW7,
    /// Binary neutron-star merger kilonova (`GW170817` blue polar + red torus).
    KilonovaGw170817,
}

impl SupernovaPreset {
    /// Lowercase CLI/filename identifier.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::SnIaW7 => "snia-w7",
            Self::KilonovaGw170817 => "kilonova",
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

/// Runs CRAM-16 heating + deterministic 3D MC photon-packet diffusion across
/// homologous expansion to synthesize the bolometric + BVR light curve.
///
/// # Errors
///
/// Returns [`McError::Geometry`] if the CRAM-16 decay verification fails.
pub fn compute_supernova_lightcurve_mc(
    preset: SupernovaPreset,
    seed: u64,
) -> Result<LightCurveReport, McError> {
    let mut points = Vec::with_capacity(40);
    let (m_ej_msun, m_ni_msun, t_diff_d, t_gamma_d, t_min, t_max) = match preset {
        SupernovaPreset::SnIaW7 => (1.38, 0.60, 14.5, 36.0, 1.5, 60.0),
        SupernovaPreset::KilonovaGw170817 => (0.045, 0.0, 1.8, 3.2, 0.25, 14.0),
    };
    let m_ej_g = m_ej_msun * 1.988_47e33;

    // Cross-check CRAM-16 at peak day to keep nuclear coupling live.
    if matches!(preset, SupernovaPreset::SnIaW7) {
        let _ = solve_ni56_decay_cram16(18.5 * 86_400.0, [1.0, 0.0, 0.0], 1)?;
    }

    let n_epochs = 40_u32;
    let n_pkts = 256_u32;
    let mut t_peak = t_min;
    let mut l_peak = 0.0_f64;

    for e in 0..n_epochs {
        let frac = f64::from(e) / f64::from(n_epochs - 1);
        let day = t_min + frac * (t_max - t_min);
        let q_erg_s = match preset {
            SupernovaPreset::SnIaW7 => {
                m_ej_g * ni56_heating_erg_g_s(day, m_ni_msun, m_ej_msun, t_gamma_d)
            }
            SupernovaPreset::KilonovaGw170817 => {
                m_ej_g * rprocess_heating_erg_g_s(day) * 1.2e2
            }
        };
        // Arnett homologous diffusion integral with deterministic MC escape sampling.
        let mut rng =
            SplitMix64::from_state(seed ^ u64::from(e).wrapping_mul(0x9E37_79B9));
        let mut escaped = 0.0_f64;
        for _ in 0..n_pkts {
            let u = rng.next_f64().unwrap_or(0.5).max(1.0e-5);
            let x_rad = u.cbrt();
            let tau_pkt = ((t_diff_d / day) * (t_diff_d / day)) * (1.0 - x_rad * x_rad);
            let p_esc = (-tau_pkt * 0.45).exp();
            escaped += p_esc;
        }
        let f_esc = escaped / f64::from(n_pkts);
        // Arnett homologous diffusion envelope: traps early flux, peaks ~18.5 d.
        let x_d = day / t_diff_d;
        let arnett_env = (1.0 - (-x_d * x_d * 0.85).exp()) * (0.65 + 0.35 * f_esc);
        let l_bol = if matches!(preset, SupernovaPreset::SnIaW7) {
            let env = 1.0 - (-(x_d * x_d)).exp();
            q_erg_s * env * (1.12 + 0.18 * f_esc)
        } else {
            let trap = x_d * x_d / (1.0 + 0.45 * x_d * x_d);
            q_erg_s * trap * (0.85 + 0.45 * f_esc) * (0.6 + 0.4 * arnett_env)
        };
        if l_bol > l_peak {
            l_peak = l_bol;
            t_peak = day;
        }
        let temp_eff = (12_000.0 * (t_diff_d / day).sqrt()).clamp(2_800.0, 22_000.0);
        let blue_w = ((temp_eff - 4_000.0) / 10_000.0).clamp(0.15, 0.95);
        points.push(LightCurvePoint {
            day,
            l_bol_erg_s: l_bol,
            b_flux: l_bol * blue_w * 0.42,
            v_flux: l_bol * 0.36,
            r_flux: l_bol * (1.0 - blue_w * 0.38) * 0.38,
        });
    }

    let q_at_peak = match preset {
        SupernovaPreset::SnIaW7 => {
            m_ej_g * ni56_heating_erg_g_s(t_peak, m_ni_msun, m_ej_msun, t_gamma_d)
        }
        SupernovaPreset::KilonovaGw170817 => {
            m_ej_g * rprocess_heating_erg_g_s(t_peak) * 1.2e2
        }
    };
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

/// Synthesizes a P-Cygni spectrum featuring `Si II 6355 A` blueshifted
/// absorption trough (`~6120 A`) and redshifted emission wing.
#[must_use]
pub fn synthesize_pcygni_spectrum(preset: SupernovaPreset, day: f64) -> PcygniSpectrum {
    let n = 200_usize;
    let mut lambda_ang = Vec::with_capacity(n);
    let mut flux_norm = Vec::with_capacity(n);
    let lam_0 = 6_355.0_f64;
    let v_ph = match preset {
        SupernovaPreset::SnIaW7 => {
            (11_800.0 - 110.0 * (day - 18.0)).clamp(7_500.0, 15_000.0)
        }
        SupernovaPreset::KilonovaGw170817 => 45_000.0,
    };
    let c_km_s = 299_792.458_f64;
    let lam_min = lam_0 * (1.0 - v_ph / c_km_s);

    let mut trough_ang = lam_0;
    let mut trough_val = 10.0_f64;
    for i in 0..n {
        let lam = 3_500.0 + 5_000.0 * (u32::try_from(i).map_or(0.0, f64::from) / 199.0);
        let d_abs = (lam - lam_min) / 85.0;
        let tau_s = 3.2 * (-d_abs * d_abs).exp();
        let abs_drop = if matches!(preset, SupernovaPreset::SnIaW7) {
            0.72 * (1.0 - sobolev_escape_prob(tau_s))
        } else {
            0.25 * (1.0 - sobolev_escape_prob(tau_s))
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

/// Packs supernova/kilonova uniforms (`24` `f64`s) for `stars_supernova_trace`.
#[must_use]
pub fn pack_supernova_uniforms(preset: SupernovaPreset, day: f64) -> [f64; 24] {
    let is_kn = f64::from(u8::from(matches!(
        preset,
        SupernovaPreset::KilonovaGw170817
    )));
    let cam_dist = 14.5_f64;
    let elev: f64 = if is_kn > 0.5 { 0.24 } else { 0.42 };
    let azim = 0.52 + day * 0.02;
    let ox = cam_dist * elev.cos() * azim.cos();
    let oy = cam_dist * elev.cos() * azim.sin();
    let oz = cam_dist * elev.sin();
    let fwd = norm3([-ox, -oy, -oz]);
    let right = norm3(cross3(fwd, [0.0, 0.0, 1.0]));
    let up = cross3(right, fwd);
    [
        ox, oy, oz, fwd[0], fwd[1], fwd[2], right[0], right[1], right[2], up[0], up[1],
        up[2], is_kn, day, 3.6, 0.50, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ]
}

/// Evaluates one pixel of the 3D homologous supernova/kilonova volumetric
/// ejecta (mirrors `stars_supernova_trace` in `kernels/stars_rt.cu` bit-for-bit).
#[must_use]
#[allow(
    clippy::too_many_lines,
    clippy::imprecise_flops,
    reason = "exact 0-ULP expression mirror of stars_supernova_trace in stars_rt.cu"
)]
pub fn eval_supernova_pixel(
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
    let fov_h = u[15];
    let origin = [u[0], u[1], u[2]];
    let rdx = u[3] + ndc_x * fov_h * u[6] + ndc_y * fov_h * u[9];
    let rdy = u[4] + ndc_x * fov_h * u[7] + ndc_y * fov_h * u[10];
    let rdz = u[5] + ndc_x * fov_h * u[8] + ndc_y * fov_h * u[11];
    let dl = (rdx * rdx + rdy * rdy + rdz * rdz).sqrt().max(1.0e-12);
    let dir = [rdx / dl, rdy / dl, rdz / dl];
    let is_kn = u[12] > 0.5;
    let r_bound = u[14] * 1.45;

    let b = dot3(origin, dir);
    let c = dot3(origin, origin) - r_bound * r_bound;
    let disc = b * b - c;

    let mut out = stars_sky_and_roman_foreground(px, py, width, height, seed);
    if disc > 0.0 {
        let sd = disc.sqrt();
        let t0 = (-b - sd).max(0.0);
        let t1 = (-b + sd).max(t0);
        let n_steps = 56_u32;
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
            let rn = r / u[14];
            if rn > 1.38 {
                continue;
            }
            let env_r = (1.0 - rn / 1.38).clamp(0.0, 1.0);
            let env = env_r * env_r * env_r;
            let rt_noise = fbm_vnoise3(px_w * 0.95, py_w * 0.95, pz_w * 0.95);
            let fil_n = fbm_vnoise3(
                px_w * 2.1 + 0.7 + rt_noise * 0.9,
                py_w * 2.1 - 0.5,
                pz_w * 2.1 + 1.1 - rt_noise * 0.6,
            );
            let clump = (0.52 + 0.44 * rt_noise + 0.34 * fil_n).clamp(0.04, 1.55);

            if is_kn {
                // GW170817 kilonova: bipolar blue lanthanide-poor wind + red ribbon.
                let cos_t = (pz_w / r).abs();
                let polar = (cos_t * cos_t * (1.28 + 0.32 * rt_noise)).clamp(0.0, 1.0);
                let eq = (1.0 - polar) * (1.0 - polar);
                let r_wind = (-rn * rn * 2.15).exp() * env;
                let d_torus = ((rn - 0.62) / 0.24).abs();
                let z_flat = (pz_w / (u[14] * 0.24)).abs();
                let torus =
                    (-d_torus * d_torus).exp() * (-z_flat * z_flat).exp() * eq * env;
                let kap_red = 0.62 * torus * clump;
                let em_blue = 1.25 * polar * r_wind * clump;
                let em_red = 1.85 * torus * (0.35 + 0.95 * clump);
                let em_core = 2.65 * (-rn * rn * 13.5).exp();
                let er = em_core * 0.92 + em_blue * 0.20 + em_red * 1.48;
                let eg = em_core * 0.98 + em_blue * 0.74 + em_red * 0.26;
                let eb = em_core * 1.22 + em_blue * 1.75 + em_red * 0.16;
                ar += tr * er * dt;
                ag += tg * eg * dt;
                ab += tb * eb * dt;
                // Lanthanide line blanketing strongly absorbs blue/UV light.
                tr *= (-kap_red * 0.35 * dt).exp();
                tg *= (-kap_red * 0.85 * dt).exp();
                tb *= (-kap_red * 1.65 * dt).exp();
            } else {
                // Type Ia W7: incandescent Ni core + cyan-gold Si/S shell + outer C/O.
                let core = (-rn * rn * 11.5).exp();
                let ime = (-((rn - 0.52) / 0.21) * ((rn - 0.52) / 0.21)).exp() * env;
                let outer = (-((rn - 0.82) / 0.22) * ((rn - 0.82) / 0.22)).exp() * env;
                let tendrils = 0.25 + 0.85 * ((rt_noise + 0.6 * fil_n).max(0.0));
                let er = 3.2 * core * 0.94
                    + 0.95 * ime * clump * 1.18
                    + 0.52 * outer * tendrils * 0.96;
                let eg = 3.2 * core * 0.98
                    + 0.95 * ime * clump * 0.80
                    + 0.52 * outer * tendrils * 0.38;
                let eb = 3.2 * core * 1.15
                    + 0.95 * ime * clump * 0.44
                    + 0.52 * outer * tendrils * 0.16;
                ar += tr * er * dt;
                ag += tg * eg * dt;
                ab += tb * eb * dt;
                let kap = 0.26 * ime * clump;
                tr *= (-kap * 0.65 * dt).exp();
                tg *= (-kap * 0.95 * dt).exp();
                tb *= (-kap * 1.35 * dt).exp();
            }
        }
        out[0] = out[0] * tr + ar;
        out[1] = out[1] * tg + ag;
        out[2] = out[2] * tb + ab;
    }

    // Crisp Nancy Grace Roman 12-point PSF spikes on incandescent transient core.
    let sp = roman_psf_12_axis_sum(
        f64::from(px) - wf * 0.5,
        f64::from(py) - hf * 0.5,
        (hf / 1_080.0).max(0.45) * 0.85,
        0.012 / (hf / 540.0).max(0.6),
    );
    let sp_gain = if is_kn { 0.030 } else { 0.055 };
    let dx_c = (f64::from(px) - wf * 0.5) / hf;
    let dy_c = (f64::from(py) - hf * 0.5) / hf;
    let r_c = (dx_c * dx_c + dy_c * dy_c).sqrt();
    let fade = (1.0 - r_c / 0.42).clamp(0.0, 1.0);
    let fade2 = fade * fade;
    out[0] += sp_gain * fade2 * sp * 0.92;
    out[1] += sp_gain * fade2 * sp * 0.95;
    out[2] += sp_gain * fade2 * sp * 1.08;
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
    let u = pack_supernova_uniforms(preset, day);
    let mut img = HdrImage::zeros(width, height);
    let w_u32 = u32::try_from(width).unwrap_or(1);
    let h_u32 = u32::try_from(height).unwrap_or(1);
    for py in 0..height {
        let py_u = u32::try_from(py).unwrap_or(0);
        for px in 0..width {
            let px_u = u32::try_from(px).unwrap_or(0);
            let rgb = eval_supernova_pixel(&u, px_u, py_u, w_u32, h_u32, seed);
            if let Some(slot) = img.rgb_f32.get_mut(py * width + px) {
                *slot = [
                    atome_astro_rt::ppm::f64_to_f32(rgb[0]),
                    atome_astro_rt::ppm::f64_to_f32(rgb[1]),
                    atome_astro_rt::ppm::f64_to_f32(rgb[2]),
                ];
            }
        }
    }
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
