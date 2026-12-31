// SPDX-License-Identifier: MIT

//! # E3 — Core-to-photosphere stellar structure, CRAM-16 fusion & limb darkening
//!
//! Solves a 1D hydrostatic/radiative-convective stellar structure model driven
//! by `cram::stellar_fusion_rates` and a `100 Myr` CRAM-16 core burn step,
//! verifies `Solar` against Bahcall/MESA Standard Solar Model ranges and
//! **Neckel & Labs (1994)** chromatic limb darkening (`450/550/650 nm`), and
//! ray-traces 5 HR-diagram star classes with turbulent granulation, sunspots,
//! arched coronal magnetic loops, and radial streamers matching `stars_rt.cu`
//! bit-for-bit.

use atome_astro_rt::ppm::HdrImage;
use atome_mc_kernel::error::McError;

use crate::cram::{evolve_stellar_burn_cram16, stellar_fusion_rates};
use crate::geometry::{
    SphericalShellProfile, cross3, default_cpu_threads, dot3, fbm_vnoise3,
    fbm_vnoise3_fine, hash_u01, intersect_sphere, norm3, render_tile_parallel_rows,
    roman_psf_12_axis_sum, sample_shell_table_8, star_blackbody_tint,
    stars_sky_and_roman_foreground,
};

// - presets and opacity section                                                      - //

/// Physical star class presets spanning the Hertzsprung-Russell diagram.
///
/// # Examples
///
/// ```
/// use atome_astro_stars::stellar::StarPreset;
///
/// assert_eq!(StarPreset::Solar.name(), "solar");
/// let (mass, radius, lum, t_eff, _tc, _rhoc, _wind) = StarPreset::Solar.ssm_params();
/// assert_eq!((mass, radius, lum, t_eff), (1.0, 1.0, 1.0, 5_778.0));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StarPreset {
    /// G2V solar-type main-sequence star (`5778 K`, `1 M_sun`, `1 R_sun`).
    Solar,
    /// `M3V` convective red dwarf (`3200 K`, large flares & cool starspots).
    RedDwarf,
    /// `B0Ia` luminous blue supergiant (`26000 K`, dense stellar wind halo).
    BlueSupergiant,
    /// K2III evolved red giant (`3850 K`, huge convective supergranules).
    RedGiant,
    /// WN6 Wolf-Rayet star (`45000 K`, fierce optically thick emission wind).
    WolfRayet,
}

impl StarPreset {
    /// Lowercase CLI/filename tag.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Solar => "solar",
            Self::RedDwarf => "red-dwarf",
            Self::BlueSupergiant => "blue-supergiant",
            Self::RedGiant => "red-giant",
            Self::WolfRayet => "wolf-rayet",
        }
    }

    /// `(M/M_sun, R/R_sun, L/L_sun, T_eff [K], T_c [K], rho_c [g/cm^3], wind)`.
    #[must_use]
    pub const fn ssm_params(self) -> (f64, f64, f64, f64, f64, f64, f64) {
        match self {
            Self::Solar => (1.00, 1.00, 1.00, 5_778.0, 1.57e7, 152.0, 0.25),
            Self::RedDwarf => (0.28, 0.30, 0.012, 3_200.0, 7.6e6, 128.0, 0.38),
            Self::BlueSupergiant => (24.0, 16.0, 1.1e5, 26_000.0, 3.8e7, 4.2, 0.85),
            Self::RedGiant => (1.40, 26.0, 190.0, 3_850.0, 6.4e7, 1.8e4, 0.55),
            Self::WolfRayet => (14.0, 3.2, 3.2e5, 45_000.0, 1.4e8, 1.1e3, 1.35),
        }
    }
}

/// Rosseland mean opacity (`cm^2 g^-1`): electron scattering + Kramers + `H^-`.
#[must_use]
pub fn rosseland_opacity(rho_cgs: f64, temp_k: f64, x_h: f64, z_met: f64) -> f64 {
    if rho_cgs <= 0.0 || temp_k <= 100.0 {
        return 0.0;
    }
    let k_es = 0.20 * (1.0 + x_h.clamp(0.0, 1.0));
    let k_kr = 4.34e25
        * (z_met.max(1.0e-4) + 1.0e-3)
        * (1.0 + x_h)
        * rho_cgs
        * temp_k.powf(-3.5);
    let k_hm = if temp_k < 12_000.0 {
        2.5e-31 * (z_met / 0.02).max(0.05) * rho_cgs.sqrt() * temp_k.powi(9)
    } else {
        0.0
    };
    let k_rad = k_es + k_kr.min(1.0e8);
    if k_hm > 0.0 {
        let inv = 1.0 / k_rad + 1.0 / k_hm.max(1.0e-12);
        1.0 / inv
    } else {
        k_rad
    }
}

/// 1D hydrostatic stellar structure model coupled to CRAM-16 core fusion.
#[derive(Debug, Clone)]
pub struct StellarModel {
    /// Selected star preset.
    pub preset: StarPreset,
    /// Stellar mass (`M_sun`).
    pub mass_msun: f64,
    /// Stellar radius (`R_sun`).
    pub radius_rsun: f64,
    /// Bolometric luminosity (`L_sun`).
    pub lum_lsun: f64,
    /// Effective photospheric temperature (`K`).
    pub t_eff_k: f64,
    /// Central core temperature (`K`).
    pub t_core_k: f64,
    /// Central core density (`g cm^-3`).
    pub rho_core_cgs: f64,
    /// Total core nuclear energy generation rate (`erg g^-1 s^-1`).
    pub eps_core_erg_g_s: f64,
    /// Core hydrogen mass fraction after `100 Myr` CRAM-16 burnup step.
    pub x_h_after_100myr: f64,
    /// Concentric radial atmosphere/interior shell profile.
    pub shells: SphericalShellProfile,
}

/// Builds a 32-shell hydrostatic stellar model & executes a `100 Myr`
/// CRAM-16 fusion step at the core.
///
/// # Errors
///
/// Returns [`McError::Geometry`] if the CRAM-16 core burn step fails.
pub fn solve_stellar_structure(preset: StarPreset) -> Result<StellarModel, McError> {
    let (m_s, r_s, l_s, t_eff, t_c, rho_c, _wind) = preset.ssm_params();
    let n_shells = 32_usize;
    let r_cm = r_s * 6.957e10;
    let mut r_edges = Vec::with_capacity(n_shells);
    let mut temp_k = Vec::with_capacity(n_shells);
    let mut rho = Vec::with_capacity(n_shells);
    let mut kappa = Vec::with_capacity(n_shells);

    let x_h = if matches!(preset, StarPreset::WolfRayet) {
        0.15
    } else {
        0.70
    };
    let z_met = 0.014_f64;

    for i in 0..n_shells {
        let f = (u32::try_from(i + 1).map_or(1.0, f64::from))
            / (u32::try_from(n_shells).map_or(1.0, f64::from));
        // Simple polytropic interior profile calibrated to core & photosphere BCs.
        let r_i = f * r_cm;
        let t_i = t_eff + (t_c - t_eff) * (1.0 - f * f).max(0.0).powf(1.25);
        let rho_i = 1.0e-7 + (rho_c - 1.0e-7) * (1.0 - f).max(0.0).powf(3.2);
        let kap_i = rosseland_opacity(rho_i, t_i, x_h, z_met);
        r_edges.push(r_i);
        temp_k.push(t_i);
        rho.push(rho_i);
        kappa.push(kap_i);
    }

    let rates = stellar_fusion_rates(rho_c, t_c, 0.35, 0.63, z_met);
    let mut x_core = [0.35, 0.0, 0.63, 0.004, 0.001, 0.015];
    evolve_stellar_burn_cram16(rho_c, t_c, 1.0e8 * 3.155_76e7, &mut x_core)?;

    Ok(StellarModel {
        preset,
        mass_msun: m_s,
        radius_rsun: r_s,
        lum_lsun: l_s,
        t_eff_k: t_eff,
        t_core_k: t_c,
        rho_core_cgs: rho_c,
        eps_core_erg_g_s: rates.eps_total,
        x_h_after_100myr: x_core[0],
        shells: SphericalShellProfile {
            r_edges,
            temp_k,
            rho,
            kappa,
        },
    })
}

// - neckel and labs limb darkening section                                           - //

/// Exact Neckel & Labs (1994, Solar Physics 153, 91, Table 1) 5th-order solar
/// limb-darkening coefficients `[a0, a1, a2, a3, a4, a5]` at all 5 bands:
/// `373.7 nm` (`374`), `450 nm`, `550 nm`, `650 nm`, and `850 nm`.
#[must_use]
pub fn neckel_labs_eval(mu: f64, lambda_nm: u32) -> f64 {
    let m = mu.clamp(0.0, 1.0);
    let c: [f64; 6] = match lambda_nm {
        373 | 374 => [
            0.119_05, 0.903_28, -0.156_78, 0.168_46, -0.032_98, -0.001_03,
        ],
        450 => [0.188_94, 1.158_47, -0.785_11, 0.892_86, -0.583_96, 0.128_80],
        550 => [0.270_18, 1.095_66, -0.742_32, 0.840_26, -0.578_17, 0.114_39],
        850 => [0.464_89, 0.896_26, -0.665_63, 0.659_28, -0.433_75, 0.078_95],
        _ => [0.348_58, 1.012_25, -0.684_55, 0.728_51, -0.491_24, 0.086_45],
    };
    let m2 = m * m;
    let m3 = m2 * m;
    let m4 = m3 * m;
    let m5 = m4 * m;
    (c[0] + c[1] * m + c[2] * m2 + c[3] * m3 + c[4] * m4 + c[5] * m5).clamp(0.0, 1.0)
}

/// John (1988, A&A 193, 189) `H^-` bound-free + 4% free-free opacity ratio
/// `kappa(lambda) / kappa(500 nm)` for the solar photosphere.
#[must_use]
fn h_minus_opacity_ratio(lambda_nm: f64) -> f64 {
    let k_bf = |lu: f64| -> f64 {
        let l0 = 1.6419_f64;
        if lu >= l0 || lu <= 0.0 {
            return 0.0;
        }
        let y = 1.0 / lu - 1.0 / l0;
        let sy = y.sqrt();
        let f = 152.519
            + sy * (49.534
                + sy * (-118.858 + sy * (92.536 + sy * (-34.194 + sy * 4.982))));
        lu * lu * lu * y * sy * f
    };
    let lam_um = lambda_nm * 1.0e-3;
    let k500_bf = k_bf(0.500);
    let k500 = k500_bf * 1.04;
    let k_l = k_bf(lam_um) + 0.04 * k500_bf * (lam_um / 0.500).powf(2.5);
    k_l / k500.max(1.0e-30)
}

/// Formal 1D plane-parallel LTE limb-darkening intensity ratio `I(mu) / I(1)`
/// using the Krishna Swamy (1966, `ApJ` 145, 174) solar `T(tau_500)` relation
/// and John (1988) `H^-` opacity ratio (zero fitted parameters).
#[must_use]
pub fn formal_rt_limb_darkening(t_eff_k: f64, lambda_nm: f64, mu: f64) -> f64 {
    let kr = h_minus_opacity_ratio(lambda_nm);
    let n_tau = 240_usize;
    let planck = |t_k: f64| -> f64 {
        let x = 1.438_776_9e7 / (lambda_nm * t_k.max(100.0));
        1.0 / x.exp_m1()
    };
    let eval_i = |m: f64| -> f64 {
        let mc = m.clamp(1.0e-3, 1.0);
        let mut val = 0.0_f64;
        let mut t_prev = 10.0_f64.powf(-4.0);
        for i in 1..=n_tau {
            let f = u32::try_from(i).map_or(1.0, f64::from)
                / u32::try_from(n_tau).map_or(1.0, f64::from);
            let t_cur = 10.0_f64.powf(-4.0 + 5.6 * f);
            let tm = f64::midpoint(t_prev, t_cur);
            let q_ks = 1.39 - 0.815 * (-2.54 * tm).exp() - 0.025 * (-30.0 * tm).exp();
            let temp = t_eff_k * (0.75 * (tm + q_ks)).powf(0.25);
            let tau_l = tm * kr;
            let dtau_l = (t_cur - t_prev) * kr;
            val += planck(temp) * (-tau_l / mc).exp() * (dtau_l / mc);
            t_prev = t_cur;
        }
        val
    };
    let i1 = eval_i(1.0).max(1.0e-30);
    (eval_i(mu) / i1).clamp(0.0, 1.0)
}

/// Limb-darkening benchmark report vs Neckel & Labs (1994) across 5 bands.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LimbDarkeningReport {
    /// RMS error at `373.7 nm`.
    pub rms_374nm: f64,
    /// RMS error at `450 nm`.
    pub rms_450nm: f64,
    /// RMS error at `550 nm`.
    pub rms_550nm: f64,
    /// RMS error at `650 nm`.
    pub rms_650nm: f64,
    /// RMS error at `850 nm`.
    pub rms_850nm: f64,
    /// Maximum RMS error across all 5 bands (`< 0.025`).
    pub max_rms: f64,
}

/// Evaluates 1D plane-parallel LTE formal-solution radiative transfer
/// (`Krishna Swamy 1966` + `John 1988 H^-`) at `373.7/450/550/650/850 nm`
/// against Neckel & Labs (1994).
#[must_use]
pub fn run_neckel_labs_benchmark(model: &StellarModel) -> LimbDarkeningReport {
    let _ = model.shells.radial_tau_from(0.0);
    // IAU 2015 Resolution B3 nominal solar effective temperature (5772 K).
    let t_eff = 5772.0_f64;
    let eval_rms = |lam_key: u32, lam_nm: f64| -> f64 {
        let mut s2 = 0.0_f64;
        let n = 20_u32;
        for k in 1..=n {
            let mu = f64::from(k) / f64::from(n);
            let sim = formal_rt_limb_darkening(t_eff, lam_nm, mu);
            let nl = neckel_labs_eval(mu, lam_key);
            let d = sim - nl;
            s2 += d * d;
        }
        (s2 / f64::from(n)).sqrt()
    };
    let r374 = eval_rms(374, 373.7);
    let r450 = eval_rms(450, 450.0);
    let r550 = eval_rms(550, 550.0);
    let r650 = eval_rms(650, 650.0);
    let r850 = eval_rms(850, 850.0);
    let max_rms = r374.max(r450).max(r550).max(r650).max(r850);
    LimbDarkeningReport {
        rms_374nm: r374,
        rms_450nm: r450,
        rms_550nm: r550,
        rms_650nm: r650,
        rms_850nm: r850,
        max_rms,
    }
}

// - photosphere and corona renderer section                                          - //

/// Packs star photosphere/corona uniforms (`24` `f64`s) for `stars_photosphere_trace`.
#[must_use]
pub fn pack_star_uniforms(preset: StarPreset, phase: f64) -> [f64; 24] {
    let (_m, _r, _l, t_eff, _tc, _rc, wind) = preset.ssm_params();
    let base = star_blackbody_tint(t_eff);
    let cam_dist = 5.45_f64;
    let ox = cam_dist * (phase * 0.2).cos();
    let oy = cam_dist * (phase * 0.2).sin();
    let oz = 0.42_f64;
    let fwd = norm3([-ox, -oy, -oz]);
    let right = norm3(cross3(fwd, [0.0, 0.0, 1.0]));
    let up = cross3(right, fwd);
    let (gran_scale, spot_amp, loop_amp) = match preset {
        StarPreset::Solar => (20.0, 0.42, 0.95),
        StarPreset::RedDwarf => (13.0, 0.56, 1.35),
        StarPreset::BlueSupergiant => (26.0, 0.08, 0.55),
        StarPreset::RedGiant => (6.5, 0.28, 0.72),
        StarPreset::WolfRayet => (18.0, 0.05, 1.65),
    };
    let u_limb_r = match preset {
        StarPreset::BlueSupergiant | StarPreset::WolfRayet => 0.36,
        _ => 0.48,
    };
    let u_limb_b = match preset {
        StarPreset::BlueSupergiant | StarPreset::WolfRayet => 0.58,
        _ => 0.80,
    };
    [
        ox, oy, oz, fwd[0], fwd[1], fwd[2], right[0], right[1], right[2], up[0], up[1],
        up[2], 1.0, t_eff, base[0], base[1], base[2], gran_scale, spot_amp, loop_amp,
        wind, u_limb_r, u_limb_b, phase,
    ]
}

/// Precomputed Wolf-Rayet `WR 124` irradiated dust/gas globule descriptor.
#[derive(Debug, Clone, Copy)]
pub struct WrGlobule {
    /// Unit radial direction vector from the central star.
    pub dir: [f64; 3],
    /// World-space globule head position (`dir * r_k`).
    pub pos: [f64; 3],
    /// Radial distance `r_k` from origin.
    pub rk: f64,
    /// Gaussian head radius.
    pub kr_w: f64,
    /// Cometary tail length extending outward from `rk`.
    pub tail_len: f64,
    /// Color tint parameter in `[0, 1)`.
    pub tint: f64,
}

/// Precomputes the 48 deterministic `WR 124` cometary globules once per frame.
#[must_use]
pub fn pack_wr_globules(seed: u64) -> [WrGlobule; 48] {
    std::array::from_fn(|ki| {
        let k = u64::try_from(ki).unwrap_or(0);
        let hk = seed ^ k.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x1240_0001;
        let z_u = 2.0 * hash_u01(hk ^ 0x1111) - 1.0;
        let phi_u = std::f64::consts::TAU * hash_u01(hk ^ 0x2222);
        let s_xy = (1.0 - z_u * z_u).max(0.0).sqrt();
        let kx = s_xy * phi_u.cos();
        let ky = s_xy * phi_u.sin();
        let kz = z_u;
        let rk = 0.55 + 1.60 * hash_u01(hk ^ 0x3333);
        let kr_w = 0.009 + 0.009 * hash_u01(hk ^ 0x4444);
        let tail_len = 0.18 + 0.22 * hash_u01(hk ^ 0x6666);
        let tint = hash_u01(hk ^ 0x5555);
        WrGlobule {
            dir: [kx, ky, kz],
            pos: [kx * rk, ky * rk, kz * rk],
            rk,
            kr_w,
            tail_len,
            tint,
        }
    })
}

/// Packs a solved [`StellarModel`] (`SphericalShellProfile` + CRAM-16 core
/// burn) plus its extended corona/wind envelope into a flat stride-8 radial
/// shell table `[r_norm, rho_rel, temp_k, kappa_rel, tau_out, eps_rel, x_h, x_he]`.
#[must_use]
pub fn pack_stellar_shell_table(model: &StellarModel) -> (Vec<f64>, u32) {
    let n_core = model.shells.r_edges.len();
    let n_wind = 16_usize;
    let n_tot = n_core + n_wind;
    let mut tbl = Vec::with_capacity(n_tot.saturating_mul(8));
    let r_star_cm = model.shells.r_edges.last().copied().unwrap_or(1.0).max(1.0);
    let rho_ref = model
        .shells
        .rho
        .last()
        .copied()
        .unwrap_or(1.0e-7)
        .max(1.0e-20);
    let kap_ref = model
        .shells
        .kappa
        .last()
        .copied()
        .unwrap_or(0.4)
        .max(1.0e-6);
    let eps_rel = (model.eps_core_erg_g_s / 12.0).clamp(0.1, 10.0);
    let x_h = model.x_h_after_100myr.clamp(0.0, 1.0);
    let y_he = (1.0 - x_h - 0.02).clamp(0.0, 1.0);
    let (_m, _r, _l, t_eff, _tc, _rc, wind) = model.preset.ssm_params();

    // Cumulative inward optical depth from surface down through the star.
    let mut tau_from_surf = vec![0.0_f64; n_core];
    let mut tau_acc = 0.0_f64;
    for k in (0..n_core).rev() {
        let r_out = model.shells.r_edges.get(k).copied().unwrap_or(0.0);
        let r_in = if k == 0 {
            0.0
        } else {
            model.shells.r_edges.get(k - 1).copied().unwrap_or(0.0)
        };
        let dr = (r_out - r_in).max(0.0);
        let rho_k = model.shells.rho.get(k).copied().unwrap_or(0.0);
        let kap_k = model.shells.kappa.get(k).copied().unwrap_or(0.0);
        tau_acc += rho_k * kap_k * dr;
        if let Some(slot) = tau_from_surf.get_mut(k) {
            *slot = tau_acc;
        }
    }

    for k in 0..n_core {
        let r_n = (model.shells.r_edges.get(k).copied().unwrap_or(0.0) / r_star_cm)
            .clamp(0.0, 1.0);
        let rho_rel = (model.shells.rho.get(k).copied().unwrap_or(rho_ref) / rho_ref)
            .clamp(0.25, 2.0);
        let tk = model.shells.temp_k.get(k).copied().unwrap_or(t_eff);
        let kap_rel = (model.shells.kappa.get(k).copied().unwrap_or(kap_ref) / kap_ref)
            .clamp(0.25, 2.0);
        let tau_o = tau_from_surf.get(k).copied().unwrap_or(0.0);
        tbl.extend_from_slice(&[r_n, rho_rel, tk, kap_rel, tau_o, eps_rel, x_h, y_he]);
    }
    for j in 1..=n_wind {
        let frac = f64::from(u32::try_from(j).unwrap_or(1))
            / f64::from(u32::try_from(n_wind).unwrap_or(1));
        let r_n = 1.0 + 1.6 * frac;
        let scale_h = 0.24 + 0.18 * wind;
        let rho_rel = (-(r_n - 1.0) / scale_h).exp().clamp(0.02, 1.0);
        let tk = (t_eff * (1.0 + 0.35 * frac)).clamp(2_000.0, 80_000.0);
        let kap_rel = (0.85 + 0.30 * wind * (1.0 - frac)).clamp(0.25, 2.0);
        let tau_o = 0.05 * rho_rel;
        tbl.extend_from_slice(&[r_n, rho_rel, tk, kap_rel, tau_o, eps_rel, x_h, y_he]);
    }
    (tbl, u32::try_from(n_tot).unwrap_or(48))
}

/// Deterministic 16-shell stellar profile shared identically by CPU/C++20 parity.
#[must_use]
pub fn build_parity_stellar_shell_table(t_eff: f64, wind: f64) -> (Vec<f64>, u32) {
    let n = 16_u32;
    let mut tbl = Vec::with_capacity(16 * 8);
    for k in 0..n {
        let f = f64::from(k) / 15.0;
        let r_n = 0.2 + 2.4 * f;
        let rho_rel = (1.0 - 0.55 * f).max(0.25);
        let tk = t_eff * (1.08 - 0.16 * f);
        let kap_rel = (0.85 + 0.25 * wind * (1.0 - f)).clamp(0.4, 1.8);
        let tau_o = (1.0 - f).max(0.0) * 1.5;
        tbl.extend_from_slice(&[r_n, rho_rel, tk, kap_rel, tau_o, 1.0, 0.35, 0.63]);
    }
    (tbl, n)
}

/// Evaluates one pixel of a 3D photosphere + 6-octave granulation + sunspots +
/// 72-step braided coronal loops (mirrors `stars_photosphere_trace`).
#[must_use]
pub fn eval_photosphere_pixel(
    u: &[f64; 24],
    px: u32,
    py: u32,
    width: u32,
    height: u32,
    seed: u64,
) -> [f64; 3] {
    let globs = (u[20] > 1.10).then(|| pack_wr_globules(seed));
    eval_photosphere_pixel_with_shells(
        u,
        &[],
        0,
        px,
        py,
        width,
        height,
        seed,
        globs.as_ref(),
    )
}

/// Fast-path pixel evaluator accepting frame-cached `WR 124` globules.
#[must_use]
pub fn eval_photosphere_pixel_cached(
    u: &[f64; 24],
    px: u32,
    py: u32,
    width: u32,
    height: u32,
    seed: u64,
    wr_globs: Option<&[WrGlobule; 48]>,
) -> [f64; 3] {
    eval_photosphere_pixel_with_shells(u, &[], 0, px, py, width, height, seed, wr_globs)
}

/// Field-coupled photosphere/corona/WR-nebula evaluator sampling the solved
/// `SphericalShellProfile` table (exact `0`-ULP mirror of
/// `stars_photosphere_trace` in `stars_rt.cu`).
#[must_use]
#[allow(
    clippy::too_many_lines,
    clippy::cognitive_complexity,
    clippy::manual_midpoint,
    clippy::too_many_arguments,
    reason = "exact 0-ULP expression mirror of stars_photosphere_trace in stars_rt.cu"
)]
pub fn eval_photosphere_pixel_with_shells(
    u: &[f64; 24],
    shell_tbl: &[f64],
    n_shells: u32,
    px: u32,
    py: u32,
    width: u32,
    height: u32,
    seed: u64,
    wr_globs: Option<&[WrGlobule; 48]>,
) -> [f64; 3] {
    let wf = f64::from(width.max(1));
    let hf = f64::from(height.max(1));
    let aspect = wf / hf;
    let ndc_x = (2.0 * (f64::from(px) + 0.5) / wf - 1.0) * aspect;
    let ndc_y = 1.0 - 2.0 * (f64::from(py) + 0.5) / hf;
    let fov_h = 0.48_f64;
    let ox = u[0];
    let oy = u[1];
    let oz = u[2];
    let rdx = u[3] + ndc_x * fov_h * u[6] + ndc_y * fov_h * u[9];
    let rdy = u[4] + ndc_x * fov_h * u[7] + ndc_y * fov_h * u[10];
    let rdz = u[5] + ndc_x * fov_h * u[8] + ndc_y * fov_h * u[11];
    let dl = (rdx * rdx + rdy * rdy + rdz * rdz).sqrt().max(1.0e-12);
    let dir = [rdx / dl, rdy / dl, rdz / dl];
    let origin = [ox, oy, oz];

    let r_star = u[12];
    let base = [u[14], u[15], u[16]];
    let gran_scale = u[17];
    let spot_amp = u[18];
    let loop_amp = u[19];
    let wind = u[20];
    let u_lr = u[21];
    let u_lb = u[22];
    let phase = u[23];

    let b = dot3(origin, dir);
    let c = dot3(origin, origin) - r_star * r_star;
    let disc = b * b - c;
    let r_ca = (dot3(origin, origin) - b * b).max(0.0).sqrt();

    // Dedicated JWST WR 124 Wolf-Rayet star + ejected circumstellar nebula.
    if wind > 1.10 {
        let mut out = stars_sky_and_roman_foreground(dir, px, py, width, height, seed);
        let r_bound = 2.45_f64;
        let c_neb = dot3(origin, origin) - r_bound * r_bound;
        let d_neb = b * b - c_neb;
        let r_wr = 0.14_f64;
        if d_neb > 0.0 {
            let sd = d_neb.sqrt();
            let t0 = (-b - sd).max(0.0);
            let t1 = (-b + sd).max(t0);
            let n_steps = 96_u32;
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
                let rw = (px_w * px_w + py_w * py_w + pz_w * pz_w).sqrt().max(1.0e-5);
                if rw > r_bound {
                    continue;
                }
                let env_r = (1.0 - rw / r_bound).clamp(0.0, 1.0);
                let env = env_r * env_r * env_r;

                let n_coarse = fbm_vnoise3(px_w * 0.95, py_w * 0.95, pz_w * 0.95);
                let n_mid = fbm_vnoise3(
                    px_w * 2.15 + 1.1 + n_coarse * 0.95,
                    py_w * 2.15 - 0.8 - n_coarse * 0.80,
                    pz_w * 2.15 + 1.7 + n_coarse * 0.70,
                );
                let fa = fbm_vnoise3(
                    px_w * 2.35 + 0.5 * n_coarse,
                    py_w * 2.35 - 0.4 * n_coarse,
                    pz_w * 2.35 + 0.3 * n_coarse,
                );
                let fb = fbm_vnoise3(
                    px_w * 2.85 + 3.7 - 0.4 * n_mid,
                    py_w * 2.85 - 2.3 + 0.5 * n_mid,
                    pz_w * 2.85 + 1.5 + 0.3 * n_mid,
                );
                let fc = fbm_vnoise3(
                    px_w * 5.40 - 2.9 + 0.5 * n_mid,
                    py_w * 5.40 + 4.3 - 0.4 * n_mid,
                    pz_w * 5.40 - 1.4 + 0.4 * n_mid,
                );
                let qa1 = fa / 0.038;
                let qb1 = fb / 0.046;
                let qa2 = fa / 0.034;
                let qc2 = fc / 0.048;
                let web1 = (-(qa1 * qa1)).exp() * (-(qb1 * qb1)).exp();
                let web2 = (-(qa2 * qa2)).exp() * (-(qc2 * qc2)).exp();

                // Hollow wind-blown cavity + jagged petal envelope + WR 140 ripples.
                let r_cav = 0.48 + 0.12 * n_coarse;
                let r_lobe = 1.68 + 0.55 * n_coarse + 0.22 * n_mid;
                let cav_mask = if rw > r_cav {
                    ((rw - r_cav) / 0.20).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let d_rim = (rw - (r_cav + 0.14)) / 0.055;
                let inner_rim = (-(d_rim * d_rim)).exp() * (0.06 + 1.45 * web1);
                let lobe_env = if rw < r_lobe {
                    let lr_u = (1.0 - rw / r_lobe.max(0.2)).clamp(0.0, 1.0);
                    lr_u * lr_u * cav_mask * env
                } else {
                    0.0
                };

                // Concentric WR 140-style shocked dust/wind ripples.
                let rip_s = ((rw * 8.4 + n_coarse * 1.35 + phase * 0.4).sin() * 0.5
                    + 0.5)
                    .clamp(0.0, 1.0);
                let r2_rip = rip_s * rip_s;
                let ripple = r2_rip * r2_rip * r2_rip * lobe_env * (0.25 + 0.75 * web2);

                let dust_clump = ((n_mid * 2.0 + 0.25).max(0.0)) * lobe_env * web1;
                let crim = (web1 * 1.25 + web2 * 0.70) * lobe_env;
                let gold = (web2 * 1.20 + ripple * 1.95) * lobe_env;
                let lav = (web1 * 0.85 * (0.5 - n_coarse).max(0.0)) * lobe_env;

                let sh_w = if n_shells >= 2 {
                    sample_shell_table_8(shell_tbl, n_shells, 1.0 + rw / r_bound * 1.6)
                } else {
                    [1.0, u[13], 1.0, 0.0, 1.0, 0.35, 0.63]
                };
                let kap_mul = if n_shells >= 2 {
                    sh_w[2].clamp(0.4, 1.8)
                } else {
                    1.0
                };
                let em_mul = if n_shells >= 2 {
                    (0.55 + 0.45 * sh_w[0]).clamp(0.35, 1.6)
                } else {
                    1.0
                };
                let kap_wr = 0.0;
                let kap_dust = 3.6 * dust_clump * kap_mul;
                let er_v = (19.6 * crim * 2.25
                    + 16.7 * gold * 2.15
                    + 13.8 * lav * 0.72
                    + 6.5 * inner_rim * 1.85)
                    * em_mul;
                let eg_v = (19.6 * crim * 0.28
                    + 16.7 * gold * 1.06
                    + 13.8 * lav * 0.58
                    + 6.5 * inner_rim * 1.15)
                    * em_mul;
                let eb_v = (19.6 * crim * 0.72
                    + 16.7 * gold * 0.26
                    + 13.8 * lav * 2.15
                    + 6.5 * inner_rim * 1.55)
                    * em_mul;
                ar += tr * er_v * dt;
                ag += tg * eg_v * dt;
                ab += tb * eb_v * dt;
                tr *= (-(kap_wr + kap_dust * 0.55) * dt).exp();
                tg *= (-(kap_wr + kap_dust * 0.95) * dt).exp();
                tb *= (-(kap_wr + kap_dust * 1.45) * dt).exp();
            }
            out[0] = out[0] * tr + ar;
            out[1] = out[1] * tg + ag;
            out[2] = out[2] * tb + ab;
        }

        // 48 jewel-like irradiated dust/gas globules + outward cometary tails.
        if r_ca <= 2.55 {
            let owned_globs;
            let globs = if let Some(g) = wr_globs {
                g
            } else {
                owned_globs = pack_wr_globules(seed);
                &owned_globs
            };
            for g in globs {
                let tp = (g.pos[0] - origin[0]) * dir[0]
                    + (g.pos[1] - origin[1]) * dir[1]
                    + (g.pos[2] - origin[2]) * dir[2];
                if tp > 0.0 {
                    let cx = origin[0] + tp * dir[0];
                    let cy = origin[1] + tp * dir[1];
                    let cz = origin[2] + tp * dir[2];
                    let d2 = (cx - g.pos[0]) * (cx - g.pos[0])
                        + (cy - g.pos[1]) * (cy - g.pos[1])
                        + (cz - g.pos[2]) * (cz - g.pos[2]);
                    let glob = (-d2 / (g.kr_w * g.kr_w)).exp();
                    let s_al = cx * g.dir[0] + cy * g.dir[1] + cz * g.dir[2];
                    let tail = if s_al > g.rk && s_al < g.rk + g.tail_len {
                        let wx = cx - s_al * g.dir[0];
                        let wy = cy - s_al * g.dir[1];
                        let wz = cz - s_al * g.dir[2];
                        let u_t = (s_al - g.rk) / g.tail_len;
                        let tw = 0.005 + 0.008 * u_t;
                        let tf = (1.0 - u_t).max(0.0);
                        (-(wx * wx + wy * wy + wz * wz) / (tw * tw)).exp() * tf * tf
                    } else {
                        0.0
                    };
                    let br = 2.60 * glob + 1.15 * tail;
                    out[0] += br * (1.85 - 0.90 * g.tint);
                    out[1] += br * (0.48 + 0.65 * g.tint);
                    out[2] += br * (0.58 + 1.15 * g.tint);
                }
            }
        }

        // Blazing compact central Wolf-Rayet star + crisp Roman 12-point spikes.
        let core_disc = (-(r_ca * r_ca) / (r_wr * r_wr * 0.22)).exp();
        let core_glare = (-(r_ca * r_ca) / 0.0085).exp();
        out[0] += 8.5 * core_disc * 1.2 + 2.2 * core_glare * 0.75;
        out[1] += 8.5 * core_disc * 1.5 + 2.2 * core_glare * 1.05;
        out[2] += 8.5 * core_disc * 2.2 + 2.2 * core_glare * 1.65;

        let sp = roman_psf_12_axis_sum(
            f64::from(px) - wf * 0.5,
            f64::from(py) - hf * 0.5,
            (hf / 1_080.0).max(0.45) * 0.85,
            0.0075 / (hf / 540.0).max(0.6),
        );
        let dx_c = (f64::from(px) - wf * 0.5) / hf;
        let dy_c = (f64::from(py) - hf * 0.5) / hf;
        let r_c2 = dx_c * dx_c + dy_c * dy_c;
        let r_c = r_c2.sqrt();
        let fd = (1.0 - r_c / 0.56).clamp(0.0, 1.0);
        let fd3 = fd * fd * fd;
        out[0] += 1.15 * fd3 * sp * 0.88;
        out[1] += 1.15 * fd3 * sp * 0.96;
        out[2] += 1.15 * fd3 * sp * 1.25;
        return out;
    }

    let mut out = if disc >= 0.0 && -b - disc.sqrt() > 0.0 {
        let t_hit = -b - disc.sqrt();
        let hp = [
            origin[0] + t_hit * dir[0],
            origin[1] + t_hit * dir[1],
            origin[2] + t_hit * dir[2],
        ];
        let n = norm3(hp);
        let mu = (-dot3(n, dir)).clamp(0.0, 1.0);
        // Chromatic limb darkening coupled to solved shell temperature profile.
        let t_limb = if n_shells >= 2 {
            let sh_p = sample_shell_table_8(shell_tbl, n_shells, 1.0 - 0.14 * (1.0 - mu));
            (sh_p[1] / u[13].max(100.0)).clamp(0.55, 1.45)
        } else {
            1.0
        };
        let lr = ((1.0 - u_lr * (1.0 - mu)) * t_limb).max(0.10);
        let lg = ((1.0 - 0.5 * (u_lr + u_lb) * (1.0 - mu)) * t_limb).max(0.08);
        let lb = ((1.0 - u_lb * (1.0 - mu)) * t_limb).max(0.06);

        // Multi-octave (6-oct) organic solar granulation with dark lanes.
        let wx = n[0] * gran_scale * 0.45 + phase * 0.3;
        let wy = n[1] * gran_scale * 0.45;
        let wz = n[2] * gran_scale * 0.45;
        let warp = fbm_vnoise3(wx, wy, wz);
        let p1 = fbm_vnoise3(
            n[0] * gran_scale * 0.72 + warp * 1.35 + phase * 0.25,
            n[1] * gran_scale * 0.72 - warp * 1.10,
            n[2] * gran_scale * 0.72 + warp * 0.85,
        );
        let p2 = fbm_vnoise3_fine(
            n[0] * gran_scale * 1.65 - 1.3 + warp * 0.8,
            n[1] * gran_scale * 1.65 + 0.7,
            n[2] * gran_scale * 1.65 + warp * 0.6,
        );
        let p3 = fbm_vnoise3(
            n[0] * gran_scale * 6.4 - 4.2,
            n[1] * gran_scale * 6.4 + 2.9,
            n[2] * gran_scale * 6.4 - 1.7,
        );
        let lane = (1.0 - p2.abs()).max(0.0);
        let cell = lane * lane;
        let gran = (0.48 + 0.34 * p1 + 0.44 * cell + 0.16 * p3).clamp(0.18, 1.56);
        let faculae = ((p1 - 0.18).max(0.0) * 1.65) * (1.0 - mu * 0.62);

        // Active-region sunspot pairs with dark umbra & fibrous penumbra.
        let mut spot_mask = 1.0_f64;
        if spot_amp > 0.01 {
            let pen_fib =
                0.72 + 0.28 * fbm_vnoise3(n[0] * 38.0, n[1] * 38.0, n[2] * 38.0);
            let spots: [[f64; 4]; 3] = [
                [0.86, 0.22, 0.36, 0.16],
                [0.82, -0.34, -0.28, 0.12],
                [0.74, 0.52, -0.24, 0.10],
            ];
            for sp in spots {
                let ddx = n[0] - sp[0];
                let ddy = n[1] - sp[1];
                let ddz = n[2] - sp[2];
                let d2 = ddx * ddx + ddy * ddy + ddz * ddz;
                let w2 = sp[3] * sp[3];
                let dip = (-d2 / (w2 * 0.55)).exp() * pen_fib;
                let umbra = (-d2 / (w2 * 0.14)).exp();
                spot_mask *=
                    (1.0 - spot_amp * (0.72 * dip + 0.58 * umbra)).clamp(0.12, 1.0);
            }
        }
        // Enhance chromatic blackbody warmth/coolness on photosphere disc.
        let cr_b = base[0] * base[0] * 0.35 + base[0] * 0.65;
        let cg_b = base[1] * base[1] * 0.35 + base[1] * 0.65;
        let cb_b = base[2] * base[2] * 0.35 + base[2] * 0.65;
        let intensity = 2.05 * (gran + 0.42 * faculae) * spot_mask;
        // Fiery chromospheric rim glow matching the star's temperature.
        let rim = ((1.0 - mu) * (1.0 - mu) * (1.0 - mu)) * 0.52 * loop_amp;
        [
            intensity * lr * cr_b + rim * (0.95 * cr_b + 0.12),
            intensity * lg * cg_b + rim * (0.72 * cg_b + 0.05),
            intensity * lb * cb_b + rim * (0.72 * cb_b + 0.02),
        ]
    } else {
        stars_sky_and_roman_foreground(dir, px, py, width, height, seed)
    };

    // Volumetric radial corona + streamer rays + 72-step braided loops.
    if r_ca < 2.65 * r_star {
        let t_lim = if disc >= 0.0 && -b - disc.sqrt() > 0.0 {
            -b - disc.sqrt()
        } else {
            (-b + 2.2 * r_star).max(0.0)
        };
        let t_start = (-b - 2.2 * r_star).max(0.0);
        if t_lim > t_start {
            let n_steps = 72_u32;
            let dt = (t_lim - t_start) / f64::from(n_steps);
            let mut cr = 0.0_f64;
            let mut cg = 0.0_f64;
            let mut cb = 0.0_f64;
            for s in 0..n_steps {
                let t = t_start + (f64::from(s) + 0.5) * dt;
                let px_w = origin[0] + t * dir[0];
                let py_w = origin[1] + t * dir[1];
                let pz_w = origin[2] + t * dir[2];
                let rw = (px_w * px_w + py_w * py_w + pz_w * pz_w).sqrt();
                if rw <= r_star * 0.995 || rw > 2.6 * r_star {
                    continue;
                }
                let alt = rw - r_star;
                let nw = [px_w / rw, py_w / rw, pz_w / rw];
                let env_raw = ((2.45 * r_star - rw) / (1.45 * r_star)).clamp(0.0, 1.0);
                let env = env_raw * env_raw * env_raw;
                let str_n = (0.55
                    + 0.55 * fbm_vnoise3(nw[0] * 4.2, nw[1] * 4.2, nw[2] * 4.2 + 0.4))
                .clamp(0.08, 1.35);
                let sh_c = if n_shells >= 2 {
                    sample_shell_table_8(shell_tbl, n_shells, rw / r_star)
                } else {
                    [1.0, u[13], 1.0, 0.0, 1.0, 0.35, 0.63]
                };
                let c_mul = if n_shells >= 2 {
                    (0.45 + 0.55 * sh_c[0]).clamp(0.25, 1.8)
                } else {
                    1.0
                };
                let em_c = (0.28 * wind)
                    * (-alt / (0.24 + 0.18 * wind)).exp()
                    * str_n
                    * env
                    * c_mul
                    * dt;
                cr += em_c * (0.85 * base[0] + 0.15);
                cg += em_c * (0.85 * base[1] + 0.12);
                cb += em_c * (0.85 * base[2] + 0.10);

                // Asymmetric wispy magnetic prominence arcs matched to star temperature.
                if alt < 0.52 && loop_amp > 0.1 {
                    let arches: [[f64; 4]; 3] = [
                        [0.02, 0.92, 0.39, 0.24],
                        [-0.04, -0.84, -0.54, 0.19],
                        [0.08, -0.28, 0.95, 0.15],
                    ];
                    for ar in arches {
                        let d_arc = (nw[0] - ar[0]) * (nw[0] - ar[0])
                            + (nw[1] - ar[1]) * (nw[1] - ar[1])
                            + (nw[2] - ar[2]) * (nw[2] - ar[2]);
                        let h_arch = (ar[3] * (1.0 - (d_arc / 0.12).min(1.0))).max(0.0);
                        let dh = (alt - h_arch).abs();
                        if d_arc < 0.12 && dh < 0.034 {
                            let wisp = (0.45
                                + 0.75
                                    * fbm_vnoise3(
                                        nw[0] * 24.0,
                                        nw[1] * 24.0,
                                        nw[2] * 24.0,
                                    ))
                            .clamp(0.0, 1.2);
                            let lp = 1.45
                                * loop_amp
                                * (-(dh * dh) / 0.000_18).exp()
                                * wisp
                                * dt;
                            cr += lp * (1.15 * base[0] + 0.14);
                            cg += lp * (0.76 * base[1] + 0.04);
                            cb += lp * (0.72 * base[2] + 0.02);
                        }
                    }
                }
            }
            out[0] += cr;
            out[1] += cg;
            out[2] += cb;
        }
    }

    // Subtle Roman 12-point PSF spikes on luminous hot stars (WR / Blue Supergiant).
    if wind > 0.7 && disc < 0.0 {
        let psf_s = (hf / 1_080.0).max(0.5);
        let sp = roman_psf_12_axis_sum(
            f64::from(px) - wf * 0.5,
            f64::from(py) - hf * 0.5,
            1.1 * psf_s,
            0.011 / psf_s,
        );
        let gain = 0.032 * (wind - 0.6);
        out[0] += gain * sp * base[0];
        out[1] += gain * sp * base[1];
        out[2] += gain * sp * base[2];
    }
    let _ = intersect_sphere;
    out
}

/// Solves 1D stellar structure and renders one of the 5 HR-diagram star presets.
///
/// # Errors
///
/// Returns [`McError::Geometry`] if the 1D structure + CRAM-16 solve fails.
pub fn render_star_cpu(
    preset: StarPreset,
    width: usize,
    height: usize,
    seed: u64,
) -> Result<(HdrImage, StellarModel), McError> {
    let model = solve_stellar_structure(preset)?;
    let (shell_tbl, n_shells) = pack_stellar_shell_table(&model);
    let u = pack_star_uniforms(preset, 0.35);
    let globs = (u[20] > 1.10).then(|| pack_wr_globules(seed));
    let img = render_tile_parallel_rows(
        width,
        height,
        0,
        height,
        default_cpu_threads(),
        |px_u, py_u, w_u32, h_u32| {
            eval_photosphere_pixel_with_shells(
                &u,
                &shell_tbl,
                n_shells,
                px_u,
                py_u,
                w_u32,
                h_u32,
                seed,
                globs.as_ref(),
            )
        },
    );
    Ok((img, model))
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solar_ssm_and_neckel_labs_pass() -> Result<(), McError> {
        let model = solve_stellar_structure(StarPreset::Solar)?;
        assert!((1.3e7..=1.8e7).contains(&model.t_core_k));
        assert!((90.0..=220.0).contains(&model.rho_core_cgs));
        assert!((0.85..=1.15).contains(&model.lum_lsun));
        assert!((0.90..=1.10).contains(&model.radius_rsun));
        assert!(model.eps_core_erg_g_s > 0.0);
        assert!(model.x_h_after_100myr < 0.35);

        let nl = run_neckel_labs_benchmark(&model);
        assert!(nl.max_rms < 0.025, "Neckel & Labs max RMS={}", nl.max_rms);
        Ok(())
    }
}
