// SPDX-License-Identifier: MIT

//! # Analytic + Volumetric AGN Engine & Strong Gravitational Lensing
//!
//! Zero-`unsafe`, deterministic module supporting Track C6 active galactic
//! nuclei (`Seyfert 1/2`, `Quasar` radio-quiet/radio-loud, `Centaurus A`),
//! `M82`-style starburst `H-alpha` superwinds, and cluster strong lensing
//! (elliptical cored-SIS Einstein arcs). Mirrors `galaxy_volrt_agn_pass` in
//! `kernels/galaxy_volrt.cu` bit-for-bit (`0`-ULP, zero `atomicAdd`).

// - types and presets section                                                        - //

/// Active-nucleus / outflow phenomenology mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AgnKind {
    /// No analytic AGN, superwind, or relativistic jet overlay.
    #[default]
    None,
    /// Unobscured Type 1 Seyfert (face-on blue-white nucleus + broad glow).
    Seyfert1,
    /// Obscured Type 2 Seyfert (edge-on torus + biconical `[O III]`/`H-alpha`).
    Seyfert2,
    /// Radio-quiet super-Eddington quasar core.
    QuasarRadioQuiet,
    /// Radio-loud quasar with Doppler-beamed relativistic jets and lobes.
    QuasarRadioLoud,
    /// Edge-on starburst (`M82`) bipolar `H-alpha` superwind filaments.
    StarburstWind,
    /// `Centaurus A` (`NGC 5128`) inner synchrotron jet and radio plumes.
    CentaurusAJet,
}

/// Parameters for the unified dusty molecular torus, NLR ionization cones,
/// starburst superwinds, and Doppler-beamed relativistic synchrotron jet.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AgnParams {
    /// Selected AGN/outflow mode.
    pub kind: AgnKind,
    /// Unit jet/cone symmetry axis in world space.
    pub axis: [f64; 3],
    /// World-space center of the central SMBH engine.
    pub center: [f64; 3],
    /// Point-like AGN nucleus bolometric luminosity proxy.
    pub core_lum: f64,
    /// Equatorial optical depth of the dusty molecular torus.
    pub torus_tau_eq: f64,
    /// Opening half-angle of the torus funnel (radians).
    pub torus_half_angle: f64,
    /// Ionization-cone / superwind emissivity scale.
    pub cone_lum: f64,
    /// Outer extent of the ionization cones / superwind (code units).
    pub cone_length: f64,
    /// Half-opening angle of the ionization cones (radians).
    pub cone_half_angle: f64,
    /// Primary cone RGB color (e.g., `[O III]` 5007 A cyan-teal or `H-alpha`).
    pub cone_color_a: [f64; 3],
    /// Secondary cone RGB color (e.g., `H-alpha` crimson filaments).
    pub cone_color_b: [f64; 3],
    /// Bulk Lorentz factor `Gamma >= 1.0` of the relativistic jet.
    pub jet_gamma: f64,
    /// Synchrotron spectral index `alpha` in boost `delta^(3 + alpha)`.
    pub jet_alpha: f64,
    /// Rest-frame synchrotron jet emissivity scale.
    pub jet_lum: f64,
    /// Outer extent of the collimated jet (code units).
    pub jet_length: f64,
    /// Jet half-opening angle (radians).
    pub jet_opening: f64,
    /// Terminal bow-shock radio lobe luminosity scale.
    pub lobe_lum: f64,
    /// Paired Kerr SMBH dimensionless spin `a*` for multi-scale RT pairing.
    pub bh_spin: f64,
}

impl Default for AgnParams {
    fn default() -> Self {
        Self {
            kind: AgnKind::None,
            axis: [0.0, 0.0, 1.0],
            center: [0.0; 3],
            core_lum: 0.0,
            torus_tau_eq: 0.0,
            torus_half_angle: 0.62,
            cone_lum: 0.0,
            cone_length: 0.0,
            cone_half_angle: 0.58,
            cone_color_a: [0.22, 0.92, 0.88],
            cone_color_b: [1.00, 0.18, 0.28],
            jet_gamma: 1.0,
            jet_alpha: 0.7,
            jet_lum: 0.0,
            jet_length: 0.0,
            jet_opening: 0.08,
            lobe_lum: 0.0,
            bh_spin: 0.90,
        }
    }
}

impl AgnParams {
    /// Unobscured Type 1 Seyfert (`NGC 4151`-like) preset.
    #[must_use]
    pub const fn seyfert1() -> Self {
        Self {
            kind: AgnKind::Seyfert1,
            axis: [0.0, 0.0, 1.0],
            center: [0.0; 3],
            core_lum: 18.0,
            torus_tau_eq: 12.0,
            torus_half_angle: 0.62,
            cone_lum: 2.8,
            cone_length: 7.0,
            cone_half_angle: 0.55,
            cone_color_a: [0.24, 0.90, 0.92],
            cone_color_b: [1.00, 0.20, 0.34],
            jet_gamma: 2.0,
            jet_alpha: 0.7,
            jet_lum: 0.0,
            jet_length: 0.0,
            jet_opening: 0.07,
            lobe_lum: 0.0,
            bh_spin: 0.85,
        }
    }

    /// Obscured Type 2 Seyfert (`NGC 1068` / `Circinus`-like) preset.
    #[must_use]
    pub const fn seyfert2() -> Self {
        Self {
            kind: AgnKind::Seyfert2,
            axis: [0.0, 0.0, 1.0],
            center: [0.0; 3],
            core_lum: 16.0,
            torus_tau_eq: 14.0,
            torus_half_angle: 0.62,
            cone_lum: 8.5,
            cone_length: 11.5,
            cone_half_angle: 0.58,
            cone_color_a: [0.16, 0.95, 0.90],
            cone_color_b: [1.00, 0.16, 0.28],
            jet_gamma: 2.0,
            jet_alpha: 0.7,
            jet_lum: 0.45,
            jet_length: 5.5,
            jet_opening: 0.08,
            lobe_lum: 0.4,
            bh_spin: 0.90,
        }
    }

    /// Super-Eddington Quasar (`3C 273` / `Cygnus A`-like) preset.
    #[must_use]
    pub const fn quasar(radio_loud: bool) -> Self {
        Self {
            kind: if radio_loud {
                AgnKind::QuasarRadioLoud
            } else {
                AgnKind::QuasarRadioQuiet
            },
            axis: [0.72, 0.16, 0.675],
            center: [0.0; 3],
            core_lum: 28.0,
            torus_tau_eq: 6.0,
            torus_half_angle: 0.78,
            cone_lum: 1.8,
            cone_length: 8.0,
            cone_half_angle: 0.45,
            cone_color_a: [0.38, 0.72, 1.00],
            cone_color_b: [0.85, 0.45, 1.00],
            jet_gamma: 4.5,
            jet_alpha: 0.7,
            jet_lum: if radio_loud { 8.5 } else { 0.0 },
            jet_length: if radio_loud { 18.0 } else { 0.0 },
            jet_opening: 0.065,
            lobe_lum: if radio_loud { 10.5 } else { 0.0 },
            bh_spin: 0.998,
        }
    }

    /// `M82`-style starburst bipolar `H-alpha` superwind preset.
    #[must_use]
    pub const fn starburst_superwind() -> Self {
        Self {
            kind: AgnKind::StarburstWind,
            axis: [0.0, 0.0, 1.0],
            center: [0.0; 3],
            core_lum: 0.0,
            torus_tau_eq: 1.2,
            torus_half_angle: 0.72,
            cone_lum: 9.2,
            cone_length: 10.5,
            cone_half_angle: 0.56,
            cone_color_a: [1.00, 0.14, 0.22],
            cone_color_b: [1.00, 0.42, 0.20],
            jet_gamma: 1.0,
            jet_alpha: 0.7,
            jet_lum: 0.0,
            jet_length: 0.0,
            jet_opening: 0.08,
            lobe_lum: 0.0,
            bh_spin: 0.0,
        }
    }

    /// `Centaurus A` (`NGC 5128`) inner synchrotron jet preset.
    #[must_use]
    pub const fn centaurus_a() -> Self {
        Self {
            kind: AgnKind::CentaurusAJet,
            axis: [0.42, -0.14, 0.896],
            center: [0.0; 3],
            core_lum: 1.6,
            torus_tau_eq: 8.0,
            torus_half_angle: 0.65,
            cone_lum: 0.8,
            cone_length: 6.0,
            cone_half_angle: 0.35,
            cone_color_a: [0.32, 0.70, 1.00],
            cone_color_b: [0.95, 0.36, 0.42],
            jet_gamma: 2.6,
            jet_alpha: 0.7,
            jet_lum: 7.5,
            jet_length: 14.5,
            jet_opening: 0.075,
            lobe_lum: 8.5,
            bh_spin: 0.92,
        }
    }

    /// Packs all scalar parameters into a fixed 24-element `f64` uniform
    /// buffer matching `galaxy_volrt_agn_pass` in `kernels/galaxy_volrt.cu`.
    #[must_use]
    pub fn pack_f64(&self) -> [f64; 24] {
        let len = (self.axis[0] * self.axis[0]
            + self.axis[1] * self.axis[1]
            + self.axis[2] * self.axis[2])
            .sqrt()
            .max(1.0e-12);
        let enabled = if self.kind == AgnKind::None { 0.0 } else { 1.0 };
        [
            enabled,
            self.axis[0] / len,
            self.axis[1] / len,
            self.axis[2] / len,
            self.center[0],
            self.center[1],
            self.center[2],
            self.core_lum,
            self.torus_tau_eq,
            self.torus_half_angle,
            self.cone_lum,
            self.cone_length,
            self.cone_half_angle,
            self.cone_color_a[0],
            self.cone_color_a[1],
            self.cone_color_a[2],
            self.cone_color_b[0],
            self.cone_color_b[1],
            self.cone_color_b[2],
            self.jet_gamma,
            self.jet_alpha,
            self.jet_lum,
            self.jet_length,
            self.lobe_lum,
        ]
    }
}

/// Parameters for elliptical cored-SIS cluster strong gravitational lensing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StrongLensParams {
    /// Whether strong gravitational lensing Einstein arcs are enabled.
    pub enabled: bool,
    /// Main cluster Einstein radius in image-plane code units.
    pub einstein_radius: f64,
    /// Softening core radius in image-plane code units.
    pub core_radius: f64,
    /// Mass-quadrupole ellipticity in `[0, 0.5]`.
    pub ellipticity: f64,
    /// External tidal shear amplitude.
    pub shear: f64,
    /// Deterministic background-source seed.
    pub source_seed: u64,
}

impl Default for StrongLensParams {
    fn default() -> Self {
        Self {
            enabled: false,
            einstein_radius: 5.2,
            core_radius: 0.45,
            ellipticity: 0.22,
            shear: 0.06,
            source_seed: 0x1E45_C105,
        }
    }
}

impl StrongLensParams {
    /// Default galaxy-cluster strong-lensing arc configuration.
    #[must_use]
    pub const fn cluster() -> Self {
        Self {
            enabled: true,
            einstein_radius: 5.4,
            core_radius: 0.42,
            ellipticity: 0.24,
            shear: 0.06,
            source_seed: 0x1E45_C105,
        }
    }

    /// Packs lens parameters into an 8-element `f64` uniform buffer matching
    /// `galaxy_volrt_agn_pass` in `kernels/galaxy_volrt.cu`.
    #[must_use]
    pub fn pack_f64(&self) -> [f64; 8] {
        [
            if self.enabled { 1.0 } else { 0.0 },
            self.einstein_radius,
            self.core_radius,
            self.ellipticity,
            self.shear,
            0.0,
            0.0,
            0.0,
        ]
    }
}

// - physics functions section                                                        - //

/// Exact relativistic Doppler beaming factor
/// `delta = 1 / (Gamma * (1 - beta * cos_theta))`.
///
/// Strictly positive and finite across all `gamma >= 1` and `cos_theta`.
#[inline]
#[must_use]
pub fn relativistic_doppler_factor(gamma: f64, cos_theta: f64) -> f64 {
    if !gamma.is_finite() || !cos_theta.is_finite() {
        return 1.0;
    }
    let g = gamma.clamp(1.0, 1.0e4);
    let beta = (1.0 - 1.0 / (g * g)).max(0.0).sqrt();
    let ct = cos_theta.clamp(-1.0, 1.0);
    let min_denom = 1.0 / (2.0 * g);
    let denom = (g * (1.0 - beta * ct)).max(min_denom);
    1.0 / denom
}

/// Smooth anisotropic dusty molecular torus optical depth `tau(theta)`.
///
/// Returns `0.0` inside the ionization funnel (`|cos_polar| >= cos(half)`),
/// smoothly ramping to `tau_eq` at the equator (`cos_polar = 0`).
#[inline]
#[must_use]
pub fn torus_optical_depth(tau_eq: f64, half_angle: f64, cos_polar: f64) -> f64 {
    if !tau_eq.is_finite() || tau_eq <= 0.0 {
        return 0.0;
    }
    let cp = cos_polar.abs().clamp(0.0, 1.0);
    let edge = half_angle.clamp(0.05, 1.50).cos();
    if cp >= edge || edge <= 1.0e-6 {
        return 0.0;
    }
    let t = (1.0 - cp / edge).clamp(0.0, 1.0);
    tau_eq * t * t * (3.0 - 2.0 * t)
}

/// Lightweight deterministic 3D filament modulation for ionization cones and
/// relativistic helical jet knots (zero `atan2`, zero `powf`).
#[inline]
#[must_use]
fn agn_filament_wave(x: f64, y: f64, z: f64) -> f64 {
    let w1 = (x * 1.9 + y * 1.4 - z * 0.7).sin();
    let w2 = (y * 2.7 - z * 2.1 + x * 0.9).cos();
    let w3 = (z * 3.8 + x * 2.3 - y * 1.8).sin();
    let m = 0.50 + 0.24 * w1 + 0.16 * w2 + 0.10 * w3;
    m.clamp(0.15, 1.35)
}

/// Evaluates analytic + volumetric AGN emission (torus-attenuated core with
/// 4-point diffraction spikes, biconical NLR ionization cones / M82 superwind,
/// and Doppler-beamed relativistic synchrotron jet + terminal radio lobes).
#[allow(
    clippy::too_many_lines,
    reason = "mirrors galaxy_volrt_agn_pass bit-for-bit across 3 AGN components"
)]
#[must_use]
pub fn eval_agn_ray(
    agn: &AgnParams,
    origin: [f64; 3],
    dir: [f64; 3],
    max_dist: f64,
    ext_tau: [f64; 3],
) -> [f64; 3] {
    if agn.kind == AgnKind::None {
        return [0.0; 3];
    }
    let u = agn.pack_f64();
    eval_agn_ray_packed(&u, origin, dir, max_dist, ext_tau)
}

/// Packed-uniform variant matching `galaxy_volrt_agn_pass` directly at `0`-ULP.
#[allow(
    clippy::too_many_lines,
    reason = "exact arithmetic mirror of CUDA galaxy_volrt_agn_pass"
)]
#[must_use]
pub fn eval_agn_ray_packed(
    u: &[f64; 24],
    origin: [f64; 3],
    dir: [f64; 3],
    max_dist: f64,
    ext_tau: [f64; 3],
) -> [f64; 3] {
    if u[0] <= 0.0 {
        return [0.0; 3];
    }
    let ax = u[1];
    let ay = u[2];
    let az = u[3];
    let cx = u[4];
    let cy = u[5];
    let cz = u[6];
    let core_lum = u[7];
    let torus_tau = u[8];
    let torus_ha = u[9];
    let cone_lum = u[10];
    let cone_len = u[11];
    let cone_ha = u[12];
    let ca = [u[13], u[14], u[15]];
    let cb = [u[16], u[17], u[18]];
    let jet_gamma = u[19];
    let jet_alpha = u[20];
    let jet_lum = u[21];
    let jet_len = u[22];
    let lobe_lum = u[23];

    let mut out = [0.0_f64; 3];
    let r_bound = cone_len.max(jet_len + 3.0).max(2.0);
    let ocx = origin[0] - cx;
    let ocy = origin[1] - cy;
    let ocz = origin[2] - cz;
    let b = ocx * dir[0] + ocy * dir[1] + ocz * dir[2];
    let c = ocx * ocx + ocy * ocy + ocz * ocz - r_bound * r_bound;
    let disc = b * b - c;

    // 1. Volumetric NLR ionization cones / M82 superwind + relativistic jet.
    if disc > 0.0 && (cone_lum > 0.0 || jet_lum > 0.0 || lobe_lum > 0.0) {
        let sd = disc.sqrt();
        let t0 = (-b - sd).max(0.0);
        let t1 = (-b + sd).min(max_dist);
        if t1 > t0 {
            let n_steps = 48_u32;
            let dt = (t1 - t0) / f64::from(n_steps);
            let cos_cone = cone_ha.cos();
            let boost_exp = 3.0 + jet_alpha;
            let ct_pos = -(dir[0] * ax + dir[1] * ay + dir[2] * az);
            let d_pos = relativistic_doppler_factor(jet_gamma, ct_pos);
            let boost_pos = (boost_exp * d_pos.ln()).exp().min(28.0);
            let d_neg = relativistic_doppler_factor(jet_gamma, -ct_pos);
            let boost_neg = (boost_exp * d_neg.ln()).exp().min(28.0);
            let dust_mid = [
                (-0.45 * ext_tau[0]).exp(),
                (-0.45 * ext_tau[1]).exp(),
                (-0.45 * ext_tau[2]).exp(),
            ];

            for s in 0..n_steps {
                let t = t0 + (f64::from(s) + 0.5) * dt;
                let px = origin[0] + t * dir[0] - cx;
                let py = origin[1] + t * dir[1] - cy;
                let pz = origin[2] + t * dir[2] - cz;
                let z_ax = px * ax + py * ay + pz * az;
                let rx = px - z_ax * ax;
                let ry = py - z_ax * ay;
                let rz = pz - z_ax * az;
                let r_perp = (rx * rx + ry * ry + rz * rz).sqrt();
                let r2 = px * px + py * py + pz * pz;
                let r = r2.sqrt().max(1.0e-6);
                let abs_cos = (z_ax / r).abs();

                if cone_lum > 0.0 && r < cone_len && abs_cos > cos_cone * 0.85 {
                    let ang = ((abs_cos - cos_cone * 0.85)
                        / (1.0 - cos_cone * 0.85).max(1.0e-4))
                    .clamp(0.0, 1.0);
                    let ang_s = ang * ang * (3.0 - 2.0 * ang);
                    let r_fade = (1.0 - r / cone_len).max(0.0);
                    let radial = r_fade * r_fade / (1.0 + 0.14 * r * r);
                    let fil = agn_filament_wave(px * 0.9, py * 0.9, pz * 0.9);
                    let edge_t = ((abs_cos - cos_cone) / 0.18).clamp(0.0, 1.0);
                    let em = cone_lum * 0.18 * ang_s * radial * fil * dt;
                    out[0] +=
                        em * (edge_t * ca[0] + (1.0 - edge_t) * cb[0]) * dust_mid[0];
                    out[1] +=
                        em * (edge_t * ca[1] + (1.0 - edge_t) * cb[1]) * dust_mid[1];
                    out[2] +=
                        em * (edge_t * ca[2] + (1.0 - edge_t) * cb[2]) * dust_mid[2];
                }

                let az_abs = z_ax.abs();
                if jet_lum > 0.0 && az_abs > 0.25 && az_abs < jet_len {
                    let w_jet = (0.14 + 0.068 * az_abs).max(0.14);
                    let q = r_perp / w_jet;
                    if q < 3.0 {
                        let core = (-q * q * 1.4).exp();
                        let sv = (az_abs * 1.65).sin();
                        let knot = 0.45
                            + 0.55
                                * ((sv * sv)
                                    * (0.65 + 0.35 * (px * 2.2 - py * 2.2).cos()));
                        let fade = (1.0 - 0.55 * (az_abs / jet_len)).max(0.0);
                        let boost = if z_ax >= 0.0 { boost_pos } else { boost_neg };
                        let em = jet_lum * 0.22 * core * knot * fade * boost * dt;
                        out[0] += em * 0.36;
                        out[1] += em * 0.62;
                        out[2] += em * 1.00;
                    }
                }

                if lobe_lum > 0.0 && jet_len > 2.0 {
                    let dz_l = az_abs - jet_len * 0.92;
                    let d2_l = dz_l * dz_l * 0.45 + r_perp * r_perp;
                    if d2_l < 14.0 {
                        let lobe = (-d2_l * 0.38).exp();
                        let boost_l = if z_ax >= 0.0 {
                            0.72 + 0.28 * boost_pos.min(2.5)
                        } else {
                            0.72 + 0.28 * boost_neg.min(2.5)
                        };
                        let em = lobe_lum * 0.055 * lobe * boost_l * dt;
                        out[0] += em * 0.34;
                        out[1] += em * 0.52;
                        out[2] += em * 1.00;
                    }
                }
            }
        }
    }

    // 2. Analytic torus-attenuated unresolved AGN core + Roman 12-point spikes.
    if core_lum > 0.0 {
        let t_ca = -b;
        if t_ca > 0.0 && t_ca < max_dist {
            let px = ocx + t_ca * dir[0];
            let py = ocy + t_ca * dir[1];
            let pz = ocz + t_ca * dir[2];
            let b_imp2 = px * px + py * py + pz * pz;
            let b_imp = b_imp2.sqrt();
            let view_cos = -(dir[0] * ax + dir[1] * ay + dir[2] * az);
            let tau_t = torus_optical_depth(torus_tau, torus_ha, view_cos);
            let tr = [
                (-tau_t * 0.68 - ext_tau[0] * 0.5).exp(),
                (-tau_t * 1.00 - ext_tau[1] * 0.5).exp(),
                (-tau_t * 1.44 - ext_tau[2] * 0.5).exp(),
            ];
            let psf = (-(b_imp2) / 0.045).exp()
                + 0.22 / (1.0 + b_imp2 * 6.5)
                + 0.035 / (1.0 + b_imp2 * 0.45);
            // Straight Roman 12-point diffraction spikes locked to camera axis (-oc).
            let ocl = (ocx * ocx + ocy * ocy + ocz * ocz).sqrt().max(1.0e-12);
            let (cvx, cvy, cvz) = (-ocx / ocl, -ocy / ocl, -ocz / ocl);
            let ref_up = if cvz.abs() < 0.9 {
                [0.0, 0.0, 1.0]
            } else {
                [0.0, 1.0, 0.0]
            };
            let rx = cvy * ref_up[2] - cvz * ref_up[1];
            let ry = cvz * ref_up[0] - cvx * ref_up[2];
            let rz = cvx * ref_up[1] - cvy * ref_up[0];
            let rl = (rx * rx + ry * ry + rz * rz).sqrt().max(1.0e-12);
            let (rx, ry, rz) = (rx / rl, ry / rl, rz / rl);
            let ux = ry * cvz - rz * cvy;
            let uy = rz * cvx - rx * cvz;
            let uz = rx * cvy - ry * cvx;
            let cx_s = px * rx + py * ry + pz * rz;
            let cy_s = px * ux + py * uy + pz * uz;
            // Nancy Grace Roman Space Telescope (WFI) 6-axis (12-spike) PSF.
            let roman_axes: [[f64; 2]; 6] = [
                [0.933_580_426_497_201_7, 0.358_367_949_545_300_3],
                [0.777_145_961_456_970_9, 0.629_320_391_049_837_5],
                [0.156_434_465_040_230_9, 0.987_688_340_595_137_8],
                [-0.156_434_465_040_230_9, 0.987_688_340_595_137_8],
                [-0.777_145_961_456_970_9, 0.629_320_391_049_837_5],
                [-0.933_580_426_497_201_7, 0.358_367_949_545_300_3],
            ];
            let spike = if b_imp < 8.5 {
                let fade = 1.0 - b_imp / 8.5;
                let fade3 = fade * fade * fade;
                let mut sp = 0.0_f64;
                for ax_r in roman_axes {
                    let along = (cx_s * ax_r[0] + cy_s * ax_r[1]).abs();
                    let perp = (-cx_s * ax_r[1] + cy_s * ax_r[0]).abs();
                    sp += (-(perp * perp) / 0.000_75).exp() * (-along / 1.85).exp();
                }
                0.10 * fade3 * sp
            } else {
                0.0
            };
            let val = core_lum * (psf + spike);
            out[0] += val * 0.78 * tr[0];
            out[1] += val * 0.90 * tr[1];
            out[2] += val * 1.15 * tr[2];
        }
    }

    out
}

/// Evaluates strong gravitational lensing Einstein arcs from an elliptical
/// cored-SIS cluster potential (`lens_f64[8]`) acting on background blue and
/// golden star-forming source galaxies near the tangential caustic.
#[must_use]
pub fn eval_strong_lens_arcs(
    lens: &[f64; 8],
    origin: [f64; 3],
    dir: [f64; 3],
    cam_right: [f64; 3],
    cam_up: [f64; 3],
    cam_fwd: [f64; 3],
) -> [f64; 3] {
    if lens[0] <= 0.0 {
        return [0.0; 3];
    }
    let theta_e = lens[1];
    let rc = lens[2].max(0.05);
    let ell = lens[3].clamp(0.0, 0.55);
    let shear = lens[4];
    let denom_z =
        (dir[0] * cam_fwd[0] + dir[1] * cam_fwd[1] + dir[2] * cam_fwd[2]).max(1.0e-6);
    let t_plane =
        -(origin[0] * cam_fwd[0] + origin[1] * cam_fwd[1] + origin[2] * cam_fwd[2])
            / denom_z;
    if t_plane <= 0.0 {
        return [0.0; 3];
    }
    let ix = origin[0] + t_plane * dir[0];
    let iy = origin[1] + t_plane * dir[1];
    let iz = origin[2] + t_plane * dir[2];
    let tx = ix * cam_right[0] + iy * cam_right[1] + iz * cam_right[2];
    let ty = ix * cam_up[0] + iy * cam_up[1] + iz * cam_up[2];

    // Main elliptical cored-SIS deflection + external tidal shear.
    let q = 1.0 - ell;
    let ty_q = ty / q;
    let r_ell = (tx * tx + ty_q.mul_add(ty_q, rc.powi(2))).sqrt();
    let mut ax = theta_e * (tx / r_ell) + shear * tx;
    let mut ay = theta_e * ((ty / (q * q)) / r_ell) - shear * ty;

    // 4 perturbing cluster member subhalos for realistic asymmetric arcs.
    let sub_pos: [[f64; 3]; 4] = [
        [3.6, 2.4, 0.95],
        [-4.2, -1.8, 0.85],
        [1.8, -4.6, 0.75],
        [-2.9, 3.9, 0.80],
    ];
    for sp in sub_pos {
        let dx = tx - sp[0];
        let dy = ty - sp[1];
        let rs = (dx * dx + dy * dy + 0.55).sqrt();
        ax += sp[2] * dx / rs;
        ay += sp[2] * dy / rs;
    }

    let bx = tx - ax;
    let by = ty - ay;
    // 6 background lensed source galaxies straddling the diamond caustic.
    let sources: [[f64; 6]; 6] = [
        [0.42, 0.25, 0.11, 0.45, 0.72, 1.35],
        [-0.36, 0.48, 0.095, 0.35, 0.68, 1.45],
        [0.18, -0.52, 0.125, 0.52, 0.78, 1.25],
        [-0.55, -0.22, 0.105, 1.15, 0.78, 0.42],
        [0.64, -0.14, 0.090, 0.50, 0.82, 1.30],
        [-0.08, 0.14, 0.085, 1.25, 0.92, 0.55],
    ];
    let mut out = [0.0_f64; 3];
    for sc in sources {
        let dx = bx - sc[0];
        let dy = by - sc[1];
        let d2 = dx * dx + dy * dy;
        let s2 = sc[2] * sc[2];
        let prof = (-d2 / (2.0 * s2)).exp();
        if prof > 1.0e-4 {
            // Boost surface brightness mildly along outer tangential rings.
            let ring_mask = (tx.hypot(ty) - 1.4).clamp(0.0, 1.0);
            let knot = 0.78 + 0.22 * (tx * 2.5 - ty * 2.1).cos();
            let val = 2.4 * prof * ring_mask * knot;
            out[0] += val * sc[3];
            out[1] += val * sc[4];
            out[2] += val * sc[5];
        }
    }
    out
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doppler_factor_positive_and_approaching_boosts() {
        let d_app = relativistic_doppler_factor(5.5, 0.92);
        let d_rec = relativistic_doppler_factor(5.5, -0.92);
        assert!(d_app.is_finite() && d_app > 1.0);
        assert!(d_rec.is_finite() && d_rec > 0.0 && d_rec < d_app);
    }

    #[test]
    fn torus_obscures_equator_not_funnel() {
        assert_eq!(torus_optical_depth(12.0, 0.62, 0.95), 0.0);
        assert!(torus_optical_depth(12.0, 0.62, 0.05) > 10.0);
    }

    #[test]
    fn strong_lens_produces_nonzero_arcs() {
        let lens = StrongLensParams::cluster().pack_f64();
        let mut peak = 0.0_f64;
        for r in [5.5_f64, 7.5, 8.5, 9.2, 10.0] {
            for i in 0..48_u32 {
                let ang = f64::from(i) * std::f64::consts::TAU / 48.0;
                let orig = [r * ang.cos(), r * ang.sin(), 20.0];
                let rgb = eval_strong_lens_arcs(
                    &lens,
                    orig,
                    [0.0, 0.0, -1.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, -1.0],
                );
                peak = peak.max(rgb[0] + rgb[1] + rgb[2]);
            }
        }
        assert!(peak > 0.5, "expected bright Einstein arcs, peak={peak}");
    }
}
