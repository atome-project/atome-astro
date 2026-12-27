// SPDX-License-Identifier: MIT

//! # Heterogeneous astrophysical & cosmological participating media
//!
//! Two validated 3D heterogeneous radiative-transfer media implementing
//! [`atome_mc_kernel::woodcock::TotalXs`] with mathematically proven analytic
//! majorants (`Sigma_maj >= Sigma_t` everywhere):
//!
//! 1. [`SchwarzschildDiskCorona`]: 3D Novikov-Thorne accretion disk with
//!    Keplerian-sheared turbulent plasma filaments + optically thin hot corona,
//!    gravitational redshift, Doppler beaming, and a real CSG horizon/escape
//!    shell (`atome_mc_kernel::geometry::Sphere`).
//! 2. [`CosmicFilamentMedium`]: 3D heterogeneous cosmological filament +
//!    beta-model dark-matter halo gas density field for intergalactic-medium
//!    (IGM) Woodcock radiative transfer.

use crate::metric::value_noise_3d;
use atome_mc_kernel::error::McError;
use atome_mc_kernel::geometry::{
    Cell, CellOp, Direction, Geometry, Point, Sense, Sphere, SurfaceKind,
};
use atome_mc_kernel::woodcock::{Majorant, TotalXs};

// - constants section                                                                - //

/// Peak value of the Novikov-Thorne dimensionless flux `(1 - x^{-1/2}) / x^3`,
/// attained at `x = (7/6)^2 = 49/36`.
const NOVIKOV_THORNE_PEAK: f64 = 0.056_652_765_4;

/// Safety margin applied to analytic majorants for IEEE-754 rounding headroom.
const MAJORANT_SAFETY: f64 = 1.000_001;

/// Strict positive floor on every local majorant so Woodcock steps stay finite.
const MAJORANT_FLOOR: f64 = 1.0e-4;

/// Planck spectral exponent constants `hc / (k_B * lambda)` in Kelvin for sRGB
/// effective wavelengths `(650, 540, 450) nm`.
const PLANCK_C_R: f64 = 22_135.028_876_923_076;
const PLANCK_C_G: f64 = 26_644.016_240_740_74;
const PLANCK_C_B: f64 = 31_972.819_488_888_887;

/// Reference denominators `exp(hc / (k_B * lambda * 6000 K)) - 1` so a
/// `6000 K` blackbody emits neutral `[1.0, 1.0, 1.0]`.
const PLANCK_REF_R: f64 = 39.011_682_720_672;
const PLANCK_REF_G: f64 = 83.831_706_765_989;
const PLANCK_REF_B: f64 = 205.191_066_901_27;

// - accretion disk medium section                                                    - //

/// 3D heterogeneous relativistic accretion disk and spherical hot corona
/// surrounding a Schwarzschild compact object (`r_s = 2M`).
///
/// All extinction and emission formulas avoid `atan2` and `powf` so Rust CPU
/// and `kernels/grrt_woodcock.cu` achieve exact `0`-ULP agreement.
#[derive(Debug, Clone)]
pub struct SchwarzschildDiskCorona {
    /// Schwarzschild event-horizon radius `r_s = 2M`.
    pub r_s: f64,
    /// Outer spherical escape boundary radius (`34.0 * r_s`).
    pub r_outer: f64,
    /// Inner disk truncation radius near Schwarzschild horizon (`2.0 * r_s`).
    pub r_in: f64,
    /// Outer disk radius (`14.0 * r_s`).
    pub r_out: f64,
    /// Peak accretion-disk extinction coefficient.
    pub disk_sigma0: f64,
    /// Peak coronal extinction coefficient.
    pub corona_sigma0: f64,
    /// Single-scattering albedo in `[0, 1)`.
    pub albedo: f64,
    /// Henyey-Greenstein scattering asymmetry parameter `g`.
    pub hg_asymmetry: f64,
}

impl Default for SchwarzschildDiskCorona {
    fn default() -> Self {
        let r_s = 2.0;
        Self {
            r_s,
            r_outer: 34.0 * r_s,
            r_in: 2.0 * r_s,
            r_out: 14.0 * r_s,
            disk_sigma0: 14.0,
            corona_sigma0: 0.0014,
            albedo: 0.08,
            hg_asymmetry: 0.48,
        }
    }
}

impl SchwarzschildDiskCorona {
    /// Builds the real `atome-mc-kernel` CSG shell `r_s < |p| < r_outer`
    /// using [`Sphere`] surfaces for exact horizon & escape ray-casting.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Geometry`] if either sphere radius is invalid.
    pub fn shell_geometry(&self) -> Result<Geometry, McError> {
        let origin = Point::new(0.0, 0.0, 0.0);
        let horizon = Sphere::new(origin.clone(), self.r_s)?;
        let outer = Sphere::new(origin, self.r_outer)?;
        let root = Cell::Op {
            op: CellOp::Intersection,
            left: Box::new(Cell::Region {
                surface: 0,
                sense: Sense::Positive,
            }),
            right: Box::new(Cell::Region {
                surface: 1,
                sense: Sense::Negative,
            }),
        };
        Ok(Geometry {
            surfaces: vec![SurfaceKind::Sphere(horizon), SurfaceKind::Sphere(outer)],
            root,
        })
    }

    /// Evaluates `(sigma_disk, sigma_corona)` separately at 3D point `p`.
    #[inline]
    #[must_use]
    pub fn extinction_components(&self, p: &Point) -> (f64, f64) {
        let rho2 = p.x * p.x + p.z * p.z;
        let rho = rho2.sqrt();
        let r2 = rho2 + p.y * p.y;
        let r = r2.sqrt();

        let sigma_disk = if rho > self.r_in && rho < self.r_out && rho2 > 0.0 {
            let h = 0.010 * rho + 0.009 * self.r_s;
            let v_ratio = p.y / h;
            let v_prof = (-0.5 * v_ratio * v_ratio).exp();
            let t_in = ((rho - self.r_in) / (1.15 * self.r_s)).clamp(0.0, 1.0);
            let s_in = t_in * t_in * (3.0 - 2.0 * t_in);
            let t_out = ((self.r_out - rho) / (2.0 * self.r_s)).clamp(0.0, 1.0);
            let s_out = t_out * t_out * (3.0 - 2.0 * t_out);
            let inv_rho = self.r_in / rho;
            let inv_rho_s = inv_rho.sqrt();
            let r_decay = inv_rho_s * inv_rho_s.sqrt();
            let (density_tex, _, _) = disk_texture(p.x, p.z, rho, self.r_s);

            self.disk_sigma0 * s_in * s_out * r_decay * v_prof * density_tex
        } else {
            0.0
        };

        let sigma_corona = if r > 1.35 * self.r_s && r < 4.5 * self.r_s {
            let rc = r / (1.8 * self.r_s);
            let rc2 = rc * rc;
            self.corona_sigma0 / (1.0 + rc2 * rc2)
        } else {
            0.0
        };

        (sigma_disk, sigma_corona)
    }

    /// Exact analytic local majorant over any ray segment of length `seg_len`
    /// starting at `p`.
    ///
    /// By the 3D, 2D, and 1D triangle inequalities, every point `q` along the
    /// segment satisfies `|q| >= max(r_s, r - seg_len)`, `rho(q) in [rho - seg_len,
    /// rho + seg_len]`, and `|q.y| >= max(0, |p.y| - seg_len)`, guaranteeing
    /// `segment_majorant(p, seg_len) >= total(q)` everywhere on the segment.
    #[inline]
    #[must_use]
    pub fn segment_majorant(&self, p: &Point, seg_len: f64) -> f64 {
        let rho2 = p.x * p.x + p.z * p.z;
        let rho = rho2.sqrt();
        let r2 = rho2 + p.y * p.y;
        let r = r2.sqrt();

        let r_min_raw = r - seg_len;
        let corona_in = 1.35 * self.r_s;
        let r_min = if r_min_raw > corona_in {
            r_min_raw
        } else {
            corona_in
        };
        let maj_corona = if r_min < 4.5 * self.r_s {
            let rc = r_min / (1.8 * self.r_s);
            let rc2 = rc * rc;
            self.corona_sigma0 / (1.0 + rc2 * rc2)
        } else {
            0.0
        };

        let rho_lo = if rho > seg_len { rho - seg_len } else { 0.0 };
        let rho_hi = rho + seg_len;
        let maj_disk = if rho_hi <= self.r_in || rho_lo >= self.r_out {
            0.0
        } else {
            let rho_eff = if rho_lo > self.r_in {
                rho_lo
            } else {
                self.r_in
            };
            let inv_rho = self.r_in / rho_eff;
            let inv_rho_s = inv_rho.sqrt();
            let r_decay_max = inv_rho_s * inv_rho_s.sqrt();
            let rho_cap = if rho_hi < self.r_out {
                rho_hi
            } else {
                self.r_out
            };
            let h_max = 0.010 * rho_cap + 0.009 * self.r_s;
            let abs_y = p.y.abs();
            let y_min = if abs_y > seg_len {
                abs_y - seg_len
            } else {
                0.0
            };
            let v_ratio = y_min / h_max;
            let v_max = (-0.5 * v_ratio * v_ratio).exp();
            self.disk_sigma0 * r_decay_max * v_max
        };

        let raw = (maj_disk + maj_corona) * MAJORANT_SAFETY;
        if raw > MAJORANT_FLOOR {
            raw
        } else {
            MAJORANT_FLOOR
        }
    }

    /// Builds a validated `atome-mc-kernel` [`Majorant`] table for `sigma_maj`.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Tracking`] if `sigma_maj` is invalid.
    #[inline]
    pub fn majorant_table(sigma_maj: f64) -> Result<Majorant, McError> {
        Majorant::new(vec![0.0, 2.0], vec![sigma_maj, sigma_maj])
    }

    /// Local relativistic RGB emission at collision site `p` along ray `dir`.
    ///
    /// Combines the Novikov-Thorne radial temperature profile `(f_nt / f_max)^(1/4)`
    /// (evaluated via nested `.sqrt().sqrt()`), gravitational redshift
    /// `sqrt(1 - r_s / r)`, Keplerian Doppler beaming `g^3`, and coronal glow.
    #[inline]
    #[must_use]
    pub fn local_emission_rgb(&self, p: &Point, dir: &Direction) -> [f64; 3] {
        let (sigma_disk, sigma_corona) = self.extinction_components(p);
        let sigma_tot = sigma_disk + sigma_corona;
        if sigma_tot <= 0.0 {
            return [0.0, 0.0, 0.0];
        }
        let disk_frac = sigma_disk / sigma_tot;
        let corona_frac = sigma_corona / sigma_tot;

        let rho2 = p.x * p.x + p.z * p.z;
        let rho = rho2.sqrt();
        let r2 = rho2 + p.y * p.y;
        let r = r2.sqrt();

        let disk_rgb = if disk_frac > 0.0 && rho > self.r_in {
            let x_r = rho / self.r_in;
            let f_nt_raw = (1.0 - (1.0 / x_r).sqrt()) / (x_r * x_r * x_r);
            let f_nt = if f_nt_raw > 0.0 { f_nt_raw } else { 0.0 };
            let t_norm = (f_nt / NOVIKOV_THORNE_PEAK).clamp(0.0, 1.0).sqrt().sqrt();

            let g_grav = if r > self.r_s {
                (1.0 - self.r_s / r).sqrt()
            } else {
                0.0
            };
            let beta_raw = (0.5 * self.r_s / rho).sqrt();
            let beta = if beta_raw < 0.58 { beta_raw } else { 0.58 };
            let v_dot_k = beta * ((p.z * dir.u - p.x * dir.w) / rho);
            let gamma = 1.0 / (1.0 - beta * beta).sqrt();
            let g_doppler = 1.0 / (gamma * (1.0 - v_dot_k));
            let g = g_grav * g_doppler;

            let (_, emit_tex, fbm) = disk_texture(p.x, p.z, rho, self.r_s);
            let t_emit = 6_500.0 * (0.18 + 0.82 * t_norm) * (0.76 + 0.34 * fbm);
            let t_obs = t_emit * g;
            let bb = planck_blackbody_rgb(t_obs);
            let t_in = ((rho - self.r_in) / (1.15 * self.r_s)).clamp(0.0, 1.0);
            let s_in = t_in * t_in * (3.0 - 2.0 * t_in);
            let t_out = ((self.r_out - rho) / (2.0 * self.r_s)).clamp(0.0, 1.0);
            let s_out = t_out * t_out * (3.0 - 2.0 * t_out);
            let scale = 0.85 * emit_tex * (s_in * s_out);
            [scale * bb[0], scale * bb[1], scale * bb[2]]
        } else {
            [0.0, 0.0, 0.0]
        };

        let corona_rgb = [0.20, 0.16, 0.11];
        [
            disk_frac * disk_rgb[0] + corona_frac * corona_rgb[0],
            disk_frac * disk_rgb[1] + corona_frac * corona_rgb[1],
            disk_frac * disk_rgb[2] + corona_frac * corona_rgb[2],
        ]
    }
}

impl TotalXs for SchwarzschildDiskCorona {
    #[inline]
    fn total(&self, position: &Point, _energy: f64) -> Result<f64, McError> {
        let (disk, corona) = self.extinction_components(position);
        let tot = disk + corona;
        if !tot.is_finite() || tot < 0.0 {
            return Err(McError::Tracking(
                "non-finite or negative disk-corona extinction".into(),
            ));
        }
        Ok(tot)
    }
}

/// 4-octave Keplerian-sheared 3D value-noise plasma filament texture returning
/// `(density_tex, emit_tex, fbm)` with `density_tex` provably bounded in
/// `[0.65, 1.00]` (zero `atan2`, zero `powf`, zero azimuthal seam).
#[inline]
#[must_use]
pub(crate) fn disk_texture(px: f64, pz: f64, rho: f64, r_s: f64) -> (f64, f64, f64) {
    disk_texture_at(px, pz, rho, r_s, 0.0)
}

/// Evaluates [`disk_texture`] with an additional azimuthal pullback phase
/// `phase_shift` (radians) for prograde Keplerian plasma advection.
#[inline]
#[must_use]
pub(crate) fn disk_texture_at(
    px: f64,
    pz: f64,
    rho: f64,
    r_s: f64,
    phase_shift: f64,
) -> (f64, f64, f64) {
    let r_rs = rho / r_s;
    let twist = 13.5 / r_rs.sqrt() + phase_shift;
    let ct = twist.cos();
    let st = twist.sin();
    let c1 = px / rho;
    let s1 = pz / rho;
    let rx = c1 * ct - s1 * st;
    let rz = s1 * ct + c1 * st;

    let n1 = value_noise_3d(rx * 2.2, rz * 2.2, r_rs * 1.15, 0xD15C_0001);
    let n2 = value_noise_3d(rx * 4.8 + 3.7, rz * 4.8 - 2.1, r_rs * 2.65, 0xD15C_0002);
    let n3 = value_noise_3d(rx * 10.5 - 5.3, rz * 10.5 + 4.9, r_rs * 5.80, 0xD15C_0003);
    let n4 = value_noise_3d(rx * 22.0 + 9.1, rz * 22.0 - 7.4, r_rs * 12.2, 0xD15C_0004);
    let fbm = 0.46 * n1 + 0.28 * n2 + 0.17 * n3 + 0.09 * n4;
    let ridge = 1.0 - (2.0 * n2 - 1.0).abs();
    let density_tex = (0.65 + 0.22 * fbm + 0.13 * fbm * ridge).clamp(0.65, 1.0);
    let fbm_c = fbm * fbm;
    let lane = ((n1 - 0.32) / 0.42).clamp(0.0, 1.0);
    let lane_s = lane * lane * (3.0 - 2.0 * lane);
    let emit_tex = (0.08 + 1.45 * fbm_c + 0.95 * ridge * fbm) * (0.28 + 0.95 * lane_s);
    (density_tex, emit_tex, fbm)
}

/// Evaluates one normalized Planck channel `ref_k / (exp(c_k / T) - 1)` with
/// the exact Rayleigh-Jeans asymptote for `x < 1e-4` (zero upper clamp).
#[inline]
#[must_use]
#[allow(
    clippy::imprecise_flops,
    reason = "matches CUDA exp(x) - 1.0 bit-for-bit for 0-ULP parity"
)]
fn planck_channel(c_k: f64, ref_k: f64, temp_k: f64) -> f64 {
    if !temp_k.is_finite() || temp_k <= 50.0 {
        return 0.0;
    }
    let x = c_k / temp_k;
    if x > 500.0 {
        return 0.0;
    }
    if x < 1.0e-4 {
        ref_k / (x * (1.0 + 0.5 * x))
    } else {
        ref_k / (x.exp() - 1.0)
    }
}

/// Exact Liouville-invariant Planck spectral radiance `B_lambda(lambda, T_obs)`
/// at visible sRGB effective wavelengths `(650, 540, 450) nm`, normalized so
/// `6000 K` emits `[1.0, 1.0, 1.0]` with zero upper temperature clamp.
///
/// Matches `kernels/grrt_woodcock.cu` and `kernels/grrt_kerr.cu` bit-for-bit.
#[inline]
#[must_use]
pub fn planck_blackbody_rgb(temp_k: f64) -> [f64; 3] {
    [
        planck_channel(PLANCK_C_R, PLANCK_REF_R, temp_k),
        planck_channel(PLANCK_C_G, PLANCK_REF_G, temp_k),
        planck_channel(PLANCK_C_B, PLANCK_REF_B, temp_k),
    ]
}

// - cosmic filament medium section                                                   - //

/// 3D heterogeneous cosmological filament + beta-model dark-matter halo gas
/// field for intergalactic-medium (IGM) radiative transfer.
///
/// Combines a central spherical beta-model galaxy-cluster halo
/// `sigma_h / (1 + (r / r_c)^2)^(3/2)` with a modulated cylindrical cosmic-web
/// filament along the `z` axis `sigma_f * exp(-0.5 * (rho / r_f)^2) *
/// (0.7 + 0.3 * cos(k_z * z))`. Its analytic majorant is provably exact across
/// all of `R^3`.
#[derive(Debug, Clone)]
pub struct CosmicFilamentMedium {
    /// Core radius of the spherical beta-model halo (Mpc).
    pub halo_core_radius: f64,
    /// Peak halo gas extinction coefficient (`1 / Mpc`).
    pub halo_sigma0: f64,
    /// Gaussian radial width of the z-aligned cosmic filament (Mpc).
    pub filament_width: f64,
    /// Peak filament extinction coefficient (`1 / Mpc`).
    pub filament_sigma0: f64,
    /// Axial density wave number `k_z` (`rad / Mpc`).
    pub axial_wavenumber: f64,
}

impl Default for CosmicFilamentMedium {
    fn default() -> Self {
        Self {
            halo_core_radius: 1.5,
            halo_sigma0: 0.65,
            filament_width: 0.8,
            filament_sigma0: 0.35,
            axial_wavenumber: 0.75,
        }
    }
}

impl CosmicFilamentMedium {
    /// Exact global analytic majorant valid everywhere in `R^3`.
    #[inline]
    #[must_use]
    pub fn global_majorant(&self) -> f64 {
        let raw = (self.halo_sigma0 + self.filament_sigma0) * MAJORANT_SAFETY;
        if raw > MAJORANT_FLOOR {
            raw
        } else {
            MAJORANT_FLOOR
        }
    }

    /// Validated `atome-mc-kernel` [`Majorant`] table dominating this medium
    /// everywhere in `R^3`.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Tracking`] if the majorant parameters are non-finite.
    pub fn global_majorant_table(&self) -> Result<Majorant, McError> {
        let m = self.global_majorant();
        Majorant::new(vec![0.0, 2.0], vec![m, m])
    }
}

impl TotalXs for CosmicFilamentMedium {
    #[inline]
    fn total(&self, position: &Point, _energy: f64) -> Result<f64, McError> {
        let rho2 = position.x * position.x + position.y * position.y;
        let r2 = rho2 + position.z * position.z;
        let u2 = r2 / (self.halo_core_radius * self.halo_core_radius);
        let one_plus_u2 = 1.0 + u2;
        let beta_halo = self.halo_sigma0 / (one_plus_u2 * one_plus_u2.sqrt());

        let f_arg = rho2 / (self.filament_width * self.filament_width);
        let radial_fil = (-0.5 * f_arg).exp();
        let axial_mod = 0.7 + 0.3 * (self.axial_wavenumber * position.z).cos();
        let filament = self.filament_sigma0 * radial_fil * axial_mod;

        let tot = beta_halo + filament;
        if !tot.is_finite() || tot < 0.0 {
            return Err(McError::Tracking(
                "non-finite or negative cosmic-filament extinction".into(),
            ));
        }
        Ok(tot)
    }
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;
    use atome_mc_kernel::rng::{CounterRng, SplitMix64};
    use atome_mc_kernel::tracking::ParticleState;
    use atome_mc_kernel::woodcock::{DeltaTracker, DeltaTracking};

    #[test]
    fn disk_corona_segment_majorant_dominates_random_segments() -> Result<(), McError> {
        let medium = SchwarzschildDiskCorona::default();
        let mut rng = SplitMix64::from_state(0xD15C_2026);
        for i in 0..20_000_u32 {
            let (x, y, z) = if i < 5_000 {
                // Stress-test grazing rays near r_s, corona, and r_in.
                let rad =
                    medium.r_s + (medium.r_in * 1.6 - medium.r_s) * rng.next_f64()?;
                let theta = std::f64::consts::TAU * rng.next_f64()?;
                let y = (rng.next_f64()? - 0.5) * 1.2 * medium.r_s;
                (rad * theta.cos(), y, rad * theta.sin())
            } else if i < 10_000 {
                // Stress-test midplane and outer taper.
                let rad = medium.r_in + (medium.r_out - medium.r_in) * rng.next_f64()?;
                let theta = std::f64::consts::TAU * rng.next_f64()?;
                let y = (rng.next_f64()? - 0.5) * 0.8 * medium.r_s;
                (rad * theta.cos(), y, rad * theta.sin())
            } else {
                (
                    (rng.next_f64()? - 0.5) * 70.0,
                    (rng.next_f64()? - 0.5) * 44.0,
                    (rng.next_f64()? - 0.5) * 70.0,
                )
            };
            let p = Point::new(x, y, z);
            let dir = Direction::new(
                rng.next_f64()? - 0.5,
                rng.next_f64()? - 0.5,
                rng.next_f64()? - 0.5,
            )?;
            let seg_len = 0.02 + 2.5 * rng.next_f64()?;
            let maj = medium.segment_majorant(&p, seg_len);
            for step_i in 0..=8_u32 {
                let frac = f64::from(step_i) / 8.0;
                let q = p.offset(&dir, seg_len * frac);
                let sig = medium.total(&q, 1.0)?;
                assert!(
                    sig <= maj,
                    "majorant violated: sig={sig} > maj={maj} at {q:?}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn cosmic_filament_delta_tracking_runs_without_majorant_violation()
    -> Result<(), McError> {
        let filament = CosmicFilamentMedium::default();
        let majorant = filament.global_majorant_table()?;
        let mut tracker = DeltaTracker::new();
        let mut rng = SplitMix64::from_state(0xC050_2026);
        let mut state = ParticleState::new(
            Point::new(0.2, -0.3, -4.0),
            Direction::new(0.05, 0.08, 0.995)?,
            1.0,
            1.0,
            0,
        )?;
        for _ in 0..1_000 {
            let _ = tracker.step(&majorant, &filament, &mut state, &mut rng, None)?;
        }
        assert!(tracker.real_collisions() > 0);
        assert!(tracker.virtual_collisions() > 0);
        Ok(())
    }

    #[test]
    fn disk_is_optically_thick_and_tapers_smoothly_at_edges() -> Result<(), McError> {
        let medium = SchwarzschildDiskCorona::default();
        let sin_i = 0.105_f64;
        for rho_rs in [4.0_f64, 6.0, 8.0, 10.0, 12.0, 12.5] {
            let rho = rho_rs * medium.r_s;
            let h = 0.010 * rho + 0.009 * medium.r_s;
            let t_in = ((rho - medium.r_in) / (1.15 * medium.r_s)).clamp(0.0, 1.0);
            let s_in = t_in * t_in * (3.0 - 2.0 * t_in);
            let t_out = ((medium.r_out - rho) / (2.0 * medium.r_s)).clamp(0.0, 1.0);
            let s_out = t_out * t_out * (3.0 - 2.0 * t_out);
            let inv_rho = medium.r_in / rho;
            let inv_rho_s = inv_rho.sqrt();
            let r_decay = inv_rho_s * inv_rho_s.sqrt();
            let sigma_min = medium.disk_sigma0 * s_in * s_out * r_decay * 0.65;
            let tau_dark = (std::f64::consts::TAU.sqrt() * h / sin_i) * sigma_min;
            assert!(
                tau_dark >= 8.0,
                "front disk too translucent at rho/r_s={rho_rs}: tau_dark={tau_dark:.2}"
            );
        }
        let disk_only = SchwarzschildDiskCorona {
            corona_sigma0: 0.0,
            ..medium.clone()
        };
        let dir = Direction::new(0.0, 0.0, 1.0)?;
        let e_in =
            disk_only.local_emission_rgb(&Point::new(medium.r_in + 1e-4, 0.0, 0.0), &dir);
        let e_out = disk_only
            .local_emission_rgb(&Point::new(medium.r_out - 1e-4, 0.0, 0.0), &dir);
        let peak_in = e_in[0].max(e_in[1]).max(e_in[2]);
        let peak_out = e_out[0].max(e_out[1]).max(e_out[2]);
        assert!(peak_in < 1e-4, "emission cliff at r_in: {peak_in}");
        assert!(peak_out < 1e-4, "emission cliff at r_out: {peak_out}");
        Ok(())
    }

    #[test]
    fn planck_blackbody_is_normalized_monotonic_and_unclamped() {
        let ref_rgb = planck_blackbody_rgb(6_000.0);
        for c in ref_rgb {
            assert!((c - 1.0).abs() < 1.0e-6, "6000K mismatch: {ref_rgb:?}");
        }
        let cool = planck_blackbody_rgb(2_500.0);
        assert!(cool[0] > cool[1] && cool[1] > cool[2] && cool[2] > 0.0);
        let hot = planck_blackbody_rgb(50_000.0);
        let ultra = planck_blackbody_rgb(1_000_000.0);
        assert!(hot[2] > hot[1] && hot[1] > hot[0]);
        assert!(ultra[2] > hot[2] && ultra[0].is_finite() && ultra[2].is_finite());
        assert_eq!(planck_blackbody_rgb(0.0), [0.0, 0.0, 0.0]);
        assert_eq!(planck_blackbody_rgb(f64::NAN), [0.0, 0.0, 0.0]);
    }
}
