// SPDX-License-Identifier: MIT

//! # Deterministic initial-condition generators for galaxy dynamics
//!
//! All generators allocate disjoint counter streams via [`StreamAllocator`]
//! and [`SplitMix64`] so identical seeds reproduce bit-identical states across
//! runs and platforms.

use std::f64::consts::{PI, TAU};

use atome_mc_kernel::error::McError;
use atome_mc_kernel::rng::{Allocate, CounterRng, SplitMix64, StreamAllocator};

use crate::types::{GalaxyState, ParticleKind};

// - configuration section                                                            - //

/// Supported deterministic initial-condition presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GalaxyPreset {
    /// Multi-component disk galaxy with SMBH, bulge, spiral arms, gas, and halo.
    IsolatedSpiral,
    /// Two tilted spiral galaxies on a prograde bound encounter orbit.
    MajorMerger,
    /// Virialized isotropic Plummer sphere (`2K / |W| ~ 1`).
    PlummerSphere,
    /// Emergent grand-design spiral (M51/M74): Hernquist DM halo + bulge +
    /// cold gas+star disk (`Q ~ 1.15`, `20%` SPH gas).
    GrandDesignSpiral,
    /// Antennae major merger (1:1): two inclined spirals on a true prograde
    /// grazing parabolic encounter (`r_sep = 8.4 kpc`, `r_peri = 2.8 kpc`).
    AntennaeMerger,
    /// Edge-on Sombrero (M104): dominant bulge (`B/T = 0.55`) + gas-rich
    /// outer ring at `86°` inclination.
    SombreroEdgeOn,
    /// Cartwheel collisional ring: bull's-eye perpendicular compact intruder
    /// (`M_int = 0.35 M_disk`) punching through disk center.
    CartwheelRing,
    /// Barred spiral (`NGC 1300`): stellar bar + inner ring + 2 arms + dust.
    BarredSpiral,
    /// Gas-poor triaxial elliptical (`M87`, `E0..E7`) with Jeans dispersion.
    Elliptical,
    /// Lenticular (`S0`, `NGC 5866`): oblate bulge + smooth armless disk.
    Lenticular,
    /// Gas-rich clumpy dwarf irregular (`LMC`, `NGC 4449`).
    IrregularDwarf,
    /// Compact edge-on starburst (`M82`) with dusty clumps and superwind.
    StarburstIrregular,
    /// Polar-ring galaxy (`NGC 4650A`): S0 host + orthogonal blue gas ring.
    PolarRing,
    /// `Centaurus A` (`NGC 5128`): elliptical + warped equatorial dust lane.
    CentaurusA,
    /// Unobscured face-on Type 1 Seyfert spiral host (`NGC 4151`).
    Seyfert1,
    /// Obscured edge-on Type 2 Seyfert host (`NGC 1068` / `Circinus`).
    Seyfert2,
    /// Super-Eddington Quasar host (`3C 273` / `Cygnus A`).
    Quasar,
    /// Galaxy cluster BCG + 4 member subhalos for strong lensing arcs.
    LensedCluster,
}

/// Optional morphology tuning overrides for Track C catalog galaxies.
#[derive(Debug, Clone, Copy)]
pub struct MorphologyOpts {
    /// Ellipticity parameter `e = 1 - b/a` in `[0.0, 0.7]` for `Elliptical`.
    pub ellipticity: f64,
    /// Include equatorial dark dust lane in `Lenticular` / `CentaurusA`.
    pub dust_lane: bool,
    /// Toggle radio-loud relativistic jets on `Quasar` hosts.
    pub radio_loud: bool,
}

impl Default for MorphologyOpts {
    fn default() -> Self {
        Self {
            ellipticity: 0.35,
            dust_lane: true,
            radio_loud: true,
        }
    }
}

/// Tensor-virial triaxial Jeans 1D velocity dispersions `[sigma_x, sigma_y, sigma_z]`
/// for a Hernquist spheroid with axis ratios `(1, axis_q, axis_s)`.
///
/// Satisfies `sigma_x^2 + sigma_y^2 + sigma_z^2 == 3 * sigma_iso^2` for finite
/// positive inputs and keeps every component strictly bounded and finite.
#[must_use]
pub fn triaxial_jeans_sigma(
    r: f64,
    a_scale: f64,
    m_tot: f64,
    g_const: f64,
    axis_q: f64,
    axis_s: f64,
) -> [f64; 3] {
    let a = a_scale.max(1.0e-4);
    let r_pos = r.max(0.0);
    let m = m_tot.max(0.0);
    let g = g_const.max(0.0);
    let q = axis_q.clamp(0.25, 1.0);
    let s = axis_s.clamp(0.25, 1.0);
    let sig_iso2 = (g * m) / (12.0 * a + 4.5 * r_pos);
    let norm = 3.0 / (1.0 + q * q + s * s);
    let sx = (sig_iso2 * norm).max(0.0).sqrt();
    let sy = (sig_iso2 * norm * q * q).max(0.0).sqrt();
    let sz = (sig_iso2 * norm * s * s).max(0.0).sqrt();
    [sx, sy, sz]
}

/// Configuration passed to [`generate_galaxy`].
#[derive(Debug, Clone, Copy)]
pub struct GalaxyIcConfig {
    /// Physical galaxy preset to construct.
    pub preset: GalaxyPreset,
    /// Total particle count (must be strictly positive).
    pub n_particles: usize,
    /// Master deterministic PRNG seed.
    pub seed: u64,
}

// - internal helpers section                                                         - //

/// Allocates an empty `GalaxyState` with capacity for `n` particles.
fn empty_state(n: usize) -> GalaxyState {
    GalaxyState {
        x: Vec::with_capacity(n),
        y: Vec::with_capacity(n),
        z: Vec::with_capacity(n),
        vx: Vec::with_capacity(n),
        vy: Vec::with_capacity(n),
        vz: Vec::with_capacity(n),
        ax: Vec::with_capacity(n),
        ay: Vec::with_capacity(n),
        az: Vec::with_capacity(n),
        pot: Vec::with_capacity(n),
        mass: Vec::with_capacity(n),
        kind: Vec::with_capacity(n),
        temp_k: Vec::with_capacity(n),
        lum: Vec::with_capacity(n),
        time: 0.0,
    }
}

/// Packed attributes for appending one particle into a `GalaxyState`.
#[derive(Clone, Copy)]
struct ParticleInit {
    pos: [f64; 3],
    vel: [f64; 3],
    mass: f64,
    kind: ParticleKind,
    temp_k: f64,
    lum: f64,
}

/// Appends one particle with zeroed initial acceleration and potential.
fn push_particle(state: &mut GalaxyState, p: ParticleInit) {
    state.x.push(p.pos[0]);
    state.y.push(p.pos[1]);
    state.z.push(p.pos[2]);
    state.vx.push(p.vel[0]);
    state.vy.push(p.vel[1]);
    state.vz.push(p.vel[2]);
    state.ax.push(0.0);
    state.ay.push(0.0);
    state.az.push(0.0);
    state.pot.push(0.0);
    state.mass.push(p.mass);
    state.kind.push(p.kind);
    state.temp_k.push(p.temp_k);
    state.lum.push(p.lum);
}

/// Shifts positions and velocities so the center of mass and momentum vanish.
fn recenter_com(state: &mut GalaxyState) {
    let mut total_m = 0.0_f64;
    let mut com = [0.0_f64; 3];
    let mut mom = [0.0_f64; 3];
    for i in 0..state.len() {
        let (Some(&m), Some(&x), Some(&y), Some(&z), Some(&vx), Some(&vy), Some(&vz)) = (
            state.mass.get(i),
            state.x.get(i),
            state.y.get(i),
            state.z.get(i),
            state.vx.get(i),
            state.vy.get(i),
            state.vz.get(i),
        ) else {
            break;
        };
        total_m += m;
        com[0] += m * x;
        com[1] += m * y;
        com[2] += m * z;
        mom[0] += m * vx;
        mom[1] += m * vy;
        mom[2] += m * vz;
    }
    if total_m <= 0.0 {
        return;
    }
    let inv_m = 1.0 / total_m;
    let cx = com[0] * inv_m;
    let cy = com[1] * inv_m;
    let cz = com[2] * inv_m;
    let cvx = mom[0] * inv_m;
    let cvy = mom[1] * inv_m;
    let cvz = mom[2] * inv_m;
    for v in &mut state.x {
        *v -= cx;
    }
    for v in &mut state.y {
        *v -= cy;
    }
    for v in &mut state.z {
        *v -= cz;
    }
    for v in &mut state.vx {
        *v -= cvx;
    }
    for v in &mut state.vy {
        *v -= cvy;
    }
    for v in &mut state.vz {
        *v -= cvz;
    }
}

/// Samples a standard normal variate via the Box-Muller transform.
fn sample_normal(rng: &mut SplitMix64) -> Result<f64, McError> {
    let u1 = rng.next_f64()?.max(1.0e-12);
    let u2 = rng.next_f64()?;
    let rad = (-2.0 * u1.ln()).max(0.0).sqrt();
    Ok(rad * (TAU * u2).cos())
}

/// Rotates a 3D vector around the `x` axis then the `z` axis.
fn rotate_xz(v: [f64; 3], rx: f64, rz: f64) -> [f64; 3] {
    let (sx, cx) = rx.sin_cos();
    let (sz, cz) = rz.sin_cos();
    let y1 = cx * v[1] - sx * v[2];
    let z1 = sx * v[1] + cx * v[2];
    let x2 = cz * v[0] - sz * y1;
    let y2 = sz * v[0] + cz * y1;
    [x2, y2, z1]
}

/// Converts a `usize` count into `f64` without `as` casts.
fn usize_to_f64(n: usize) -> Result<f64, McError> {
    let u = u32::try_from(n)
        .map_err(|_| McError::Rng("particle count exceeds u32::MAX".into()))?;
    Ok(f64::from(u))
}

/// Samples an isotropic unit vector using two uniform draws.
fn sample_unit_sphere(u_cos: f64, u_phi: f64) -> [f64; 3] {
    let cz = 1.0 - 2.0 * u_cos;
    let sz = (1.0 - cz * cz).max(0.0).sqrt();
    let phi = TAU * u_phi;
    [sz * phi.cos(), sz * phi.sin(), cz]
}

// - spiral model helpers section                                                     - //

/// Structural masses and scale lengths for a multi-component spiral galaxy.
struct SpiralModel {
    m_smbh: f64,
    m_bulge: f64,
    a_bulge: f64,
    m_disk: f64,
    r_disk: f64,
    m_gas: f64,
    m_halo: f64,
    r_halo_core: f64,
    r_halo_max: f64,
    softening: f64,
}

impl SpiralModel {
    /// Returns the default Milky-Way-like normalized spiral model.
    fn standard() -> Self {
        Self {
            m_smbh: 0.03,
            m_bulge: 0.17,
            a_bulge: 0.55,
            m_disk: 0.30,
            r_disk: 2.2,
            m_gas: 0.05,
            m_halo: 1.45,
            r_halo_core: 1.4,
            r_halo_max: 11.5,
            softening: 0.08,
        }
    }

    /// Returns the bulge-dominated Sombrero (M104) model (`B/T = 0.55`).
    fn sombrero() -> Self {
        Self {
            m_smbh: 0.04,
            m_bulge: 0.95,
            a_bulge: 1.05,
            m_disk: 0.55,
            r_disk: 3.4,
            m_gas: 0.22,
            m_halo: 1.80,
            r_halo_core: 2.0,
            r_halo_max: 12.5,
            softening: 0.10,
        }
    }

    /// Returns the grand-design M74/M51 spiral model with extended disk.
    fn grand_design() -> Self {
        Self {
            m_smbh: 0.03,
            m_bulge: 0.22,
            a_bulge: 0.75,
            m_disk: 0.34,
            r_disk: 2.75,
            m_gas: 0.09,
            m_halo: 1.50,
            r_halo_core: 1.6,
            r_halo_max: 14.5,
            softening: 0.08,
        }
    }

    /// Enclosed mass inside spherical radius `r` (pseudo-isothermal halo).
    fn enclosed_mass(&self, r: f64) -> f64 {
        let rb = r + self.a_bulge;
        let bulge = self.m_bulge * (r * r) / (rb * rb);
        let x_d = r / self.r_disk;
        let disk = (self.m_disk + self.m_gas) * (1.0 - (1.0 + x_d) * (-x_d).exp());
        let rc = self.r_halo_core;
        let halo_norm = self.r_halo_max - rc * (self.r_halo_max / rc).atan();
        let r_h = r.min(self.r_halo_max);
        let halo = self.m_halo * (r_h - rc * (r_h / rc).atan()) / halo_norm;
        self.m_smbh + bulge + disk + halo
    }

    /// Circular velocity balancing the analytic enclosed mass at radius `r`.
    fn v_circ(&self, r: f64) -> f64 {
        let r_eff = r.hypot(self.softening);
        (self.enclosed_mass(r) / r_eff).sqrt()
    }
}

/// Samples radius from the pseudo-isothermal halo profile `rho ~ 1/(r^2+rc^2)`.
fn sample_halo_radius(u: f64, rc: f64, r_max: f64) -> f64 {
    let target = u.clamp(1.0e-6, 0.999_999) * (r_max - rc * (r_max / rc).atan());
    let mut lo = 0.0_f64;
    let mut hi = r_max;
    for _ in 0..28 {
        let mid = f64::midpoint(lo, hi);
        let f_mid = mid - rc * (mid / rc).atan();
        if f_mid < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    f64::midpoint(lo, hi)
}

/// Samples radius from a 2D exponential disk CDF `1 - (1 + x) exp(-x)`.
fn sample_exp_disk_radius(u: f64, scale_r: f64) -> f64 {
    let target = (u * 0.982).clamp(1.0e-6, 0.982);
    let mut lo = 0.0_f64;
    let mut hi = 6.5_f64;
    for _ in 0..28 {
        let mid = f64::midpoint(lo, hi);
        let cdf = 1.0 - (1.0 + mid) * (-mid).exp();
        if cdf < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    f64::midpoint(lo, hi) * scale_r
}

/// Samples radius from a Hernquist bulge profile `M(r) ~ r^2 / (r + a)^2`.
fn sample_hernquist_radius(u: f64, a: f64) -> f64 {
    let sr = (u * 0.80).clamp(1.0e-8, 0.80).sqrt();
    a * sr / (1.0 - sr)
}

/// Frame and scaling parameters for placing one spiral galaxy component.
struct GalaxyFrame<'a> {
    model: &'a SpiralModel,
    alloc: &'a StreamAllocator,
    seed: u64,
    batch: u64,
    v_scale: f64,
    incl_x: f64,
    incl_z: f64,
    offset: [f64; 3],
    vel_off: [f64; 3],
}

impl GalaxyFrame<'_> {
    /// Transforms local position/velocity into the frame and appends one body.
    fn push_local(
        &self,
        state: &mut GalaxyState,
        pos_l: [f64; 3],
        vel_l: [f64; 3],
        mass: f64,
        kind: ParticleKind,
        optics: (f64, f64),
    ) {
        let pr = rotate_xz(pos_l, self.incl_x, self.incl_z);
        let vr = rotate_xz(vel_l, self.incl_x, self.incl_z);
        push_particle(
            state,
            ParticleInit {
                pos: [
                    pr[0] + self.offset[0],
                    pr[1] + self.offset[1],
                    pr[2] + self.offset[2],
                ],
                vel: [
                    vr[0] + self.vel_off[0],
                    vr[1] + self.vel_off[1],
                    vr[2] + self.vel_off[2],
                ],
                mass,
                kind,
                temp_k: optics.0,
                lum: optics.1,
            },
        );
    }
}

/// Appends warm spheroidal bulge stars for one spiral galaxy.
fn append_bulge(
    state: &mut GalaxyState,
    frame: &GalaxyFrame<'_>,
    count: usize,
    mass_i: f64,
    idx: &mut u64,
) -> Result<(), McError> {
    for _ in 0..count {
        let range = frame.alloc.allocate(frame.batch, *idx)?;
        let mut rng = SplitMix64::from_range(frame.seed, &range)?;
        let r = sample_hernquist_radius(rng.next_f64()?, frame.model.a_bulge);
        let dir = sample_unit_sphere(rng.next_f64()?, rng.next_f64()?);
        let sigma = frame.model.v_circ(r) * 0.52 * frame.v_scale;
        let pos_l = [r * dir[0], r * dir[1], 0.85 * r * dir[2]];
        let vel_l = [
            sigma * sample_normal(&mut rng)?,
            sigma * sample_normal(&mut rng)?,
            sigma * sample_normal(&mut rng)?,
        ];
        let temp_k = 3_400.0 + 1_900.0 * rng.next_f64()?;
        let lum = 0.7 + 1.1 * rng.next_f64()?;
        frame.push_local(
            state,
            pos_l,
            vel_l,
            mass_i,
            ParticleKind::Bulge,
            (temp_k, lum),
        );
        *idx += 1;
    }
    Ok(())
}

/// Appends rotation-supported spiral disk stars for one spiral galaxy.
fn append_disk(
    state: &mut GalaxyState,
    frame: &GalaxyFrame<'_>,
    count: usize,
    mass_i: f64,
    grand_design_mode: bool,
    idx: &mut u64,
) -> Result<(), McError> {
    let pitch = if grand_design_mode { 2.55 } else { 2.35 };
    for k in 0..count {
        let range = frame.alloc.allocate(frame.batch, *idx)?;
        let mut rng = SplitMix64::from_range(frame.seed, &range)?;
        let r = sample_exp_disk_radius(rng.next_f64()?, frame.model.r_disk).max(0.22);
        let arm = if k % 2 == 0 { 0.0 } else { PI };
        let spiral_phi = ((r + 0.55) / 0.55).ln() * pitch + arm;
        let u_arm = rng.next_f64()?;
        let (in_arm, phi) = if grand_design_mode && u_arm < 0.28 {
            // Rich branching secondary feather spurs off primary arms.
            let spur_off = 0.22 + 0.45 * rng.next_f64()?;
            let sign = if (k / 2) % 2 == 0 { 1.0 } else { -1.0 };
            (
                true,
                spiral_phi + sign * spur_off + 0.16 * sample_normal(&mut rng)?,
            )
        } else if u_arm < if grand_design_mode { 0.80 } else { 0.65 } {
            let spread = if grand_design_mode { 0.22 } else { 0.34 };
            (true, spiral_phi + spread * sample_normal(&mut rng)?)
        } else {
            let spread = if grand_design_mode { 1.65 } else { 1.35 };
            (false, spiral_phi + spread * sample_normal(&mut rng)?)
        };
        let z = (0.065 + 0.014 * r) * sample_normal(&mut rng)?;
        let (sp, cp) = phi.sin_cos();
        let pos_l = [r * cp, r * sp, z];

        let vc = frame.model.v_circ(r.hypot(z)) * frame.v_scale;
        let sigma_r = 0.085 * vc;
        let sigma_z = 0.045 * vc;
        let v_phi = (vc * vc - 0.5 * sigma_r * sigma_r).max(0.0).sqrt();
        let v_r = sigma_r * sample_normal(&mut rng)?;
        let vel_l = [
            v_r * cp - v_phi * sp,
            v_r * sp + v_phi * cp,
            sigma_z * sample_normal(&mut rng)?,
        ];
        let u_spec = rng.next_f64()?;
        let (mut temp_k, lum) =
            sample_stellar_spectrum(u_spec, in_arm, r / frame.model.r_disk);
        if grand_design_mode {
            if r < 4.0 {
                let w_in = ((4.0 - r) / 4.0).clamp(0.0, 1.0);
                let warm_t = 4_200.0 + 2_600.0 * u_spec;
                temp_k = temp_k * (1.0 - w_in * 0.85) + warm_t * (w_in * 0.85);
            } else if in_arm && u_spec < 0.55 {
                temp_k = (10_000.0 + 18_000.0 * (u_spec / 0.55)).max(temp_k);
            }
        }
        frame.push_local(
            state,
            pos_l,
            vel_l,
            mass_i,
            ParticleKind::DiskStar,
            (temp_k, lum),
        );
        *idx += 1;
    }
    Ok(())
}

/// Appends star-forming gas nebula knots along the inner concave edge of
/// spiral arms (with secondary spurs), or an outer dust ring when `ring_mode`.
fn append_gas(
    state: &mut GalaxyState,
    frame: &GalaxyFrame<'_>,
    count: usize,
    mass_i: f64,
    ring_mode: bool,
    grand_design_mode: bool,
    idx: &mut u64,
) -> Result<(), McError> {
    let pitch = if grand_design_mode { 2.55 } else { 2.35 };
    for k in 0..count {
        let range = frame.alloc.allocate(frame.batch, *idx)?;
        let mut rng = SplitMix64::from_range(frame.seed, &range)?;
        let (r, phi, z) = if ring_mode {
            let u_zone = rng.next_f64()?;
            let r_ring = if u_zone < 0.82 {
                // Razor-thin peaked outer M104 dust belt (r ~ 7.4..10.1 kpc).
                let u1 = rng.next_f64()?;
                let u2 = rng.next_f64()?;
                7.4 + 2.7 * f64::midpoint(u1, u2)
            } else {
                // Delicate backlit translucent inner dust disk (r ~ 4.6..7.4 kpc).
                4.6 + 2.8 * rng.next_f64()?
            };
            let phi_ring = TAU * rng.next_f64()?;
            let z_ring = 0.022 * sample_normal(&mut rng)?;
            (r_ring, phi_ring, z_ring)
        } else {
            let r_s = sample_exp_disk_radius(rng.next_f64()?, frame.model.r_disk * 1.04)
                .max(0.45);
            let arm = if k % 2 == 0 { 0.0 } else { PI };
            let spiral_phi = ((r_s + 0.55) / 0.55).ln() * pitch + arm;
            // Tight inner concave dust-lane offset + branching feather spurs.
            let u_spur = rng.next_f64()?;
            let spur = if grand_design_mode && u_spur < 0.42 {
                let sign = if (k / 2) % 2 == 0 { 1.0 } else { -1.0 };
                sign * (0.14 + 0.52 * rng.next_f64()?)
            } else if k % 5 == 0 {
                0.36 * (0.5 - rng.next_f64()?)
            } else {
                0.0
            };
            let spread = if grand_design_mode { 0.085 } else { 0.14 };
            let phi_s = spiral_phi - 0.14 + spur + spread * sample_normal(&mut rng)?;
            let z_s = (0.016 + 0.003 * r_s) * sample_normal(&mut rng)?;
            (r_s, phi_s, z_s)
        };
        let (sp, cp) = phi.sin_cos();
        let pos_l = [r * cp, r * sp, z];
        let vc = frame.model.v_circ(r.hypot(z)) * frame.v_scale;
        let v_r = 0.03 * vc * sample_normal(&mut rng)?;
        let vz_sig = if ring_mode { 0.008 } else { 0.015 };
        let vel_l = [
            v_r * cp - vc * sp,
            v_r * sp + vc * cp,
            vz_sig * vc * sample_normal(&mut rng)?,
        ];
        let temp_k = 11_000.0 + 17_000.0 * rng.next_f64()?;
        let lum = 1.4 + 2.2 * rng.next_f64()?;
        frame.push_local(
            state,
            pos_l,
            vel_l,
            mass_i,
            ParticleKind::GasNebula,
            (temp_k, lum),
        );
        *idx += 1;
    }
    Ok(())
}

/// Appends collisionless dark-matter halo particles for one spiral galaxy.
fn append_halo(
    state: &mut GalaxyState,
    frame: &GalaxyFrame<'_>,
    count: usize,
    mass_i: f64,
    idx: &mut u64,
) -> Result<(), McError> {
    for _ in 0..count {
        let range = frame.alloc.allocate(frame.batch, *idx)?;
        let mut rng = SplitMix64::from_range(frame.seed, &range)?;
        let r = sample_halo_radius(
            rng.next_f64()?,
            frame.model.r_halo_core,
            frame.model.r_halo_max,
        );
        let dir = sample_unit_sphere(rng.next_f64()?, rng.next_f64()?);
        let sigma = frame.model.v_circ(r) * 0.62 * frame.v_scale;
        let pos_l = [r * dir[0], r * dir[1], r * dir[2]];
        let vel_l = [
            sigma * sample_normal(&mut rng)?,
            sigma * sample_normal(&mut rng)?,
            sigma * sample_normal(&mut rng)?,
        ];
        frame.push_local(
            state,
            pos_l,
            vel_l,
            mass_i,
            ParticleKind::DarkMatter,
            (0.0, 0.0),
        );
        *idx += 1;
    }
    Ok(())
}

/// Placement and scaling parameters for constructing one spiral galaxy.
#[derive(Clone, Copy)]
struct SpiralPlacement {
    n_total: usize,
    seed: u64,
    batch: u64,
    mass_scale: f64,
    incl_x: f64,
    incl_z: f64,
    offset: [f64; 3],
    vel_off: [f64; 3],
}

/// Appends one complete spiral galaxy configured by `spec`.
fn append_spiral_galaxy(
    state: &mut GalaxyState,
    spec: SpiralPlacement,
) -> Result<(), McError> {
    append_spiral_with_model(
        state,
        spec,
        &SpiralModel::standard(),
        split_spiral_counts(spec.n_total),
        false,
        false,
    )
}

/// Appends one complete spiral galaxy using an explicit structural model.
fn append_spiral_with_model(
    state: &mut GalaxyState,
    spec: SpiralPlacement,
    model: &SpiralModel,
    counts: (usize, usize, usize, usize, usize),
    gas_ring_mode: bool,
    grand_design_mode: bool,
) -> Result<(), McError> {
    if spec.n_total == 0 {
        return Ok(());
    }
    let n_u64 = u64::try_from(spec.n_total)
        .map_err(|_| McError::Rng("particle count exceeds u64".into()))?;
    let alloc = StreamAllocator::new(16, n_u64)?;
    let (n_smbh, n_bulge, n_disk, n_gas, n_halo) = counts;
    let unit_mass = |count: usize, total: f64| -> Result<f64, McError> {
        if count > 0 {
            Ok(spec.mass_scale * total / usize_to_f64(count)?)
        } else {
            Ok(0.0)
        }
    };
    let m_bulge_i = unit_mass(n_bulge, model.m_bulge)?;
    let m_disk_i = unit_mass(n_disk, model.m_disk)?;
    let m_gas_i = unit_mass(n_gas, model.m_gas)?;
    let m_halo_i = unit_mass(n_halo, model.m_halo)?;
    let frame = GalaxyFrame {
        model,
        alloc: &alloc,
        seed: spec.seed,
        batch: spec.batch,
        v_scale: spec.mass_scale.sqrt(),
        incl_x: spec.incl_x,
        incl_z: spec.incl_z,
        offset: spec.offset,
        vel_off: spec.vel_off,
    };
    let mut idx = 0_u64;
    if n_smbh > 0 {
        push_particle(
            state,
            ParticleInit {
                pos: spec.offset,
                vel: spec.vel_off,
                mass: spec.mass_scale * model.m_smbh,
                kind: ParticleKind::Smbh,
                temp_k: 50_000.0,
                lum: 12.0,
            },
        );
        idx += 1;
    }
    append_bulge(state, &frame, n_bulge, m_bulge_i, &mut idx)?;
    append_disk(state, &frame, n_disk, m_disk_i, grand_design_mode, &mut idx)?;
    append_gas(
        state,
        &frame,
        n_gas,
        m_gas_i,
        gas_ring_mode,
        grand_design_mode,
        &mut idx,
    )?;
    append_halo(state, &frame, n_halo, m_halo_i, &mut idx)?;
    Ok(())
}

/// Splits `n_total` across `(smbh, bulge, disk, gas, halo)`.
fn split_spiral_counts(n_total: usize) -> (usize, usize, usize, usize, usize) {
    if n_total < 16 {
        let n_smbh = usize::from(n_total >= 4);
        let rem = n_total - n_smbh;
        let n_halo = rem / 4;
        let n_disk = rem - n_halo;
        return (n_smbh, 0, n_disk, 0, n_halo);
    }
    let n_smbh = 1;
    let rem = n_total - n_smbh;
    let n_bulge = rem * 14 / 100;
    let n_gas = rem * 14 / 100;
    let n_halo = rem * 30 / 100;
    let n_disk = rem - n_bulge - n_gas - n_halo;
    (n_smbh, n_bulge, n_disk, n_gas, n_halo)
}

/// Maps a uniform draw to realistic O/B/A/F/G/K/M temperature and luminosity.
fn sample_stellar_spectrum(u: f64, in_arm: bool, r_norm: f64) -> (f64, f64) {
    if in_arm && u < 0.28 {
        (
            15_000.0 + 13_000.0 * (u / 0.28),
            2.0 + 2.4 * r_norm.min(1.5),
        )
    } else if u < 0.55 {
        (6_200.0 + 3_200.0 * u, 1.0 + 0.9 * (1.0 - u))
    } else if u < 0.80 {
        (4_800.0 + 1_400.0 * u, 0.7 + 0.5 * (1.0 - u))
    } else {
        (3_100.0 + 1_100.0 * u, 0.4 + 0.4 * (1.0 - u))
    }
}

// - preset generators section                                                        - //

/// Generates a virialized isotropic Plummer sphere (`a = 1`, `M = 1`).
fn generate_plummer(n: usize, seed: u64) -> Result<GalaxyState, McError> {
    let n_u64 = u64::try_from(n)
        .map_err(|_| McError::Rng("particle count exceeds u64".into()))?;
    let m_i = 1.0 / usize_to_f64(n)?;
    let alloc = StreamAllocator::new(32, n_u64)?;
    let mut state = empty_state(n);
    let a = 1.0_f64;

    for i in 0..n_u64 {
        let range = alloc.allocate(0, i)?;
        let mut rng = SplitMix64::from_range(seed, &range)?;
        let u_r = rng.next_f64()?.clamp(1.0e-8, 0.992);
        let inv_u23 = ((-2.0 / 3.0) * u_r.ln()).exp();
        let r = a / (inv_u23 - 1.0).max(1.0e-12).sqrt();
        let dir = sample_unit_sphere(rng.next_f64()?, rng.next_f64()?);
        let v_esc = (2.0 / r.hypot(a)).sqrt();

        // Aarseth (1974) rejection sampling for q = v / v_esc.
        let mut q = 0.4_f64;
        for _ in 0..12 {
            let cand = rng.next_f64()?;
            let test = rng.next_f64()?;
            let q2 = cand * cand;
            let omq2 = (1.0 - q2).max(0.0);
            let pdf = q2 * omq2 * omq2 * omq2 * omq2.sqrt();
            if 0.1 * test <= pdf {
                q = cand;
                break;
            }
        }
        let vmag = q * v_esc;
        let vdir = sample_unit_sphere(rng.next_f64()?, rng.next_f64()?);
        let temp_k = 3_900.0 + 3_400.0 * rng.next_f64()?;
        let lum = 0.6 + 1.2 * rng.next_f64()?;
        push_particle(
            &mut state,
            ParticleInit {
                pos: [r * dir[0], r * dir[1], r * dir[2]],
                vel: [vmag * vdir[0], vmag * vdir[1], vmag * vdir[2]],
                mass: m_i,
                kind: ParticleKind::Bulge,
                temp_k,
                lum,
            },
        );
    }
    recenter_com(&mut state);
    Ok(state)
}

// - public api section                                                               - //

/// Asymmetric Cartwheel spoke definition:
/// `(base_phi, pitch, spread, r_min, r_max, kink_phase, fork_prob)`.
const CARTWHEEL_SPOKES: [(f64, f64, f64, f64, f64, f64, f64); 6] = [
    (0.15, 0.21, 0.10, 1.9, 6.9, 0.4, 0.35),
    (1.12, 0.32, 0.14, 2.0, 6.8, 1.8, 0.25),
    (2.28, 0.17, 0.11, 2.1, 6.6, 3.1, 0.40),
    (3.18, 0.29, 0.16, 1.9, 6.7, 4.5, 0.30),
    (4.42, 0.15, 0.09, 2.2, 6.5, 5.2, 0.22),
    (5.48, 0.34, 0.15, 2.0, 6.9, 0.9, 0.38),
];

/// Evaluates the elliptical Cartwheel outer ring radius at azimuth `phi`.
#[inline]
fn cartwheel_ring_radius(phi: f64) -> f64 {
    6.8 * (1.0 + 0.08 * (phi - 0.55).cos() + 0.035 * (2.0 * phi + 1.1).cos())
}

/// Converts a uniform draw `u in [0, 1)` into an index in `[0, max_idx]`.
#[inline]
fn uniform_index(u: f64, len: usize) -> usize {
    let mut idx = 0_usize;
    while idx + 1 < len {
        let next = u32::try_from(idx + 1).unwrap_or(0);
        let total = u32::try_from(len).unwrap_or(1);
        if u * f64::from(total) >= f64::from(next) {
            idx += 1;
        } else {
            break;
        }
    }
    idx
}

/// Samples a point along one of the 6 organic, variable-width, forking spokes.
fn sample_cartwheel_spoke(rng: &mut SplitMix64) -> Result<(f64, f64), McError> {
    let si = uniform_index(rng.next_f64()?, CARTWHEEL_SPOKES.len());
    let sp = CARTWHEEL_SPOKES
        .get(si)
        .copied()
        .unwrap_or(CARTWHEEL_SPOKES[0]);
    let (base_phi, pitch, spread, r_min, r_max, kink_phase, fork_prob) = sp;
    let rr = r_min + (r_max - r_min) * rng.next_f64()?;
    let kink = 0.14 * (1.25 * rr + kink_phase).sin();
    let fork = if rr > 4.0 && rng.next_f64()? < fork_prob {
        let sign = if rng.next_f64()? < 0.5 { 1.0 } else { -1.0 };
        sign * 0.11 * (rr - 4.0)
    } else {
        0.0
    };
    let w_scale = 0.75 + 0.55 * ((rr - r_min) / (r_max - r_min).max(0.1));
    let pp = base_phi + pitch * rr + kink + fork + spread * w_scale * sample_normal(rng)?;
    Ok((rr, pp))
}

/// Appends the structured tilted miniature spiral companion galaxy for Cartwheel.
#[allow(
    clippy::too_many_lines,
    reason = "builds compact bulge, 2-arm mini-spiral disk, and dust lane"
)]
fn append_cartwheel_companion(
    s: &mut GalaxyState,
    n_intruder: usize,
    seed: u64,
    m_target_disk: f64,
) -> Result<(), McError> {
    if n_intruder == 0 {
        return Ok(());
    }
    let n_u64 = u64::try_from(n_intruder)
        .map_err(|_| McError::Rng("intruder count exceeds u64".into()))?;
    let alloc = StreamAllocator::new(16, n_u64)?;
    let n_core = (n_intruder * 28 / 100).max(1);
    let n_gas = n_intruder * 15 / 100;
    let n_disk = n_intruder.saturating_sub(n_core + n_gas);
    let m_tot = 0.35 * m_target_disk;
    let m_core = m_tot * 0.42 / usize_to_f64(n_core)?;
    let m_disk = if n_disk > 0 {
        m_tot * 0.46 / usize_to_f64(n_disk)?
    } else {
        0.0
    };
    let m_gas = if n_gas > 0 {
        m_tot * 0.12 / usize_to_f64(n_gas)?
    } else {
        0.0
    };
    let offset = [8.2, -4.3, -1.0];
    let vel_off = [0.0, 0.0, 0.70];
    let incl_x = 0.72_f64;
    let incl_z = -0.48_f64;
    let mut idx = 0_u64;
    let v_vir = (m_tot / 0.72).max(0.02).sqrt();

    for _ in 0..n_core {
        let range = alloc.allocate(0, idx)?;
        let mut rng = SplitMix64::from_range(seed ^ 0xCA47_0101, &range)?;
        let r = sample_hernquist_radius(rng.next_f64()?, 0.22).min(0.95);
        let dir = sample_unit_sphere(rng.next_f64()?, rng.next_f64()?);
        let sig = 0.42 * v_vir;
        let pl = rotate_xz([r * dir[0], r * dir[1], 0.78 * r * dir[2]], incl_x, incl_z);
        let vl = rotate_xz(
            [
                sig * sample_normal(&mut rng)?,
                sig * sample_normal(&mut rng)?,
                sig * sample_normal(&mut rng)?,
            ],
            incl_x,
            incl_z,
        );
        push_particle(
            s,
            ParticleInit {
                pos: [pl[0] + offset[0], pl[1] + offset[1], pl[2] + offset[2]],
                vel: [vl[0] + vel_off[0], vl[1] + vel_off[1], vl[2] + vel_off[2]],
                mass: m_core,
                kind: ParticleKind::Bulge,
                temp_k: 4_600.0 + 1_000.0 * rng.next_f64()?,
                lum: 1.1 + 0.9 * rng.next_f64()?,
            },
        );
        idx += 1;
    }
    for k in 0..n_disk {
        let range = alloc.allocate(0, idx)?;
        let mut rng = SplitMix64::from_range(seed ^ 0xCA47_0101, &range)?;
        let u_r = rng.next_f64()?;
        let r = sample_exp_disk_radius(u_r * 0.85, 0.58).clamp(0.06, 1.75);
        let arm = if k % 2 == 0 { 0.0 } else { PI };
        let in_arm = rng.next_f64()? < 0.58;
        let sp_phi = ((r + 0.30) / 0.30).ln() * 1.95 + arm;
        let phi = if in_arm {
            sp_phi + 0.42 * sample_normal(&mut rng)?
        } else {
            TAU * rng.next_f64()?
        };
        let z = (0.045 + 0.025 * r) * sample_normal(&mut rng)?;
        let (sp, cp) = phi.sin_cos();
        let vc = {
            let xd = r / 0.58;
            let m_enc =
                m_tot * (0.42 * r / (r + 0.22) + 0.58 * (1.0 - (1.0 + xd) * (-xd).exp()));
            (m_enc / (r + 0.15)).max(0.01).sqrt()
        };
        let pl = rotate_xz([r * cp, r * sp, z], incl_x, incl_z);
        let vl = rotate_xz(
            [-vc * sp, vc * cp, 0.05 * vc * sample_normal(&mut rng)?],
            incl_x,
            incl_z,
        );
        let u_s = rng.next_f64()?;
        let temp_k = if in_arm && r > 0.45 && u_s < 0.42 {
            7_500.0 + 7_500.0 * (u_s / 0.42)
        } else {
            4_300.0 + 2_200.0 * u_s
        };
        push_particle(
            s,
            ParticleInit {
                pos: [pl[0] + offset[0], pl[1] + offset[1], pl[2] + offset[2]],
                vel: [vl[0] + vel_off[0], vl[1] + vel_off[1], vl[2] + vel_off[2]],
                mass: m_disk,
                kind: ParticleKind::DiskStar,
                temp_k,
                lum: 0.75 + 1.05 * rng.next_f64()?,
            },
        );
        idx += 1;
    }
    for k in 0..n_gas {
        let range = alloc.allocate(0, idx)?;
        let mut rng = SplitMix64::from_range(seed ^ 0xCA47_0101, &range)?;
        let r = 0.18 + 1.15 * rng.next_f64()?;
        let arm = if k % 2 == 0 { 0.0 } else { PI };
        let phi = ((r + 0.30) / 0.30).ln() * 1.95 + arm - 0.10
            + 0.22 * sample_normal(&mut rng)?;
        let z = 0.025 * sample_normal(&mut rng)?;
        let (sp, cp) = phi.sin_cos();
        let vc = {
            let xd = r / 0.58;
            let m_enc =
                m_tot * (0.42 * r / (r + 0.22) + 0.58 * (1.0 - (1.0 + xd) * (-xd).exp()));
            (m_enc / (r + 0.15)).max(0.01).sqrt()
        };
        let pl = rotate_xz([r * cp, r * sp, z], incl_x, incl_z);
        let vl = rotate_xz([-vc * sp, vc * cp, 0.0], incl_x, incl_z);
        push_particle(
            s,
            ParticleInit {
                pos: [pl[0] + offset[0], pl[1] + offset[1], pl[2] + offset[2]],
                vel: [vl[0] + vel_off[0], vl[1] + vel_off[1], vl[2] + vel_off[2]],
                mass: m_gas,
                kind: ParticleKind::GasNebula,
                temp_k: 12_000.0 + 12_000.0 * rng.next_f64()?,
                lum: 1.5 + 1.4 * rng.next_f64()?,
            },
        );
        idx += 1;
    }
    Ok(())
}

/// Generates a deterministic galaxy initial condition for the requested preset
/// using default [`MorphologyOpts`].
///
/// # Errors
///
/// Returns [`McError::Rng`] when `n_particles == 0`, exceeds `u32::MAX`, or
/// counter-space allocation fails.
pub fn generate_galaxy(cfg: &GalaxyIcConfig) -> Result<GalaxyState, McError> {
    generate_galaxy_opts(cfg, &MorphologyOpts::default())
}

/// Appends a barred spiral (`NGC 1300`-like): exponential bar + inner ring +
/// 2 logarithmic spiral arms springing from bar ends + straight dust lanes.
#[allow(
    clippy::too_many_lines,
    reason = "constructs SMBH, bulge, bar, inner ring, arms, dust, and halo"
)]
fn generate_barred_spiral(n: usize, seed: u64) -> Result<GalaxyState, McError> {
    let mut s = empty_state(n);
    let model = SpiralModel::grand_design();
    let n_u64 = u64::try_from(n)
        .map_err(|_| McError::Rng("particle count exceeds u64".into()))?;
    let alloc = StreamAllocator::new(16, n_u64)?;
    let (n_smbh, n_bulge, n_disk, n_gas, n_halo) = if n < 16 {
        split_spiral_counts(n)
    } else {
        let r = n - 1;
        let nb = r * 12 / 100;
        let ng = r * 18 / 100;
        let nh = r * 24 / 100;
        (1, nb, r - nb - ng - nh, ng, nh)
    };
    let mut idx = 0_u64;
    if n_smbh > 0 {
        push_particle(
            &mut s,
            ParticleInit {
                pos: [0.0; 3],
                vel: [0.0; 3],
                mass: model.m_smbh,
                kind: ParticleKind::Smbh,
                temp_k: 50_000.0,
                lum: 10.0,
            },
        );
        idx += 1;
    }
    let frame = GalaxyFrame {
        model: &model,
        alloc: &alloc,
        seed,
        batch: 2,
        v_scale: 1.0,
        incl_x: 0.0,
        incl_z: 0.0,
        offset: [0.0; 3],
        vel_off: [0.0; 3],
    };
    let mb = if n_bulge > 0 {
        model.m_bulge / usize_to_f64(n_bulge)?
    } else {
        0.0
    };
    let md = if n_disk > 0 {
        model.m_disk / usize_to_f64(n_disk)?
    } else {
        0.0
    };
    let mg = if n_gas > 0 {
        model.m_gas / usize_to_f64(n_gas)?
    } else {
        0.0
    };
    let mh = if n_halo > 0 {
        model.m_halo / usize_to_f64(n_halo)?
    } else {
        0.0
    };
    append_bulge(&mut s, &frame, n_bulge, mb, &mut idx)?;
    let bar_len = 3.9_f64;
    let bar_ang = 0.28_f64;
    let (sba, cba) = bar_ang.sin_cos();
    for k in 0..n_disk {
        let range = alloc.allocate(2, idx)?;
        let mut rng = SplitMix64::from_range(seed, &range)?;
        let u = rng.next_f64()?;
        let (x, y, z, tk, lm) = if u < 0.34 {
            // Elongated warm stellar bar (b/a ~ 0.26).
            let xb = (2.0 * rng.next_f64()? - 1.0) * bar_len;
            let taper = (1.0 - (xb.abs() / (bar_len * 1.15)).powi(2)).max(0.18);
            let yb = 0.42 * taper * sample_normal(&mut rng)?;
            let zb = 0.14 * taper * sample_normal(&mut rng)?;
            let rx = xb * cba - yb * sba;
            let ry = xb * sba + yb * cba;
            (
                rx,
                ry,
                zb,
                3_800.0 + 1_300.0 * rng.next_f64()?,
                1.0 + 1.1 * taper,
            )
        } else if u < 0.46 {
            // Inner resonance starburst ring around bar ends.
            let phi = TAU * rng.next_f64()?;
            let r = bar_len * 0.96 + 0.24 * sample_normal(&mut rng)?;
            let (sp, cp) = phi.sin_cos();
            let z = 0.05 * sample_normal(&mut rng)?;
            let u_s = rng.next_f64()?;
            (
                r * cp,
                r * sp,
                z,
                if u_s < 0.48 {
                    12_500.0 + 11_000.0 * u_s
                } else {
                    5_600.0 + 2_500.0 * u_s
                },
                1.1 + 1.2 * u_s,
            )
        } else {
            // Two open grand-design arms starting smoothly from both bar ends.
            let side = if k % 2 == 0 { 0.0 } else { PI };
            let t = rng.next_f64()?;
            let r = bar_len + 6.4 * t.sqrt();
            let spread = if rng.next_f64()? < 0.78 { 0.19 } else { 0.95 };
            let phi = bar_ang
                + side
                + 1.95 * (r / bar_len).ln()
                + spread * sample_normal(&mut rng)?;
            let (sp, cp) = phi.sin_cos();
            let z = 0.06 * sample_normal(&mut rng)?;
            let (t_s, l_s) = sample_stellar_spectrum(rng.next_f64()?, spread < 0.3, t);
            (r * cp, r * sp, z, t_s, l_s)
        };
        let r_xy = x.hypot(y).max(0.15);
        let vc = model.v_circ(r_xy.hypot(z));
        let (cp, sp) = (x / r_xy, y / r_xy);
        let sig = if u < 0.34 { 0.28 * vc } else { 0.08 * vc };
        push_particle(
            &mut s,
            ParticleInit {
                pos: [x, y, z],
                vel: [
                    -vc * sp + sig * sample_normal(&mut rng)?,
                    vc * cp + sig * sample_normal(&mut rng)?,
                    0.06 * vc * sample_normal(&mut rng)?,
                ],
                mass: md,
                kind: ParticleKind::DiskStar,
                temp_k: tk,
                lum: lm,
            },
        );
        idx += 1;
    }
    for k in 0..n_gas {
        let range = alloc.allocate(2, idx)?;
        let mut rng = SplitMix64::from_range(seed, &range)?;
        let u = rng.next_f64()?;
        let (x, y, z) = if u < 0.30 {
            // Classic offset straight dust lanes along leading edges of bar.
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            let xb = sign * (0.55 + 3.25 * rng.next_f64()?);
            let yb = -sign * (0.34 + 0.08 * sample_normal(&mut rng)?);
            let zb = 0.03 * sample_normal(&mut rng)?;
            (xb * cba - yb * sba, xb * sba + yb * cba, zb)
        } else if u < 0.44 {
            // Nuclear starburst ring knots.
            let phi = TAU * rng.next_f64()?;
            let r = 0.85 + 0.12 * sample_normal(&mut rng)?;
            let (sp, cp) = phi.sin_cos();
            (r * cp, r * sp, 0.025 * sample_normal(&mut rng)?)
        } else {
            let side = if k % 2 == 0 { 0.0 } else { PI };
            let t = rng.next_f64()?;
            let r = bar_len + 6.3 * t.sqrt();
            let phi = bar_ang + side + 1.95 * (r / bar_len).ln() - 0.10
                + 0.08 * sample_normal(&mut rng)?;
            let (sp, cp) = phi.sin_cos();
            (r * cp, r * sp, 0.02 * sample_normal(&mut rng)?)
        };
        let r_xy = x.hypot(y).max(0.15);
        let vc = model.v_circ(r_xy);
        let (cp, sp) = (x / r_xy, y / r_xy);
        push_particle(
            &mut s,
            ParticleInit {
                pos: [x, y, z],
                vel: [-vc * sp, vc * cp, 0.01 * vc * sample_normal(&mut rng)?],
                mass: mg,
                kind: ParticleKind::GasNebula,
                temp_k: 13_000.0 + 14_000.0 * rng.next_f64()?,
                lum: 1.8 + 2.0 * rng.next_f64()?,
            },
        );
        idx += 1;
    }
    append_halo(&mut s, &frame, n_halo, mh, &mut idx)?;
    recenter_com(&mut s);
    Ok(s)
}

/// Appends a gas-poor triaxial elliptical spheroid (`E0..E7`, `M87`-like)
/// initialized with tensor-virial [`triaxial_jeans_sigma`].
fn generate_elliptical(
    n: usize,
    seed: u64,
    ellipticity: f64,
) -> Result<GalaxyState, McError> {
    let mut s = empty_state(n);
    let e = ellipticity.clamp(0.0, 0.68);
    let q_y = (1.0 - 0.45 * e).clamp(0.55, 1.0);
    let s_z = (1.0 - e).clamp(0.32, 1.0);
    let a = 1.65_f64;
    let m_tot = 2.4_f64;
    let m_smbh = 0.06_f64;
    let n_smbh = usize::from(n >= 16);
    let n_halo = n * 24 / 100;
    let n_stars = n.saturating_sub(n_smbh + n_halo).max(1);
    let n_u64 = u64::try_from(n)
        .map_err(|_| McError::Rng("particle count exceeds u64".into()))?;
    let alloc = StreamAllocator::new(16, n_u64)?;
    let m_star = (m_tot * 0.48) / usize_to_f64(n_stars)?;
    let m_halo = if n_halo > 0 {
        (m_tot * 0.52) / usize_to_f64(n_halo)?
    } else {
        0.0
    };
    let mut idx = 0_u64;
    if n_smbh > 0 {
        push_particle(
            &mut s,
            ParticleInit {
                pos: [0.0; 3],
                vel: [0.0; 3],
                mass: m_smbh,
                kind: ParticleKind::Smbh,
                temp_k: 45_000.0,
                lum: 6.0,
            },
        );
        idx += 1;
    }
    for _ in 0..n_stars {
        let range = alloc.allocate(3, idx)?;
        let mut rng = SplitMix64::from_range(seed, &range)?;
        let u_r = rng.next_f64()?.clamp(1.0e-5, 0.999);
        let sr = (u_r * 0.78).sqrt();
        let r = (a * sr / (1.0 - sr)).min(11.5);
        let dir = sample_unit_sphere(rng.next_f64()?, rng.next_f64()?);
        let pos = [r * dir[0], q_y * r * dir[1], s_z * r * dir[2]];
        let sig = triaxial_jeans_sigma(r, a, m_tot, 1.0, q_y, s_z);
        let vx = 1.27 * sig[0] * sample_normal(&mut rng)?;
        let vy = 1.27 * sig[1] * sample_normal(&mut rng)?;
        let vz = 1.27 * sig[2] * sample_normal(&mut rng)?;
        // Mild figure rotation (< 10% sigma) keeps v/sigma < 0.25.
        let r_xy = pos[0].hypot(pos[1]).max(0.2);
        let v_rot = 0.05 * sig[0] * (r_xy / (r_xy + 1.5));
        let u_t = rng.next_f64()?;
        let taper = (1.0 - ((r - 6.0) / 6.0).clamp(0.0, 1.0)).powi(2);
        let (temp_k, lum) = if r > 2.8 && rng.next_f64()? < 0.025 {
            (4_700.0 + 500.0 * u_t, 2.2 + 1.4 * u_t)
        } else {
            (
                3_350.0 + 1_350.0 * u_t,
                (0.95 + 1.15 * u_t) * taper.max(0.08),
            )
        };
        push_particle(
            &mut s,
            ParticleInit {
                pos,
                vel: [
                    vx - v_rot * (pos[1] / r_xy),
                    vy + v_rot * (pos[0] / r_xy),
                    vz,
                ],
                mass: m_star,
                kind: ParticleKind::Bulge,
                temp_k,
                lum,
            },
        );
        idx += 1;
    }
    for _ in 0..n_halo {
        let range = alloc.allocate(3, idx)?;
        let mut rng = SplitMix64::from_range(seed, &range)?;
        let r = sample_halo_radius(rng.next_f64()?, 2.4, 15.0);
        let dir = sample_unit_sphere(rng.next_f64()?, rng.next_f64()?);
        let sig = triaxial_jeans_sigma(r, 2.4, m_tot, 1.0, q_y, s_z);
        push_particle(
            &mut s,
            ParticleInit {
                pos: [r * dir[0], q_y * r * dir[1], s_z * r * dir[2]],
                vel: [
                    sig[0] * sample_normal(&mut rng)?,
                    sig[1] * sample_normal(&mut rng)?,
                    sig[2] * sample_normal(&mut rng)?,
                ],
                mass: m_halo,
                kind: ParticleKind::DarkMatter,
                temp_k: 0.0,
                lum: 0.0,
            },
        );
        idx += 1;
    }
    recenter_com(&mut s);
    Ok(s)
}

/// Appends a lenticular (`S0`, `NGC 5866` Spindle) galaxy: prominent oblate
/// bulge + smooth featureless warm stellar disk + optional thin equatorial dust.
#[allow(
    clippy::too_many_lines,
    reason = "constructs SMBH, bulge, smooth disk, optional dust lane, and halo"
)]
fn generate_lenticular(
    n: usize,
    seed: u64,
    dust_lane: bool,
) -> Result<GalaxyState, McError> {
    let mut s = empty_state(n);
    let model = SpiralModel::sombrero();
    let n_u64 = u64::try_from(n)
        .map_err(|_| McError::Rng("particle count exceeds u64".into()))?;
    let alloc = StreamAllocator::new(16, n_u64)?;
    let n_smbh = usize::from(n >= 16);
    let rem = n - n_smbh;
    let n_bulge = rem * 40 / 100;
    let n_gas = if dust_lane { rem * 7 / 100 } else { 0 };
    let n_halo = rem * 22 / 100;
    let n_disk = rem.saturating_sub(n_bulge + n_gas + n_halo);
    let mb = if n_bulge > 0 {
        model.m_bulge / usize_to_f64(n_bulge)?
    } else {
        0.0
    };
    let md = if n_disk > 0 {
        model.m_disk / usize_to_f64(n_disk)?
    } else {
        0.0
    };
    let mg = if n_gas > 0 {
        (model.m_gas * 0.55) / usize_to_f64(n_gas)?
    } else {
        0.0
    };
    let mh = if n_halo > 0 {
        model.m_halo / usize_to_f64(n_halo)?
    } else {
        0.0
    };
    let frame = GalaxyFrame {
        model: &model,
        alloc: &alloc,
        seed,
        batch: 4,
        v_scale: 1.0,
        incl_x: 0.0,
        incl_z: 0.0,
        offset: [0.0; 3],
        vel_off: [0.0; 3],
    };
    let mut idx = 0_u64;
    if n_smbh > 0 {
        push_particle(
            &mut s,
            ParticleInit {
                pos: [0.0; 3],
                vel: [0.0; 3],
                mass: model.m_smbh,
                kind: ParticleKind::Smbh,
                temp_k: 45_000.0,
                lum: 6.0,
            },
        );
        idx += 1;
    }
    append_bulge(&mut s, &frame, n_bulge, mb, &mut idx)?;
    // Purely axisymmetric smooth stellar disk (zero spiral arms).
    for _ in 0..n_disk {
        let range = alloc.allocate(4, idx)?;
        let mut rng = SplitMix64::from_range(seed, &range)?;
        let r = sample_exp_disk_radius(rng.next_f64()?, model.r_disk * 0.92)
            .clamp(0.25, 10.0);
        let phi = TAU * rng.next_f64()?;
        let z = (0.14 + 0.015 * r) * sample_normal(&mut rng)?;
        let (sp, cp) = phi.sin_cos();
        let vc = model.v_circ(r.hypot(z));
        let sig = 0.14 * vc;
        push_particle(
            &mut s,
            ParticleInit {
                pos: [r * cp, r * sp, z],
                vel: [
                    -vc * sp + sig * sample_normal(&mut rng)?,
                    vc * cp + sig * sample_normal(&mut rng)?,
                    0.08 * vc * sample_normal(&mut rng)?,
                ],
                mass: md,
                kind: ParticleKind::DiskStar,
                temp_k: 3_900.0 + 1_650.0 * rng.next_f64()?,
                lum: 0.8 + 0.9 * rng.next_f64()?,
            },
        );
        idx += 1;
    }
    for _ in 0..n_gas {
        let range = alloc.allocate(4, idx)?;
        let mut rng = SplitMix64::from_range(seed, &range)?;
        let r = 1.6 + 6.4 * rng.next_f64()?;
        let phi = TAU * rng.next_f64()?;
        let z = 0.03 * sample_normal(&mut rng)?;
        let (sp, cp) = phi.sin_cos();
        let vc = model.v_circ(r);
        push_particle(
            &mut s,
            ParticleInit {
                pos: [r * cp, r * sp, z],
                vel: [-vc * sp, vc * cp, 0.0],
                mass: mg,
                kind: ParticleKind::GasNebula,
                temp_k: 4_500.0 + 1_800.0 * rng.next_f64()?,
                lum: 0.35 + 0.35 * rng.next_f64()?,
            },
        );
        idx += 1;
    }
    append_halo(&mut s, &frame, n_halo, mh, &mut idx)?;
    recenter_com(&mut s);
    Ok(s)
}

/// Appends a gas-rich clumpy dwarf irregular (`LMC` / `NGC 4449`).
#[allow(
    clippy::too_many_lines,
    reason = "constructs clump centers, bar, OB stars, gas, and halo"
)]
fn generate_irregular_dwarf(n: usize, seed: u64) -> Result<GalaxyState, McError> {
    let mut s = empty_state(n);
    let n_u64 = u64::try_from(n)
        .map_err(|_| McError::Rng("particle count exceeds u64".into()))?;
    let alloc = StreamAllocator::new(24, n_u64)?;
    let n_halo = n * 24 / 100;
    let n_vis = n.saturating_sub(n_halo).max(1);
    let n_gas = (n_vis * 52 / 100).max(1);
    let n_stars = n_vis.saturating_sub(n_gas);
    let mg = 0.60 / usize_to_f64(n_gas)?;
    let ms = if n_stars > 0 {
        0.55 / usize_to_f64(n_stars)?
    } else {
        0.0
    };
    let mh = if n_halo > 0 {
        1.10 / usize_to_f64(n_halo)?
    } else {
        0.0
    };
    // 14 deterministic stochastic star-forming clump centers (LMC 30 Doradus-like).
    let mut clump_pos = [[0.0_f64; 3]; 14];
    let mut crng = SplitMix64::from_state(seed ^ 0x1A66_0142);
    for (ci, cp) in clump_pos.iter_mut().enumerate() {
        let u = f64::from(u32::try_from(ci).unwrap_or(0)) / 14.0;
        let rr = 0.6 + 5.0 * u.sqrt();
        let ang = TAU * crng.next_f64()?;
        let ox = if ci < 4 { 0.85 } else { -0.55 };
        *cp = [
            ox + rr * ang.cos(),
            0.35 + 0.82 * rr * ang.sin(),
            0.48 * (crng.next_f64()? - 0.5),
        ];
    }
    let mut idx = 0_u64;
    for _ in 0..n_stars {
        let range = alloc.allocate(5, idx)?;
        let mut rng = SplitMix64::from_range(seed, &range)?;
        let u = rng.next_f64()?;
        let (pos, tk, lm) = if u < 0.28 {
            // Off-center tilted stubby LMC bar.
            let xb = (2.0 * rng.next_f64()? - 1.0) * 3.1;
            let yb = 0.65 * sample_normal(&mut rng)?;
            let zb = 0.35 * sample_normal(&mut rng)?;
            (
                [xb + 0.7, yb - 0.25, zb],
                5_400.0 + 3_400.0 * rng.next_f64()?,
                1.0 + 0.9 * rng.next_f64()?,
            )
        } else if u < 0.70 {
            let ci = uniform_index(rng.next_f64()?, clump_pos.len());
            let c = clump_pos.get(ci).copied().unwrap_or([0.0; 3]);
            let spread = 0.42 + 0.55 * rng.next_f64()?;
            (
                [
                    c[0] + spread * sample_normal(&mut rng)?,
                    c[1] + spread * sample_normal(&mut rng)?,
                    c[2] + 0.45 * spread * sample_normal(&mut rng)?,
                ],
                12_000.0 + 16_000.0 * rng.next_f64()?,
                1.6 + 2.2 * rng.next_f64()?,
            )
        } else {
            let r = sample_exp_disk_radius(rng.next_f64()?, 2.4).min(7.5);
            let phi = TAU * rng.next_f64()?;
            (
                [
                    r * phi.cos(),
                    0.78 * r * phi.sin(),
                    0.6 * sample_normal(&mut rng)?,
                ],
                6_200.0 + 6_500.0 * rng.next_f64()?,
                0.7 + 0.9 * rng.next_f64()?,
            )
        };
        let sig = 0.30;
        push_particle(
            &mut s,
            ParticleInit {
                pos,
                vel: [
                    sig * sample_normal(&mut rng)?,
                    sig * sample_normal(&mut rng)?,
                    sig * sample_normal(&mut rng)?,
                ],
                mass: ms,
                kind: ParticleKind::DiskStar,
                temp_k: tk,
                lum: lm,
            },
        );
        idx += 1;
    }
    for _ in 0..n_gas {
        let range = alloc.allocate(5, idx)?;
        let mut rng = SplitMix64::from_range(seed, &range)?;
        let ci = uniform_index(rng.next_f64()?, clump_pos.len());
        let c = clump_pos.get(ci).copied().unwrap_or([0.0; 3]);
        let spread = 0.34 + 0.85 * rng.next_f64()?;
        let pos = [
            c[0] + spread * sample_normal(&mut rng)?,
            c[1] + spread * sample_normal(&mut rng)?,
            c[2] + 0.40 * spread * sample_normal(&mut rng)?,
        ];
        let sig = 0.24;
        push_particle(
            &mut s,
            ParticleInit {
                pos,
                vel: [
                    sig * sample_normal(&mut rng)?,
                    sig * sample_normal(&mut rng)?,
                    sig * sample_normal(&mut rng)?,
                ],
                mass: mg,
                kind: ParticleKind::GasNebula,
                temp_k: 14_000.0 + 16_000.0 * rng.next_f64()?,
                lum: 1.8 + 2.4 * rng.next_f64()?,
            },
        );
        idx += 1;
    }
    for _ in 0..n_halo {
        let range = alloc.allocate(5, idx)?;
        let mut rng = SplitMix64::from_range(seed, &range)?;
        let r = sample_halo_radius(rng.next_f64()?, 1.5, 10.0);
        let dir = sample_unit_sphere(rng.next_f64()?, rng.next_f64()?);
        push_particle(
            &mut s,
            ParticleInit {
                pos: [r * dir[0], r * dir[1], r * dir[2]],
                vel: [
                    0.34 * sample_normal(&mut rng)?,
                    0.34 * sample_normal(&mut rng)?,
                    0.34 * sample_normal(&mut rng)?,
                ],
                mass: mh,
                kind: ParticleKind::DarkMatter,
                temp_k: 0.0,
                lum: 0.0,
            },
        );
        idx += 1;
    }
    recenter_com(&mut s);
    Ok(s)
}

/// Appends a compact edge-on starburst disk (`M82` Cigar galaxy) with dense
/// nuclear starburst clumps and vertical outflow dust tendrils.
#[allow(
    clippy::too_many_lines,
    reason = "constructs starburst bulge, disk, superwind gas, and halo"
)]
fn generate_starburst(n: usize, seed: u64) -> Result<GalaxyState, McError> {
    let mut s = empty_state(n);
    let model = SpiralModel::standard();
    let n_u64 = u64::try_from(n)
        .map_err(|_| McError::Rng("particle count exceeds u64".into()))?;
    let alloc = StreamAllocator::new(16, n_u64)?;
    let n_smbh = usize::from(n >= 16);
    let rem = n - n_smbh;
    let n_bulge = rem * 20 / 100;
    let n_gas = rem * 30 / 100;
    let n_halo = rem * 18 / 100;
    let n_disk = rem.saturating_sub(n_bulge + n_gas + n_halo);
    let mb = if n_bulge > 0 {
        0.35 / usize_to_f64(n_bulge)?
    } else {
        0.0
    };
    let md = if n_disk > 0 {
        0.48 / usize_to_f64(n_disk)?
    } else {
        0.0
    };
    let mg = if n_gas > 0 {
        0.32 / usize_to_f64(n_gas)?
    } else {
        0.0
    };
    let mh = if n_halo > 0 {
        1.10 / usize_to_f64(n_halo)?
    } else {
        0.0
    };
    let frame = GalaxyFrame {
        model: &model,
        alloc: &alloc,
        seed,
        batch: 6,
        v_scale: 1.0,
        incl_x: 0.0,
        incl_z: 0.0,
        offset: [0.0; 3],
        vel_off: [0.0; 3],
    };
    let mut idx = 0_u64;
    if n_smbh > 0 {
        push_particle(
            &mut s,
            ParticleInit {
                pos: [0.0; 3],
                vel: [0.0; 3],
                mass: 0.03,
                kind: ParticleKind::Smbh,
                temp_k: 45_000.0,
                lum: 8.0,
            },
        );
        idx += 1;
    }
    append_bulge(&mut s, &frame, n_bulge, mb, &mut idx)?;
    for _ in 0..n_disk {
        let range = alloc.allocate(6, idx)?;
        let mut rng = SplitMix64::from_range(seed, &range)?;
        let r = sample_exp_disk_radius(rng.next_f64()?, 2.3).clamp(0.15, 8.8);
        let phi = TAU * rng.next_f64()?;
        let z = (0.14 + 0.035 * r) * sample_normal(&mut rng)?;
        let (sp, cp) = phi.sin_cos();
        let vc = model.v_circ(r.hypot(z));
        let u_s = rng.next_f64()?;
        let (tk, lm) = if r < 2.2 {
            (11_000.0 + 16_000.0 * u_s, 1.8 + 2.4 * u_s)
        } else {
            (4_200.0 + 4_500.0 * u_s, 0.75 + 0.85 * u_s)
        };
        push_particle(
            &mut s,
            ParticleInit {
                pos: [r * cp, r * sp, z],
                vel: [-vc * sp, vc * cp, 0.06 * vc * sample_normal(&mut rng)?],
                mass: md,
                kind: ParticleKind::DiskStar,
                temp_k: tk,
                lum: lm,
            },
        );
        idx += 1;
    }
    for _ in 0..n_gas {
        let range = alloc.allocate(6, idx)?;
        let mut rng = SplitMix64::from_range(seed, &range)?;
        let u = rng.next_f64()?;
        let (pos, vel, tk, lm) = if u < 0.45 {
            // Vertical dusty/H-alpha superwind filaments launched from the core.
            let sign = if rng.next_f64()? < 0.5 { 1.0 } else { -1.0 };
            let z = sign * (0.25 + 6.2 * rng.next_f64()?.powf(1.3));
            let rw = 0.45 + 0.36 * z.abs() + 0.25 * sample_normal(&mut rng)?;
            let phi = TAU * rng.next_f64()?;
            let (sp, cp) = phi.sin_cos();
            (
                [rw * cp, rw * sp, z],
                [0.10 * cp, 0.10 * sp, sign * 0.48],
                18_000.0 + 12_000.0 * rng.next_f64()?,
                1.8 + 2.2 * rng.next_f64()?,
            )
        } else {
            let r = 0.25 + 5.8 * rng.next_f64()?;
            let phi = TAU * rng.next_f64()?;
            let z = 0.10 * sample_normal(&mut rng)?;
            let (sp, cp) = phi.sin_cos();
            let vc = model.v_circ(r);
            (
                [r * cp, r * sp, z],
                [-vc * sp, vc * cp, 0.0],
                15_000.0 + 12_000.0 * rng.next_f64()?,
                2.0 + 2.2 * rng.next_f64()?,
            )
        };
        push_particle(
            &mut s,
            ParticleInit {
                pos,
                vel,
                mass: mg,
                kind: ParticleKind::GasNebula,
                temp_k: tk,
                lum: lm,
            },
        );
        idx += 1;
    }
    append_halo(&mut s, &frame, n_halo, mh, &mut idx)?;
    recenter_com(&mut s);
    Ok(s)
}

/// Appends a polar-ring galaxy (`NGC 4650A`): warm inner S0 host in XY plane +
/// orthogonal young blue star-forming polar ring in XZ plane.
#[allow(
    clippy::too_many_lines,
    reason = "constructs S0 host, orthogonal polar ring stars/gas, and halo"
)]
fn generate_polar_ring(n: usize, seed: u64) -> Result<GalaxyState, McError> {
    let mut s = empty_state(n);
    let model = SpiralModel::standard();
    let n_u64 = u64::try_from(n)
        .map_err(|_| McError::Rng("particle count exceeds u64".into()))?;
    let alloc = StreamAllocator::new(16, n_u64)?;
    let n_smbh = usize::from(n >= 16);
    let rem = n - n_smbh;
    let n_bulge = rem * 26 / 100;
    let n_polar_gas = rem * 22 / 100;
    let n_halo = rem * 20 / 100;
    let n_polar_star = rem * 18 / 100;
    let n_host_disk = rem.saturating_sub(n_bulge + n_polar_gas + n_halo + n_polar_star);
    let frame = GalaxyFrame {
        model: &model,
        alloc: &alloc,
        seed,
        batch: 7,
        v_scale: 1.0,
        incl_x: 0.0,
        incl_z: 0.0,
        offset: [0.0; 3],
        vel_off: [0.0; 3],
    };
    let mut idx = 0_u64;
    if n_smbh > 0 {
        push_particle(
            &mut s,
            ParticleInit {
                pos: [0.0; 3],
                vel: [0.0; 3],
                mass: model.m_smbh,
                kind: ParticleKind::Smbh,
                temp_k: 45_000.0,
                lum: 6.0,
            },
        );
        idx += 1;
    }
    let mb = if n_bulge > 0 {
        0.40 / usize_to_f64(n_bulge)?
    } else {
        0.0
    };
    let md_h = if n_host_disk > 0 {
        0.24 / usize_to_f64(n_host_disk)?
    } else {
        0.0
    };
    let mp_s = if n_polar_star > 0 {
        0.20 / usize_to_f64(n_polar_star)?
    } else {
        0.0
    };
    let mp_g = if n_polar_gas > 0 {
        0.16 / usize_to_f64(n_polar_gas)?
    } else {
        0.0
    };
    let mh = if n_halo > 0 {
        1.40 / usize_to_f64(n_halo)?
    } else {
        0.0
    };
    append_bulge(&mut s, &frame, n_bulge, mb, &mut idx)?;
    // Warm horizontal S0 host disk in XY plane.
    for _ in 0..n_host_disk {
        let range = alloc.allocate(7, idx)?;
        let mut rng = SplitMix64::from_range(seed, &range)?;
        let r = sample_exp_disk_radius(rng.next_f64()?, 1.25).clamp(0.18, 3.8);
        let phi = TAU * rng.next_f64()?;
        let z = 0.09 * sample_normal(&mut rng)?;
        let (sp, cp) = phi.sin_cos();
        let vc = model.v_circ(r);
        push_particle(
            &mut s,
            ParticleInit {
                pos: [r * cp, r * sp, z],
                vel: [-vc * sp, vc * cp, 0.05 * vc * sample_normal(&mut rng)?],
                mass: md_h,
                kind: ParticleKind::DiskStar,
                temp_k: 3_800.0 + 1_300.0 * rng.next_f64()?,
                lum: 1.0 + 0.9 * rng.next_f64()?,
            },
        );
        idx += 1;
    }
    // Orthogonal blue polar ring tilted ~87° around X (mostly in XZ plane).
    let ring_tilt = 1.52_f64;
    for _ in 0..n_polar_star {
        let range = alloc.allocate(7, idx)?;
        let mut rng = SplitMix64::from_range(seed, &range)?;
        let r = (4.6 + 2.8 * rng.next_f64()? + 0.25 * sample_normal(&mut rng)?).max(3.6);
        let phi = TAU * rng.next_f64()?;
        let (sp, cp) = phi.sin_cos();
        let pl = rotate_xz(
            [r * cp, r * sp, 0.14 * sample_normal(&mut rng)?],
            ring_tilt,
            0.12,
        );
        let vc = model.v_circ(r);
        let vl = rotate_xz([-vc * sp, vc * cp, 0.0], ring_tilt, 0.12);
        push_particle(
            &mut s,
            ParticleInit {
                pos: pl,
                vel: vl,
                mass: mp_s,
                kind: ParticleKind::DiskStar,
                temp_k: 12_500.0 + 15_500.0 * rng.next_f64()?,
                lum: 1.4 + 1.8 * rng.next_f64()?,
            },
        );
        idx += 1;
    }
    for _ in 0..n_polar_gas {
        let range = alloc.allocate(7, idx)?;
        let mut rng = SplitMix64::from_range(seed, &range)?;
        let r = (4.3 + 3.2 * rng.next_f64()? + 0.20 * sample_normal(&mut rng)?).max(3.5);
        let phi = TAU * rng.next_f64()?;
        let (sp, cp) = phi.sin_cos();
        let pl = rotate_xz(
            [r * cp, r * sp, 0.08 * sample_normal(&mut rng)?],
            ring_tilt,
            0.12,
        );
        let vc = model.v_circ(r);
        let vl = rotate_xz([-vc * sp, vc * cp, 0.0], ring_tilt, 0.12);
        push_particle(
            &mut s,
            ParticleInit {
                pos: pl,
                vel: vl,
                mass: mp_g,
                kind: ParticleKind::GasNebula,
                temp_k: 14_000.0 + 15_000.0 * rng.next_f64()?,
                lum: 1.7 + 2.1 * rng.next_f64()?,
            },
        );
        idx += 1;
    }
    append_halo(&mut s, &frame, n_halo, mh, &mut idx)?;
    recenter_com(&mut s);
    Ok(s)
}

/// Appends `Centaurus A` (`NGC 5128`): giant luminous elliptical spheroid +
/// warped dark equatorial dust belt slicing diagonally across the bulge.
fn generate_centaurus_a(
    n: usize,
    seed: u64,
    dust_lane: bool,
) -> Result<GalaxyState, McError> {
    let n_ell = (n * 74 / 100).max(1);
    let n_dust = if dust_lane {
        n.saturating_sub(n_ell)
    } else {
        0
    };
    let mut s = generate_elliptical(
        n_ell + usize::from(!dust_lane) * n.saturating_sub(n_ell),
        seed,
        0.20,
    )?;
    if n_dust == 0 {
        return Ok(s);
    }
    let n_u64 = u64::try_from(n_dust)
        .map_err(|_| McError::Rng("particle count exceeds u64".into()))?;
    let alloc = StreamAllocator::new(16, n_u64)?;
    let mg = 0.26 / usize_to_f64(n_dust)?;
    let model = SpiralModel::sombrero();
    for i in 0..n_dust {
        let range = alloc.allocate(8, u64::try_from(i).unwrap_or(0))?;
        let mut rng = SplitMix64::from_range(seed ^ 0xCE4A_0128, &range)?;
        let r = 1.1 + 7.2 * rng.next_f64()?;
        let phi = TAU * rng.next_f64()?;
        let (sp, cp) = phi.sin_cos();
        // S-shaped warped equatorial dust belt tilted ~20° across the galaxy.
        let warp = 0.78 * (r / 7.5).powi(2) * (phi + 0.35).sin();
        let z = warp + 0.22 * sample_normal(&mut rng)?;
        let pl = rotate_xz([r * cp, r * sp, z], 0.34, 0.20);
        let vc = model.v_circ(r);
        let vl = rotate_xz([-vc * sp, vc * cp, 0.0], 0.34, 0.20);
        let is_knot = rng.next_f64()? < 0.38;
        push_particle(
            &mut s,
            ParticleInit {
                pos: pl,
                vel: vl,
                mass: mg * 0.75,
                kind: ParticleKind::GasNebula,
                temp_k: if is_knot {
                    15_000.0 + 12_000.0 * rng.next_f64()?
                } else {
                    4_500.0 + 1_600.0 * rng.next_f64()?
                },
                lum: if is_knot { 2.2 } else { 0.48 },
            },
        );
    }
    recenter_com(&mut s);
    Ok(s)
}

/// Appends a galaxy-cluster BCG + 4 subhalo member ellipticals aligned with
/// `eval_strong_lens_arcs` plus faint diffuse intracluster light.
fn generate_lensed_cluster(n: usize, seed: u64) -> Result<GalaxyState, McError> {
    let mut s = empty_state(n);
    let n_u64 = u64::try_from(n)
        .map_err(|_| McError::Rng("particle count exceeds u64".into()))?;
    let alloc = StreamAllocator::new(16, n_u64)?;
    // Positions match subhalo potentials in agn::eval_strong_lens_arcs.
    let members: [([f64; 3], f64, usize, f64); 5] = [
        ([0.0, 0.0, 0.0], 1.15, 44, 0.44),
        ([3.6, 2.4, -0.4], 0.52, 15, 0.15),
        ([-4.2, -1.8, 0.3], 0.48, 14, 0.14),
        ([1.8, -4.6, 0.2], 0.42, 13, 0.13),
        ([-2.9, 3.9, -0.3], 0.46, 14, 0.14),
    ];
    let n_halo = n * 20 / 100;
    let n_vis = n.saturating_sub(n_halo).max(1);
    let sub_sum: usize = (n_vis * 15 / 100).max(1)
        + (n_vis * 14 / 100).max(1)
        + (n_vis * 13 / 100).max(1)
        + (n_vis * 14 / 100).max(1);
    let mut idx = 0_u64;
    for (mi, &(center, a_s, pct, frac)) in members.iter().enumerate() {
        let count = if mi == 0 {
            n_vis.saturating_sub(sub_sum).max(1)
        } else {
            (n_vis * pct / 100).max(1)
        };
        let m_i = (frac * 3.0) / usize_to_f64(count.max(1))?;
        for _ in 0..count {
            let range = alloc.allocate(9, idx)?;
            let mut rng = SplitMix64::from_range(seed ^ 0xC105_7E41, &range)?;
            let sr = (rng.next_f64()? * 0.76).sqrt();
            let r = (a_s * sr / (1.0 - sr)).min(a_s * 3.8);
            let dir = sample_unit_sphere(rng.next_f64()?, rng.next_f64()?);
            let sig = triaxial_jeans_sigma(r, a_s, frac * 3.0, 1.0, 0.88, 0.78);
            push_particle(
                &mut s,
                ParticleInit {
                    pos: [
                        center[0] + r * dir[0],
                        center[1] + 0.88 * r * dir[1],
                        center[2] + 0.78 * r * dir[2],
                    ],
                    vel: [
                        sig[0] * sample_normal(&mut rng)?,
                        sig[1] * sample_normal(&mut rng)?,
                        sig[2] * sample_normal(&mut rng)?,
                    ],
                    mass: m_i,
                    kind: ParticleKind::Bulge,
                    temp_k: 3_500.0 + 1_300.0 * rng.next_f64()?,
                    lum: if mi == 0 { 1.35 } else { 1.10 },
                },
            );
            idx += 1;
        }
    }
    let mh = if n_halo > 0 {
        6.0 / usize_to_f64(n_halo)?
    } else {
        0.0
    };
    for _ in 0..n_halo {
        let range = alloc.allocate(9, idx)?;
        let mut rng = SplitMix64::from_range(seed ^ 0xC105_7E41, &range)?;
        let r = sample_halo_radius(rng.next_f64()?, 2.5, 16.0);
        let dir = sample_unit_sphere(rng.next_f64()?, rng.next_f64()?);
        push_particle(
            &mut s,
            ParticleInit {
                pos: [r * dir[0], r * dir[1], r * dir[2]],
                vel: [
                    0.5 * sample_normal(&mut rng)?,
                    0.5 * sample_normal(&mut rng)?,
                    0.5 * sample_normal(&mut rng)?,
                ],
                mass: mh,
                kind: ParticleKind::DarkMatter,
                temp_k: 0.0,
                lum: 0.0,
            },
        );
        idx += 1;
    }
    recenter_com(&mut s);
    Ok(s)
}

/// Generates a deterministic galaxy initial condition for the requested preset
/// with explicit [`MorphologyOpts`].
///
/// # Errors
///
/// Returns [`McError::Rng`] when `n_particles == 0`, exceeds `u32::MAX`, or
/// counter-space allocation fails.
#[expect(
    clippy::too_many_lines,
    clippy::cognitive_complexity,
    reason = "match dispatches across all 18 presets with inline placement configs"
)]
pub fn generate_galaxy_opts(
    cfg: &GalaxyIcConfig,
    opts: &MorphologyOpts,
) -> Result<GalaxyState, McError> {
    if cfg.n_particles == 0 {
        return Err(McError::Rng("n_particles must be strictly positive".into()));
    }
    let _ = usize_to_f64(cfg.n_particles)?;
    let mut state = match cfg.preset {
        GalaxyPreset::PlummerSphere => generate_plummer(cfg.n_particles, cfg.seed)?,
        GalaxyPreset::IsolatedSpiral => {
            let mut s = empty_state(cfg.n_particles);
            append_spiral_galaxy(
                &mut s,
                SpiralPlacement {
                    n_total: cfg.n_particles,
                    seed: cfg.seed,
                    batch: 0,
                    mass_scale: 1.0,
                    incl_x: 0.0,
                    incl_z: 0.0,
                    offset: [0.0, 0.0, 0.0],
                    vel_off: [0.0, 0.0, 0.0],
                },
            )?;
            recenter_com(&mut s);
            s
        }
        GalaxyPreset::MajorMerger => {
            let n1 = (cfg.n_particles / 2).max(1);
            let n2 = cfg.n_particles.saturating_sub(n1);
            let mut s = empty_state(cfg.n_particles);
            append_spiral_galaxy(
                &mut s,
                SpiralPlacement {
                    n_total: n1,
                    seed: cfg.seed,
                    batch: 0,
                    mass_scale: 1.0,
                    incl_x: 0.35,
                    incl_z: 0.25,
                    offset: [-3.6, -1.6, -0.45],
                    vel_off: [0.24, 0.16, 0.02],
                },
            )?;
            if n2 > 0 {
                append_spiral_galaxy(
                    &mut s,
                    SpiralPlacement {
                        n_total: n2,
                        seed: cfg.seed,
                        batch: 1,
                        mass_scale: 0.85,
                        incl_x: -0.55,
                        incl_z: -0.80,
                        offset: [3.6, 1.6, 0.45],
                        vel_off: [-0.24, -0.16, -0.02],
                    },
                )?;
            }
            recenter_com(&mut s);
            s
        }
        GalaxyPreset::GrandDesignSpiral => {
            // M51/M74: Hernquist DM halo + bulge + cold gas+star disk (19% gas,
            // 41% disk stars, zero post-hoc disk conversion bug).
            let model = SpiralModel::grand_design();
            let mut s = empty_state(cfg.n_particles);
            let counts = if cfg.n_particles < 16 {
                split_spiral_counts(cfg.n_particles)
            } else {
                let n_smbh = 1;
                let rem = cfg.n_particles - n_smbh;
                let n_bulge = rem * 14 / 100;
                let n_gas = rem * 19 / 100;
                let n_halo = rem * 26 / 100;
                let n_disk = rem - n_bulge - n_gas - n_halo;
                (n_smbh, n_bulge, n_disk, n_gas, n_halo)
            };
            append_spiral_with_model(
                &mut s,
                SpiralPlacement {
                    n_total: cfg.n_particles,
                    seed: cfg.seed,
                    batch: 0,
                    mass_scale: 1.0,
                    incl_x: 0.0,
                    incl_z: 0.0,
                    offset: [0.0, 0.0, 0.0],
                    vel_off: [0.0, 0.0, 0.0],
                },
                &model,
                counts,
                false,
                true,
            )?;
            recenter_com(&mut s);
            s
        }
        GalaxyPreset::AntennaeMerger => {
            // Antennae: classic Toomre-Toomre (1972) bound prograde elliptical
            // encounter (L_orb = +z aligned with disk spin) tuned for two tight
            // colliding starburst cores and two long curving tidal antennae.
            let n1 = (cfg.n_particles / 2).max(1);
            let n2 = cfg.n_particles.saturating_sub(n1);
            let mut s = empty_state(cfg.n_particles);
            let mut ant_model = SpiralModel::standard();
            ant_model.r_disk = 2.8;
            let r_sep = 8.4_f64;
            let r_peri = 2.0_f64;
            let m_gal = 2.0_f64;
            let m_tot = 2.0 * m_gal;
            let v_esc = (2.0 * m_tot / r_sep).sqrt();
            let v_rel = 0.76 * v_esc;
            let v_tang = ((1.65 * m_tot * r_peri).sqrt() / r_sep).min(0.88 * v_rel);
            let v_rad = (v_rel * v_rel - v_tang * v_tang).max(0.0).sqrt();
            let half_r = 0.5 * r_sep;
            let half_vr = 0.5 * v_rad;
            let half_vt = 0.5 * v_tang;
            append_spiral_with_model(
                &mut s,
                SpiralPlacement {
                    n_total: n1,
                    seed: cfg.seed,
                    batch: 0,
                    mass_scale: 1.0,
                    incl_x: 0.58,
                    incl_z: 0.30,
                    offset: [-half_r, 0.0, 0.0],
                    vel_off: [half_vr, -half_vt, 0.0],
                },
                &ant_model,
                split_spiral_counts(n1),
                false,
                true,
            )?;
            if n2 > 0 {
                append_spiral_with_model(
                    &mut s,
                    SpiralPlacement {
                        n_total: n2,
                        seed: cfg.seed,
                        batch: 1,
                        mass_scale: 1.0,
                        incl_x: -0.54,
                        incl_z: -0.45,
                        offset: [half_r, 0.0, 0.0],
                        vel_off: [-half_vr, half_vt, 0.0],
                    },
                    &ant_model,
                    split_spiral_counts(n2),
                    false,
                    true,
                )?;
            }
            recenter_com(&mut s);
            s
        }
        GalaxyPreset::SombreroEdgeOn => {
            // M104: dedicated bulge-dominated model (B/T = 0.55) with disk flat
            // in XY plane (incl_x = 0) so low cam_el views dust lane edge-on.
            let model = SpiralModel::sombrero();
            let mut s = empty_state(cfg.n_particles);
            let counts = if cfg.n_particles < 16 {
                split_spiral_counts(cfg.n_particles)
            } else {
                let n_smbh = 1;
                let rem = cfg.n_particles - n_smbh;
                let n_bulge = rem * 38 / 100;
                let n_gas = rem * 18 / 100;
                let n_halo = rem * 22 / 100;
                let n_disk = rem - n_bulge - n_gas - n_halo;
                (n_smbh, n_bulge, n_disk, n_gas, n_halo)
            };
            append_spiral_with_model(
                &mut s,
                SpiralPlacement {
                    n_total: cfg.n_particles,
                    seed: cfg.seed,
                    batch: 0,
                    mass_scale: 1.0,
                    incl_x: 0.0,
                    incl_z: 0.0,
                    offset: [0.0, 0.0, 0.0],
                    vel_off: [0.0, 0.0, 0.0],
                },
                &model,
                counts,
                true,
                false,
            )?;
            // Smooth two-zone oblate spheroid (no sharp cutoff) with outer
            // globular clusters and razor-thin disk/rim stars behind dust ring.
            for i in 0..s.len() {
                match s.kind.get(i).copied() {
                    Some(ParticleKind::Bulge) => {
                        let i_u64 = u64::try_from(i).unwrap_or(0);
                        let mut brng = SplitMix64::from_state(
                            cfg.seed
                                ^ i_u64.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                                ^ 0x5018_BEEF,
                        );
                        let u_rad = brng.next_f64()?;
                        let sr = (0.002 + 0.90 * u_rad).clamp(0.002, 0.902).sqrt();
                        let r_new = (model.a_bulge * sr / (1.0 - sr)).min(14.0);
                        let px = s.x.get(i).copied().unwrap_or(0.0);
                        let py = s.y.get(i).copied().unwrap_or(0.0);
                        let pz = s.z.get(i).copied().unwrap_or(0.0);
                        let r_old = (px * px + py * py + pz * pz).sqrt().max(1.0e-6);
                        let sc = r_new / r_old;
                        if let Some(x) = s.x.get_mut(i) {
                            *x = px * sc;
                        }
                        if let Some(y) = s.y.get_mut(i) {
                            *y = py * sc;
                        }
                        if let Some(z) = s.z.get_mut(i) {
                            *z = pz * sc * 0.52;
                        }
                        // Re-virialize bulge velocities for the rescaled oblate
                        // Jeans equilibrium so the spheroid stays stable past 360 steps.
                        let sigma = model.v_circ(r_new) * 0.48;
                        let sigma_z = 0.70 * sigma;
                        let vx_new = sigma * sample_normal(&mut brng)?;
                        let vy_new = sigma * sample_normal(&mut brng)?;
                        let vz_new = sigma_z * sample_normal(&mut brng)?;
                        if let Some(vx) = s.vx.get_mut(i) {
                            *vx = vx_new;
                        }
                        if let Some(vy) = s.vy.get_mut(i) {
                            *vy = vy_new;
                        }
                        if let Some(vz) = s.vz.get_mut(i) {
                            *vz = vz_new;
                        }
                        let taper = (1.0 - ((r_new - 9.0) / 5.5).clamp(0.0, 1.0)).powi(2);
                        let u_gc = brng.next_f64()?;
                        let u_t = brng.next_f64()?;
                        if r_new > 3.2 && u_gc < 0.035 {
                            if let Some(tk) = s.temp_k.get_mut(i) {
                                *tk = 4_800.0 + 600.0 * u_t;
                            }
                            if let Some(lm) = s.lum.get_mut(i) {
                                *lm = 3.0 + 2.2 * u_t;
                            }
                        } else {
                            if let Some(tk) = s.temp_k.get_mut(i) {
                                *tk = 4_300.0 + 1_200.0 * u_t;
                            }
                            if let Some(lm) = s.lum.get_mut(i) {
                                *lm = (*lm) * 1.45 * taper.max(0.04);
                            }
                        }
                    }
                    Some(ParticleKind::DiskStar) => {
                        let px = s.x.get(i).copied().unwrap_or(0.0);
                        let py = s.y.get(i).copied().unwrap_or(0.0);
                        let mut r = px.hypot(py);
                        if r > 9.6 {
                            let r_new = (1.2 + (r - 9.6) * 0.45).min(9.55);
                            let sc = r_new / r.max(1.0e-6);
                            if let Some(x) = s.x.get_mut(i) {
                                *x *= sc;
                            }
                            if let Some(y) = s.y.get_mut(i) {
                                *y *= sc;
                            }
                            r = r_new;
                        }
                        if let Some(z) = s.z.get_mut(i) {
                            *z *= 0.14;
                        }
                        if let Some(vz) = s.vz.get_mut(i) {
                            *vz *= 0.22;
                        }
                        if let Some(tk) = s.temp_k.get_mut(i) {
                            if r >= 7.8 {
                                let rim = ((r - 7.8) / 1.8).clamp(0.0, 1.0);
                                *tk = 6_200.0 + 3_300.0 * rim;
                            } else {
                                *tk = 4_600.0 + 1_600.0 * (r / 7.8).clamp(0.0, 1.0);
                            }
                        }
                    }
                    _ => {}
                }
            }
            recenter_com(&mut s);
            s
        }
        GalaxyPreset::CartwheelRing => {
            // Cartwheel: eccentric golden core + inner dusty ring + clumpy
            // elliptical OB/H-alpha outer ring + 6 organic forking spokes +
            // faint inter-ring disk + structured tilted mini-spiral companion.
            let n_disk = (cfg.n_particles * 85 / 100).max(1);
            let n_intruder = cfg.n_particles.saturating_sub(n_disk);
            let mut s = empty_state(cfg.n_particles);
            let mut model = SpiralModel::standard();
            model.a_bulge = 0.42;
            let n_u64 = u64::try_from(n_disk)
                .map_err(|_| McError::Rng("particle count exceeds u64".into()))?;
            let alloc = StreamAllocator::new(16, n_u64)?;
            let (n_smbh, n_bulge, n_disk_s, n_gas, n_halo) = split_spiral_counts(n_disk);
            let mut idx = 0_u64;
            if n_smbh > 0 {
                push_particle(
                    &mut s,
                    ParticleInit {
                        pos: [0.0, 0.0, 0.0],
                        vel: [0.0, 0.0, 0.0],
                        mass: model.m_smbh,
                        kind: ParticleKind::Smbh,
                        temp_k: 50_000.0,
                        lum: 12.0,
                    },
                );
                idx += 1;
            }
            let frame = GalaxyFrame {
                model: &model,
                alloc: &alloc,
                seed: cfg.seed,
                batch: 0,
                v_scale: 1.0,
                incl_x: 0.0,
                incl_z: 0.0,
                offset: [0.0, 0.0, 0.0],
                vel_off: [0.0, 0.0, 0.0],
            };
            let m_bulge_i = if n_bulge > 0 {
                model.m_bulge / usize_to_f64(n_bulge)?
            } else {
                0.0
            };
            let m_disk_i = if n_disk_s > 0 {
                model.m_disk / usize_to_f64(n_disk_s)?
            } else {
                0.0
            };
            let m_gas_i = if n_gas > 0 {
                (model.m_gas * 2.2) / usize_to_f64(n_gas)?
            } else {
                0.0
            };
            let m_halo_i = if n_halo > 0 {
                model.m_halo / usize_to_f64(n_halo)?
            } else {
                0.0
            };
            // Precompute 24 deterministic OB super-star-cluster knots on outer ring.
            let mut knot_phi = [0.0_f64; 24];
            let mut knot_r = [6.8_f64; 24];
            let mut krng = SplitMix64::from_state(cfg.seed ^ 0xCA47_B007);
            for (ki, (kp, kr)) in knot_phi.iter_mut().zip(&mut knot_r).enumerate() {
                let ku = f64::from(u32::try_from(ki).unwrap_or(0));
                let phi = (ku / 24.0) * TAU + 0.14 * (krng.next_f64()? - 0.5);
                *kp = phi;
                *kr = cartwheel_ring_radius(phi) + 0.22 * (krng.next_f64()? - 0.5);
            }
            append_bulge(&mut s, &frame, n_bulge, m_bulge_i, &mut idx)?;
            for _ in 0..n_disk_s {
                let range = alloc.allocate(0, idx)?;
                let mut rng = SplitMix64::from_range(cfg.seed, &range)?;
                let u_pop = rng.next_f64()?;
                let (px, py, temp_k, lum, v_rad) = if u_pop < 0.44 {
                    let u_k = rng.next_f64()?;
                    let (rr, pp, tk, lm) = if u_k < 0.45 {
                        let ki = uniform_index(rng.next_f64()?, 24);
                        let phi_c = knot_phi.get(ki).copied().unwrap_or(0.0);
                        let r_c = knot_r.get(ki).copied().unwrap_or(6.8);
                        let dr = 0.16 * sample_normal(&mut rng)?;
                        let dp = (0.16 / r_c.max(1.0)) * sample_normal(&mut rng)?;
                        (
                            (r_c + dr).max(2.5),
                            phi_c + dp,
                            16_000.0 + 12_000.0 * rng.next_f64()?,
                            2.4 + 2.2 * rng.next_f64()?,
                        )
                    } else {
                        let pp = TAU * rng.next_f64()?;
                        let w_phi = 0.28 + 0.24 * (0.5 + 0.5 * (pp + 0.8).sin());
                        let rr =
                            cartwheel_ring_radius(pp) + w_phi * sample_normal(&mut rng)?;
                        let arc = (pp - 0.5).cos().max(0.0);
                        (
                            rr.max(2.5),
                            pp,
                            11_000.0 + 14_000.0 * rng.next_f64()?,
                            1.5 + 1.2 * rng.next_f64()? + 0.9 * arc,
                        )
                    };
                    let (sp, cp) = pp.sin_cos();
                    (rr * cp, rr * sp, tk, lm, 0.06)
                } else if u_pop < 0.50 {
                    let rr = 7.2 + 1.6 * rng.next_f64()?;
                    let pp = TAU * rng.next_f64()?;
                    let (sp, cp) = pp.sin_cos();
                    (
                        rr * cp,
                        rr * sp,
                        6_500.0 + 4_500.0 * rng.next_f64()?,
                        0.35 + 0.30 * rng.next_f64()?,
                        0.04,
                    )
                } else if u_pop < 0.58 {
                    let pp = TAU * rng.next_f64()?;
                    let rr = (1.92 + 0.20 * sample_normal(&mut rng)?).clamp(1.2, 2.5);
                    let (sp, cp) = pp.sin_cos();
                    (
                        0.28 + 1.08 * rr * cp,
                        -0.16 + 0.92 * rr * sp,
                        5_600.0 + 6_200.0 * rng.next_f64()?,
                        1.0 + 0.9 * rng.next_f64()?,
                        0.03,
                    )
                } else if u_pop < 0.80 {
                    let (rr, pp) = sample_cartwheel_spoke(&mut rng)?;
                    let (sp, cp) = pp.sin_cos();
                    (
                        rr * cp,
                        rr * sp,
                        5_800.0 + 5_800.0 * rng.next_f64()?,
                        0.85 + 0.75 * rng.next_f64()?,
                        0.03,
                    )
                } else {
                    let rr = 2.1 + 4.5 * rng.next_f64()?;
                    let pp = TAU * rng.next_f64()?;
                    let (sp, cp) = pp.sin_cos();
                    (
                        rr * cp,
                        rr * sp,
                        4_800.0 + 3_700.0 * rng.next_f64()?,
                        0.45 + 0.40 * rng.next_f64()?,
                        0.02,
                    )
                };
                let z = 0.055 * sample_normal(&mut rng)?;
                let r = px.hypot(py).max(1.0e-4);
                let (cp, sp) = (px / r, py / r);
                let vc = model.v_circ(r.hypot(z));
                let vr = v_rad * vc;
                push_particle(
                    &mut s,
                    ParticleInit {
                        pos: [px, py, z],
                        vel: [vr * cp - vc * sp, vr * sp + vc * cp, 0.0],
                        mass: m_disk_i,
                        kind: ParticleKind::DiskStar,
                        temp_k,
                        lum,
                    },
                );
                idx += 1;
            }
            for _ in 0..n_gas {
                let range = alloc.allocate(0, idx)?;
                let mut rng = SplitMix64::from_range(cfg.seed, &range)?;
                let u_g = rng.next_f64()?;
                let (px, py) = if u_g < 0.58 {
                    if rng.next_f64()? < 0.50 {
                        let ki = uniform_index(rng.next_f64()?, 24);
                        let phi_c = knot_phi.get(ki).copied().unwrap_or(0.0);
                        let r_c = knot_r.get(ki).copied().unwrap_or(6.8);
                        let rr = (r_c + 0.14 * sample_normal(&mut rng)?).max(2.5);
                        let pp = phi_c + (0.14 / r_c.max(1.0)) * sample_normal(&mut rng)?;
                        let (sp, cp) = pp.sin_cos();
                        (rr * cp, rr * sp)
                    } else {
                        let pp = TAU * rng.next_f64()?;
                        let rr = (cartwheel_ring_radius(pp)
                            + 0.24 * sample_normal(&mut rng)?)
                        .max(2.5);
                        let (sp, cp) = pp.sin_cos();
                        (rr * cp, rr * sp)
                    }
                } else if u_g < 0.82 {
                    let (rr, pp) = sample_cartwheel_spoke(&mut rng)?;
                    let (sp, cp) = pp.sin_cos();
                    (rr * cp, rr * sp)
                } else if u_g < 0.88 {
                    let pp = TAU * rng.next_f64()?;
                    let rr = (1.92 + 0.18 * sample_normal(&mut rng)?).clamp(1.2, 2.5);
                    let (sp, cp) = pp.sin_cos();
                    (0.28 + 1.08 * rr * cp, -0.16 + 0.92 * rr * sp)
                } else {
                    let rr = 2.1 + 4.5 * rng.next_f64()?;
                    let pp = TAU * rng.next_f64()?;
                    let (sp, cp) = pp.sin_cos();
                    (rr * cp, rr * sp)
                };
                let z = 0.032 * sample_normal(&mut rng)?;
                let r = px.hypot(py).max(1.0e-4);
                let (cp, sp) = (px / r, py / r);
                let vc = model.v_circ(r.hypot(z));
                let vr = 0.05 * vc;
                push_particle(
                    &mut s,
                    ParticleInit {
                        pos: [px, py, z],
                        vel: [vr * cp - vc * sp, vr * sp + vc * cp, 0.0],
                        mass: m_gas_i,
                        kind: ParticleKind::GasNebula,
                        temp_k: 14_000.0 + 14_000.0 * rng.next_f64()?,
                        lum: 2.0 + 2.2 * rng.next_f64()?,
                    },
                );
                idx += 1;
            }
            append_halo(&mut s, &frame, n_halo, m_halo_i, &mut idx)?;
            append_cartwheel_companion(
                &mut s,
                n_intruder,
                cfg.seed,
                model.m_disk + model.m_gas * 2.2,
            )?;
            recenter_com(&mut s);
            s
        }
        GalaxyPreset::BarredSpiral | GalaxyPreset::Seyfert1 => {
            generate_barred_spiral(cfg.n_particles, cfg.seed)?
        }
        GalaxyPreset::Elliptical => {
            generate_elliptical(cfg.n_particles, cfg.seed, opts.ellipticity)?
        }
        GalaxyPreset::Lenticular => {
            generate_lenticular(cfg.n_particles, cfg.seed, opts.dust_lane)?
        }
        GalaxyPreset::IrregularDwarf => {
            generate_irregular_dwarf(cfg.n_particles, cfg.seed)?
        }
        GalaxyPreset::StarburstIrregular => {
            generate_starburst(cfg.n_particles, cfg.seed)?
        }
        GalaxyPreset::PolarRing => generate_polar_ring(cfg.n_particles, cfg.seed)?,
        GalaxyPreset::CentaurusA => {
            generate_centaurus_a(cfg.n_particles, cfg.seed, opts.dust_lane)?
        }
        GalaxyPreset::Seyfert2 => {
            let mut s = empty_state(cfg.n_particles);
            append_spiral_with_model(
                &mut s,
                SpiralPlacement {
                    n_total: cfg.n_particles,
                    seed: cfg.seed,
                    batch: 10,
                    mass_scale: 1.0,
                    incl_x: 0.0,
                    incl_z: 0.0,
                    offset: [0.0; 3],
                    vel_off: [0.0; 3],
                },
                &SpiralModel::grand_design(),
                split_spiral_counts(cfg.n_particles),
                false,
                true,
            )?;
            recenter_com(&mut s);
            s
        }
        GalaxyPreset::Quasar => generate_elliptical(cfg.n_particles, cfg.seed, 0.16)?,
        GalaxyPreset::LensedCluster => {
            generate_lensed_cluster(cfg.n_particles, cfg.seed)?
        }
    };
    state.time = 0.0;
    Ok(state)
}

/// Generates `(GalaxyState, GasState)` with initialized SPH index maps,
/// thermal energy, and dust fraction ready for coupled SPH + `VolRT` runs.
///
/// # Errors
///
/// Returns [`McError::Rng`] when generation fails.
pub fn generate_galaxy_with_gas(
    cfg: &GalaxyIcConfig,
) -> Result<(GalaxyState, crate::types::GasState), McError> {
    let state = generate_galaxy(cfg)?;
    let mut gas = crate::types::GasState::default();
    gas.rebuild_index_maps(&state);
    let n_gas = gas.gas_indices.len();
    let mut full = crate::types::GasState::zeros(n_gas);
    full.u_int.fill(0.05);
    full.dust_frac.fill(0.015);
    full.gas_indices = gas.gas_indices;
    full.particle_to_gas = gas.particle_to_gas;
    Ok((state, full))
}

/// Generates the 0-ULP cross-language parity cluster shared with CUDA and C++20.
///
/// Uses `StreamAllocator::new(16, n)` with `SplitMix64::from_range(seed, &range)`
/// and six uniform draws per particle without `cbrt`, `powf`, or `atan2`.
///
/// # Errors
///
/// Returns [`McError::Rng`] when `n == 0`, `n > u32::MAX`, or stream allocation
/// fails.
pub fn generate_parity_cluster(n: usize, seed: u64) -> Result<GalaxyState, McError> {
    if n == 0 {
        return Err(McError::Rng(
            "parity cluster particle count must be positive".into(),
        ));
    }
    let n_u32 = u32::try_from(n)
        .map_err(|_| McError::Rng("parity cluster count exceeds u32::MAX".into()))?;
    let n_u64 = u64::from(n_u32);
    let alloc = StreamAllocator::new(16, n_u64)?;
    let m_i = 1.0 / f64::from(n_u32);
    let mut state = empty_state(n);

    for i in 0..n_u64 {
        let range = alloc.allocate(0, i)?;
        let mut rng = SplitMix64::from_range(seed, &range)?;
        let u1 = rng.next_f64()?;
        let u2 = rng.next_f64()?;
        let u3 = rng.next_f64()?;
        let u4 = rng.next_f64()?;
        let u5 = rng.next_f64()?;
        let u6 = rng.next_f64()?;

        let sr = u1.sqrt();
        let r = 1.2 * sr / (1.0 - 0.90 * sr);
        let cz = 1.0 - 2.0 * u2;
        let sz = (1.0 - cz * cz).max(0.0).sqrt();
        let phi = TAU * u3;
        let x = r * sz * phi.cos();
        let y = r * sz * phi.sin();
        let z = r * cz;

        let v_circ = (1.0 / (r + 1.2)).sqrt() * 0.45;
        let vcz = 1.0 - 2.0 * u4;
        let vsz = (1.0 - vcz * vcz).max(0.0).sqrt();
        let vphi = TAU * u5;
        let vmag = v_circ * (0.4 + 0.8 * u6);
        let vx = vmag * vsz * vphi.cos();
        let vy = vmag * vsz * vphi.sin();
        let vz = vmag * vcz;

        push_particle(
            &mut state,
            ParticleInit {
                pos: [x, y, z],
                vel: [vx, vy, vz],
                mass: m_i,
                kind: ParticleKind::DiskStar,
                temp_k: 6_500.0,
                lum: 1.0,
            },
        );
    }
    state.time = 0.0;
    Ok(state)
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gravity::{
        compute_conservation, compute_direct_accel, compute_rotation_curve,
    };
    use crate::types::SimParams;

    #[test]
    fn plummer_sphere_is_near_virial_equilibrium() -> Result<(), McError> {
        let cfg = GalaxyIcConfig {
            preset: GalaxyPreset::PlummerSphere,
            n_particles: 384,
            seed: 42,
        };
        let mut state = generate_galaxy(&cfg)?;
        let params = SimParams::default();
        compute_direct_accel(&mut state, &params)?;
        let report = compute_conservation(&state)?;
        assert!(
            report.virial_ratio > 0.7 && report.virial_ratio < 1.3,
            "unexpected virial ratio: {}",
            report.virial_ratio
        );
        Ok(())
    }

    #[test]
    fn isolated_spiral_rotation_curve_stays_flat() -> Result<(), McError> {
        let cfg = GalaxyIcConfig {
            preset: GalaxyPreset::IsolatedSpiral,
            n_particles: 1200,
            seed: 101,
        };
        let state = generate_galaxy(&cfg)?;
        let bins = compute_rotation_curve(&state, 10.0, 10);
        let mut speeds = Vec::new();
        for b in &bins {
            if b.r_mid >= 2.0 && b.r_mid <= 8.0 && b.count >= 5 {
                speeds.push(b.v_circ_mean);
            }
        }
        assert!(speeds.len() >= 3, "too few populated mid-outer radial bins");
        let min_v = speeds.iter().copied().fold(f64::INFINITY, f64::min);
        let max_v = speeds.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(
            min_v > 0.1 && (max_v / min_v) < 1.5,
            "rotation curve not flat: min={min_v}, max={max_v}, bins={bins:?}"
        );
        Ok(())
    }

    #[test]
    fn major_merger_has_separated_centers_and_zero_com_momentum() -> Result<(), McError> {
        let cfg = GalaxyIcConfig {
            preset: GalaxyPreset::MajorMerger,
            n_particles: 512,
            seed: 77,
        };
        let state = generate_galaxy(&cfg)?;
        state.validate()?;
        let mut smbh_pos = Vec::new();
        for i in 0..state.len() {
            if state.kind.get(i).copied() == Some(ParticleKind::Smbh) {
                let (Some(&x), Some(&y), Some(&z)) =
                    (state.x.get(i), state.y.get(i), state.z.get(i))
                else {
                    continue;
                };
                smbh_pos.push([x, y, z]);
            }
        }
        assert_eq!(smbh_pos.len(), 2);
        let (Some(a), Some(b)) = (smbh_pos.first(), smbh_pos.get(1)) else {
            return Err(McError::Geometry("missing SMBH pair".into()));
        };
        let sep = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2))
            .sqrt();
        assert!(sep > 5.0, "expected separated merger cores, got {sep}");

        let report = compute_conservation(&state)?;
        let p_norm = (report.momentum[0].powi(2)
            + report.momentum[1].powi(2)
            + report.momentum[2].powi(2))
        .sqrt();
        assert!(p_norm < 1.0e-12, "non-zero COM momentum: {p_norm}");
        Ok(())
    }

    #[test]
    fn parity_cluster_is_deterministic_with_nonzero_accel() -> Result<(), McError> {
        let mut a = generate_parity_cluster(32, 0xCAFE_BABE)?;
        let b = generate_parity_cluster(32, 0xCAFE_BABE)?;
        for i in 0..a.len() {
            assert_eq!(
                a.x.get(i).copied().map(f64::to_bits),
                b.x.get(i).copied().map(f64::to_bits)
            );
            assert_eq!(
                a.vz.get(i).copied().map(f64::to_bits),
                b.vz.get(i).copied().map(f64::to_bits)
            );
        }
        compute_direct_accel(&mut a, &SimParams::default())?;
        let ax0 = a.ax.first().copied().unwrap_or(0.0);
        assert!(ax0.abs() > 0.0);
        Ok(())
    }

    #[test]
    fn a3_showcases_satisfy_mass_orbit_and_gas_specs() -> Result<(), McError> {
        let (gd, gd_gas) = generate_galaxy_with_gas(&GalaxyIcConfig {
            preset: GalaxyPreset::GrandDesignSpiral,
            n_particles: 500,
            seed: 11,
        })?;
        assert!(
            gd_gas.len() >= 90,
            "expected ~20% gas count, got {}",
            gd_gas.len()
        );
        assert_eq!(gd_gas.particle_to_gas.len(), gd.len());

        let ant = generate_galaxy(&GalaxyIcConfig {
            preset: GalaxyPreset::AntennaeMerger,
            n_particles: 512,
            seed: 12,
        })?;
        let mut smbh = Vec::new();
        for (i, &k) in ant.kind.iter().enumerate() {
            if k == ParticleKind::Smbh {
                smbh.push([
                    ant.x.get(i).copied().unwrap_or(0.0),
                    ant.y.get(i).copied().unwrap_or(0.0),
                    ant.z.get(i).copied().unwrap_or(0.0),
                ]);
            }
        }
        assert_eq!(smbh.len(), 2);
        let (Some(a), Some(b)) = (smbh.first(), smbh.get(1)) else {
            return Err(McError::Geometry("missing Antennae SMBH pair".into()));
        };
        let sep = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2))
            .sqrt();
        assert!((sep - 8.4).abs() < 1.0, "expected r_sep~8.4 kpc, got {sep}");

        let som = generate_galaxy(&GalaxyIcConfig {
            preset: GalaxyPreset::SombreroEdgeOn,
            n_particles: 500,
            seed: 13,
        })?;
        let mut mb = 0.0;
        let mut mdg = 0.0;
        for (&k, &m) in som.kind.iter().zip(&som.mass) {
            if k == ParticleKind::Bulge {
                mb += m;
            } else if matches!(k, ParticleKind::DiskStar | ParticleKind::GasNebula) {
                mdg += m;
            }
        }
        let bt = mb / (mb + mdg);
        assert!((bt - 0.55).abs() < 0.03, "expected B/T=0.55, got {bt}");

        let cw = generate_galaxy(&GalaxyIcConfig {
            preset: GalaxyPreset::CartwheelRing,
            n_particles: 500,
            seed: 14,
        })?;
        assert_eq!(cw.len(), 500);
        Ok(())
    }
}
