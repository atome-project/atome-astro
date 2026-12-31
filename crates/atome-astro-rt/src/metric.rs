// SPDX-License-Identifier: MIT

//! # Relativistic geodesics, anisotropic scattering, and cosmological lensing
//!
//! Shared mathematical primitives for general-relativistic ray tracing (GRRT)
//! and cosmological strong/weak gravitational lensing:
//!
//! - [`SchwarzschildMetric`]: adaptive null-geodesic sub-stepping near the
//!   photon sphere (`1.5 * r_s`) and exact rational/square-root deflection kick.
//! - [`sample_henyey_greenstein`]: pole-safe (`w = ±1`) anisotropic radiative
//!   transfer phase function for dust, coronal electrons, and nebular media.
//! - [`PointMassLens`] & [`SisHaloLens`]: thin-lens cosmological deflection,
//!   Einstein-radius image solver, surface convergence `kappa`, and shear `gamma`.

use atome_mc_kernel::error::McError;
use atome_mc_kernel::geometry::{Direction, Point};
use std::f64::consts::TAU;

// - geodesic section                                                                 - //

/// Non-rotating Schwarzschild spacetime parameterized by event-horizon radius
/// `r_s = 2 G M / c^2` (geometric units `G = c = 1`).
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use atome_astro_rt::metric::SchwarzschildMetric;
///
/// let metric = SchwarzschildMetric::new(2.0)?;
/// assert_eq!(metric.r_s(), 2.0);
/// assert_eq!(metric.photon_sphere_radius(), 3.0);
/// assert_eq!(metric.isco_radius(), 6.0);
/// assert!(SchwarzschildMetric::new(0.0).is_err());
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Copy)]
pub struct SchwarzschildMetric {
    /// Schwarzschild event-horizon radius `r_s = 2M`.
    r_s: f64,
}

impl SchwarzschildMetric {
    /// Creates a validated Schwarzschild metric with positive finite `r_s`.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Geometry`] when `r_s` is non-finite or non-positive.
    pub fn new(r_s: f64) -> Result<Self, McError> {
        if !r_s.is_finite() || r_s <= 0.0 {
            return Err(McError::Geometry(
                "Schwarzschild radius r_s must be finite and positive".into(),
            ));
        }
        Ok(Self { r_s })
    }

    /// Event-horizon radius `r_s = 2M`.
    #[inline]
    #[must_use]
    pub fn r_s(&self) -> f64 {
        self.r_s
    }

    /// Unstable circular photon-sphere radius `r_ph = 1.5 * r_s`.
    #[inline]
    #[must_use]
    pub fn photon_sphere_radius(&self) -> f64 {
        1.5 * self.r_s
    }

    /// Innermost stable circular orbit `r_isco = 3.0 * r_s`.
    #[inline]
    #[must_use]
    pub fn isco_radius(&self) -> f64 {
        3.0 * self.r_s
    }

    /// Adaptive piecewise-linear null-geodesic sub-step length at radius `r`.
    ///
    /// Tightens cleanly inside `3 * r_s` around the photon sphere so strong
    /// gravitational bending stays accurate without wasting steps far away.
    #[inline]
    #[must_use]
    pub fn adaptive_substep(&self, r: f64) -> f64 {
        adaptive_substep_raw(r, self.r_s)
    }
}

/// Pure function matching `kernels/grrt_woodcock.cu::astro_adaptive_substep`.
#[inline]
#[must_use]
pub fn adaptive_substep_raw(r: f64, r_s: f64) -> f64 {
    let margin = r - r_s;
    let base = 0.045 * r;
    let mut ds = if r < 3.5 * r_s {
        let near = 0.020 * margin;
        if near < base { near } else { base }
    } else {
        base
    };
    let min_ds = 0.012 * r_s;
    let max_ds = 1.0 * r_s;
    if ds < min_ds {
        ds = min_ds;
    }
    if ds > max_ds {
        ds = max_ds;
    }
    ds
}

/// Applies one piecewise-linear Schwarzschild null-geodesic deflection kick
/// over path length `ds`, matching `kernels/grrt_woodcock.cu` bit-for-bit.
///
/// The exact spatial null-geodesic equation in Schwarzschild coordinates obeys
/// `d^2 r / d lambda^2 = -1.5 * r_s * |r x d|^2 * r / |r|^5`, which admits an
/// exact circular photon orbit at `r = 1.5 * r_s`.
///
/// # Errors
///
/// Returns [`McError::Geometry`] if the resulting vector cannot be normalized.
#[inline]
pub fn bend_null_geodesic_direction(
    pos: &Point,
    dir: &Direction,
    r_s: f64,
    ds: f64,
) -> Result<Direction, McError> {
    let r2 = pos.x * pos.x + pos.y * pos.y + pos.z * pos.z;
    if r2 <= r_s * r_s * 0.25 {
        return Ok(dir.clone());
    }
    let r = r2.sqrt();
    let hx = pos.y * dir.w - pos.z * dir.v;
    let hy = pos.z * dir.u - pos.x * dir.w;
    let hz = pos.x * dir.v - pos.y * dir.u;
    let h2 = hx * hx + hy * hy + hz * hz;
    let r5 = r2 * r2 * r;
    let k = -1.5 * r_s * h2 / r5;
    let nu = dir.u + ds * (k * pos.x);
    let nv = dir.v + ds * (k * pos.y);
    let nw = dir.w + ds * (k * pos.z);
    Direction::new(nu, nv, nw)
}

// - scattering and sky section                                                       - //

/// Samples a scattered unit direction from the Henyey-Greenstein phase
/// function with asymmetry parameter `g in (-1, 1)` and uniform draws
/// `xi1, xi2 in [0, 1)`.
///
/// Uses a pole-safe orthonormal basis (`|w| > 0.999999`) so axial rays
/// (`w = ±1`) never divide by zero. Bit-identical to `kernels/grrt_woodcock.cu`.
///
/// # Errors
///
/// Returns [`McError::Geometry`] if the rotated direction cannot be normalized.
#[inline]
pub fn sample_henyey_greenstein(
    dir: &Direction,
    g: f64,
    xi1: f64,
    xi2: f64,
) -> Result<Direction, McError> {
    let cos_theta = if g.abs() < 1e-6 {
        1.0 - 2.0 * xi1
    } else {
        let g2 = g * g;
        let sq = (1.0 - g2) / (1.0 - g + 2.0 * g * xi1);
        let raw = (1.0 + g2 - sq * sq) / (2.0 * g);
        raw.clamp(-1.0, 1.0)
    };
    let sin2 = 1.0 - cos_theta * cos_theta;
    let sin_theta = if sin2 > 0.0 { sin2.sqrt() } else { 0.0 };
    let phi = TAU * xi2;
    let cos_phi = phi.cos();
    let sin_phi = phi.sin();

    let (nu, nv, nw) = if dir.w.abs() > 0.999_999 {
        let sign_w = if dir.w >= 0.0 { 1.0 } else { -1.0 };
        (sin_theta * cos_phi, sin_theta * sin_phi, sign_w * cos_theta)
    } else {
        let s_xy2 = 1.0 - dir.w * dir.w;
        let s_xy = s_xy2.sqrt();
        let inv_s = 1.0 / s_xy;
        let a = sin_theta * cos_phi;
        let b = sin_theta * sin_phi;
        let nu = dir.u * cos_theta + (dir.u * dir.w * a - dir.v * b) * inv_s;
        let nv = dir.v * cos_theta + (dir.v * dir.w * a + dir.u * b) * inv_s;
        let nw = dir.w * cos_theta - s_xy * a;
        (nu, nv, nw)
    };
    Direction::new(nu, nv, nw)
}

/// Mixes a 64-bit star-cell hash with the canonical `SplitMix64` finalizer.
#[inline]
#[must_use]
fn star_splitmix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Converts a 64-bit hash word into a uniform `f64` in `[0.0, 1.0)`.
#[inline]
#[must_use]
fn star_u01(word: u64) -> f64 {
    f64::from_bits(0x3FF0_0000_0000_0000_u64 + (word / 4096)) - 1.0
}

/// Maps `t` in `[0, grid_n]` to `(cell_index, frac)` with zero `as` casts.
#[inline]
#[must_use]
fn star_cell_coord(t: f64, grid_n: u32) -> (u32, f64) {
    let mut lo = 0_u32;
    let mut hi = grid_n;
    while lo + 1 < hi {
        let mid = u32::midpoint(lo, hi);
        if t >= f64::from(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo, t - f64::from(lo))
}

/// Projects a unit direction onto a cube face `(face, u_f, v_f)` in `[-1, 1]^2`.
#[inline]
#[must_use]
pub fn cubemap_project(du: f64, dv: f64, dw: f64) -> (u64, f64, f64) {
    let au = du.abs();
    let av = dv.abs();
    let aw = dw.abs();
    if au >= av && au >= aw {
        let inv = if au > 0.0 { 1.0 / au } else { 0.0 };
        if du >= 0.0 {
            (0, dv * inv, dw * inv)
        } else {
            (1, -dv * inv, dw * inv)
        }
    } else if av >= aw {
        let inv = if av > 0.0 { 1.0 / av } else { 0.0 };
        if dv >= 0.0 {
            (2, du * inv, dw * inv)
        } else {
            (3, -du * inv, dw * inv)
        }
    } else {
        let inv = if aw > 0.0 { 1.0 / aw } else { 0.0 };
        if dw >= 0.0 {
            (4, du * inv, dv * inv)
        } else {
            (5, -du * inv, dv * inv)
        }
    }
}

/// Smooth Hermite interpolation matching CUDA `astro_smoothstep`.
#[inline]
#[must_use]
fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Converts a shifted floor coordinate into `(idx, frac)` with zero `as` casts
/// via exact IEEE-754 `2^52` integer-bias extraction.
#[inline]
#[must_use]
fn noise_cell_coord(v: f64) -> (u32, f64) {
    let t = (v + 32_768.0).clamp(0.0, 65_534.0);
    let fl = t.floor();
    let frac = t - fl;
    let biased = fl + 4_503_599_627_370_496.0_f64;
    let idx = u32::try_from(biased.to_bits() & 0xFFFF_u64).unwrap_or(0);
    (idx, frac)
}

/// Hashes one 3D integer lattice corner `(ix, iy, iz, seed)` to `[0, 1)`.
#[inline]
#[must_use]
fn hash_corner_3d(ix: u32, iy: u32, iz: u32, seed: u64) -> f64 {
    let h = u64::from(ix).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ u64::from(iy).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ u64::from(iz).wrapping_mul(0x94D0_49BB_1331_11EB)
        ^ seed;
    star_u01(star_splitmix64(h))
}

/// Bit-exact 3D smoothstep value noise bounded strictly in `[0.0, 1.0]`.
#[inline]
#[must_use]
pub(crate) fn value_noise_3d(x: f64, y: f64, z: f64, seed: u64) -> f64 {
    let (ix, fx) = noise_cell_coord(x);
    let (iy, fy) = noise_cell_coord(y);
    let (iz, fz) = noise_cell_coord(z);
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let uz = fz * fz * (3.0 - 2.0 * fz);

    let mut acc_z = 0.0;
    for dz in 0_u32..2_u32 {
        let wz = if dz == 0 { 1.0 - uz } else { uz };
        let mut acc_y = 0.0;
        for dy in 0_u32..2_u32 {
            let wy = if dy == 0 { 1.0 - uy } else { uy };
            let c0 = hash_corner_3d(ix, iy + dy, iz + dz, seed);
            let c1 = hash_corner_3d(ix + 1, iy + dy, iz + dz, seed);
            let lx = c0 + (c1 - c0) * ux;
            acc_y += wy * lx;
        }
        acc_z += wz * acc_y;
    }
    acc_z.clamp(0.0, 1.0)
}

/// Normalized multi-octave 3D fBm value noise bounded in `[0.0, 1.0]`.
#[inline]
#[must_use]
pub(crate) fn fbm_3d(x: f64, y: f64, z: f64, seed: u64, octaves: u32) -> f64 {
    let mut sum = 0.0;
    let mut norm = 0.0;
    let mut amp = 0.5;
    let mut px = x;
    let mut py = y;
    let mut pz = z;
    let mut s = seed;
    let count = octaves.min(4);
    for _ in 0..count {
        sum += amp * value_noise_3d(px, py, pz, s);
        norm += amp;
        px = px * 2.03 + 17.3;
        py = py * 2.03 - 11.7;
        pz = pz * 2.03 + 23.1;
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        amp *= 0.5;
    }
    if norm > 0.0 {
        (sum / norm).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Unprojects cube-map coordinates `(face, u_f, v_f)` onto a unit 3D vector.
#[inline]
#[must_use]
fn cubemap_unproject(face: u64, u_f: f64, v_f: f64) -> [f64; 3] {
    let (x, y, z) = match face {
        0 => (1.0, u_f, v_f),
        1 => (-1.0, -u_f, v_f),
        2 => (u_f, 1.0, v_f),
        3 => (-u_f, -1.0, v_f),
        4 => (u_f, v_f, 1.0),
        _ => (-u_f, v_f, -1.0),
    };
    let inv = 1.0 / (x * x + y * y + z * z).sqrt();
    [x * inv, y * inv, z * inv]
}

/// Realistic 6-band Planckian O/B/A/F/G/K/M stellar chromaticity ramp.
#[inline]
#[must_use]
fn star_spectral_rgb(tint: f64) -> [f64; 3] {
    if tint < 0.06 {
        [0.66, 0.80, 1.00]
    } else if tint < 0.20 {
        [0.88, 0.93, 1.00]
    } else if tint < 0.42 {
        [1.00, 0.97, 0.90]
    } else if tint < 0.66 {
        [1.00, 0.91, 0.74]
    } else if tint < 0.86 {
        [1.00, 0.76, 0.48]
    } else {
        [1.00, 0.52, 0.30]
    }
}

/// Evaluates one deterministic 3x3-neighbor cube-map star catalog layer using
/// exact 3D spherical chord distance (zero corner distortion or border clipping).
#[inline]
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors astro_cubemap_star_layer scalar signature bit-for-bit"
)]
fn eval_cubemap_star_layer(
    du: f64,
    dv: f64,
    dw: f64,
    face: u64,
    u_f: f64,
    v_f: f64,
    grid_n: u32,
    seed: u64,
    prob_thresh: f64,
    r_core: f64,
    cutoff_ch2: f64,
    bright_base: f64,
    bright_span: f64,
    mag_power: u32,
    halo_strength: f64,
    margin: f64,
) -> [f64; 3] {
    let gn_f = f64::from(grid_n);
    let fu = f64::midpoint(u_f, 1.0) * gn_f;
    let fv = f64::midpoint(v_f, 1.0) * gn_f;
    let (ix0, _) = star_cell_coord(fu, grid_n);
    let (iy0, _) = star_cell_coord(fv, grid_n);
    let span = 1.0 - 2.0 * margin;
    let inv_c2 = 1.0 / (r_core * r_core);
    let inv_h2 = 1.0 / (1.3e-3 * 1.3e-3);
    let mut out = [0.0, 0.0, 0.0];

    for oy in 0_u32..3_u32 {
        if (oy == 0 && iy0 == 0) || (oy == 2 && iy0 + 1 >= grid_n) {
            continue;
        }
        let iy = iy0 + oy - 1;
        for ox in 0_u32..3_u32 {
            if (ox == 0 && ix0 == 0) || (ox == 2 && ix0 + 1 >= grid_n) {
                continue;
            }
            let ix = ix0 + ox - 1;
            let key = (face << 40) ^ (u64::from(ix) << 20) ^ u64::from(iy) ^ seed;
            let h0 = star_splitmix64(key);
            if star_u01(h0) >= prob_thresh {
                continue;
            }
            let h1 = star_splitmix64(key.wrapping_add(0x9E37_79B9_7F4A_7C15));
            let h2 = star_splitmix64(key.wrapping_add(0x3C6E_F372_FE94_F82A));
            let cx = margin + span * star_u01(h1);
            let cy = margin + span * star_u01(h2);
            let su = 2.0 * (f64::from(ix) + cx) / gn_f - 1.0;
            let sv = 2.0 * (f64::from(iy) + cy) / gn_f - 1.0;
            let sdir = cubemap_unproject(face, su, sv);
            let dx = du - sdir[0];
            let dy = dv - sdir[1];
            let dz = dw - sdir[2];
            let ch2 = dx * dx + dy * dy + dz * dz;
            if ch2 >= cutoff_ch2 {
                continue;
            }
            let h3 = star_splitmix64(key.wrapping_add(0xDA86_6D2B_7DE0_743F));
            let mu = star_u01(h3);
            let mpow = match mag_power {
                2 => mu * mu,
                3 => mu * mu * mu,
                _ => {
                    let m2 = mu * mu;
                    m2 * m2
                }
            };
            let mag = bright_base + bright_span * mpow;
            let core = (-ch2 * inv_c2).exp();
            let halo = if halo_strength > 0.0 {
                halo_strength * (-ch2 * inv_h2).exp()
            } else {
                0.0
            };
            let w = mag * (core + halo);
            let tint = star_u01(star_splitmix64(h3));
            let rgb = star_spectral_rgb(tint);
            out[0] += w * rgb[0];
            out[1] += w * rgb[1];
            out[2] += w * rgb[2];
        }
    }
    out
}

/// Evaluates sparse distant elliptical and spiral background galaxies that
/// naturally shear into curved Einstein arcs near the photon sphere.
#[inline]
#[must_use]
#[allow(
    clippy::imprecise_flops,
    reason = "matches CUDA astro_sqrt(a*a + b*b) bit-for-bit for 0-ULP parity"
)]
fn eval_cubemap_galaxy_layer(
    du: f64,
    dv: f64,
    dw: f64,
    face: u64,
    u_f: f64,
    v_f: f64,
) -> [f64; 3] {
    let grid_n = 32_u32;
    let gn_f = f64::from(grid_n);
    let fu = f64::midpoint(u_f, 1.0) * gn_f;
    let fv = f64::midpoint(v_f, 1.0) * gn_f;
    let (ix0, _) = star_cell_coord(fu, grid_n);
    let (iy0, _) = star_cell_coord(fv, grid_n);
    let seed = 0x4741_4C41_5859_3031_u64;
    let margin = 0.22;
    let span = 1.0 - 2.0 * margin;
    let mut out = [0.0, 0.0, 0.0];

    for oy in 0_u32..3_u32 {
        if (oy == 0 && iy0 == 0) || (oy == 2 && iy0 + 1 >= grid_n) {
            continue;
        }
        let iy = iy0 + oy - 1;
        for ox in 0_u32..3_u32 {
            if (ox == 0 && ix0 == 0) || (ox == 2 && ix0 + 1 >= grid_n) {
                continue;
            }
            let ix = ix0 + ox - 1;
            let key = (face << 40) ^ (u64::from(ix) << 20) ^ u64::from(iy) ^ seed;
            let h0 = star_splitmix64(key);
            if star_u01(h0) >= 0.055 {
                continue;
            }
            let h1 = star_splitmix64(key.wrapping_add(0x9E37_79B9_7F4A_7C15));
            let h2 = star_splitmix64(key.wrapping_add(0x3C6E_F372_FE94_F82A));
            let cx = margin + span * star_u01(h1);
            let cy = margin + span * star_u01(h2);
            let su = 2.0 * (f64::from(ix) + cx) / gn_f - 1.0;
            let sv = 2.0 * (f64::from(iy) + cy) / gn_f - 1.0;
            let gdir = cubemap_unproject(face, su, sv);
            let dx = du - gdir[0];
            let dy = dv - gdir[1];
            let dz = dw - gdir[2];
            let ch2 = dx * dx + dy * dy + dz * dz;
            if ch2 >= 3.7e-5 {
                continue;
            }

            let h3 = star_splitmix64(key.wrapping_add(0xDA86_6D2B_7DE0_743F));
            let h4 = star_splitmix64(h3);
            let h5 = star_splitmix64(h4);
            let r_gal = 6.5e-4 + 7.0e-4 * star_u01(h3);
            let q = 0.26 + 0.42 * star_u01(h4);
            let ang = TAU * star_u01(h5);
            let ca = ang.cos();
            let sa = ang.sin();

            // Pole-safe tangent basis at galaxy center.
            let (t1x, t1y, t1z) = if gdir[1].abs() < 0.9 {
                let bx = -gdir[2];
                let bz = gdir[0];
                let inv = 1.0 / (bx * bx + bz * bz).sqrt();
                (bx * inv, 0.0, bz * inv)
            } else {
                let by = gdir[2];
                let bz = -gdir[1];
                let inv = 1.0 / (by * by + bz * bz).sqrt();
                (0.0, by * inv, bz * inv)
            };
            let t2x = gdir[1] * t1z - gdir[2] * t1y;
            let t2y = gdir[2] * t1x - gdir[0] * t1z;
            let t2z = gdir[0] * t1y - gdir[1] * t1x;
            let px = dx * t1x + dy * t1y + dz * t1z;
            let py = dx * t2x + dy * t2y + dz * t2z;
            let rx = px * ca - py * sa;
            let ry = (px * sa + py * ca) / q;
            let r_ell = (rx * rx + ry * ry).sqrt();
            if r_ell > 4.5 * r_gal {
                continue;
            }
            let nr = r_ell / r_gal;
            let prof = 0.35 * (-nr).exp() + 0.65 * (-3.5 * nr).exp();
            let br_u = star_u01(star_splitmix64(h5));
            let mag = (0.16 + 0.24 * br_u * br_u) * prof;
            let is_ellip = star_u01(star_splitmix64(h5.wrapping_add(17))) < 0.55;
            let (cr, cg, cb) = if is_ellip {
                (1.00, 0.86, 0.66)
            } else {
                (0.78, 0.88, 1.00)
            };
            out[0] += mag * cr;
            out[1] += mag * cg;
            out[2] += mag * cb;
        }
    }
    out
}

/// Evaluates the shared deep-space astronomical sky along unit direction
/// `(du, dv, dw)` (used by both black-hole GRRT and Track E star renderers).
#[inline]
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "keeps galactic basis, dust rifts, nebulae, and star layers together"
)]
pub fn background_sky_rgb_xyz(du: f64, dv: f64, dw: f64) -> [f64; 3] {
    // Pre-normalized galactic north pole & bulge center (matches CUDA).
    let gn_x = -0.220_000_000_000_000_03_f64;
    let gn_y = 0.820_000_000_000_000_1_f64;
    let gn_z = 0.528_393_792_544_916_4_f64;
    let gc_x = -0.776_795_870_208_413_8_f64;
    let gc_y = 0.180_388_655_504_417_02_f64;
    let gc_z = -0.603_363_993_781_914_3_f64;

    let glat = du * gn_x + dv * gn_y + dw * gn_z;
    let glat2 = glat * glat;
    let mw_broad = (-16.0 * glat2).exp();
    let mw_core = (-64.0 * glat2).exp();
    let g_dot = (du * gc_x + dv * gc_y + dw * gc_z).clamp(0.0, 1.0);
    let bulge = (-3.2 * (1.0 - g_dot)).exp();

    let c_fbm = fbm_3d(du * 3.4, dv * 3.4, dw * 3.4, 0x4D49_4C4B_5957_4159, 4);
    let d_fbm = fbm_3d(
        du * 7.2 + 0.45 * c_fbm,
        dv * 7.2 - 0.35 * c_fbm,
        dw * 7.2 + 0.25 * c_fbm,
        0x4455_5354_5249_4654,
        4,
    );
    let dust_mask = smoothstep(0.40, 0.68, d_fbm) * (-80.0 * glat2).exp();
    let dust_trans = 1.0 - 0.90 * dust_mask;

    let c_clump = c_fbm * c_fbm * c_fbm;
    let cloud = (0.06 + 1.85 * c_clump) * (0.42 * mw_broad + 0.90 * mw_core);
    let warm_w = bulge;
    let cool_w = 1.0 - 0.55 * bulge;
    let mw_r =
        (0.095 * warm_w + 0.018 * cool_w) * cloud * dust_trans * (1.0 + 0.28 * dust_mask);
    let mw_g = (0.068 * warm_w + 0.032 * cool_w) * cloud * dust_trans;
    let mw_b =
        (0.040 * warm_w + 0.068 * cool_w) * cloud * dust_trans * (1.0 - 0.22 * dust_mask);

    let n_fbm = fbm_3d(
        du * 5.6 - 4.1,
        dv * 5.6 + 2.7,
        dw * 5.6 - 1.9,
        0x4E45_4255_4C41_3031,
        3,
    );
    let h_alpha = smoothstep(0.66, 0.87, n_fbm) * mw_broad * dust_trans;
    let o_iii = smoothstep(0.64, 0.85, 1.0 - n_fbm)
        * smoothstep(0.48, 0.82, c_fbm)
        * mw_broad
        * dust_trans;

    let mut r = 0.00018 + mw_r + 0.052 * h_alpha + 0.010 * o_iii;
    let mut g = 0.00024 + mw_g + 0.012 * h_alpha + 0.028 * o_iii;
    let mut b = 0.00055 + mw_b + 0.020 * h_alpha + 0.055 * o_iii;

    let (face, u_f, v_f) = cubemap_project(du, dv, dw);
    let s0 = eval_cubemap_star_layer(
        du,
        dv,
        dw,
        face,
        u_f,
        v_f,
        48,
        0xA5A5_1234_5678_9ABC,
        0.085,
        2.8e-4,
        1.8e-5,
        0.95,
        5.5,
        4,
        0.055,
        0.22,
    );
    let s1 = eval_cubemap_star_layer(
        du,
        dv,
        dw,
        face,
        u_f,
        v_f,
        128,
        0x5A5A_FEDC_BA98_7654,
        0.16 + 0.14 * mw_broad,
        1.65e-4,
        1.2e-6,
        0.30,
        1.65,
        3,
        0.0,
        0.20,
    );
    let s2 = eval_cubemap_star_layer(
        du,
        dv,
        dw,
        face,
        u_f,
        v_f,
        320,
        0x3C3C_0F0F_1234_5555,
        0.14 + 0.46 * mw_broad,
        1.05e-4,
        4.5e-7,
        0.14,
        0.72,
        3,
        0.0,
        0.22,
    );
    let s3 = eval_cubemap_star_layer(
        du,
        dv,
        dw,
        face,
        u_f,
        v_f,
        768,
        0xC3C3_F0F0_8765_AAAA,
        0.08 + 0.62 * mw_broad,
        5.8e-5,
        1.4e-7,
        0.07,
        0.32,
        2,
        0.0,
        0.25,
    );
    let d1 = 1.0 - 0.55 * dust_mask;
    let d2 = 1.0 - 0.78 * dust_mask;
    let d3 = 1.0 - 0.85 * dust_mask;
    r += s0[0] + d1 * s1[0] + d2 * s2[0] + d3 * s3[0];
    g += s0[1] + d1 * s1[1] + d2 * s2[1] + d3 * s3[1];
    b += s0[2] + d1 * s1[2] + d2 * s2[2] + d3 * s3[2];

    if dust_mask < 0.45 {
        let gal = eval_cubemap_galaxy_layer(du, dv, dw, face, u_f, v_f);
        let g_att = 1.0 - dust_mask / 0.45;
        r += g_att * gal[0];
        g += g_att * gal[1];
        b += g_att * gal[2];
    }
    [r, g, b]
}

/// Realistic deterministic deep-space astronomical sky along `dir`:
/// tilted Milky Way star clouds, warm galactic bulge, Great Rift dark dust
/// absorption lanes, subtle H-alpha/O-III nebulae, 4-layer exact-chord
/// cube-map pinpoint star catalog (O/B/A/F/G/K/M), and sparse distant
/// background galaxies that lens into Einstein arcs.
#[inline]
#[must_use]
pub fn background_sky_rgb(dir: &Direction) -> [f64; 3] {
    background_sky_rgb_xyz(dir.u, dir.v, dir.w)
}

// - cosmological lensing section                                                     - //

/// Thin-lens point-mass (Schwarzschild) gravitational lens parameterized by
/// angular Einstein radius `theta_e` (radians or arcseconds).
///
/// Governed by the lens equation `beta = theta - alpha(theta)` with
/// `alpha(theta) = theta_e^2 * theta / |theta|^2`.
#[derive(Debug, Clone, Copy)]
pub struct PointMassLens {
    /// Angular Einstein radius `theta_e > 0`.
    theta_e: f64,
}

impl PointMassLens {
    /// Constructs a validated point-mass cosmological lens.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Geometry`] when `theta_e` is non-finite or `<= 0`.
    pub fn new(theta_e: f64) -> Result<Self, McError> {
        if !theta_e.is_finite() || theta_e <= 0.0 {
            return Err(McError::Geometry(
                "Einstein radius theta_e must be finite and positive".into(),
            ));
        }
        Ok(Self { theta_e })
    }

    /// Angular Einstein radius `theta_e`.
    #[inline]
    #[must_use]
    pub fn theta_e(&self) -> f64 {
        self.theta_e
    }

    /// Reduced deflection vector `alpha(theta)` at image-plane position
    /// `(theta_x, theta_y)`.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Geometry`] on non-finite inputs or at the exact
    /// lens singularity `|theta|^2 <= 1e-30`.
    pub fn deflection(&self, theta_x: f64, theta_y: f64) -> Result<[f64; 2], McError> {
        if !theta_x.is_finite() || !theta_y.is_finite() {
            return Err(McError::Geometry(
                "lens image-plane coordinates must be finite".into(),
            ));
        }
        let r2 = theta_x * theta_x + theta_y * theta_y;
        if r2 <= 1e-30 {
            return Err(McError::Geometry(
                "point-mass deflection singular at origin".into(),
            ));
        }
        let factor = (self.theta_e * self.theta_e) / r2;
        Ok([factor * theta_x, factor * theta_y])
    }

    /// Analytic primary (`theta_+ > 0`) and secondary (`theta_- < 0`) radial
    /// image positions for an aligned source at angular separation `beta >= 0`,
    /// along with their signed magnifications `(mu_+, mu_-)`.
    ///
    /// Satisfies Vieta's identity `theta_+ * theta_- = -theta_e^2` and total
    /// unsigned magnification `|mu_+| + |mu_-| = (u^2 + 2) / (u * sqrt(u^2 + 4))`.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Geometry`] when `beta` is non-finite or negative.
    pub fn image_positions_and_magnifications(
        &self,
        beta: f64,
    ) -> Result<([f64; 2], [f64; 2]), McError> {
        if !beta.is_finite() || beta < 0.0 {
            return Err(McError::Geometry(
                "source separation beta must be finite and non-negative".into(),
            ));
        }
        let disc = (beta * beta + 4.0 * self.theta_e * self.theta_e).sqrt();
        let theta_plus = f64::midpoint(beta, disc);
        let theta_minus = 0.5 * (beta - disc);
        let u = beta / self.theta_e;
        let (mu_plus, mu_minus) = if u <= 1e-12 {
            (f64::INFINITY, f64::NEG_INFINITY)
        } else {
            let root = (u * u + 4.0).sqrt();
            let mu_tot = (u * u + 2.0) / (u * root);
            (f64::midpoint(mu_tot, 1.0), 0.5 * (1.0 - mu_tot))
        };
        Ok(([theta_plus, theta_minus], [mu_plus, mu_minus]))
    }
}

/// Singular Isothermal Sphere (SIS) cosmological dark-matter halo lens
/// characterized by Einstein radius `theta_e = 4 pi (sigma_v / c)^2 D_ls / D_s`.
///
/// Produces a constant-magnitude radial deflection `|alpha(theta)| = theta_e`
/// and identical surface convergence and shear `kappa(r) = gamma(r) = theta_e / (2 r)`.
#[derive(Debug, Clone, Copy)]
pub struct SisHaloLens {
    /// Angular Einstein radius `theta_e > 0`.
    theta_e: f64,
}

impl SisHaloLens {
    /// Constructs a validated SIS dark-matter halo lens.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Geometry`] when `theta_e` is non-finite or `<= 0`.
    pub fn new(theta_e: f64) -> Result<Self, McError> {
        if !theta_e.is_finite() || theta_e <= 0.0 {
            return Err(McError::Geometry(
                "SIS Einstein radius theta_e must be finite and positive".into(),
            ));
        }
        Ok(Self { theta_e })
    }

    /// Reduced deflection vector `alpha(theta) = theta_e * theta / |theta|`.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Geometry`] on non-finite coordinates or at the
    /// singular halo cusp `|theta| <= 1e-15`.
    pub fn deflection(&self, theta_x: f64, theta_y: f64) -> Result<[f64; 2], McError> {
        if !theta_x.is_finite() || !theta_y.is_finite() {
            return Err(McError::Geometry("SIS coordinates must be finite".into()));
        }
        let r2 = theta_x * theta_x + theta_y * theta_y;
        let r = r2.sqrt();
        if r <= 1e-15 {
            return Err(McError::Geometry(
                "SIS halo deflection singular at cusp".into(),
            ));
        }
        let scale = self.theta_e / r;
        Ok([scale * theta_x, scale * theta_y])
    }

    /// Dimensionless surface mass convergence `kappa(r) = theta_e / (2 r)`.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Geometry`] when `r` is non-finite or `<= 0`.
    pub fn convergence(&self, r: f64) -> Result<f64, McError> {
        if !r.is_finite() || r <= 0.0 {
            return Err(McError::Geometry(
                "SIS radius r must be finite and positive".into(),
            ));
        }
        Ok(self.theta_e / (2.0 * r))
    }

    /// Tangential shear magnitude `gamma(r) = theta_e / (2 r)` (equals
    /// [`Self::convergence`] identically for an SIS profile).
    ///
    /// # Errors
    ///
    /// Returns [`McError::Geometry`] when `r` is non-finite or `<= 0`.
    pub fn shear_magnitude(&self, r: f64) -> Result<f64, McError> {
        self.convergence(r)
    }
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schwarzschild_photon_sphere_deflection_matches_circular_orbit()
    -> Result<(), McError> {
        let metric = SchwarzschildMetric::new(2.0)?;
        let r_ph = metric.photon_sphere_radius();
        // Tangential photon at r = 1.5 * r_s = 3.0 experiences inward
        // centripetal acceleration a_r = -1 / r_ph = -1/3.
        let pos = Point::new(r_ph, 0.0, 0.0);
        let dir = Direction::new(0.0, 0.0, 1.0)?;
        let ds = 1e-4;
        let bent = bend_null_geodesic_direction(&pos, &dir, metric.r_s(), ds)?;
        let expected_du = -ds / r_ph;
        assert!((bent.u - expected_du).abs() < 1e-10);
        let norm2 = bent.u * bent.u + bent.v * bent.v + bent.w * bent.w;
        assert!((norm2 - 1.0).abs() < 1e-14);
        Ok(())
    }

    #[test]
    fn henyey_greenstein_pole_safe_preserves_unit_norm() -> Result<(), McError> {
        let poles = [
            Direction::new(0.0, 0.0, 1.0)?,
            Direction::new(0.0, 0.0, -1.0)?,
            Direction::new(0.3, -0.4, 0.866_025_403_784_438_6)?,
        ];
        for dir in &poles {
            for g in [-0.7, 0.0, 0.65] {
                for xi1 in [0.0, 0.25, 0.5, 0.99] {
                    for xi2 in [0.0, 0.37, 0.91] {
                        let out = sample_henyey_greenstein(dir, g, xi1, xi2)?;
                        let norm2 = out.u * out.u + out.v * out.v + out.w * out.w;
                        assert!((norm2 - 1.0).abs() < 1e-12);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn point_mass_lens_satisfies_vieta_and_einstein_ring() -> Result<(), McError> {
        let lens = PointMassLens::new(1.5)?;
        // On the Einstein ring |theta| = theta_e, deflection maps back to beta = 0.
        let alpha = lens.deflection(1.5, 0.0)?;
        assert!((1.5 - alpha[0]).abs() < 1e-14);
        assert!(alpha[1].abs() < 1e-14);

        let ([tp, tm], [mup, mum]) = lens.image_positions_and_magnifications(0.75)?;
        assert!((tp * tm + 1.5 * 1.5).abs() < 1e-12);
        assert!(mup > 1.0 && mum < 0.0);
        // Signed magnifications sum to +1; unsigned magnifications sum to
        // (u^2 + 2) / (u * sqrt(u^2 + 4)).
        let u: f64 = 0.75 / 1.5;
        let expected_tot = (u * u + 2.0) / (u * (u * u + 4.0).sqrt());
        assert!(((mup + mum) - 1.0).abs() < 1e-12);
        assert!(((mup.abs() + mum.abs()) - expected_tot).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn sis_halo_lens_deflection_convergence_and_shear() -> Result<(), McError> {
        let halo = SisHaloLens::new(2.4)?;
        let alpha = halo.deflection(3.0, 4.0)?;
        let mag = alpha[0].hypot(alpha[1]);
        assert!((mag - 2.4).abs() < 1e-14);
        let kappa = halo.convergence(1.2)?;
        let gamma = halo.shear_magnitude(1.2)?;
        assert!((kappa - 1.0).abs() < 1e-14);
        assert!((kappa - gamma).abs() < 1e-14);
        Ok(())
    }
}
