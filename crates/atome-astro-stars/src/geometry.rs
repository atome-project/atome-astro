// SPDX-License-Identifier: MIT

//! # Shared Track E geometry, spherical shells, and Roman 12-point PSF
//!
//! Reusable primitives for oblate millisecond pulsars (`AlGendy & Morsink`),
//! radial spherical-shell stellar atmospheres & supernova ejecta, deep-field
//! background skies, and the Nancy Grace Roman Space Telescope (WFI) 12-point
//! diffraction pattern matching `kernels/stars_rt.cu` bit-for-bit.

use std::sync::atomic::{AtomicUsize, Ordering};

use atome_astro_kernel::checked_shell_index;
use atome_astro_rt::metric::background_sky_rgb_xyz;
use atome_astro_rt::ppm::{HdrImage, f64_to_f32, parallel_chunks_worksteal};

// - constants section                                                                - //

/// Exact 6 non-parallel V-paired strut axes for the Nancy Grace Roman WFI PSF.
/// Angles: `[21, 39, 81, 99, 141, 159]` degrees (12 distinct spikes).
pub const ROMAN_AXES_6: [[f64; 2]; 6] = [
    [0.933_580_426_497_201_7, 0.358_367_949_545_300_3],
    [0.777_145_961_456_970_9, 0.629_320_391_049_837_5],
    [0.156_434_465_040_230_9, 0.987_688_340_595_137_8],
    [-0.156_434_465_040_230_9, 0.987_688_340_595_137_8],
    [-0.777_145_961_456_970_9, 0.629_320_391_049_837_5],
    [-0.933_580_426_497_201_7, 0.358_367_949_545_300_3],
];

// - vector helpers section                                                           - //

/// Dot product of two 3-vectors.
#[inline]
#[must_use]
pub fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Cross product of two 3-vectors.
#[inline]
#[must_use]
pub fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Normalizes a 3-vector with safe zero guard.
#[inline]
#[must_use]
pub fn norm3(v: [f64; 3]) -> [f64; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l > 1.0e-15 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// Deterministic `SplitMix64` hash mixer returning a uniform float in `[0, 1)`.
#[inline]
#[must_use]
pub fn hash_u01(mut x: u64) -> f64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x = x ^ (x >> 31);
    let top = u32::try_from(x >> 40).unwrap_or(0);
    f64::from(top) * (1.0 / 16_777_216.0)
}

/// Simple deterministic sinusoidal pseudo-noise in `[-1, 1]`.
#[inline]
#[must_use]
pub fn trig_fbm3(x: f64, y: f64, z: f64) -> f64 {
    let a = (x * 1.7 + y * 2.3 - z * 1.9).sin() * (z * 1.5 - x * 2.1 + y * 0.8).cos();
    let b = (x * 3.9 - y * 3.1 + z * 4.3).sin() * (y * 3.7 + z * 2.9 + x * 1.3).cos();
    let c = (x * 7.8 + y * 8.2 - z * 7.1).sin() * (z * 8.5 - x * 6.9 - y * 3.2).cos();
    0.55 * a + 0.30 * b + 0.15 * c
}

/// Pure-hash canonical lattice value in `[0, 1)` for exact IEEE-754 integer doubles.
#[inline]
#[must_use]
fn hash_f64_lattice(fx: f64, fy: f64, fz: f64) -> f64 {
    let bx = (fx + 0.0).to_bits();
    let by = (fy + 0.0).to_bits();
    let bz = (fz + 0.0).to_bits();
    let mut h = bx.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ by.wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ bz.wrapping_mul(0x94D0_49BB_1331_11EB);
    h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h = h ^ (h >> 31);
    let top = u32::try_from(h >> 40).unwrap_or(0);
    f64::from(top) * (1.0 / 16_777_216.0)
}

/// Smooth trilinear 3D value noise in `[0, 1)` (organic, zero grid banding).
///
/// Lattice hash outputs are exact 24-bit mantissa values, so interpolating
/// with `f32` keeps exact CPU/GPU parity while boosting FP32 throughput.
#[inline]
#[must_use]
pub fn vnoise3(x: f64, y: f64, z: f64) -> f64 {
    let ix = x.floor();
    let iy = y.floor();
    let iz = z.floor();
    let fx = f64_to_f32(x - ix);
    let fy = f64_to_f32(y - iy);
    let fz = f64_to_f32(z - iz);
    let ux = fx * fx * (3.0_f32 - 2.0_f32 * fx);
    let uy = fy * fy * (3.0_f32 - 2.0_f32 * fy);
    let uz = fz * fz * (3.0_f32 - 2.0_f32 * fz);
    let ix1 = ix + 1.0;
    let iy1 = iy + 1.0;
    let iz1 = iz + 1.0;
    let c000 = f64_to_f32(hash_f64_lattice(ix, iy, iz));
    let c100 = f64_to_f32(hash_f64_lattice(ix1, iy, iz));
    let c010 = f64_to_f32(hash_f64_lattice(ix, iy1, iz));
    let c110 = f64_to_f32(hash_f64_lattice(ix1, iy1, iz));
    let c001 = f64_to_f32(hash_f64_lattice(ix, iy, iz1));
    let c101 = f64_to_f32(hash_f64_lattice(ix1, iy, iz1));
    let c011 = f64_to_f32(hash_f64_lattice(ix, iy1, iz1));
    let c111 = f64_to_f32(hash_f64_lattice(ix1, iy1, iz1));
    let x00 = c000 + (c100 - c000) * ux;
    let x10 = c010 + (c110 - c010) * ux;
    let x01 = c001 + (c101 - c001) * ux;
    let x11 = c011 + (c111 - c011) * ux;
    let y0 = x00 + (x10 - x00) * uy;
    let y1 = x01 + (x11 - x01) * uy;
    f64::from(y0 + (y1 - y0) * uz)
}

/// Three-octave organic domain-shifted value-noise fBM in `[-1, 1]`.
#[inline]
#[must_use]
pub fn fbm_vnoise3(x: f64, y: f64, z: f64) -> f64 {
    let n1 = vnoise3(x, y, z);
    let n2 = vnoise3(x * 2.03 + 7.1, y * 2.03 - 3.7, z * 2.03 + 5.3);
    let n3 = vnoise3(x * 4.11 - 2.9, y * 4.11 + 8.3, z * 4.11 - 4.7);
    (0.56 * n1 + 0.30 * n2 + 0.14 * n3) * 2.0 - 1.0
}

/// Six-octave domain-shifted value-noise fBM in `[-1, 1]` for crisp 4K/18K
/// micro-granulation, crustal bands, and shock filaments.
#[inline]
#[must_use]
pub fn fbm_vnoise3_fine(x: f64, y: f64, z: f64) -> f64 {
    let base = fbm_vnoise3(x, y, z);
    let hi = fbm_vnoise3(x * 7.85 + 11.4, y * 7.85 - 6.8, z * 7.85 + 3.9);
    (base + 0.24 * hi) / 1.24
}

/// Evaluates a warm-to-blue Planckian display tint for temperatures in Kelvin.
#[inline]
#[must_use]
pub fn star_blackbody_tint(temp_k: f64) -> [f64; 3] {
    let t = temp_k.clamp(1_200.0, 80_000.0) * 0.01;
    let r = if t <= 66.0 {
        1.0
    } else {
        let u = (t - 60.0).max(1.0);
        (1.292_936_186 * (u.ln() * -0.133_204_759_2).exp()).clamp(0.0, 1.0)
    };
    let g = if t <= 66.0 {
        (0.390_081_578 * t.ln() - 0.631_841_444).clamp(0.0, 1.0)
    } else {
        let u = (t - 60.0).max(1.0);
        (1.129_890_861 * (u.ln() * -0.075_514_849_2).exp()).clamp(0.0, 1.0)
    };
    let b = if t >= 66.0 {
        1.0
    } else if t <= 19.0 {
        0.0
    } else {
        (0.543_206_789 * (t - 10.0).ln() - 1.196_254_089).clamp(0.0, 1.0)
    };
    [r, g, b]
}

// - oblate surface section                                                           - //

/// Hit record returned by [`OblateSurface::intersect_ray`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OblateHit {
    /// Positive ray distance to the nearest intersection.
    pub t: f64,
    /// Hit point in surface-centered coordinates.
    pub pos: [f64; 3],
    /// Unit outward surface normal at `pos`.
    pub normal: [f64; 3],
}

/// Axisymmetric oblate spheroid `(x^2 + y^2)/r_eq^2 + z^2/r_pol^2 = 1`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OblateSurface {
    /// Equatorial radius (`> 0`).
    pub r_eq: f64,
    /// Polar radius (`0 < r_pol <= r_eq`).
    pub r_pol: f64,
}

impl OblateSurface {
    /// Computes the `AlGendy` & Morsink (2014) rotationally flattened neutron-star
    /// surface for mass `mass_msun`, equatorial radius `r_eq_km`, and `spin_hz`.
    #[must_use]
    pub fn algendy_morsink_oblate(mass_msun: f64, r_eq_km: f64, spin_hz: f64) -> Self {
        let g_msun_c2_km = 1.476_625;
        let r_eq = r_eq_km.max(1.0);
        let x_comp = (g_msun_c2_km * mass_msun.max(0.1)) / r_eq;
        let c_km_s = 299_792.458;
        let omega = std::f64::consts::TAU * spin_hz.abs();
        let omega_bar2 = (omega * omega * r_eq * r_eq * r_eq)
            / (g_msun_c2_km * mass_msun.max(0.1) * c_km_s * c_km_s);
        let o2 = (-0.788 + 1.030 * x_comp) * omega_bar2;
        let ratio = (1.0 + o2).clamp(0.65, 1.0);
        Self {
            r_eq,
            r_pol: r_eq * ratio,
        }
    }

    /// Exact ray–oblate-spheroid intersection returning the nearest forward hit.
    #[must_use]
    pub fn intersect_ray(&self, origin: [f64; 3], dir: [f64; 3]) -> Option<OblateHit> {
        if !self.r_eq.is_finite()
            || !self.r_pol.is_finite()
            || self.r_eq <= 0.0
            || self.r_pol <= 0.0
        {
            return None;
        }
        let inv_re2 = 1.0 / (self.r_eq * self.r_eq);
        let inv_rp2 = 1.0 / (self.r_pol * self.r_pol);
        let a = (dir[0] * dir[0] + dir[1] * dir[1]) * inv_re2 + dir[2] * dir[2] * inv_rp2;
        let b = (origin[0] * dir[0] + origin[1] * dir[1]) * inv_re2
            + origin[2] * dir[2] * inv_rp2;
        let c = (origin[0] * origin[0] + origin[1] * origin[1]) * inv_re2
            + origin[2] * origin[2] * inv_rp2
            - 1.0;
        if a <= 0.0 || !a.is_finite() || !b.is_finite() || !c.is_finite() {
            return None;
        }
        let disc = b.mul_add(b, -(a * c));
        if disc < 0.0 || !disc.is_finite() {
            return None;
        }
        let sd = disc.sqrt();
        let t0 = (-b - sd) / a;
        let t1 = (-b + sd) / a;
        let t = if t0 >= 0.0 {
            t0
        } else if t1 >= 0.0 {
            t1
        } else {
            return None;
        };
        let pos = [
            origin[0] + t * dir[0],
            origin[1] + t * dir[1],
            origin[2] + t * dir[2],
        ];
        let normal = norm3([pos[0] * inv_re2, pos[1] * inv_re2, pos[2] * inv_rp2]);
        Some(OblateHit { t, pos, normal })
    }
}

// - spherical shell profile section                                                  - //

/// Concentric 1D spherical shell table shared by stellar atmospheres (E3) and
/// homologous supernova ejecta (E4).
#[derive(Debug, Clone)]
pub struct SphericalShellProfile {
    /// Strictly increasing shell outer radii (`len == n_shells`).
    pub r_edges: Vec<f64>,
    /// Representative shell temperature in Kelvin (`len == n_shells`).
    pub temp_k: Vec<f64>,
    /// Shell mass density in CGS (`len == n_shells`).
    pub rho: Vec<f64>,
    /// Shell Rosseland/continuum opacity in `cm^2/g` (`len == n_shells`).
    pub kappa: Vec<f64>,
}

impl SphericalShellProfile {
    /// Returns the checked shell index containing radius `r`, if any.
    #[must_use]
    pub fn find_shell(&self, r: f64) -> Option<usize> {
        let n = self.r_edges.len();
        for idx in 0..n {
            if let Some(i) = checked_shell_index(idx, n)
                && let Some(&r_out) = self.r_edges.get(i)
                && r <= r_out
            {
                return Some(i);
            }
        }
        None
    }

    /// Computes total radial optical depth `tau` from shell `i_start` outward.
    #[must_use]
    pub fn radial_tau_from(&self, r_start: f64) -> f64 {
        let n = self.r_edges.len();
        let mut tau = 0.0_f64;
        let mut r_prev = r_start.max(0.0);
        for idx in 0..n {
            if let Some(i) = checked_shell_index(idx, n)
                && let (Some(&r_out), Some(&rho), Some(&kap)) =
                    (self.r_edges.get(i), self.rho.get(i), self.kappa.get(i))
                && r_out > r_prev
            {
                let dr = r_out - r_prev;
                tau += (rho * kap).max(0.0) * dr;
                r_prev = r_out;
            }
        }
        tau
    }
}

/// Samples a packed stride-8 radial shell table `[r_norm, v0..v6]` via linear
/// interpolation with endpoint clamping (exact `0`-ULP mirror of
/// `s_sample_shell8` in `stars_rt.cu`).
#[must_use]
pub fn sample_shell_table_8(tbl: &[f64], n_shells: u32, rn: f64) -> [f64; 7] {
    let mut out = [0.0_f64; 7];
    let n = usize::try_from(n_shells).unwrap_or(0);
    if n == 0 || tbl.len() < n.saturating_mul(8) {
        return out;
    }
    let last = n - 1;
    let r_first = tbl.first().copied().unwrap_or(0.0);
    let r_last = tbl.get(last.saturating_mul(8)).copied().unwrap_or(1.0);
    if rn <= r_first || n == 1 {
        let base = 0_usize;
        for (j, slot) in out.iter_mut().enumerate() {
            *slot = tbl.get(base + 1 + j).copied().unwrap_or(0.0);
        }
        return out;
    }
    if rn >= r_last {
        let base = last.saturating_mul(8);
        for (j, slot) in out.iter_mut().enumerate() {
            *slot = tbl.get(base + 1 + j).copied().unwrap_or(0.0);
        }
        return out;
    }
    let mut hi = last;
    for idx in 1..n {
        if let Some(i) = checked_shell_index(idx, n)
            && tbl.get(i.saturating_mul(8)).copied().unwrap_or(1.0) >= rn
        {
            hi = i;
            break;
        }
    }
    let lo = hi.saturating_sub(1);
    let b0 = lo.saturating_mul(8);
    let b1 = hi.saturating_mul(8);
    let r0 = tbl.get(b0).copied().unwrap_or(0.0);
    let r1 = tbl.get(b1).copied().unwrap_or(1.0);
    let frac = ((rn - r0) / (r1 - r0).max(1.0e-12)).clamp(0.0, 1.0);
    for (j, slot) in out.iter_mut().enumerate() {
        let v0 = tbl.get(b0 + 1 + j).copied().unwrap_or(0.0);
        let v1 = tbl.get(b1 + 1 + j).copied().unwrap_or(v0);
        *slot = v0 + frac * (v1 - v0);
    }
    out
}

/// Exact ray–sphere outer intersection distance `(t_enter, t_exit)` for a
/// sphere centered at the origin with radius `radius`.
#[inline]
#[must_use]
pub fn intersect_sphere(
    origin: [f64; 3],
    dir: [f64; 3],
    radius: f64,
) -> Option<(f64, f64)> {
    let b = dot3(origin, dir);
    let c = dot3(origin, origin) - radius * radius;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let sd = disc.sqrt();
    let t0 = -b - sd;
    let t1 = -b + sd;
    if t1 <= 0.0 {
        None
    } else {
        Some((t0.max(0.0), t1))
    }
}

// - roman psf and sky background section                                             - //

/// Evaluates the Nancy Grace Roman Space Telescope (WFI) 6-axis (12-spike)
/// diffraction sum at screen offset `(dx, dy)` in pixels.
#[inline]
#[must_use]
pub fn roman_psf_12_axis_sum(dx: f64, dy: f64, spike_w: f64, inv_decay: f64) -> f64 {
    let inv_w2 = 1.0 / (2.0 * spike_w * spike_w).max(1.0e-12);
    let mut sp = 0.0_f64;
    for ax in ROMAN_AXES_6 {
        let along = (dx * ax[0] + dy * ax[1]).abs();
        let perp = (-dx * ax[1] + dy * ax[0]).abs();
        sp += (-perp * perp * inv_w2).exp() * (-along * inv_decay).exp();
    }
    sp
}

/// Evaluates the shared deep-space astronomical sky (`atome_astro_rt::metric`)
/// along unit direction `dir`, plus 2 subtle resolution-proportional corner
/// foreground stars with Nancy Grace Roman 12-point diffraction spikes.
#[must_use]
pub fn stars_sky_and_roman_foreground(
    dir: [f64; 3],
    px: u32,
    py: u32,
    width: u32,
    height: u32,
    _seed: u64,
) -> [f64; 3] {
    let wf = f64::from(width.max(1));
    let hf = f64::from(height.max(1));
    let fx = f64::from(px) + 0.5;
    let fy = f64::from(py) + 0.5;
    let mut out = background_sky_rgb_xyz(dir[0], dir[1], dir[2]);
    // 2 subtle corner foreground stars with Roman 12-point spikes.
    let scale = ((hf / 1_080.0).ln() * 0.85).exp().clamp(0.24, 9.5);
    let corner_pal: [[f64; 3]; 2] = [[0.86, 0.93, 1.00], [1.00, 0.92, 0.78]];
    let corner_uv: [[f64; 2]; 2] = [[0.11, 0.14], [0.89, 0.84]];
    for si in 0..2_usize {
        let uv = corner_uv.get(si).copied().unwrap_or([0.1, 0.1]);
        let pal = corner_pal.get(si).copied().unwrap_or([1.0, 1.0, 1.0]);
        let scx = uv[0] * wf;
        let scy = uv[1] * hf;
        let dx = fx - scx;
        let dy = fy - scy;
        let r2 = dx * dx + dy * dy;
        let mag = if si == 0 { 0.85 } else { 0.60 };
        let core_sigma = (0.52 + 0.25 * mag) * scale;
        let spike_len = (9.0 + 11.0 * mag) * scale;
        let max_r = spike_len * 2.4;
        if r2 < max_r * max_r {
            let spike_w = (core_sigma * 0.14).max(0.26);
            let inv_2cs2 = 1.0 / (2.0 * core_sigma * core_sigma);
            let core = (-r2 * inv_2cs2).exp();
            let halo = 0.03 * (-r2 * inv_2cs2 * 0.12).exp();
            let sp = roman_psf_12_axis_sum(dx, dy, spike_w, 1.0 / (spike_len * 0.65));
            let gain = if si == 0 { 1.0 } else { 0.62 };
            let inten = (1.3 + 2.0 * mag) * gain * (core + halo + 0.11 * sp);
            out[0] += inten * pal[0];
            out[1] += inten * pal[1];
            out[2] += inten * pal[2];
        }
    }
    out
}

// - parallel render section                                                          - //

static CPU_THREADS_OVERRIDE: AtomicUsize = AtomicUsize::new(0);

/// Sets a process-wide CPU thread-count override for `atome-astro-stars` renderers.
pub fn set_cpu_threads_override(threads: usize) {
    CPU_THREADS_OVERRIDE.store(threads.clamp(1, 64), Ordering::Relaxed);
}

/// Returns the default CPU thread count for parallel pixel evaluation.
#[must_use]
pub fn default_cpu_threads() -> usize {
    let over = CPU_THREADS_OVERRIDE.load(Ordering::Relaxed);
    if over > 0 {
        return over;
    }
    if let Ok(raw) = std::env::var("ATOME_STARS_THREADS")
        && let Ok(parsed) = raw.trim().parse::<usize>()
        && parsed >= 1
    {
        return parsed.clamp(1, 64);
    }
    std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(16)
}

/// Evaluates `eval(px, py, width, full_height)` across a row tile using
/// `std::thread::scope` dynamic row-strip work-stealing (zero `unsafe`,
/// bit-identical `0`-ULP output vs single-threaded execution).
#[must_use]
pub fn render_tile_parallel_rows<F>(
    width: usize,
    full_height: usize,
    row_start: usize,
    tile_rows: usize,
    threads: usize,
    eval: F,
) -> HdrImage
where
    F: Fn(u32, u32, u32, u32) -> [f64; 3] + Sync,
{
    let mut img = HdrImage::zeros(width, tile_rows);
    if width == 0 || tile_rows == 0 {
        return img;
    }
    let w_u32 = u32::try_from(width).unwrap_or(1);
    let h_u32 = u32::try_from(full_height).unwrap_or(1);
    let n_threads = threads.max(1).min(tile_rows);
    if n_threads == 1 || tile_rows < 8 {
        for (ly, row) in img.rgb_f32.chunks_mut(width).enumerate() {
            let py_u = u32::try_from(row_start + ly).unwrap_or(0);
            for (px, slot) in row.iter_mut().enumerate() {
                let px_u = u32::try_from(px).unwrap_or(0);
                let rgb = eval(px_u, py_u, w_u32, h_u32);
                *slot = [f64_to_f32(rgb[0]), f64_to_f32(rgb[1]), f64_to_f32(rgb[2])];
            }
        }
        return img;
    }

    let strip_rows = (tile_rows / (n_threads * 16)).clamp(1, 16);
    parallel_chunks_worksteal(
        &mut img.rgb_f32,
        strip_rows.saturating_mul(width),
        n_threads,
        |strip_idx, strip_buf| {
            let base_y = row_start + strip_idx * strip_rows;
            for (sy, row) in strip_buf.chunks_mut(width).enumerate() {
                let py_u = u32::try_from(base_y + sy).unwrap_or(0);
                for (px, slot) in row.iter_mut().enumerate() {
                    let px_u = u32::try_from(px).unwrap_or(0);
                    let rgb = eval(px_u, py_u, w_u32, h_u32);
                    *slot = [f64_to_f32(rgb[0]), f64_to_f32(rgb[1]), f64_to_f32(rgb[2])];
                }
            }
        },
    );
    img
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oblate_surface_intersects_and_flattens_with_spin() {
        let s0 = OblateSurface::algendy_morsink_oblate(1.4, 11.8, 0.0);
        let sf = OblateSurface::algendy_morsink_oblate(1.4, 11.8, 600.0);
        assert!((s0.r_pol - s0.r_eq).abs() < 1.0e-12);
        assert!(sf.r_pol < s0.r_pol);
        let hit = sf.intersect_ray([0.0, 0.0, 30.0], [0.0, 0.0, -1.0]);
        assert!(hit.is_some());
        if let Some(h) = hit {
            assert!((h.pos[2] - sf.r_pol).abs() < 1.0e-9);
            assert!((h.normal[2] - 1.0).abs() < 1.0e-9);
        }
        assert!(
            sf.intersect_ray([20.0, 0.0, 30.0], [0.0, 0.0, -1.0])
                .is_none()
        );
    }

    #[test]
    fn roman_psf_and_spherical_shell_behave() {
        let on_axis = roman_psf_12_axis_sum(
            ROMAN_AXES_6[0][0] * 5.0,
            ROMAN_AXES_6[0][1] * 5.0,
            0.3,
            0.1,
        );
        let off_axis = roman_psf_12_axis_sum(5.0, 0.0, 0.3, 0.1);
        assert!(on_axis > off_axis * 10.0);
        let prof = SphericalShellProfile {
            r_edges: vec![1.0, 2.0, 3.0],
            temp_k: vec![10_000.0, 6_000.0, 4_000.0],
            rho: vec![1.0, 0.5, 0.2],
            kappa: vec![0.4, 0.4, 0.4],
        };
        assert_eq!(prof.find_shell(0.5), Some(0));
        assert_eq!(prof.find_shell(2.5), Some(2));
        assert_eq!(prof.find_shell(4.0), None);
        assert!(prof.radial_tau_from(0.0) > 0.6);
    }

    #[test]
    fn parallel_row_render_matches_single_thread_bit_exact() {
        let f = |px: u32, py: u32, w: u32, h: u32| -> [f64; 3] {
            let fx = f64::from(px) / f64::from(w.max(1));
            let fy = f64::from(py) / f64::from(h.max(1));
            [
                (fx * 3.1 + fy).sin(),
                (fy * 2.7 - fx).cos(),
                hash_u01(u64::from(py) * 1009 + u64::from(px)),
            ]
        };
        let a = render_tile_parallel_rows(37, 64, 5, 29, 1, f);
        let b = render_tile_parallel_rows(37, 64, 5, 29, 6, f);
        assert_eq!(a.rgb_f32.len(), b.rgb_f32.len());
        for (pa, pb) in a.rgb_f32.iter().zip(b.rgb_f32.iter()) {
            assert_eq!(pa[0].to_bits(), pb[0].to_bits());
            assert_eq!(pa[1].to_bits(), pb[1].to_bits());
            assert_eq!(pa[2].to_bits(), pb[2].to_bits());
        }
    }
}
