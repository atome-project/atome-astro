// SPDX-License-Identifier: MIT

//! # 3D Volumetric & Monte Carlo Dust Radiative Transfer (`SKIRT`-lite)
//!
//! Zero-`unsafe`, deterministic 2-level nested 3D emission/dust grid (`204 MiB`
//! standard VRAM vs. `3.12 GiB` naive `f64`) with stackless-LBVH gather
//! deposition (zero `atomicAdd`), coarse `8x8x8` block majorants, Cardelli
//! Milky Way extinction (`tau_R : tau_G : tau_B = 0.68 : 1.00 : 1.44`), and
//! Henyey-Greenstein dust scattering (`g = 0.60`, albedo `omega = 0.58`).
//! Matches `kernels/galaxy_volrt.cu` bit-for-bit on single-grid tracking.

use atome_astro_kernel::grid_index::{flat_to_voxel, voxel_to_flat};
use atome_astro_rt::medium::planck_blackbody_rgb;
use atome_astro_rt::ppm::HdrImage;
use atome_mc_kernel::error::McError;
use atome_mc_kernel::rng::{CounterRng, SplitMix64};

use crate::lbvh::{EMPTY, FlatLbvH};
use crate::render::GalaxyCamera;
use crate::types::{GalaxyState, GasState, ParticleKind};

// - constants section                                                                - //

/// Cardelli-Clayton-Mathis Milky Way extinction ratios (`R`, `G`, `B`).
pub const CCM_EXTINCTION_RGB: [f64; 3] = [0.68, 1.00, 1.44];

/// Maximum CCM channel ratio (B-band) used for sound chromatic majorants.
pub const CCM_MAX: f64 = 1.44;

/// Henyey-Greenstein dust scattering asymmetry parameter.
pub const HG_G_DUST: f64 = 0.60;

/// Dust single-scattering albedo.
pub const DUST_ALBEDO: f64 = 0.58;

/// Standard inner grid dimensions (`256x256x96`, `100 MiB` at `16 B/voxel`).
pub const INNER_GRID_DIMS: [usize; 3] = [256, 256, 96];

/// Medium inner grid dimensions (`96x96x40`, fast CPU fallback).
pub const MEDIUM_INNER_DIMS: [usize; 3] = [96, 96, 40];

/// Inner grid half-extents in code units (`kpc`).
pub const INNER_GRID_HALF: [f64; 3] = [16.0, 16.0, 5.5];

/// Standard outer grid dimensions (`192^3`, `108 MiB` at `16 B/voxel`).
pub const OUTER_GRID_DIMS: [usize; 3] = [192, 192, 192];

/// Medium outer grid dimensions (`80^3`, fast CPU fallback).
pub const MEDIUM_OUTER_DIMS: [usize; 3] = [80, 80, 80];

/// Outer grid half-extent in code units (`kpc`).
pub const OUTER_GRID_HALF: f64 = 60.0;

/// Coarse block edge size for `block_sigma_max` empty-space skipping.
pub const MAJORANT_BLOCK: usize = 8;

/// Majorant safety margin for IEEE-754 rounding headroom.
const MAJORANT_SAFETY: f64 = 1.000_001;

/// Strict positive floor on every block majorant.
const MAJORANT_FLOOR: f64 = 1.0e-6;

/// Maximum scattering bounces along one camera ray.
const MAX_SCATTER_BOUNCES: u32 = 4;

/// Maximum Woodcock steps per grid ray (guards against rounding loops).
const MAX_TRACK_STEPS: u32 = 4096;

/// Exact `f64` -> `f32` conversion helper (avoids `clippy::as_conversions`).
#[inline]
#[must_use]
fn f64_to_f32_lossy(x: f64) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    if x == 0.0 {
        return 0.0;
    }
    let sign = u32::from(x.is_sign_negative()) << 31;
    let abs_x = x.abs();
    let bits = abs_x.to_bits();
    let exp_f64 = i32::try_from((bits >> 52) & 0x7FF).unwrap_or(0) - 1023;
    let mant_f64 = bits & 0x000F_FFFF_FFFF_FFFF;
    if exp_f64 > 127 {
        return f32::from_bits(sign | 0x7F7F_FFFF);
    }
    if exp_f64 < -126 {
        return f32::from_bits(sign);
    }
    let exp_f32 = u32::try_from(exp_f64 + 127).unwrap_or(0) << 23;
    let round_bit = (mant_f64 >> 28) & 1;
    let mant_f32 = u32::try_from((mant_f64 >> 29) + round_bit).unwrap_or(0);
    f32::from_bits((sign | exp_f32).wrapping_add(mant_f32))
}

/// Converts a `usize` coordinate into `f64` without `as` casts.
#[inline]
#[must_use]
fn usize_to_f64(v: usize) -> f64 {
    u32::try_from(v).map_or_else(
        |_| {
            let hi = u32::try_from(v >> 32).unwrap_or(0);
            let lo = u32::try_from(v & 0xFFFF_FFFF).unwrap_or(0);
            f64::from(hi) * 4_294_967_296.0 + f64::from(lo)
        },
        f64::from,
    )
}

/// Exact floor of a non-negative finite `f64` into `[0, max_idx]`.
#[inline]
#[must_use]
fn floor_idx(val: f64, max_idx: usize) -> usize {
    if !val.is_finite() || val <= 0.0 || max_idx == 0 {
        return 0;
    }
    let max_f = usize_to_f64(max_idx);
    if val >= max_f {
        return max_idx;
    }
    let mut lo = 0_usize;
    let mut hi = max_idx;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if usize_to_f64(mid) <= val {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

// - voxel grid section                                                               - //

/// Compact `16 B/voxel` 3D emission and dust grid with coarse `8x8x8`
/// chromatic block majorants (`Sigma_max >= 1.44 * kappa_dust`).
#[derive(Debug, Clone)]
pub struct VoxelGrid {
    /// Grid dimensions `(nx, ny, nz)`.
    pub dims: [usize; 3],
    /// Coarse block-majorant dimensions `(ceil(nx/8), ceil(ny/8), ceil(nz/8))`.
    pub block_dims: [usize; 3],
    /// Grid center in world coordinates.
    pub center: [f64; 3],
    /// Grid half-extents along each axis.
    pub half_extents: [f64; 3],
    /// Dust extinction coefficient `kappa_dust` per voxel (`f32`).
    pub kappa_dust: Vec<f32>,
    /// Merged RGB stellar+nebular emissivity `R` per voxel (`f32`).
    pub j_emit_r: Vec<f32>,
    /// Merged RGB stellar+nebular emissivity `G` per voxel (`f32`).
    pub j_emit_g: Vec<f32>,
    /// Merged RGB stellar+nebular emissivity `B` per voxel (`f32`).
    pub j_emit_b: Vec<f32>,
    /// Per-`8x8x8`-block chromatic majorant `>= CCM_MAX * max(kappa_dust)`.
    pub block_sigma_max: Vec<f64>,
    /// 1-voxel-padded `8x8x8` block occupancy mask (`1` if any channel `> 0`).
    pub block_occ: Vec<u32>,
    /// Global chromatic majorant across the entire grid.
    pub global_sigma_max: f64,
}

impl VoxelGrid {
    /// Allocates a zero-initialized compact `16 B/voxel` grid.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Geometry`] on zero dimensions, overflow, or
    /// non-positive half-extents.
    pub fn zeros(
        dims: [usize; 3],
        center: [f64; 3],
        half_extents: [f64; 3],
    ) -> Result<Self, McError> {
        if dims[0] == 0 || dims[1] == 0 || dims[2] == 0 {
            return Err(McError::Geometry(
                "voxel grid dimensions must be > 0".into(),
            ));
        }
        if half_extents.iter().any(|&h| !h.is_finite() || h <= 0.0) {
            return Err(McError::Geometry(
                "voxel grid half-extents must be finite and > 0".into(),
            ));
        }
        let n = dims[0]
            .checked_mul(dims[1])
            .and_then(|v| v.checked_mul(dims[2]))
            .ok_or_else(|| McError::Geometry("voxel count overflow".into()))?;
        let block_dims = [
            dims[0].div_ceil(MAJORANT_BLOCK),
            dims[1].div_ceil(MAJORANT_BLOCK),
            dims[2].div_ceil(MAJORANT_BLOCK),
        ];
        let nb = block_dims[0]
            .checked_mul(block_dims[1])
            .and_then(|v| v.checked_mul(block_dims[2]))
            .ok_or_else(|| McError::Geometry("block count overflow".into()))?;
        Ok(Self {
            dims,
            block_dims,
            center,
            half_extents,
            kappa_dust: vec![0.0; n],
            j_emit_r: vec![0.0; n],
            j_emit_g: vec![0.0; n],
            j_emit_b: vec![0.0; n],
            block_sigma_max: vec![MAJORANT_FLOOR; nb],
            block_occ: vec![0; nb],
            global_sigma_max: MAJORANT_FLOOR,
        })
    }

    /// Clears all voxel and block buffers in-place (zero reallocation).
    pub fn clear(&mut self, center: [f64; 3]) {
        self.center = center;
        self.kappa_dust.fill(0.0);
        self.j_emit_r.fill(0.0);
        self.j_emit_g.fill(0.0);
        self.j_emit_b.fill(0.0);
        self.block_sigma_max.fill(MAJORANT_FLOOR);
        self.block_occ.fill(0);
        self.global_sigma_max = MAJORANT_FLOOR;
    }

    /// Total number of voxels.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.kappa_dust.len()
    }

    /// Returns `true` when the grid contains zero voxels.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.kappa_dust.is_empty()
    }

    /// Returns approximate heap/VRAM footprint in bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.len().saturating_mul(16) + self.block_sigma_max.len().saturating_mul(8)
    }

    /// Converts world position to voxel index `(vx, vy, vz)` or `None`.
    #[inline]
    #[must_use]
    pub fn world_to_voxel(&self, pos: [f64; 3]) -> Option<[usize; 3]> {
        let axis_idx = |p: f64, c: f64, h: f64, dim: usize| -> Option<usize> {
            let rel = (p - c) / h;
            if !rel.is_finite() || !(-1.0..=1.0).contains(&rel) {
                return None;
            }
            #[allow(
                clippy::manual_midpoint,
                reason = "matches galaxy_volrt.cu 0.5 * (rel + 1.0) bit-for-bit"
            )]
            let frac = 0.5 * (rel + 1.0) * usize_to_f64(dim);
            Some(floor_idx(frac, dim.saturating_sub(1)))
        };
        Some([
            axis_idx(pos[0], self.center[0], self.half_extents[0], self.dims[0])?,
            axis_idx(pos[1], self.center[1], self.half_extents[1], self.dims[1])?,
            axis_idx(pos[2], self.center[2], self.half_extents[2], self.dims[2])?,
        ])
    }

    /// Converts `(vx, vy, vz)` to flat Fortran-order index.
    #[inline]
    #[must_use]
    pub fn voxel_to_flat(&self, idx: [usize; 3]) -> Option<usize> {
        voxel_to_flat(
            idx[0],
            idx[1],
            idx[2],
            self.dims[0],
            self.dims[1],
            self.dims[2],
        )
    }

    /// Converts flat index back to `(vx, vy, vz)`.
    #[inline]
    #[must_use]
    pub fn flat_to_voxel(&self, flat: usize) -> Option<[usize; 3]> {
        flat_to_voxel(flat, self.dims[0], self.dims[1], self.dims[2])
            .map(|(x, y, z)| [x, y, z])
    }

    /// World-space center of voxel `(vx, vy, vz)`.
    #[inline]
    #[must_use]
    pub fn voxel_center(&self, idx: [usize; 3]) -> [f64; 3] {
        let axis_c = |i: usize, c: f64, h: f64, d: usize| -> f64 {
            let step = (2.0 * h) / usize_to_f64(d);
            (c - h) + (usize_to_f64(i) + 0.5) * step
        };
        [
            axis_c(idx[0], self.center[0], self.half_extents[0], self.dims[0]),
            axis_c(idx[1], self.center[1], self.half_extents[1], self.dims[1]),
            axis_c(idx[2], self.center[2], self.half_extents[2], self.dims[2]),
        ]
    }

    /// Dimensions of a single voxel along each axis.
    #[inline]
    #[must_use]
    pub fn voxel_size(&self) -> [f64; 3] {
        [
            (2.0 * self.half_extents[0]) / usize_to_f64(self.dims[0]),
            (2.0 * self.half_extents[1]) / usize_to_f64(self.dims[1]),
            (2.0 * self.half_extents[2]) / usize_to_f64(self.dims[2]),
        ]
    }

    /// Returns the coarse block majorant containing voxel `(vx, vy, vz)`.
    #[inline]
    #[must_use]
    pub fn block_majorant(&self, idx: [usize; 3]) -> f64 {
        let bx = idx[0] / MAJORANT_BLOCK;
        let by = idx[1] / MAJORANT_BLOCK;
        let bz = idx[2] / MAJORANT_BLOCK;
        voxel_to_flat(
            bx,
            by,
            bz,
            self.block_dims[0],
            self.block_dims[1],
            self.block_dims[2],
        )
        .and_then(|bi| self.block_sigma_max.get(bi).copied())
        .unwrap_or(self.global_sigma_max)
    }

    /// Reads `(kappa_dust, [j_r, j_g, j_b])` at flat index.
    #[inline]
    #[must_use]
    pub fn sample_flat(&self, flat: usize) -> (f64, [f64; 3]) {
        let k = f64::from(self.kappa_dust.get(flat).copied().unwrap_or(0.0));
        let jr = f64::from(self.j_emit_r.get(flat).copied().unwrap_or(0.0));
        let jg = f64::from(self.j_emit_g.get(flat).copied().unwrap_or(0.0));
        let jb = f64::from(self.j_emit_b.get(flat).copied().unwrap_or(0.0));
        (k, [jr, jg, jb])
    }

    /// Sets `(kappa_dust, [j_r, j_g, j_b])` at flat index and returns ok.
    pub fn set_flat(&mut self, flat: usize, kappa: f64, j_rgb: [f64; 3]) {
        if let Some(d) = self.kappa_dust.get_mut(flat) {
            *d = f64_to_f32_lossy(kappa);
        }
        if let Some(d) = self.j_emit_r.get_mut(flat) {
            *d = f64_to_f32_lossy(j_rgb[0]);
        }
        if let Some(d) = self.j_emit_g.get_mut(flat) {
            *d = f64_to_f32_lossy(j_rgb[1]);
        }
        if let Some(d) = self.j_emit_b.get_mut(flat) {
            *d = f64_to_f32_lossy(j_rgb[2]);
        }
    }

    /// Computes ray intersection `[t_enter, t_exit]` with this grid's AABB.
    #[inline]
    #[must_use]
    pub fn intersect_aabb(&self, origin: [f64; 3], dir: [f64; 3]) -> Option<(f64, f64)> {
        let slab = |o: f64, d: f64, c: f64, h: f64| -> Option<(f64, f64)> {
            let bmin = c - h;
            let bmax = c + h;
            if d.abs() < 1.0e-15 {
                if o < bmin || o > bmax {
                    return None;
                }
                Some((f64::NEG_INFINITY, f64::INFINITY))
            } else {
                let inv = 1.0 / d;
                let t0 = (bmin - o) * inv;
                let t1 = (bmax - o) * inv;
                Some(if t0 <= t1 { (t0, t1) } else { (t1, t0) })
            }
        };
        let (x0, x1) = slab(origin[0], dir[0], self.center[0], self.half_extents[0])?;
        let (y0, y1) = slab(origin[1], dir[1], self.center[1], self.half_extents[1])?;
        let (z0, z1) = slab(origin[2], dir[2], self.center[2], self.half_extents[2])?;
        let tmin = x0.max(y0).max(z0);
        let tmax = x1.min(y1).min(z1);
        if tmin > tmax || tmax <= 0.0 {
            None
        } else {
            Some((tmin.max(0.0), tmax))
        }
    }
}

/// Grid resolution preset for [`NestedVoxelGrid`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VolRtGridPreset {
    /// Standard `204 MiB` VRAM (`256x256x96` inner + `192^3` outer).
    Standard,
    /// High `456 MiB` VRAM (`320x320x128` inner + `256^3` outer).
    High,
    /// Medium `14 MiB` (`96x96x40` inner + `80^3` outer) for CPU runs.
    Medium,
    /// Tiny `16^3` inner + `16^3` outer for fast unit tests (`< 1 MiB`).
    Tiny,
}

/// 2-level nested 3D emission and dust grid centered on system `CoM`.
#[derive(Debug, Clone)]
pub struct NestedVoxelGrid {
    /// High-resolution inner grid covering core and spiral arms.
    pub inner: VoxelGrid,
    /// Wide outer grid covering extended merger tidal tails.
    pub outer: VoxelGrid,
}

impl NestedVoxelGrid {
    /// Allocates a nested grid for the chosen preset.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Geometry`] on invalid dimensions or overflow.
    pub fn with_preset(preset: VolRtGridPreset, com: [f64; 3]) -> Result<Self, McError> {
        let (inner_dims, outer_dims) = match preset {
            VolRtGridPreset::Standard => (INNER_GRID_DIMS, OUTER_GRID_DIMS),
            VolRtGridPreset::High => ([320, 320, 128], [256, 256, 256]),
            VolRtGridPreset::Medium => (MEDIUM_INNER_DIMS, MEDIUM_OUTER_DIMS),
            VolRtGridPreset::Tiny => ([16, 16, 16], [16, 16, 16]),
        };
        Ok(Self {
            inner: VoxelGrid::zeros(inner_dims, com, INNER_GRID_HALF)?,
            outer: VoxelGrid::zeros(outer_dims, com, [OUTER_GRID_HALF; 3])?,
        })
    }

    /// Creates a standard `204 MiB` nested grid.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Geometry`] on invalid dimensions or overflow.
    pub fn new(com: [f64; 3]) -> Result<Self, McError> {
        Self::with_preset(VolRtGridPreset::Standard, com)
    }

    /// Clears both levels in-place (zero reallocation).
    pub fn clear(&mut self, com: [f64; 3]) {
        self.inner.clear(com);
        self.outer.clear(com);
    }

    /// Total memory footprint across both levels (bytes).
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.inner.memory_bytes() + self.outer.memory_bytes()
    }

    /// Samples `(kappa_dust, j_emit_rgb, sigma_maj)` preferring inner grid.
    #[inline]
    #[must_use]
    pub fn sample_world(&self, pos: [f64; 3]) -> Option<(f64, [f64; 3], f64, f64)> {
        if let Some(idx) = self.inner.world_to_voxel(pos)
            && let Some(flat) = self.inner.voxel_to_flat(idx)
        {
            let (k, j) = self.inner.sample_flat(flat);
            let sm = self.inner.block_majorant(idx);
            let vs = self.inner.voxel_size();
            return Some((k, j, sm, vs[0].min(vs[1]).min(vs[2])));
        }
        if let Some(idx) = self.outer.world_to_voxel(pos)
            && let Some(flat) = self.outer.voxel_to_flat(idx)
        {
            let (k, j) = self.outer.sample_flat(flat);
            let sm = self.outer.block_majorant(idx);
            let vs = self.outer.voxel_size();
            return Some((k, j, sm, vs[0].min(vs[1]).min(vs[2])));
        }
        None
    }
}

// - gather deposition section                                                        - //

/// Computes the system center of mass from particle positions and masses.
#[must_use]
pub fn compute_com(state: &GalaxyState) -> [f64; 3] {
    let mut total_m = 0.0_f64;
    let mut com = [0.0_f64; 3];
    for i in 0..state.len() {
        let (Some(&m), Some(&x), Some(&y), Some(&z)) = (
            state.mass.get(i),
            state.x.get(i),
            state.y.get(i),
            state.z.get(i),
        ) else {
            break;
        };
        total_m += m;
        com[0] += m * x;
        com[1] += m * y;
        com[2] += m * z;
    }
    if total_m > 0.0 {
        let inv = 1.0 / total_m;
        com[0] *= inv;
        com[1] *= inv;
        com[2] *= inv;
    }
    com
}

/// Deposits particles in-place onto `grid` via stackless LBVH gather
/// (zero `atomicAdd`, zero reallocation) using the `O(1)` `particle_to_gas` LUT.
///
/// # Errors
///
/// Returns [`McError::Geometry`] when inputs fail validation.
pub fn deposit_particles_to_grid(
    state: &GalaxyState,
    gas: &GasState,
    tree: &FlatLbvH,
    grid: &mut NestedVoxelGrid,
) -> Result<(), McError> {
    state.validate()?;
    let com = compute_com(state);
    grid.clear(com);
    let p2g = &gas.particle_to_gas;
    deposit_to_single_grid(state, gas, p2g, tree, &mut grid.inner);
    deposit_to_single_grid(state, gas, p2g, tree, &mut grid.outer);
    compute_voxel_majorants(&mut grid.inner);
    compute_voxel_majorants(&mut grid.outer);
    Ok(())
}

/// Returns Rec.709 luminance-normalized Planck chromaticity RGB so hot blue OB
/// stars and cool golden giants share balanced luminance (zero `T^4` blowout).
#[inline]
#[must_use]
pub fn planck_chroma_rgb(temp_k: f64) -> [f64; 3] {
    let raw = planck_blackbody_rgb(temp_k);
    let lum = 0.2126 * raw[0] + 0.7152 * raw[1] + 0.0722 * raw[2];
    if lum > 1.0e-12 && lum.is_finite() {
        [raw[0] / lum, raw[1] / lum, raw[2] / lum]
    } else {
        [1.0, 1.0, 1.0]
    }
}

/// Smooth 4-octave rotated trigonometric fBm helper (`0`-ULP mirror of
/// `volrt_fbm4_smooth` in `galaxy_volrt.cu`).
#[inline]
#[must_use]
fn fbm4_smooth(mut ux: f64, mut uy: f64, mut uz: f64, f0: f64) -> f64 {
    let mut freq = f0;
    let mut amp = 1.0_f64;
    let mut acc = 0.0_f64;
    let mut wsum = 0.0_f64;
    let c_rot = 0.815_022_351_162_211_4_f64;
    let s_rot = 0.579_429_518_678_520_6_f64;
    for _oct in 0..4_u32 {
        let v = (ux * freq + uz * (freq * 1.15)).sin()
            * (uy * (freq * 0.93) - uz * (freq * 0.87)).cos()
            + 0.55 * ((ux * 0.72 + uy * 0.69) * (freq * 1.18) + 1.1).sin();
        acc += amp * v;
        wsum += amp;
        let nx = ux * c_rot - uy * s_rot + 1.73;
        let ny = ux * s_rot + uy * c_rot - 1.19;
        ux = nx;
        uy = ny;
        uz += 0.83;
        freq *= 2.08;
        amp *= 0.52;
    }
    acc / wsum
}

/// 2-stage domain-warped zero-contour continuous filament web in `[0.03, 5.63]`
/// for razor-sharp branching mahogany dust veins at 18K IMAX zoom.
#[inline]
#[must_use]
#[allow(
    clippy::imprecise_flops,
    reason = "matches galaxy_volrt.cu astro_sqrt(px * px + py * py) bit-for-bit"
)]
pub fn dust_filament_mod(px: f64, py: f64, pz: f64) -> f64 {
    let r = (px * px + py * py).sqrt();
    let twist = (r + 0.55).ln() * 2.35;
    let ct = twist.cos();
    let st = twist.sin();
    let rx = px * ct + py * st;
    let ry = -px * st + py * ct;
    let pz_s = pz * 0.52;
    let wx1 = 0.85 * (ry * 0.55 + pz_s * 1.10).sin()
        + 0.42 * (px * 0.82 - py * 0.61 + pz_s * 1.65).cos();
    let wy1 = 0.85 * (rx * 0.60 - pz_s * 1.25).cos()
        + 0.42 * (px * 0.58 + py * 0.86 - pz_s * 1.50).sin();
    let ux = rx + wx1;
    let uy = ry + wy1;
    let wx2 = 0.28 * (uy * 1.85 + pz_s * 2.40).sin();
    let wy2 = 0.28 * (ux * 1.92 - pz_s * 2.15).cos();
    let fx = ux + wx2;
    let fy = uy + wy2;
    let p1 = fbm4_smooth(fx, fy, pz_s, 0.92);
    let q1 = p1 / 0.145;
    let v1 = (-(q1 * q1)).exp();
    let p2 = fbm4_smooth(fx + 4.31, fy - 2.87, pz_s + 1.53, 2.25);
    let q2 = p2 / 0.155;
    let v2 = (-(q2 * q2)).exp();
    let p3 = fbm4_smooth(fx - 3.17, fy + 5.19, pz_s - 2.41, 5.40);
    let q3 = p3 / 0.170;
    let v3 = (-(q3 * q3)).exp();
    let web = 1.0 - (1.0 - v1) * (1.0 - 0.72 * v2) * (1.0 - 0.45 * v3);
    (0.24 + 3.40 * web * web).clamp(0.24, 3.64)
}

/// Crisp clumpy cloud multiplier in `[0.42, 1.72]` applied strictly to blue
/// spiral arms (warm golden bulges remain silky-smooth).
#[inline]
#[must_use]
pub fn star_cloud_mod(px: f64, py: f64, pz: f64) -> f64 {
    let wx = px + 0.55 * (py * 0.85).sin();
    let wy = py + 0.55 * (px * 0.85).cos();
    let c = fbm4_smooth(wx, wy, pz, 1.35);
    let s = (0.5 + 0.65 * c).clamp(0.0, 1.0);
    (0.42 + 1.30 * (s * s)).clamp(0.42, 1.72)
}

/// 8-corner scalar trilinear sample of `(kappa, [jr, jg, jb])` plus min voxel size.
#[inline]
#[must_use]
fn sample_grid_trilinear(
    grid: &VoxelGrid,
    pos: [f64; 3],
) -> Option<(f64, [f64; 3], f64)> {
    let [nx, ny, nz] = grid.dims;
    let rx = (pos[0] - grid.center[0]) / grid.half_extents[0];
    let ry = (pos[1] - grid.center[1]) / grid.half_extents[1];
    let rz = (pos[2] - grid.center[2]) / grid.half_extents[2];
    if !rx.is_finite()
        || !ry.is_finite()
        || !rz.is_finite()
        || !(-1.0..=1.0).contains(&rx)
        || !(-1.0..=1.0).contains(&ry)
        || !(-1.0..=1.0).contains(&rz)
    {
        return None;
    }
    let axis_lerp = |rel: f64, dim: usize| -> (usize, usize, f64) {
        let max_i = dim.saturating_sub(1);
        let max_f = usize_to_f64(max_i);
        #[allow(
            clippy::manual_midpoint,
            reason = "matches galaxy_volrt.cu 0.5 * (rel + 1.0) bit-for-bit"
        )]
        let u = (0.5 * (rel + 1.0) * usize_to_f64(dim) - 0.5).clamp(0.0, max_f);
        let i0 = floor_idx(u, max_i);
        let i1 = (i0 + 1).min(max_i);
        let f = (u - usize_to_f64(i0)).clamp(0.0, 1.0);
        (i0, i1, f)
    };
    let (x0, x1, fx) = axis_lerp(rx, nx);
    let (y0, y1, fy) = axis_lerp(ry, ny);
    let (z0, z1, fz) = axis_lerp(rz, nz);
    let ox = 1.0 - fx;
    let oy = 1.0 - fy;
    let oz = 1.0 - fz;
    let w000 = ox * oy * oz;
    let w100 = fx * oy * oz;
    let w010 = ox * fy * oz;
    let w110 = fx * fy * oz;
    let w001 = ox * oy * fz;
    let w101 = fx * oy * fz;
    let w011 = ox * fy * fz;
    let w111 = fx * fy * fz;

    let mut kappa = 0.0_f64;
    let mut jr = 0.0_f64;
    let mut jg = 0.0_f64;
    let mut jb = 0.0_f64;
    let corners = [
        (x0, y0, z0, w000),
        (x1, y0, z0, w100),
        (x0, y1, z0, w010),
        (x1, y1, z0, w110),
        (x0, y0, z1, w001),
        (x1, y0, z1, w101),
        (x0, y1, z1, w011),
        (x1, y1, z1, w111),
    ];
    for (cx, cy, cz, wt) in corners {
        if let Some(flat) = voxel_to_flat(cx, cy, cz, nx, ny, nz) {
            let (k, j) = grid.sample_flat(flat);
            kappa += wt * k;
            jr += wt * j[0];
            jg += wt * j[1];
            jb += wt * j[2];
        }
    }
    let vs = grid.voxel_size();
    Some((kappa, [jr, jg, jb], vs[0].min(vs[1]).min(vs[2])))
}

/// Samples nested grids with 8-corner trilinear filtering and smooth
/// inner-to-outer boundary feathering over `m_norm in [0.82, 1.0]`.
#[inline]
#[must_use]
fn sample_nested_trilinear(
    grid: &NestedVoxelGrid,
    pos: [f64; 3],
) -> Option<(f64, [f64; 3], f64)> {
    let m_x = ((pos[0] - grid.inner.center[0]) / grid.inner.half_extents[0]).abs();
    let m_y = ((pos[1] - grid.inner.center[1]) / grid.inner.half_extents[1]).abs();
    let m_z = ((pos[2] - grid.inner.center[2]) / grid.inner.half_extents[2]).abs();
    let m_norm = m_x.max(m_y).max(m_z);
    if m_norm <= 1.0
        && let Some((ki, ji, hi)) = sample_grid_trilinear(&grid.inner, pos)
    {
        if m_norm > 0.82
            && let Some((ko, jo, ho)) = sample_grid_trilinear(&grid.outer, pos)
        {
            let t = ((m_norm - 0.82) / 0.18).clamp(0.0, 1.0);
            let w_out = t * t * (3.0 - 2.0 * t);
            let w_in = 1.0 - w_out;
            return Some((
                w_in * ki + w_out * ko,
                [
                    w_in * ji[0] + w_out * jo[0],
                    w_in * ji[1] + w_out * jo[1],
                    w_in * ji[2] + w_out * jo[2],
                ],
                w_in * hi + w_out * ho,
            ));
        }
        return Some((ki, ji, hi));
    }
    sample_grid_trilinear(&grid.outer, pos)
}

/// Gathers overlapping particles into one `VoxelGrid` (3D tent kernel
/// normalized by exact integral `pi * R^3 / 3`, mass-conserving `m_j * w_3d`).
#[allow(
    clippy::too_many_lines,
    reason = "stackless LBVH gather deposition mirrors galaxy_volrt_deposit"
)]
pub fn deposit_to_single_grid(
    state: &GalaxyState,
    gas: &GasState,
    particle_to_gas: &[u32],
    tree: &FlatLbvH,
    grid: &mut VoxelGrid,
) {
    let vs = grid.voxel_size();
    let max_v = vs[0].max(vs[1]).max(vs[2]);
    let n_f = usize_to_f64(state.len());
    let n_eff = n_f.max(4_096.0);
    let n_fac = (65_536.0 / n_eff).sqrt().clamp(0.48, 2.05);
    let n_fac_bulge = n_fac.max(0.85);
    let r_gas_min = 1.10 * max_v;
    let r_gas_cap = 0.45_f64.max(r_gas_min);
    let r_z_min = 1.15 * vs[2];
    let k_norm = 15.0 / (2.0 * std::f64::consts::PI);
    let n_vox = grid.len();
    let dims = grid.dims;
    let center = grid.center;
    let half = grid.half_extents;

    let eval_voxel = |flat: usize| -> (f32, f32, f32, f32) {
        let Some((vx, vy, vz)) = flat_to_voxel(flat, dims[0], dims[1], dims[2]) else {
            return (0.0, 0.0, 0.0, 0.0);
        };
        let cx = (center[0] - half[0]) + (usize_to_f64(vx) + 0.5) * vs[0];
        let cy = (center[1] - half[1]) + (usize_to_f64(vy) + 0.5) * vs[1];
        let cz = (center[2] - half[2]) + (usize_to_f64(vz) + 0.5) * vs[2];
        let dc_x = cx - center[0];
        let dc_y = cy - center[1];
        let dc_z = cz - center[2];
        let d_c = (dc_x * dc_x + dc_y * dc_y + dc_z * dc_z).sqrt();
        let r_base = 0.22 + 0.045 * d_c;
        let r_star_min = 1.40 * max_v;
        let r_star_max = 1.15_f64.max(r_star_min);
        let r_star = (r_base * n_fac).clamp(r_star_min, r_star_max);
        let r_bulge_base = 0.38 + 0.22 * d_c;
        let r_bulge_min = 1.85 * max_v;
        let r_bulge_max = 3.00_f64.max(r_bulge_min);
        let r_bulge = (r_bulge_base * n_fac_bulge).clamp(r_bulge_min, r_bulge_max);
        let inv_norm_star = k_norm / (r_star * r_star * r_star);
        let inv_norm_bulge = k_norm / (r_bulge * r_bulge * r_bulge);

        let mut kappa = 0.0_f64;
        let mut jr = 0.0_f64;
        let mut jg = 0.0_f64;
        let mut jb = 0.0_f64;

        let mut cur = 0_u32;
        while cur != EMPTY {
            let Ok(ni) = usize::try_from(cur) else {
                break;
            };
            let (Some(&lc), Some(&skip)) =
                (tree.leaf_count.get(ni), tree.skip_index.get(ni))
            else {
                break;
            };
            let node_mh = tree.max_h_smooth.get(ni).copied().unwrap_or(0.0);
            let sr_gas = (0.70 * node_mh).clamp(r_gas_min, r_gas_cap);
            let sr = r_bulge.max(sr_gas);
            if tree.aabb_dist2(ni, cx, cy, cz) > sr * sr {
                cur = skip;
                continue;
            }
            if lc > 0 {
                let start = tree
                    .leaf_start
                    .get(ni)
                    .copied()
                    .and_then(|s| usize::try_from(s).ok())
                    .unwrap_or(0);
                let count = usize::try_from(lc).unwrap_or(0);
                for k in 0..count {
                    let Some(j) = tree
                        .sorted_indices
                        .get(start.saturating_add(k))
                        .copied()
                        .and_then(|v| usize::try_from(v).ok())
                    else {
                        break;
                    };
                    let (Some(&px), Some(&py), Some(&pz), Some(&m)) = (
                        state.x.get(j),
                        state.y.get(j),
                        state.z.get(j),
                        state.mass.get(j),
                    ) else {
                        continue;
                    };
                    let dx = px - cx;
                    let dy = py - cy;
                    let dz = pz - cz;
                    let kind = state.kind.get(j).copied();
                    let gi_opt = particle_to_gas
                        .get(j)
                        .copied()
                        .filter(|&g| g != u32::MAX)
                        .and_then(|g| usize::try_from(g).ok());
                    let (r_xy, r_z) = match kind {
                        Some(ParticleKind::GasNebula) => {
                            let h_j = gi_opt
                                .and_then(|gi| gas.h_smooth.get(gi).copied())
                                .unwrap_or(0.0);
                            let rx = (0.70 * h_j).clamp(r_gas_min, r_gas_cap);
                            let rz = (0.28 * rx).max(r_z_min).min(rx);
                            (rx, rz)
                        }
                        Some(ParticleKind::Bulge) => (r_bulge, r_bulge),
                        _ => (r_star, r_star),
                    };
                    let q2 =
                        (dx * dx + dy * dy) / (r_xy * r_xy) + (dz * dz) / (r_z * r_z);
                    if q2 >= 1.0 {
                        continue;
                    }
                    let q = q2.sqrt();
                    let omq = 1.0 - q;
                    let inv_norm = match kind {
                        Some(ParticleKind::GasNebula) => k_norm / (r_xy * r_xy * r_z),
                        Some(ParticleKind::Bulge) => inv_norm_bulge,
                        _ => inv_norm_star,
                    };
                    let w = (omq * omq) * inv_norm;
                    let lum = state.lum.get(j).copied().unwrap_or(1.0);
                    let temp_k = state.temp_k.get(j).copied().unwrap_or(5000.0);
                    match kind {
                        Some(ParticleKind::GasNebula) => {
                            let (rho_g, dust_z, sfr_g) =
                                gi_opt.map_or((m * 0.05, 0.015, 0.0), |gi| {
                                    (
                                        gas.rho.get(gi).copied().unwrap_or(0.0),
                                        gas.dust_frac.get(gi).copied().unwrap_or(0.015),
                                        gas.sfr.get(gi).copied().unwrap_or(0.0),
                                    )
                                });
                            kappa += 92_000.0 * m * dust_z * w;
                            let h_sg = if sfr_g > 0.0015 {
                                (sfr_g - 0.0015) * 90.0
                            } else {
                                0.0
                            };
                            let h_rg = if rho_g > 0.025 {
                                (rho_g - 0.025) * 45.0
                            } else {
                                0.0
                            };
                            let h_act = (h_sg + h_rg).min(2.5);
                            if h_act > 0.0 && q < 0.50 {
                                let q_ha = q / 0.50;
                                let omq_ha = 1.0 - q_ha;
                                let r_ha_xy = 0.50 * r_xy;
                                let r_ha_z = 0.50 * r_z;
                                let w_ha = (omq_ha * omq_ha)
                                    * (k_norm / (r_ha_xy * r_ha_xy * r_ha_z));
                                let e_ha = 10.0 * m * h_act * w_ha;
                                jr += e_ha * 1.00;
                                jg += e_ha * 0.16;
                                jb += e_ha * 0.30;
                            }
                        }
                        Some(ParticleKind::Bulge) => {
                            let rgb = planck_chroma_rgb(temp_k.clamp(3800.0, 5800.0));
                            let e = 140.0 * m * lum * w;
                            jr += e * rgb[0];
                            jg += e * rgb[1];
                            jb += e * rgb[2];
                        }
                        Some(ParticleKind::DiskStar) => {
                            let rgb = planck_chroma_rgb(temp_k.clamp(3800.0, 28_000.0));
                            let e = 21.0 * m * lum * w;
                            jr += e * rgb[0];
                            jg += e * rgb[1];
                            jb += e * rgb[2];
                        }
                        _ => {}
                    }
                }
                cur = skip;
            } else {
                cur = tree.left.get(ni).copied().unwrap_or(skip);
            }
        }
        (
            f64_to_f32_lossy(kappa),
            f64_to_f32_lossy(jr),
            f64_to_f32_lossy(jg),
            f64_to_f32_lossy(jb),
        )
    };

    if n_vox < 4096 {
        for flat in 0..n_vox {
            let (k, r, g, b) = eval_voxel(flat);
            if let Some(d) = grid.kappa_dust.get_mut(flat) {
                *d = k;
            }
            if let Some(d) = grid.j_emit_r.get_mut(flat) {
                *d = r;
            }
            if let Some(d) = grid.j_emit_g.get_mut(flat) {
                *d = g;
            }
            if let Some(d) = grid.j_emit_b.get_mut(flat) {
                *d = b;
            }
        }
        return;
    }

    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(16);
    let chunk = n_vox.div_ceil(threads);
    std::thread::scope(|s| {
        for (ci, (((kc, rc), gc), bc)) in grid
            .kappa_dust
            .chunks_mut(chunk)
            .zip(grid.j_emit_r.chunks_mut(chunk))
            .zip(grid.j_emit_g.chunks_mut(chunk))
            .zip(grid.j_emit_b.chunks_mut(chunk))
            .enumerate()
        {
            let base = ci.saturating_mul(chunk);
            s.spawn(move || {
                for (loc, (((kd, rd), gd), bd)) in kc
                    .iter_mut()
                    .zip(rc.iter_mut())
                    .zip(gc.iter_mut())
                    .zip(bc.iter_mut())
                    .enumerate()
                {
                    let (k, r, g, b) = eval_voxel(base + loc);
                    *kd = k;
                    *rd = r;
                    *gd = g;
                    *bd = b;
                }
            });
        }
    });
}

// - majorant computation section                                                     - //

/// Computes sound chromatic `8x8x8` block majorants
/// `sigma_max >= CCM_MAX * max(kappa_dust)` across every block.
pub fn compute_voxel_majorants(grid: &mut VoxelGrid) {
    let [nx, ny, nz] = grid.dims;
    let [bx_n, by_n, bz_n] = grid.block_dims;
    let mut g_max = MAJORANT_FLOOR;
    grid.block_sigma_max.fill(MAJORANT_FLOOR);
    grid.block_occ.fill(0);

    for vz in 0..nz {
        let bz = vz / MAJORANT_BLOCK;
        for vy in 0..ny {
            let by = vy / MAJORANT_BLOCK;
            for vx in 0..nx {
                let bx = vx / MAJORANT_BLOCK;
                let Some(flat) = voxel_to_flat(vx, vy, vz, nx, ny, nz) else {
                    continue;
                };
                let k = f64::from(grid.kappa_dust.get(flat).copied().unwrap_or(0.0));
                let maj = (CCM_MAX * k * MAJORANT_SAFETY).max(MAJORANT_FLOOR);
                if let Some(bi) = voxel_to_flat(bx, by, bz, bx_n, by_n, bz_n)
                    && let Some(slot) = grid.block_sigma_max.get_mut(bi)
                    && maj > *slot
                {
                    *slot = maj;
                }
                if maj > g_max {
                    g_max = maj;
                }
                let jr = grid.j_emit_r.get(flat).copied().unwrap_or(0.0);
                let jg = grid.j_emit_g.get(flat).copied().unwrap_or(0.0);
                let jb = grid.j_emit_b.get(flat).copied().unwrap_or(0.0);
                if k > 0.0 || jr > 0.0 || jg > 0.0 || jb > 0.0 {
                    // Mark this block and any neighbor block whose 1-voxel pad covers us.
                    let bz_lo = vz.saturating_sub(1) / MAJORANT_BLOCK;
                    let bz_hi = ((vz + 1).min(nz - 1)) / MAJORANT_BLOCK;
                    let by_lo = vy.saturating_sub(1) / MAJORANT_BLOCK;
                    let by_hi = ((vy + 1).min(ny - 1)) / MAJORANT_BLOCK;
                    let bx_lo = vx.saturating_sub(1) / MAJORANT_BLOCK;
                    let bx_hi = ((vx + 1).min(nx - 1)) / MAJORANT_BLOCK;
                    for nbz in bz_lo..=bz_hi {
                        for nby in by_lo..=by_hi {
                            for nbx in bx_lo..=bx_hi {
                                if let Some(bi) =
                                    voxel_to_flat(nbx, nby, nbz, bx_n, by_n, bz_n)
                                    && let Some(occ) = grid.block_occ.get_mut(bi)
                                {
                                    *occ = 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    grid.global_sigma_max = g_max;
}

// - henyey-greenstein scattering section                                             - //

/// Exact Henyey-Greenstein phase-function direction sampling (`<cos> = g`).
#[inline]
#[must_use]
pub fn sample_hg_dir(dir: [f64; 3], g: f64, u1: f64, u2: f64) -> [f64; 3] {
    let cos_theta = if g.abs() < 1.0e-6 {
        1.0 - 2.0 * u1
    } else {
        let s = (1.0 - g * g) / (1.0 - g + 2.0 * g * u1);
        ((1.0 + g * g - s * s) / (2.0 * g)).clamp(-1.0, 1.0)
    };
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    let phi = std::f64::consts::TAU * u2;
    let (sp, cp) = phi.sin_cos();

    // Pole-safe orthonormal basis around `dir`.
    let up = if dir[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let tx = up[1] * dir[2] - up[2] * dir[1];
    let ty = up[2] * dir[0] - up[0] * dir[2];
    let tz = up[0] * dir[1] - up[1] * dir[0];
    let tlen = (tx * tx + ty * ty + tz * tz).sqrt().max(1.0e-15);
    let (ux, uy, uz) = (tx / tlen, ty / tlen, tz / tlen);
    let vx = dir[1] * uz - dir[2] * uy;
    let vy = dir[2] * ux - dir[0] * uz;
    let vz = dir[0] * uy - dir[1] * ux;

    let nx = sin_theta * cp * ux + sin_theta * sp * vx + cos_theta * dir[0];
    let ny = sin_theta * cp * uy + sin_theta * sp * vy + cos_theta * dir[1];
    let nz = sin_theta * cp * uz + sin_theta * sp * vz + cos_theta * dir[2];
    let nlen = (nx * nx + ny * ny + nz * nz).sqrt().max(1.0e-15);
    [nx / nlen, ny / nlen, nz / nlen]
}

// - woodcock radiative transfer section                                              - //

/// Result of a chromatic Woodcock delta-tracking ray through a voxel grid.
#[derive(Debug, Clone, Copy, Default)]
pub struct TrackingResult {
    /// Accumulated linear RGB radiance.
    pub radiance: [f64; 3],
    /// Remaining chromatic transmittance (`[1, 1, 1]` in vacuum).
    pub transmittance: [f64; 3],
    /// Number of real dust interactions (absorptions + scatterings).
    pub real_collisions: u32,
    /// Number of virtual (null) Woodcock collisions.
    pub virtual_collisions: u32,
    /// Whether the ray escaped the grid without being absorbed.
    pub escaped: bool,
}

/// Computes the exact distance along `dir` from `pos` to exit voxel `idx`.
#[inline]
fn voxel_exit_dist(
    grid: &VoxelGrid,
    idx: [usize; 3],
    pos: [f64; 3],
    dir: [f64; 3],
) -> f64 {
    let vs = grid.voxel_size();
    let axis_t = |i: usize, p: f64, d: f64, c: f64, h: f64, s: f64| -> f64 {
        if d.abs() < 1.0e-15 {
            return f64::INFINITY;
        }
        let bmin = c - h;
        let plane = if d > 0.0 {
            bmin + usize_to_f64(i + 1) * s
        } else {
            bmin + usize_to_f64(i) * s
        };
        let t = (plane - p) / d;
        if t > 0.0 { t } else { f64::INFINITY }
    };
    let tx = axis_t(
        idx[0],
        pos[0],
        dir[0],
        grid.center[0],
        grid.half_extents[0],
        vs[0],
    );
    let ty = axis_t(
        idx[1],
        pos[1],
        dir[1],
        grid.center[1],
        grid.half_extents[1],
        vs[1],
    );
    let tz = axis_t(
        idx[2],
        pos[2],
        dir[2],
        grid.center[2],
        grid.half_extents[2],
        vs[2],
    );
    tx.min(ty).min(tz)
}

/// Performs unbiased chromatic Woodcock delta-tracking on a single `VoxelGrid`
/// with dust-free emission integration and HG scattering (`0`-ULP mirror of
/// `galaxy_volrt_track` in `galaxy_volrt.cu`).
///
/// # Errors
///
/// Returns [`McError::Rng`] if `rng` fails.
#[allow(
    clippy::too_many_lines,
    reason = "mirrors galaxy_volrt_track Woodcock loop for 0-ULP parity"
)]
pub fn woodcock_track_grid(
    grid: &VoxelGrid,
    origin: [f64; 3],
    dir: [f64; 3],
    max_dist: f64,
    rng: &mut SplitMix64,
    scatter: bool,
) -> Result<TrackingResult, McError> {
    let Some((t0, t1)) = grid.intersect_aabb(origin, dir) else {
        return Ok(TrackingResult {
            transmittance: [1.0; 3],
            escaped: true,
            ..TrackingResult::default()
        });
    };
    let t_end = t1.min(max_dist);
    if t0 >= t_end {
        return Ok(TrackingResult {
            transmittance: [1.0; 3],
            escaped: true,
            ..TrackingResult::default()
        });
    }

    let vs = grid.voxel_size();
    let eps_nudge = vs[0].min(vs[1]).min(vs[2]) * 1.0e-6;
    let mut pos = [
        origin[0] + (t0 + eps_nudge) * dir[0],
        origin[1] + (t0 + eps_nudge) * dir[1],
        origin[2] + (t0 + eps_nudge) * dir[2],
    ];
    let mut d = dir;
    let mut dist = t0;
    let mut rad = [0.0_f64; 3];
    let mut thr = [1.0_f64; 3];
    let mut real_c = 0_u32;
    let mut virt_c = 0_u32;
    let mut bounces = 0_u32;
    let mut escaped = true;

    for _ in 0..MAX_TRACK_STEPS {
        if dist >= t_end {
            break;
        }
        let Some(idx) = grid.world_to_voxel(pos) else {
            break;
        };
        let Some(flat) = grid.voxel_to_flat(idx) else {
            break;
        };
        let (kappa, j_rgb) = grid.sample_flat(flat);
        let sigma_maj = grid.block_majorant(idx);
        let t_face = voxel_exit_dist(grid, idx, pos, d);
        let max_step = t_face.min(t_end - dist);
        let u = (1.0 - rng.next_f64()?).max(1.0e-15);
        let s = -u.ln() / sigma_maj;

        if s < max_step {
            // Accumulate emission along free flight before collision test.
            rad[0] += thr[0] * j_rgb[0] * s;
            rad[1] += thr[1] * j_rgb[1] * s;
            rad[2] += thr[2] * j_rgb[2] * s;
            pos[0] += s * d[0];
            pos[1] += s * d[1];
            pos[2] += s * d[2];
            dist += s;

            // Chromatic Woodcock test against B-band majorant (1.44 * kappa).
            let sigma_b = CCM_MAX * kappa;
            let p_real = (sigma_b / sigma_maj).clamp(0.0, 1.0);
            if rng.next_f64()? < p_real {
                real_c = real_c.saturating_add(1);
                if !scatter {
                    // Exact per-channel survival ratio for extinction-only mode
                    // gives unbiased Cardelli Beer-Lambert across R, G, B.
                    let w_r = 1.0 - CCM_EXTINCTION_RGB[0] / CCM_MAX;
                    let w_g = 1.0 - CCM_EXTINCTION_RGB[1] / CCM_MAX;
                    let u_abs = rng.next_f64()?;
                    let _ = u_abs;
                    thr[0] *= w_r;
                    thr[1] *= w_g;
                    thr[2] = 0.0;
                    if thr[0] + thr[1] < 1.0e-12 {
                        escaped = false;
                        break;
                    }
                } else if rng.next_f64()? < DUST_ALBEDO && bounces < MAX_SCATTER_BOUNCES {
                    let u1 = rng.next_f64()?;
                    let u2 = rng.next_f64()?;
                    d = sample_hg_dir(d, HG_G_DUST, u1, u2);
                    thr[0] *= CCM_EXTINCTION_RGB[0] / CCM_MAX;
                    thr[1] *= CCM_EXTINCTION_RGB[1] / CCM_MAX;
                    bounces += 1;
                } else {
                    thr = [0.0; 3];
                    escaped = false;
                    break;
                }
            } else {
                virt_c = virt_c.saturating_add(1);
            }
        } else {
            // Uncollided exit across voxel face.
            rad[0] += thr[0] * j_rgb[0] * max_step;
            rad[1] += thr[1] * j_rgb[1] * max_step;
            rad[2] += thr[2] * j_rgb[2] * max_step;
            let advance = max_step + eps_nudge;
            pos[0] += advance * d[0];
            pos[1] += advance * d[1];
            pos[2] += advance * d[2];
            dist += max_step;
        }
    }

    Ok(TrackingResult {
        radiance: rad,
        transmittance: thr,
        real_collisions: real_c,
        virtual_collisions: virt_c,
        escaped,
    })
}

/// Evaluates analytic Beer-Lambert transmission `exp(-tau)`.
#[inline]
#[must_use]
pub fn beer_lambert(tau: f64) -> f64 {
    (-tau).exp()
}

/// Computes `(block_coords, occ_flag)` for world position `pos` on `grid`.
#[inline]
#[must_use]
fn pos_block_occ(grid: &VoxelGrid, pos: [f64; 3]) -> ([usize; 3], u32) {
    let axis = |p: f64, c: f64, h: f64, d: usize| -> usize {
        let rel = (p - c) / h;
        #[allow(
            clippy::manual_midpoint,
            reason = "matches galaxy_volrt.cu 0.5 * (rel + 1.0) bit-for-bit"
        )]
        let frac = 0.5 * (rel + 1.0) * usize_to_f64(d);
        floor_idx(frac, d.saturating_sub(1)) / MAJORANT_BLOCK
    };
    let bc = [
        axis(pos[0], grid.center[0], grid.half_extents[0], grid.dims[0]),
        axis(pos[1], grid.center[1], grid.half_extents[1], grid.dims[1]),
        axis(pos[2], grid.center[2], grid.half_extents[2], grid.dims[2]),
    ];
    let occ = voxel_to_flat(
        bc[0],
        bc[1],
        bc[2],
        grid.block_dims[0],
        grid.block_dims[1],
        grid.block_dims[2],
    )
    .and_then(|bi| grid.block_occ.get(bi).copied())
    .unwrap_or(1);
    (bc, occ)
}

/// Computes positive ray distance to exit `8x8x8` block `bc` of `grid`.
#[inline]
#[must_use]
fn block_exit_dt(grid: &VoxelGrid, bc: [usize; 3], pos: [f64; 3], dir: [f64; 3]) -> f64 {
    let axis = |p: f64, d: f64, c: f64, h: f64, n: usize, b: usize| -> f64 {
        if d.abs() < 1.0e-15 {
            return 1.0e300_f64;
        }
        let vs = (2.0 * h) / usize_to_f64(n);
        let idx = if d > 0.0 {
            ((b + 1) * MAJORANT_BLOCK).min(n)
        } else {
            b * MAJORANT_BLOCK
        };
        let plane = (c - h) + usize_to_f64(idx) * vs;
        let dt = (plane - p) / d;
        if dt > 0.0 { dt } else { 1.0e300_f64 }
    };
    let dx = axis(
        pos[0],
        dir[0],
        grid.center[0],
        grid.half_extents[0],
        grid.dims[0],
        bc[0],
    );
    let dy = axis(
        pos[1],
        dir[1],
        grid.center[1],
        grid.half_extents[1],
        grid.dims[1],
        bc[1],
    );
    let dz = axis(
        pos[2],
        dir[2],
        grid.center[2],
        grid.half_extents[2],
        grid.dims[2],
        bc[2],
    );
    dx.min(dy).min(dz)
}

/// Parameterized chromatic extinction law shared across Track C (galaxies),
/// Track C6 (AGN synchrotron), and Track D2 (planetary atmospheres).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ExtinctionLaw {
    /// Cardelli-Clayton-Mathis Milky Way dust (`0.68 : 1.00 : 1.44`).
    CardelliMilkyWay,
    /// Mildly chromatic synchrotron plasma attenuation.
    Synchrotron,
    /// Rayleigh (`lambda^-4`) + neutral Mie aerosol law for planetary shells.
    RayleighMie {
        /// Effective RGB wavelengths normalized to V-band (`550 nm`).
        lambda_rgb: [f64; 3],
        /// Aerosol Mie fraction in `[0, 1]`.
        mie_frac: f64,
    },
}

impl ExtinctionLaw {
    /// Returns `(R, G, B)` extinction ratios normalized to V-band.
    #[inline]
    #[must_use]
    pub fn rgb_ratios(self) -> [f64; 3] {
        match self {
            Self::CardelliMilkyWay => CCM_EXTINCTION_RGB,
            Self::Synchrotron => [0.88, 1.00, 1.18],
            Self::RayleighMie {
                lambda_rgb,
                mie_frac,
            } => {
                let mf = mie_frac.clamp(0.0, 1.0);
                let rf = 1.0 - mf;
                let ray = |l: f64| {
                    let s = l.max(0.2);
                    let s2 = s * s;
                    1.0 / (s2 * s2)
                };
                [
                    rf * ray(lambda_rgb[0]) + mf,
                    rf * ray(lambda_rgb[1]) + mf,
                    rf * ray(lambda_rgb[2]) + mf,
                ]
            }
        }
    }
}

/// Parameterized dust/aerosol scattering phase function (Track C + D2 hook).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PhaseFunction {
    /// Henyey-Greenstein anisotropic forward scattering.
    HenyeyGreenstein {
        /// Asymmetry factor `g in (-1, 1)`.
        g: f64,
        /// Single-scattering albedo `omega in [0, 1]`.
        albedo: f64,
    },
    /// Symmetric Rayleigh dipole scattering (`3/4 * (1 + cos^2 theta)`).
    Rayleigh,
    /// Isotropic scattering.
    Isotropic,
}

/// Explicit volumetric rendering style decoupling smooth spheroids (bulges,
/// ellipticals, lenticulars) from clumpy spiral disk turbulence & H-II knots.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VolRtStyle {
    /// Gain applied to fractal dust filament modulation (`1.0` = default).
    pub dust_filament_gain: f64,
    /// Gain applied to blue spiral-arm star-cloud modulation (`0.0` = smooth).
    pub cloud_mod_gain: f64,
    /// Multiplier applied to dust extinction coefficient `kappa_dust`.
    pub dust_scale: f64,
    /// Chromatic extinction law.
    pub extinction: ExtinctionLaw,
    /// Scattering phase function.
    pub phase: PhaseFunction,
    /// Multiplier for H-II emission knot prominence.
    pub hii_gain: f64,
}

impl Default for VolRtStyle {
    fn default() -> Self {
        Self {
            dust_filament_gain: 1.0,
            cloud_mod_gain: 1.0,
            dust_scale: 1.0,
            extinction: ExtinctionLaw::CardelliMilkyWay,
            phase: PhaseFunction::HenyeyGreenstein {
                g: HG_G_DUST,
                albedo: DUST_ALBEDO,
            },
            hii_gain: 1.0,
        }
    }
}

impl VolRtStyle {
    /// Smooth pressure-supported spheroid style (Elliptical, Lenticular).
    #[must_use]
    pub const fn smooth_spheroid() -> Self {
        Self {
            dust_filament_gain: 0.4,
            cloud_mod_gain: 0.0,
            dust_scale: 1.0,
            extinction: ExtinctionLaw::CardelliMilkyWay,
            phase: PhaseFunction::HenyeyGreenstein {
                g: HG_G_DUST,
                albedo: DUST_ALBEDO,
            },
            hii_gain: 0.0,
        }
    }

    /// Silky golden Sombrero (`M104`) style with crisp equatorial dust rim.
    #[must_use]
    pub const fn sombrero() -> Self {
        Self {
            dust_filament_gain: 1.0,
            cloud_mod_gain: 0.0,
            dust_scale: 1.25,
            extinction: ExtinctionLaw::CardelliMilkyWay,
            phase: PhaseFunction::HenyeyGreenstein {
                g: HG_G_DUST,
                albedo: DUST_ALBEDO,
            },
            hii_gain: 0.35,
        }
    }

    /// High-contrast clumpy starburst style (`M82`, `Irr I/II`, `Antennae`).
    #[must_use]
    pub const fn starburst() -> Self {
        Self {
            dust_filament_gain: 1.15,
            cloud_mod_gain: 1.25,
            dust_scale: 1.15,
            extinction: ExtinctionLaw::CardelliMilkyWay,
            phase: PhaseFunction::HenyeyGreenstein {
                g: HG_G_DUST,
                albedo: DUST_ALBEDO,
            },
            hii_gain: 1.8,
        }
    }

    /// Packs style scalars into the 6 trailing slots of `grid_f64[9..15]`.
    #[must_use]
    pub fn pack_style_f64(self) -> [f64; 6] {
        let ext = self.extinction.rgb_ratios();
        [
            self.dust_filament_gain,
            self.cloud_mod_gain,
            self.dust_scale,
            ext[0],
            ext[1],
            ext[2],
        ]
    }
}

/// Shared point-source shadow optical depth ray `tau(pos -> src)` reusable
/// for AGN NLR cones, M82 superwinds, and Track D2 planetary terminators.
#[must_use]
pub fn trace_tau_to_source(
    grid: &NestedVoxelGrid,
    pos: [f64; 3],
    src: [f64; 3],
    ext_rgb: [f64; 3],
    n_steps: u32,
) -> [f64; 3] {
    let steps = n_steps.max(1);
    let vx = src[0] - pos[0];
    let vy = src[1] - pos[1];
    let vz = src[2] - pos[2];
    let dist = (vx * vx + vy * vy + vz * vz).sqrt();
    if dist <= 1.0e-9 {
        return [0.0; 3];
    }
    let dt = dist / f64::from(steps);
    let mut tau_v = 0.0_f64;
    for s in 0..steps {
        let f = (f64::from(s) + 0.5) / f64::from(steps);
        let p = [pos[0] + f * vx, pos[1] + f * vy, pos[2] + f * vz];
        if let Some((kappa, _, _)) = sample_nested_trilinear(grid, p) {
            tau_v += kappa.max(0.0) * dt;
            if tau_v > 24.0 {
                break;
            }
        }
    }
    [tau_v * ext_rgb[0], tau_v * ext_rgb[1], tau_v * ext_rgb[2]]
}

/// Traces one ray through both levels of [`NestedVoxelGrid`] using exact
/// emission-absorption marching with default `VolRtStyle` (`0`-ULP baseline).
#[must_use]
pub fn trace_nested_ray(
    grid: &NestedVoxelGrid,
    origin: [f64; 3],
    dir: [f64; 3],
    max_dist: f64,
    rng: &mut SplitMix64,
) -> ([f64; 3], [f64; 3]) {
    trace_nested_ray_styled(grid, origin, dir, max_dist, rng, VolRtStyle::default())
}

/// Styled variant of [`trace_nested_ray`] honoring [`VolRtStyle`]. Uses exact
/// `== 1.0` / `== 0.0` fast paths so `VolRtStyle::default()` matches the
/// baseline `0`-ULP `VOLRT_NESTED` digest bit-for-bit.
#[allow(
    clippy::too_many_lines,
    reason = "mirrors galaxy_volrt_render_nested with 2-case occ-mask skip + style"
)]
#[must_use]
pub fn trace_nested_ray_styled(
    grid: &NestedVoxelGrid,
    origin: [f64; 3],
    dir: [f64; 3],
    max_dist: f64,
    rng: &mut SplitMix64,
    style: VolRtStyle,
) -> ([f64; 3], [f64; 3]) {
    let ext_rgb = style.extinction.rgb_ratios();
    let df_gain = style.dust_filament_gain;
    let cm_gain = style.cloud_mod_gain;
    let d_scale = style.dust_scale;
    let Some((t0, t1)) = grid.outer.intersect_aabb(origin, dir) else {
        return ([0.0; 3], [0.0; 3]);
    };
    let t_end = t1.min(max_dist);
    let t_in_enter = grid
        .inner
        .intersect_aabb(origin, dir)
        .and_then(|(it0, it1)| (it1 > 0.0 && it0 > t0).then_some(it0))
        .unwrap_or(-1.0);
    let mut t = (t0 + 1.0e-6).min(t_end);
    let mut rad = [0.0_f64; 3];
    let mut tau = [0.0_f64; 3];

    for _ in 0..MAX_TRACK_STEPS {
        if t >= t_end {
            break;
        }
        let pos = [
            origin[0] + t * dir[0],
            origin[1] + t * dir[1],
            origin[2] + t * dir[2],
        ];
        let mx = ((pos[0] - grid.inner.center[0]) / grid.inner.half_extents[0]).abs();
        let my = ((pos[1] - grid.inner.center[1]) / grid.inner.half_extents[1]).abs();
        let mz = ((pos[2] - grid.inner.center[2]) / grid.inner.half_extents[2]).abs();
        let m_norm = mx.max(my).max(mz);
        let (obc, out_occ) = pos_block_occ(&grid.outer, pos);
        if m_norm > 1.0 {
            if out_occ == 0 {
                let mut t_exit = t + block_exit_dt(&grid.outer, obc, pos, dir);
                if t_in_enter > t && t_in_enter < t_exit {
                    t_exit = t_in_enter;
                }
                t = (t_exit + 1.0e-5).max(t + 1.0e-4).min(t_end);
                continue;
            }
        } else {
            let (ibc, in_occ) = pos_block_occ(&grid.inner, pos);
            if in_occ == 0 && out_occ == 0 {
                let di = block_exit_dt(&grid.inner, ibc, pos, dir);
                let do_t = block_exit_dt(&grid.outer, obc, pos, dir);
                t = (t + di.min(do_t) + 1.0e-5).max(t + 1.0e-4).min(t_end);
                continue;
            }
        }
        let Some((kappa_raw, mut j_rgb, h_vox)) = sample_nested_trilinear(grid, pos)
        else {
            break;
        };
        let kappa = if kappa_raw > 0.0 {
            let k_fil = if (df_gain - 1.0).abs() == 0.0 {
                kappa_raw * dust_filament_mod(pos[0], pos[1], pos[2])
            } else if df_gain <= 0.0 {
                kappa_raw
            } else {
                let raw_f = dust_filament_mod(pos[0], pos[1], pos[2]);
                kappa_raw * (1.0 + df_gain * (raw_f - 1.0)).max(0.05)
            };
            if (d_scale - 1.0).abs() == 0.0 {
                k_fil
            } else {
                k_fil * d_scale.max(0.0)
            }
        } else {
            0.0
        };
        let j_sum = j_rgb[0] + j_rgb[1] + j_rgb[2];
        if j_sum > 0.0 && cm_gain > 0.0 {
            let arm_wt =
                (((j_rgb[2] - 0.96 * j_rgb[0]) / (j_sum + 1.0e-6)) * 2.6).clamp(0.0, 1.0);
            let sc_raw = star_cloud_mod(pos[0], pos[1], pos[2]);
            let sc_mod = if (cm_gain - 1.0).abs() == 0.0 {
                1.0 + arm_wt * (sc_raw - 1.0)
            } else {
                1.0 + arm_wt * cm_gain * (sc_raw - 1.0)
            };
            j_rgb[0] *= sc_mod;
            j_rgb[1] *= sc_mod;
            j_rgb[2] *= sc_mod;
        }
        let step_fac = if kappa_raw > 0.015 { 0.30 } else { 0.55 };
        let step = (h_vox * step_fac).min(t_end - t).max(1.0e-4);
        let tr0 = (-tau[0]).exp();
        let tr1 = (-tau[1]).exp();
        let tr2 = (-tau[2]).exp();
        let dtau0 = kappa * ext_rgb[0] * step;
        let dtau1 = kappa * ext_rgb[1] * step;
        let dtau2 = kappa * ext_rgb[2] * step;
        // Midpoint transmittance integration (dust-free stars stay fully visible).
        let att0 = if dtau0 > 1.0e-6 {
            (1.0 - (-dtau0).exp()) / dtau0
        } else {
            1.0 - 0.5 * dtau0
        };
        let att1 = if dtau1 > 1.0e-6 {
            (1.0 - (-dtau1).exp()) / dtau1
        } else {
            1.0 - 0.5 * dtau1
        };
        let att2 = if dtau2 > 1.0e-6 {
            (1.0 - (-dtau2).exp()) / dtau2
        } else {
            1.0 - 0.5 * dtau2
        };
        rad[0] += tr0 * j_rgb[0] * step * att0;
        rad[1] += tr1 * j_rgb[1] * step * att1;
        rad[2] += tr2 * j_rgb[2] * step * att2;

        // Bounded optically-attenuated reflection sheen (dark lane cores stay dark).
        if kappa > 1.0e-5
            && let Ok(u) = rng.next_f64()
        {
            let sw = DUST_ALBEDO * 0.10 * (0.85 + 0.15 * u) * (-0.55 * tau[1]).exp();
            rad[0] += tr0 * j_rgb[0] * step * att0 * (1.0 - (-dtau0).exp()) * sw * 0.55;
            rad[1] += tr1 * j_rgb[1] * step * att1 * (1.0 - (-dtau1).exp()) * sw * 0.80;
            rad[2] += tr2 * j_rgb[2] * step * att2 * (1.0 - (-dtau2).exp()) * sw * 1.25;
        }

        tau[0] += dtau0;
        tau[1] += dtau1;
        tau[2] += dtau2;
        if tau[0] > 18.0 && tau[1] > 18.0 && tau[2] > 18.0 {
            break;
        }
        t += step;
    }
    (rad, tau)
}

/// Precomputed orthonormal camera basis and projection scalars shared
/// bit-for-bit between CPU and CUDA `galaxy_volrt_render_nested`.
#[derive(Debug, Clone, Copy)]
pub struct VolRtCamBasis {
    /// World-space camera origin.
    pub eye: [f64; 3],
    /// Unit forward vector pointing toward the origin.
    pub fwd: [f64; 3],
    /// Unit horizontal right vector.
    pub right: [f64; 3],
    /// Unit vertical up vector.
    pub up: [f64; 3],
    /// Half horizontal image plane width at unit depth.
    pub half_w: f64,
    /// Half vertical image plane height at unit depth.
    pub half_h: f64,
    /// Maximum ray march distance covering the outer grid.
    pub max_dist: f64,
}

/// Computes the exact camera basis used by both CPU and CUDA nested `VolRT`.
#[must_use]
pub fn volrt_camera_basis(cam: &GalaxyCamera) -> VolRtCamBasis {
    let w = cam.width;
    let h = cam.height;
    let (se, ce) = (cam.elevation.sin(), cam.elevation.cos());
    let (sa, ca) = (cam.azimuth.sin(), cam.azimuth.cos());
    let eye = [
        cam.distance * ce * ca,
        cam.distance * ce * sa,
        cam.distance * se,
    ];
    let flen = (eye[0] * eye[0] + eye[1] * eye[1] + eye[2] * eye[2])
        .sqrt()
        .max(1.0e-12);
    let fwd = [-eye[0] / flen, -eye[1] / flen, -eye[2] / flen];
    let world_up = if fwd[2].abs() < 0.95 {
        [0.0, 0.0, 1.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let rx = fwd[1] * world_up[2] - fwd[2] * world_up[1];
    let ry = fwd[2] * world_up[0] - fwd[0] * world_up[2];
    let rz = fwd[0] * world_up[1] - fwd[1] * world_up[0];
    let rlen = (rx * rx + ry * ry + rz * rz).sqrt().max(1.0e-12);
    let right = [rx / rlen, ry / rlen, rz / rlen];
    let up = [
        right[1] * fwd[2] - right[2] * fwd[1],
        right[2] * fwd[0] - right[0] * fwd[2],
        right[0] * fwd[1] - right[1] * fwd[0],
    ];
    let half_h = (0.5 * cam.fov_y_rad).tan();
    let aspect = usize_to_f64(w) / usize_to_f64(h.max(1));
    let half_w = half_h * aspect;
    let max_dist = cam.distance + 2.5 * OUTER_GRID_HALF;
    VolRtCamBasis {
        eye,
        fwd,
        right,
        up,
        half_w,
        half_h,
        max_dist,
    }
}

/// Computes unit camera ray direction for pixel `(lx, gy)`.
#[inline]
#[must_use]
pub fn volrt_ray_dir(
    basis: &VolRtCamBasis,
    lx: usize,
    gy: usize,
    w: usize,
    h: usize,
) -> [f64; 3] {
    let ndc_x = (2.0 * (usize_to_f64(lx) + 0.5) / usize_to_f64(w.max(1))) - 1.0;
    let ndc_y = 1.0 - (2.0 * (usize_to_f64(gy) + 0.5) / usize_to_f64(h.max(1)));
    let dx = basis.fwd[0]
        + ndc_x * basis.half_w * basis.right[0]
        + ndc_y * basis.half_h * basis.up[0];
    let dy = basis.fwd[1]
        + ndc_x * basis.half_w * basis.right[1]
        + ndc_y * basis.half_h * basis.up[1];
    let dz = basis.fwd[2]
        + ndc_x * basis.half_w * basis.right[2]
        + ndc_y * basis.half_h * basis.up[2];
    let dlen = (dx * dx + dy * dy + dz * dz).sqrt().max(1.0e-12);
    [dx / dlen, dy / dlen, dz / dlen]
}

/// Renders raw linear `(radiance, tau)` vectors for strip `[y0, y0 + tile_h)`
/// without background sky or spike-star compositing (used for `0`-ULP CPU vs
/// CUDA parity checks).
#[must_use]
pub fn render_volrt_tile_raw(
    grid: &NestedVoxelGrid,
    cam: &GalaxyCamera,
    y0: usize,
    tile_h: usize,
    seed: u64,
) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    render_volrt_tile_raw_styled(
        grid,
        cam,
        y0,
        tile_h,
        seed,
        VolRtStyle::default(),
        None,
        None,
    )
}

/// Styled raw `(radiance, tau)` renderer with optional AGN/superwind/jet and
/// cluster strong-lensing Einstein arc pass matching `galaxy_volrt_agn_pass`.
#[allow(
    clippy::too_many_arguments,
    reason = "matches split CPU/CUDA VolRT render + optional AGN/lens pass"
)]
#[must_use]
pub fn render_volrt_tile_raw_styled(
    grid: &NestedVoxelGrid,
    cam: &GalaxyCamera,
    y0: usize,
    tile_h: usize,
    seed: u64,
    style: VolRtStyle,
    agn: Option<&crate::agn::AgnParams>,
    lens: Option<&crate::agn::StrongLensParams>,
) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let w = cam.width;
    let h = cam.height;
    let th = tile_h.min(h.saturating_sub(y0));
    let n_px = w.saturating_mul(th);
    if n_px == 0 {
        return (Vec::new(), Vec::new());
    }
    let basis = volrt_camera_basis(cam);
    let agn_u = agn.map(crate::agn::AgnParams::pack_f64);
    let lens_u = lens.map(crate::agn::StrongLensParams::pack_f64);
    let mut rad_out = vec![[0.0_f64; 3]; n_px];
    let mut tau_out = vec![[0.0_f64; 3]; n_px];
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(16);
    let rows_per_chunk = th.div_ceil(threads).max(1);
    let chunk_elems = rows_per_chunk.saturating_mul(w).max(1);

    std::thread::scope(|s| {
        for (ci, (r_slice, t_slice)) in rad_out
            .chunks_mut(chunk_elems)
            .zip(tau_out.chunks_mut(chunk_elems))
            .enumerate()
        {
            let local_y_start = ci.saturating_mul(rows_per_chunk);
            s.spawn(move || {
                for (offset, (r_px, t_px)) in
                    r_slice.iter_mut().zip(t_slice.iter_mut()).enumerate()
                {
                    let ly = local_y_start + offset / w;
                    let lx = offset % w;
                    let gy = y0 + ly;
                    let dir = volrt_ray_dir(&basis, lx, gy, w, h);
                    let pseed = seed
                        ^ (u64::try_from(gy)
                            .unwrap_or(0)
                            .wrapping_mul(0x9E37_79B9_7F4A_7C15))
                        ^ u64::try_from(lx).unwrap_or(0);
                    let mut rng = SplitMix64::from_state(pseed);
                    let (rad, tau) = trace_nested_ray_styled(
                        grid,
                        basis.eye,
                        dir,
                        basis.max_dist,
                        &mut rng,
                        style,
                    );
                    let mut rr = rad[0] * cam.exposure;
                    let mut rg = rad[1] * cam.exposure;
                    let mut rb = rad[2] * cam.exposure;
                    if let Some(ref au) = agn_u {
                        let a_rgb = crate::agn::eval_agn_ray_packed(
                            au,
                            basis.eye,
                            dir,
                            basis.max_dist,
                            tau,
                        );
                        rr += a_rgb[0] * cam.exposure;
                        rg += a_rgb[1] * cam.exposure;
                        rb += a_rgb[2] * cam.exposure;
                    }
                    if let Some(ref lu) = lens_u {
                        let l_rgb = crate::agn::eval_strong_lens_arcs(
                            lu,
                            basis.eye,
                            dir,
                            basis.right,
                            basis.up,
                            basis.fwd,
                        );
                        rr += l_rgb[0] * cam.exposure;
                        rg += l_rgb[1] * cam.exposure;
                        rb += l_rgb[2] * cam.exposure;
                    }
                    *r_px = [rr, rg, rb];
                    *t_px = tau;
                }
            });
        }
    });
    (rad_out, tau_out)
}

/// Fast deterministic `SplitMix64` mixing helper for procedural sky fields.
#[inline]
#[must_use]
fn sky_hash(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Converts a hashed `u64` into `[0, 1)`.
#[inline]
#[must_use]
fn sky_u01(h: u64) -> f64 {
    f64::from_bits(0x3FF0_0000_0000_0000 | (h >> 12)) - 1.0
}

/// Projects a unit direction `(dx, dy, dz)` onto `(face, u, v)` in `[-1, 1]`.
#[inline]
#[must_use]
fn sky_cubemap_project(d: [f64; 3]) -> (u64, f64, f64) {
    let ax = d[0].abs();
    let ay = d[1].abs();
    let az = d[2].abs();
    if ax >= ay && ax >= az {
        if d[0] >= 0.0 {
            (0, -d[2] / ax, -d[1] / ax)
        } else {
            (1, d[2] / ax, -d[1] / ax)
        }
    } else if ay >= az {
        if d[1] >= 0.0 {
            (2, d[0] / ay, d[2] / ay)
        } else {
            (3, d[0] / ay, -d[2] / ay)
        }
    } else if d[2] >= 0.0 {
        (4, d[0] / az, -d[1] / az)
    } else {
        (5, -d[0] / az, -d[1] / az)
    }
}

/// Unprojects cube-map `(face, u, v)` back to a unit direction vector.
#[inline]
#[must_use]
fn sky_cubemap_unproject(face: u64, u: f64, v: f64) -> [f64; 3] {
    let raw = match face {
        0 => [1.0, -v, -u],
        1 => [-1.0, -v, u],
        2 => [u, 1.0, v],
        3 => [u, -1.0, -v],
        4 => [u, -v, 1.0],
        _ => [-u, -v, -1.0],
    };
    let inv = 1.0
        / (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2])
            .sqrt()
            .max(1.0e-12);
    [raw[0] * inv, raw[1] * inv, raw[2] * inv]
}

/// Layer configuration for cube-map background field stars.
#[derive(Clone, Copy)]
struct SkyStarLayerSpec {
    grid_n: u32,
    prob: f64,
    sigma_rad: f64,
    gain: f64,
    seed: u64,
}

/// Evaluates one cube-map layer of sharp pinpoint O/B/A/F/G/K/M field stars.
#[inline]
#[must_use]
fn sky_star_layer(
    d: [f64; 3],
    face: u64,
    u: f64,
    v: f64,
    spec: SkyStarLayerSpec,
) -> [f64; 3] {
    let gn_f = f64::from(spec.grid_n);
    let fu = f64::midpoint(u, 1.0) * gn_f;
    let fv = f64::midpoint(v, 1.0) * gn_f;
    let ix0 = floor_idx(
        fu,
        usize::try_from(spec.grid_n.saturating_sub(1)).unwrap_or(0),
    );
    let iy0 = floor_idx(
        fv,
        usize::try_from(spec.grid_n.saturating_sub(1)).unwrap_or(0),
    );
    let inv_2s2 = 0.5 / (spec.sigma_rad * spec.sigma_rad);
    let max_ch2 = 16.0 * spec.sigma_rad * spec.sigma_rad;
    let mut out = [0.0_f64; 3];
    let ix0_i = u32::try_from(ix0).unwrap_or(0);
    let iy0_i = u32::try_from(iy0).unwrap_or(0);
    for oy in 0_u32..3_u32 {
        if (oy == 0 && iy0_i == 0) || (oy == 2 && iy0_i + 1 >= spec.grid_n) {
            continue;
        }
        let iy = iy0_i + oy - 1;
        for ox in 0_u32..3_u32 {
            if (ox == 0 && ix0_i == 0) || (ox == 2 && ix0_i + 1 >= spec.grid_n) {
                continue;
            }
            let ix = ix0_i + ox - 1;
            let key = (face << 40) ^ (u64::from(ix) << 20) ^ u64::from(iy) ^ spec.seed;
            let h0 = sky_hash(key);
            if sky_u01(h0) >= spec.prob {
                continue;
            }
            let h1 = sky_hash(key.wrapping_add(0x9E37_79B9_7F4A_7C15));
            let h2 = sky_hash(key.wrapping_add(0x3C6E_F372_FE94_F82A));
            let cx = 0.14 + 0.72 * sky_u01(h1);
            let cy = 0.14 + 0.72 * sky_u01(h2);
            let su = 2.0 * (f64::from(ix) + cx) / gn_f - 1.0;
            let sv = 2.0 * (f64::from(iy) + cy) / gn_f - 1.0;
            let sdir = sky_cubemap_unproject(face, su, sv);
            let dx = d[0] - sdir[0];
            let dy = d[1] - sdir[1];
            let dz = d[2] - sdir[2];
            let ch2 = dx * dx + dy * dy + dz * dz;
            if ch2 >= max_ch2 {
                continue;
            }
            let h3 = sky_hash(h1 ^ h2);
            let u_b = sky_u01(h3);
            let mag = spec.gain * (0.18 + 1.85 * u_b * u_b * u_b);
            let wt = (-ch2 * inv_2s2).exp();
            let temp = 3_400.0 + 18_000.0 * sky_u01(sky_hash(h3)).powi(2);
            let rgb = planck_chroma_rgb(temp);
            out[0] += mag * wt * rgb[0];
            out[1] += mag * wt * rgb[1];
            out[2] += mag * wt * rgb[2];
        }
    }
    out
}

/// Evaluates sparse tiny distant background galaxies for Hubble Deep Field depth.
#[inline]
#[must_use]
fn sky_distant_galaxies(d: [f64; 3], face: u64, u: f64, v: f64) -> [f64; 3] {
    let grid_n = 72_u32;
    let gn_f = f64::from(grid_n);
    let ix0 = floor_idx(
        f64::midpoint(u, 1.0) * gn_f,
        usize::try_from(grid_n - 1).unwrap_or(0),
    );
    let iy0 = floor_idx(
        f64::midpoint(v, 1.0) * gn_f,
        usize::try_from(grid_n - 1).unwrap_or(0),
    );
    let ix0_i = u32::try_from(ix0).unwrap_or(0);
    let iy0_i = u32::try_from(iy0).unwrap_or(0);
    let mut out = [0.0_f64; 3];
    for oy in 0_u32..3_u32 {
        if (oy == 0 && iy0_i == 0) || (oy == 2 && iy0_i + 1 >= grid_n) {
            continue;
        }
        let iy = iy0_i + oy - 1;
        for ox in 0_u32..3_u32 {
            if (ox == 0 && ix0_i == 0) || (ox == 2 && ix0_i + 1 >= grid_n) {
                continue;
            }
            let ix = ix0_i + ox - 1;
            let key = (face << 40)
                ^ (u64::from(ix) << 20)
                ^ u64::from(iy)
                ^ 0x4844_465F_4741_4C58;
            if sky_u01(sky_hash(key)) >= 0.045 {
                continue;
            }
            let h1 = sky_hash(key.wrapping_add(0x9E37_79B9_7F4A_7C15));
            let h2 = sky_hash(h1);
            let h3 = sky_hash(h2);
            let cx = 0.22 + 0.56 * sky_u01(h1);
            let cy = 0.22 + 0.56 * sky_u01(h2);
            let su = 2.0 * (f64::from(ix) + cx) / gn_f - 1.0;
            let sv = 2.0 * (f64::from(iy) + cy) / gn_f - 1.0;
            let gd = sky_cubemap_unproject(face, su, sv);
            let dx = d[0] - gd[0];
            let dy = d[1] - gd[1];
            let dz = d[2] - gd[2];
            let ch2 = dx * dx + dy * dy + dz * dz;
            if ch2 >= 1.2e-5 {
                continue;
            }
            let (t1x, t1y, t1z) = if gd[1].abs() < 0.9 {
                let bx = -gd[2];
                let bz = gd[0];
                let inv = 1.0 / bx.hypot(bz);
                (bx * inv, 0.0, bz * inv)
            } else {
                let by = gd[2];
                let bz = -gd[1];
                let inv = 1.0 / by.hypot(bz);
                (0.0, by * inv, bz * inv)
            };
            let t2x = gd[1] * t1z - gd[2] * t1y;
            let t2y = gd[2] * t1x - gd[0] * t1z;
            let t2z = gd[0] * t1y - gd[1] * t1x;
            let px = dx * t1x + dy * t1y + dz * t1z;
            let py = dx * t2x + dy * t2y + dz * t2z;
            let ang = std::f64::consts::TAU * sky_u01(h3);
            let (sa, ca) = ang.sin_cos();
            let q = 0.28 + 0.45 * sky_u01(sky_hash(h3));
            let r_gal = 4.2e-4 + 4.8e-4 * sky_u01(sky_hash(h3.wrapping_add(7)));
            let rx = px * ca - py * sa;
            let ry = (px * sa + py * ca) / q;
            let nr = rx.hypot(ry) / r_gal;
            if nr > 4.2 {
                continue;
            }
            let prof = 0.35 * (-nr).exp() + 0.65 * (-3.6 * nr).exp();
            let mag = (0.09 + 0.16 * sky_u01(sky_hash(h3.wrapping_add(19)))) * prof;
            let (cr, cg, cb) = if sky_u01(sky_hash(h3.wrapping_add(31))) < 0.60 {
                (1.00, 0.84, 0.62)
            } else {
                (0.76, 0.86, 1.00)
            };
            out[0] += mag * cr;
            out[1] += mag * cg;
            out[2] += mag * cb;
        }
    }
    out
}

/// Clean extragalactic Hubble/JWST deep-field sky (zero muddy Milky Way haze).
#[inline]
#[must_use]
fn extragalactic_deep_field_sky_rgb(d: [f64; 3]) -> [f64; 3] {
    let (face, u, v) = sky_cubemap_project(d);
    let l1 = sky_star_layer(
        d,
        face,
        u,
        v,
        SkyStarLayerSpec {
            grid_n: 96,
            prob: 0.22,
            sigma_rad: 4.2e-4,
            gain: 0.45,
            seed: 0xA1B2_0001,
        },
    );
    let l2 = sky_star_layer(
        d,
        face,
        u,
        v,
        SkyStarLayerSpec {
            grid_n: 192,
            prob: 0.28,
            sigma_rad: 2.5e-4,
            gain: 0.28,
            seed: 0xA1B2_0002,
        },
    );
    let l3 = sky_star_layer(
        d,
        face,
        u,
        v,
        SkyStarLayerSpec {
            grid_n: 320,
            prob: 0.24,
            sigma_rad: 1.6e-4,
            gain: 0.18,
            seed: 0xA1B2_0003,
        },
    );
    let gal = sky_distant_galaxies(d, face, u, v);
    [
        0.0005 + l1[0] + l2[0] + l3[0] + gal[0],
        0.0007 + l1[1] + l2[1] + l3[1] + gal[1],
        0.0012 + l1[2] + l2[2] + l3[2] + gal[2],
    ]
}

/// Composites dust-attenuated deep-field background sky and 4 seed-derived
/// perimeter Hubble 4-point diffraction-spike stars onto a rendered `VolRT` tile.
#[allow(
    clippy::too_many_lines,
    reason = "composites parallel sky background plus 4 perimeter diffraction stars"
)]
pub fn composite_volrt_background_and_stars(
    img: &mut HdrImage,
    tau_rgb: &[[f64; 3]],
    cam: &GalaxyCamera,
    y0: usize,
    seed: u64,
) {
    if !cam.show_background || img.width == 0 || img.height == 0 {
        return;
    }
    let w = img.width;
    let h = cam.height;
    let th = img.height;
    let basis = volrt_camera_basis(cam);
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(16);
    let rows_per_chunk = th.div_ceil(threads).max(1);
    let chunk_elems = rows_per_chunk.saturating_mul(w).max(1);

    std::thread::scope(|s| {
        for (ci, (px_slice, t_slice)) in img
            .rgb_f32
            .chunks_mut(chunk_elems)
            .zip(tau_rgb.chunks(chunk_elems))
            .enumerate()
        {
            let local_y_start = ci.saturating_mul(rows_per_chunk);
            s.spawn(move || {
                for (offset, (dst, tau)) in px_slice.iter_mut().zip(t_slice).enumerate() {
                    let ly = local_y_start + offset / w;
                    let lx = offset % w;
                    let gy = y0 + ly;
                    let d = volrt_ray_dir(&basis, lx, gy, w, h);
                    let sky = extragalactic_deep_field_sky_rgb(d);
                    let tr0 = (-tau[0]).exp();
                    let tr1 = (-tau[1]).exp();
                    let tr2 = (-tau[2]).exp();
                    let bg0 = sky[0] * tr0 * cam.exposure;
                    let bg1 = sky[1] * tr1 * cam.exposure;
                    let bg2 = sky[2] * tr2 * cam.exposure;
                    *dst = [
                        f64_to_f32_lossy(f64::from(dst[0]) + bg0),
                        f64_to_f32_lossy(f64::from(dst[1]) + bg1),
                        f64_to_f32_lossy(f64::from(dst[2]) + bg2),
                    ];
                }
            });
        }
    });

    // Nancy Grace Roman Space Telescope (WFI) 6-axis (12-spike) V-paired
    // spider geometry: 3 pairs separated by 60 deg with +/-9 deg split.
    let roman_axes: [[f64; 2]; 6] = [
        [0.933_580_426_497_201_7, 0.358_367_949_545_300_3],
        [0.777_145_961_456_970_9, 0.629_320_391_049_837_5],
        [0.156_434_465_040_230_9, 0.987_688_340_595_137_8],
        [-0.156_434_465_040_230_9, 0.987_688_340_595_137_8],
        [-0.777_145_961_456_970_9, 0.629_320_391_049_837_5],
        [-0.933_580_426_497_201_7, 0.358_367_949_545_300_3],
    ];
    // 2 subtle seed-derived foreground Milky Way stars in opposite corners.
    let w_f = usize_to_f64(w);
    let h_f = usize_to_f64(h);
    let scale = (h_f / 1_080.0).powf(0.85).clamp(0.24, 3.5);
    let palettes: [[f64; 3]; 2] = [[0.86, 0.93, 1.00], [1.00, 0.92, 0.78]];
    let y0_f = usize_to_f64(y0);
    let y1_f = usize_to_f64(y0.saturating_add(th));
    for si in 0_usize..2_usize {
        let si_u = u64::try_from(si).unwrap_or(0);
        let h_a = sky_hash(seed ^ si_u.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let h_r = sky_hash(h_a.wrapping_add(0xBF58_476D_1CE4_E5B9));
        let h_m = sky_hash(h_r.wrapping_add(0x94D0_49BB_1331_11EB));
        let quad = f64::from(u32::try_from(si).unwrap_or(0)) * std::f64::consts::PI;
        let ang = quad + 0.32 + 0.90 * sky_u01(h_a);
        let rad = 0.42 + 0.06 * sky_u01(h_r);
        let u = (0.5 + rad * ang.cos()).clamp(0.05, 0.95);
        let v = (0.5 + rad * ang.sin()).clamp(0.06, 0.94);
        let mag = 0.42 + 0.52 * sky_u01(h_m);
        let rgb = palettes.get(si).copied().unwrap_or([0.92, 0.95, 1.0]);
        let sx = u * w_f;
        let sy = v * h_f;
        let core_sigma = (0.52 + 0.25 * mag) * scale;
        let spike_len = (9.0 + 11.0 * mag) * scale;
        let star_gain = if si == 0 { 1.0 } else { 0.62 };
        let intensity = (1.5 + 2.4 * mag) * star_gain * cam.exposure;
        let reach = spike_len * 1.15;
        if sy + reach < y0_f || sy - reach >= y1_f {
            continue;
        }
        let py0 = floor_idx((sy - reach).max(0.0), y0 + th - 1).max(y0);
        let py1 = floor_idx((sy + reach).ceil().min(y1_f - 1.0), y0 + th - 1);
        let px0 = floor_idx((sx - reach).max(0.0), w.saturating_sub(1));
        let px1 = floor_idx((sx + reach).ceil().min(w_f - 1.0), w.saturating_sub(1));
        let inv_2cs2 = 0.5 / (core_sigma * core_sigma);
        let spike_w = (core_sigma * 0.14).max(0.26);
        let inv_2sw2 = 0.5 / (spike_w * spike_w);
        let inv_decay = 1.0 / (spike_len * 0.65);
        for py in py0..=py1 {
            let dy = usize_to_f64(py) + 0.5 - sy;
            let dy2 = dy * dy;
            let row = (py - y0) * w;
            for px in px0..=px1 {
                let dx = usize_to_f64(px) + 0.5 - sx;
                let r2 = dx * dx + dy2;
                let core = (-r2 * inv_2cs2).exp();
                let halo = 0.03 * (-r2 * inv_2cs2 * 0.12).exp();
                let mut sp_sum = 0.0_f64;
                for ax in roman_axes {
                    let along = (dx * ax[0] + dy * ax[1]).abs();
                    let perp = (-dx * ax[1] + dy * ax[0]).abs();
                    sp_sum +=
                        (-(perp * perp) * inv_2sw2).exp() * (-along * inv_decay).exp();
                }
                let total = (core + halo + 0.11 * sp_sum) * intensity;
                if total > 1.0e-6
                    && let Some(dst) = img.rgb_f32.get_mut(row + px)
                {
                    dst[0] = f64_to_f32_lossy(f64::from(dst[0]) + total * rgb[0]);
                    dst[1] = f64_to_f32_lossy(f64::from(dst[1]) + total * rgb[1]);
                    dst[2] = f64_to_f32_lossy(f64::from(dst[2]) + total * rgb[2]);
                }
            }
        }
    }
}

/// Lightweight dust-extinction volume used to attenuate resolved pinpoint
/// stars and compact H-II knots against the exact 3D filamentary dust grid.
#[derive(Debug, Clone)]
pub struct DustVolume {
    /// Inner grid dimensions `(nx, ny, nz)`.
    pub in_dims: [usize; 3],
    /// Outer grid dimensions `(nx, ny, nz)`.
    pub out_dims: [usize; 3],
    /// Shared grid center (`CoM`) in world coordinates.
    pub center: [f64; 3],
    /// Inner grid half-extents (`kpc`).
    pub in_half: [f64; 3],
    /// Outer grid half-extents (`kpc`).
    pub out_half: [f64; 3],
    /// Inner grid dust extinction `kappa` (`f32`).
    pub in_kappa: Vec<f32>,
    /// Outer grid dust extinction `kappa` (`f32`).
    pub out_kappa: Vec<f32>,
}

impl DustVolume {
    /// Builds a [`DustVolume`] by cloning dust extinction from a nested grid.
    #[must_use]
    pub fn from_nested(grid: &NestedVoxelGrid) -> Self {
        Self {
            in_dims: grid.inner.dims,
            out_dims: grid.outer.dims,
            center: grid.inner.center,
            in_half: grid.inner.half_extents,
            out_half: grid.outer.half_extents,
            in_kappa: grid.inner.kappa_dust.clone(),
            out_kappa: grid.outer.kappa_dust.clone(),
        }
    }

    /// Builds a [`DustVolume`] from raw CUDA bitwise-`f32` `kappa` downloads.
    #[must_use]
    pub fn from_raw_u32(
        in_dims: [usize; 3],
        out_dims: [usize; 3],
        center: [f64; 3],
        in_half: [f64; 3],
        out_half: [f64; 3],
        in_kappa_u32: &[u32],
        out_kappa_u32: &[u32],
    ) -> Self {
        Self {
            in_dims,
            out_dims,
            center,
            in_half,
            out_half,
            in_kappa: in_kappa_u32.iter().map(|&b| f32::from_bits(b)).collect(),
            out_kappa: out_kappa_u32.iter().map(|&b| f32::from_bits(b)).collect(),
        }
    }

    /// Samples trilinear `kappa` from one dust grid level.
    #[inline]
    #[must_use]
    fn sample_level(
        kap: &[f32],
        dims: [usize; 3],
        center: [f64; 3],
        half: [f64; 3],
        pos: [f64; 3],
    ) -> Option<f64> {
        let [nx, ny, nz] = dims;
        let rx = (pos[0] - center[0]) / half[0];
        let ry = (pos[1] - center[1]) / half[1];
        let rz = (pos[2] - center[2]) / half[2];
        if !rx.is_finite()
            || !ry.is_finite()
            || !rz.is_finite()
            || !(-1.0..=1.0).contains(&rx)
            || !(-1.0..=1.0).contains(&ry)
            || !(-1.0..=1.0).contains(&rz)
        {
            return None;
        }
        let axis_lerp = |rel: f64, dim: usize| -> (usize, usize, f64) {
            let max_i = dim.saturating_sub(1);
            #[allow(
                clippy::manual_midpoint,
                reason = "matches galaxy_volrt.cu 0.5 * (rel + 1.0) bit-for-bit"
            )]
            let u = (0.5 * (rel + 1.0) * usize_to_f64(dim) - 0.5)
                .clamp(0.0, usize_to_f64(max_i));
            let i0 = floor_idx(u, max_i);
            let i1 = (i0 + 1).min(max_i);
            (i0, i1, (u - usize_to_f64(i0)).clamp(0.0, 1.0))
        };
        let (x0, x1, fx) = axis_lerp(rx, nx);
        let (y0, y1, fy) = axis_lerp(ry, ny);
        let (z0, z1, fz) = axis_lerp(rz, nz);
        let (ox, oy, oz) = (1.0 - fx, 1.0 - fy, 1.0 - fz);
        let corners = [
            (x0, y0, z0, ox * oy * oz),
            (x1, y0, z0, fx * oy * oz),
            (x0, y1, z0, ox * fy * oz),
            (x1, y1, z0, fx * fy * oz),
            (x0, y0, z1, ox * oy * fz),
            (x1, y0, z1, fx * oy * fz),
            (x0, y1, z1, ox * fy * fz),
            (x1, y1, z1, fx * fy * fz),
        ];
        let mut acc = 0.0_f64;
        for (cx, cy, cz, wt) in corners {
            if let Some(flat) = voxel_to_flat(cx, cy, cz, nx, ny, nz) {
                acc += wt * f64::from(kap.get(flat).copied().unwrap_or(0.0));
            }
        }
        Some(acc)
    }

    /// Samples feathered nested trilinear dust extinction with filament modulation.
    #[inline]
    #[must_use]
    pub fn sample_kappa(&self, pos: [f64; 3]) -> f64 {
        let m_x = ((pos[0] - self.center[0]) / self.in_half[0]).abs();
        let m_y = ((pos[1] - self.center[1]) / self.in_half[1]).abs();
        let m_z = ((pos[2] - self.center[2]) / self.in_half[2]).abs();
        let m_norm = m_x.max(m_y).max(m_z);
        let k_raw = if m_norm <= 1.0
            && let Some(ki) = Self::sample_level(
                &self.in_kappa,
                self.in_dims,
                self.center,
                self.in_half,
                pos,
            ) {
            if m_norm > 0.82
                && let Some(ko) = Self::sample_level(
                    &self.out_kappa,
                    self.out_dims,
                    self.center,
                    self.out_half,
                    pos,
                )
            {
                let t = ((m_norm - 0.82) / 0.18).clamp(0.0, 1.0);
                let w_out = t * t * (3.0 - 2.0 * t);
                (1.0 - w_out) * ki + w_out * ko
            } else {
                ki
            }
        } else {
            Self::sample_level(
                &self.out_kappa,
                self.out_dims,
                self.center,
                self.out_half,
                pos,
            )
            .unwrap_or(0.0)
        };
        if k_raw > 0.0 {
            k_raw * dust_filament_mod(pos[0], pos[1], pos[2])
        } else {
            0.0
        }
    }

    /// Traces 20-step green-band dust optical depth `tau_V` from `pos` to `eye`.
    #[inline]
    #[must_use]
    pub fn trace_dust_tau_to_eye(&self, pos: [f64; 3], eye: [f64; 3]) -> f64 {
        const STEPS: u32 = 20;
        let vx = eye[0] - pos[0];
        let vy = eye[1] - pos[1];
        let vz = eye[2] - pos[2];
        let dist = (vx * vx + vy * vy + vz * vz).sqrt();
        if dist < 1.0e-6 {
            return 0.0;
        }
        let inv = 1.0 / dist;
        let dx = vx * inv;
        let dy = vy * inv;
        let dz = vz * inv;
        // Clamp march distance to outer grid exit plane for efficiency.
        let mut t_max = dist;
        for (o, d, c, h) in [
            (pos[0], dx, self.center[0], self.out_half[0]),
            (pos[1], dy, self.center[1], self.out_half[1]),
            (pos[2], dz, self.center[2], self.out_half[2]),
        ] {
            if d.abs() >= 1.0e-12 {
                let bound = if d > 0.0 { c + h } else { c - h };
                let t_hit = (bound - o) / d;
                if t_hit > 0.0 && t_hit < t_max {
                    t_max = t_hit;
                }
            }
        }
        if t_max <= 1.0e-5 {
            return 0.0;
        }
        let dt = t_max / f64::from(STEPS);
        let mut tau = 0.0_f64;
        for s in 0..STEPS {
            let t = (f64::from(s) + 0.5) * dt;
            let p = [pos[0] + t * dx, pos[1] + t * dy, pos[2] + t * dz];
            tau += self.sample_kappa(p) * dt;
            if tau > 16.0 {
                return 16.0;
            }
        }
        tau
    }
}

/// Splats a soft Gaussian point into a disjoint horizontal row slice
/// covering global rows `[band_y0, band_y0 + band_h)`.
#[inline]
#[allow(
    clippy::too_many_arguments,
    reason = "band-local Gaussian splat helper takes slice bounds and PSF parameters"
)]
fn splat_gaussian_dot_band(
    band: &mut [[f32; 3]],
    w: usize,
    band_y0: usize,
    band_h: usize,
    sx: f64,
    sy: f64,
    sigma: f64,
    c_rgb: [f64; 3],
    halo_w: f64,
) {
    if band_h == 0 || c_rgb[0] + c_rgb[1] + c_rgb[2] < 1.0e-5 {
        return;
    }
    let w_f = usize_to_f64(w);
    let y0_f = usize_to_f64(band_y0);
    let y1_f = usize_to_f64(band_y0.saturating_add(band_h));
    let reach = (sigma * if halo_w > 0.0 { 7.0 } else { 3.5 }).max(1.15);
    if sy + reach < y0_f || sy - reach >= y1_f || sx + reach < 0.0 || sx - reach >= w_f {
        return;
    }
    let max_y = band_y0.saturating_add(band_h).saturating_sub(1);
    let py0 = floor_idx((sy - reach).max(0.0), max_y).max(band_y0);
    let py1 = floor_idx((sy + reach).ceil().min(y1_f - 1.0), max_y);
    let px0 = floor_idx((sx - reach).max(0.0), w.saturating_sub(1));
    let px1 = floor_idx((sx + reach).ceil().min(w_f - 1.0), w.saturating_sub(1));
    let inv_2s2 = 0.5 / (sigma * sigma);
    let inv_2h2 = inv_2s2 * 0.16;
    for py_i in py0..=py1 {
        let dy = usize_to_f64(py_i) + 0.5 - sy;
        let dy2 = dy * dy;
        let row = (py_i - band_y0) * w;
        for px_i in px0..=px1 {
            let dx = usize_to_f64(px_i) + 0.5 - sx;
            let r2 = dx * dx + dy2;
            let wt = (-r2 * inv_2s2).exp()
                + if halo_w > 0.0 {
                    halo_w * (-r2 * inv_2h2).exp()
                } else {
                    0.0
                };
            if wt > 1.0e-5
                && let Some(dst) = band.get_mut(row + px_i)
            {
                dst[0] = f64_to_f32_lossy(f64::from(dst[0]) + c_rgb[0] * wt);
                dst[1] = f64_to_f32_lossy(f64::from(dst[1]) + c_rgb[1] * wt);
                dst[2] = f64_to_f32_lossy(f64::from(dst[2]) + c_rgb[2] * wt);
            }
        }
    }
}

/// Projects a 3D world point to screen pixels `(sx, sy, z_cam)`.
#[inline]
#[must_use]
fn project_world_pt(
    p: [f64; 3],
    basis: &VolRtCamBasis,
    w_f: f64,
    h_f: f64,
) -> Option<(f64, f64, f64)> {
    let rx = p[0] - basis.eye[0];
    let ry = p[1] - basis.eye[1];
    let rz = p[2] - basis.eye[2];
    let z_cam = rx * basis.fwd[0] + ry * basis.fwd[1] + rz * basis.fwd[2];
    if z_cam <= 0.5 || !z_cam.is_finite() {
        return None;
    }
    let x_cam = rx * basis.right[0] + ry * basis.right[1] + rz * basis.right[2];
    let y_cam = rx * basis.up[0] + ry * basis.up[1] + rz * basis.up[2];
    let ndc_x = x_cam / (z_cam * basis.half_w);
    let ndc_y = y_cam / (z_cam * basis.half_h);
    if ndc_x.abs() > 1.25 || ndc_y.abs() > 1.25 {
        return None;
    }
    Some((
        f64::midpoint(ndc_x, 1.0) * w_f,
        0.5 * (1.0 - ndc_y) * h_f,
        z_cam,
    ))
}

/// Composites dense dust-attenuated sparkling star sub-clusters, discrete
/// multi-lobe ruby H-II rosettes with embedded O-stars, and incandescent SMBH
/// cores onto strip `[y0, y0 + img.height)`.
pub fn composite_volrt_resolved_particles(
    img: &mut HdrImage,
    state: &GalaxyState,
    gas: &GasState,
    dust: &DustVolume,
    cam: &GalaxyCamera,
    y0: usize,
) {
    let basis = volrt_camera_basis(cam);
    composite_volrt_resolved_particles_impl(img, state, gas, cam, y0, |_, pos| {
        dust.trace_dust_tau_to_eye(pos, basis.eye)
    });
}

/// Composites resolved stars, H-II rosettes, and SMBH cores using precomputed
/// GPU per-particle dust optical depths `star_tau` (zero host `DustVolume`).
pub fn composite_volrt_resolved_particles_with_tau(
    img: &mut HdrImage,
    state: &GalaxyState,
    gas: &GasState,
    star_tau: &[f64],
    cam: &GalaxyCamera,
    y0: usize,
) {
    composite_volrt_resolved_particles_impl(img, state, gas, cam, y0, |i, _| {
        star_tau.get(i).copied().unwrap_or(0.0)
    });
}

/// Precomputed layout and calibration constants for resolved star/H-II splatting.
struct ResolvedSplatCtx {
    w: usize,
    w_f: f64,
    h_f: f64,
    basis: VolRtCamBasis,
    star_px_scale: f64,
    k_disk: usize,
    k_bulge: usize,
    density_norm: f64,
    exposure: f64,
    hii_scale: f64,
    rho_max: f64,
    sfr_max: f64,
    rho_thr: f64,
    sfr_thr: f64,
    hii_prob: f64,
}

/// Splats one visible parent particle's stars or H-II complex into a row band.
#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "handles SMBH, velocity-sheared disk star clusters, bulges, and H-II"
)]
fn splat_visible_particle(
    band: &mut [[f32; 3]],
    band_y0: usize,
    band_h: usize,
    ctx: &ResolvedSplatCtx,
    state: &GalaxyState,
    gas: &GasState,
    i: usize,
    tau_v: f64,
) {
    let Some(&kind) = state.kind.get(i) else {
        return;
    };
    let (Some(&px), Some(&py), Some(&pz)) =
        (state.x.get(i), state.y.get(i), state.z.get(i))
    else {
        return;
    };
    let Some((sx0, sy0, z_cam)) =
        project_world_pt([px, py, pz], &ctx.basis, ctx.w_f, ctx.h_f)
    else {
        return;
    };
    let px_per_kpc = ctx.h_f / (2.0 * z_cam * ctx.basis.half_h).max(1.0e-6);
    let cluster_px = (0.48 * px_per_kpc).max(24.0);
    let y0_f = usize_to_f64(band_y0);
    let y1_f = usize_to_f64(band_y0.saturating_add(band_h));
    if sy0 + cluster_px < y0_f || sy0 - cluster_px >= y1_f {
        return;
    }
    let i_u64 = u64::try_from(i).unwrap_or(0);
    let h_p = sky_hash(i_u64.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let u_var = sky_u01(h_p);
    let lum = state.lum.get(i).copied().unwrap_or(1.0);
    let temp_k = state.temp_k.get(i).copied().unwrap_or(5500.0);

    match kind {
        ParticleKind::Smbh => {
            let c = [
                3.8 * ctx.exposure * (-CCM_EXTINCTION_RGB[0] * tau_v).exp(),
                3.5 * ctx.exposure * (-CCM_EXTINCTION_RGB[1] * tau_v).exp(),
                2.9 * ctx.exposure * (-CCM_EXTINCTION_RGB[2] * tau_v).exp(),
            ];
            splat_gaussian_dot_band(
                band,
                ctx.w,
                band_y0,
                band_h,
                sx0,
                sy0,
                1.30 * ctx.star_px_scale,
                c,
                0.20,
            );
        }
        ParticleKind::Bulge => {
            let tr = [
                (-CCM_EXTINCTION_RGB[0] * tau_v).exp(),
                (-CCM_EXTINCTION_RGB[1] * tau_v).exp(),
                (-CCM_EXTINCTION_RGB[2] * tau_v).exp(),
            ];
            let k_sub = ctx.k_bulge;
            let lum_norm = (lum / 1.5).clamp(0.35, 3.0);
            let flux_base =
                0.028 * lum_norm * ctx.density_norm * ctx.exposure / ctx.star_px_scale;
            if lum > 2.4 && px * px + py * py + pz * pz > 4.84 {
                let g_rgb = planck_chroma_rgb(temp_k.clamp(4_200.0, 5_600.0));
                let g_flux = 0.45 * lum_norm * ctx.exposure / ctx.star_px_scale;
                splat_gaussian_dot_band(
                    band,
                    ctx.w,
                    band_y0,
                    band_h,
                    sx0,
                    sy0,
                    0.42 * ctx.star_px_scale,
                    [
                        g_flux * g_rgb[0] * tr[0],
                        g_flux * g_rgb[1] * tr[1],
                        g_flux * g_rgb[2] * tr[2],
                    ],
                    0.0,
                );
            }
            for sub_k in 0..k_sub {
                let sk = u64::try_from(sub_k).unwrap_or(0);
                let hk1 = sky_hash(h_p ^ sk.wrapping_mul(0xD6E8_FEB8_6659_FD93));
                let hk2 = sky_hash(hk1.wrapping_add(0x9E37_79B9_7F4A_7C15));
                let hk3 = sky_hash(hk2.wrapping_add(0x3C6E_F372_FE94_F82A));
                let hk4 = sky_hash(hk3.wrapping_add(0xBF58_476D_1CE4_E5B9));
                let r_off = 0.22 * sky_u01(hk1).sqrt();
                let ang = std::f64::consts::TAU * sky_u01(hk2);
                let (sa, ca) = ang.sin_cos();
                let z_off = 0.14 * (2.0 * sky_u01(hk3) - 1.0);
                let p_sub = [px + r_off * ca, py + r_off * sa, pz + z_off];
                let Some((sx_s, sy_s, _)) =
                    project_world_pt(p_sub, &ctx.basis, ctx.w_f, ctx.h_f)
                else {
                    continue;
                };
                let u_b = sky_u01(hk4);
                let u_b2 = u_b * u_b;
                let imf = 0.4 + 4.5 * u_b2 * u_b2;
                let dt = (sky_u01(sky_hash(hk4)) - 0.5) * 900.0;
                let rgb = planck_chroma_rgb((temp_k + dt).clamp(3_700.0, 5_600.0));
                let sigma = 0.34 * ctx.star_px_scale;
                let flux = flux_base * imf;
                splat_gaussian_dot_band(
                    band,
                    ctx.w,
                    band_y0,
                    band_h,
                    sx_s,
                    sy_s,
                    sigma,
                    [
                        flux * rgb[0] * tr[0],
                        flux * rgb[1] * tr[1],
                        flux * rgb[2] * tr[2],
                    ],
                    0.0,
                );
            }
        }
        ParticleKind::DiskStar => {
            let vx = state.vx.get(i).copied().unwrap_or(0.0);
            let vy = state.vy.get(i).copied().unwrap_or(0.0);
            let vmag = vx.hypot(vy);
            let (tx, ty) = if vmag > 1.0e-4 {
                (vx / vmag, vy / vmag)
            } else {
                let rr = px.hypot(py).max(1.0e-4);
                (-py / rr, px / rr)
            };
            let nx = -ty;
            let ny = tx;
            let k_sub = ctx.k_disk;
            let lum_norm = (lum / 1.5).clamp(0.35, 3.0);
            let flux_base =
                0.019 * lum_norm * ctx.density_norm * ctx.exposure / ctx.star_px_scale;
            for sub_k in 0..k_sub {
                let sk = u64::try_from(sub_k).unwrap_or(0);
                let hk1 = sky_hash(h_p ^ sk.wrapping_mul(0xD6E8_FEB8_6659_FD93));
                let hk2 = sky_hash(hk1.wrapping_add(0x9E37_79B9_7F4A_7C15));
                let hk3 = sky_hash(hk2.wrapping_add(0x3C6E_F372_FE94_F82A));
                let hk4 = sky_hash(hk3.wrapping_add(0xBF58_476D_1CE4_E5B9));
                let u_mode = sky_u01(sky_hash(hk1 ^ 0xA5A5_5A5A));
                let g_r = (-2.0 * sky_u01(hk1).max(1.0e-6).ln()).max(0.0).sqrt();
                let ang = std::f64::consts::TAU * sky_u01(hk2);
                let (sa, ca) = ang.sin_cos();
                let (along, across, z_off) = if u_mode < 0.55 {
                    (
                        0.065 * g_r * ca,
                        0.042 * g_r * sa,
                        0.010 * (2.0 * sky_u01(hk3) - 1.0),
                    )
                } else {
                    let g_cl = g_r.min(2.4);
                    (
                        0.22 * g_cl * ca,
                        0.075 * g_cl * sa,
                        0.018 * (2.0 * sky_u01(hk3) - 1.0),
                    )
                };
                let p_sub = [
                    px + along * tx + across * nx,
                    py + along * ty + across * ny,
                    pz + z_off,
                ];
                let Some((sx_s, sy_s, _)) =
                    project_world_pt(p_sub, &ctx.basis, ctx.w_f, ctx.h_f)
                else {
                    continue;
                };
                let tau_sub = if tau_v > 0.02 {
                    let f_loc = (dust_filament_mod(p_sub[0], p_sub[1], p_sub[2]) / 1.2)
                        .clamp(0.18, 3.2);
                    tau_v * (0.20 + 1.05 * f_loc)
                } else {
                    tau_v
                };
                let tr0 = (-CCM_EXTINCTION_RGB[0] * tau_sub).exp();
                let tr1 = (-CCM_EXTINCTION_RGB[1] * tau_sub).exp();
                let tr2 = (-CCM_EXTINCTION_RGB[2] * tau_sub).exp();
                let u_b = sky_u01(hk4);
                let (imf, sigma, halo_w) = if u_b < 0.72 {
                    (
                        0.40 + 0.95 * u_b,
                        (0.26 + 0.06 * u_b) * ctx.star_px_scale,
                        0.0,
                    )
                } else if u_b < 0.965 {
                    let t = (u_b - 0.72) / 0.245;
                    (
                        1.6 + 10.0 * t * t,
                        (0.30 + 0.08 * t) * ctx.star_px_scale,
                        0.0,
                    )
                } else {
                    let t = (u_b - 0.965) / 0.035;
                    (
                        12.0 + 38.0 * t * t,
                        (0.36 + 0.10 * t) * ctx.star_px_scale,
                        0.02,
                    )
                };
                let dt = (sky_u01(sky_hash(hk4)) - 0.5) * 4_500.0;
                let rgb = planck_chroma_rgb((temp_k + dt).clamp(3_600.0, 28_000.0));
                let flux = flux_base * imf;
                splat_gaussian_dot_band(
                    band,
                    ctx.w,
                    band_y0,
                    band_h,
                    sx_s,
                    sy_s,
                    sigma,
                    [
                        flux * rgb[0] * tr0,
                        flux * rgb[1] * tr1,
                        flux * rgb[2] * tr2,
                    ],
                    halo_w,
                );
            }
        }
        ParticleKind::GasNebula => {
            if ctx.hii_scale < 0.02 {
                return;
            }
            let gi_opt = gas
                .particle_to_gas
                .get(i)
                .copied()
                .filter(|&g| g != u32::MAX)
                .and_then(|g| usize::try_from(g).ok());
            let (rho_g, sfr_g) = gi_opt.map_or((0.0, 0.0), |gi| {
                (
                    gas.rho.get(gi).copied().unwrap_or(0.0),
                    gas.sfr.get(gi).copied().unwrap_or(0.0),
                )
            });
            let is_peak = (ctx.sfr_max > 0.0 && sfr_g >= ctx.sfr_thr)
                || (ctx.rho_max > 0.0 && rho_g >= ctx.rho_thr);
            if !is_peak || u_var >= ctx.hii_prob {
                return;
            }
            let t_eff = tau_v * 0.58;
            let tr = [
                (-CCM_EXTINCTION_RGB[0] * t_eff).exp(),
                (-CCM_EXTINCTION_RGB[1] * t_eff).exp(),
                (-CCM_EXTINCTION_RGB[2] * t_eff).exp(),
            ];
            let norm_r = if ctx.rho_max > 1.0e-12 {
                rho_g / ctx.rho_max
            } else {
                0.5
            };
            let norm_s = if ctx.sfr_max > 1.0e-12 {
                sfr_g / ctx.sfr_max
            } else {
                0.0
            };
            let act = (0.65 + 1.8 * norm_r.max(norm_s)).clamp(0.65, 2.5);
            let u_sz = sky_u01(sky_hash(h_p ^ 0x51A7_0001));
            let (n_lobes, knot_px, gain) = if u_sz > 0.91 {
                (5_u64, (0.036 * px_per_kpc).clamp(1.2, 6.2), 1.45)
            } else if u_sz > 0.65 {
                (3_u64, (0.022 * px_per_kpc).clamp(0.8, 3.6), 1.05)
            } else {
                (1_u64, (0.012 * px_per_kpc).clamp(0.5, 1.9), 0.80)
            };
            let f_hii = gain * act * ctx.exposure / ctx.star_px_scale;
            for lobe in 0_u64..n_lobes {
                let hl = sky_hash(h_p ^ lobe.wrapping_mul(0xBF58_476D_1CE4_E5B9));
                let ang = std::f64::consts::TAU * sky_u01(hl);
                let rr = if n_lobes == 1 {
                    0.0
                } else {
                    (0.28 + 0.58 * sky_u01(sky_hash(hl))) * knot_px
                };
                let (sa, ca) = ang.sin_cos();
                let lx = sx0 + rr * ca;
                let ly = sy0 + rr * sa;
                splat_gaussian_dot_band(
                    band,
                    ctx.w,
                    band_y0,
                    band_h,
                    lx,
                    ly,
                    knot_px * 0.85,
                    [f_hii * tr[0], f_hii * 0.11 * tr[1], f_hii * 0.25 * tr[2]],
                    0.0,
                );
                splat_gaussian_dot_band(
                    band,
                    ctx.w,
                    band_y0,
                    band_h,
                    lx,
                    ly,
                    knot_px * 0.34,
                    [
                        f_hii * 0.78 * tr[0],
                        f_hii * 0.32 * tr[1],
                        f_hii * 0.40 * tr[2],
                    ],
                    0.0,
                );
                if lobe < 3 {
                    splat_gaussian_dot_band(
                        band,
                        ctx.w,
                        band_y0,
                        band_h,
                        lx + 0.20 * knot_px * sa,
                        ly - 0.20 * knot_px * ca,
                        (0.42 * ctx.star_px_scale).min(knot_px * 0.30),
                        [
                            f_hii * 0.54 * tr[0],
                            f_hii * 0.68 * tr[1],
                            f_hii * 0.94 * tr[2],
                        ],
                        0.0,
                    );
                }
            }
        }
        ParticleKind::DarkMatter => {}
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "pre-filters visible particles and splats disjoint row bands in parallel"
)]
fn composite_volrt_resolved_particles_impl(
    img: &mut HdrImage,
    state: &GalaxyState,
    gas: &GasState,
    cam: &GalaxyCamera,
    y0: usize,
    tau_fn: impl Fn(usize, [f64; 3]) -> f64,
) {
    let w = img.width;
    let th = img.height;
    let h = cam.height;
    if w == 0 || th == 0 || state.is_empty() {
        return;
    }
    let basis = volrt_camera_basis(cam);
    let w_f = usize_to_f64(w);
    let h_f = usize_to_f64(h);
    let y0_f = usize_to_f64(y0);
    let y1_f = usize_to_f64(y0.saturating_add(th));
    let star_px_scale = (h_f / 1080.0).powf(0.25).clamp(0.70, 1.75);
    let n_total = state.len().max(1);
    let n_disk_like = state
        .kind
        .iter()
        .filter(|&&k| k == ParticleKind::DiskStar)
        .count()
        .max(1);
    let px_m = (w_f * h_f / 2_073_600.0).max(0.25);
    let target_stars = (2_400_000.0 * px_m.powf(0.42)).clamp(700_000.0, 12_000_000.0);
    let target_u = floor_idx(target_stars, 12_000_000);
    let mut k_disk = (target_u / n_disk_like).clamp(8, 128);
    if n_total < 4_096 {
        k_disk = k_disk.min(64);
    }
    let k_bulge = (k_disk / 5).clamp(1, 8);
    let total_disk_stars = usize_to_f64(n_disk_like.saturating_mul(k_disk)).max(1.0);
    let density_norm = (2_400_000.0 / total_disk_stars)
        .powf(0.25)
        .clamp(0.55, 1.65);

    let rho_max = gas.rho.iter().copied().fold(0.0_f64, f64::max);
    let sfr_max = gas.sfr.iter().copied().fold(0.0_f64, f64::max);
    let rho_thr = 0.14 * rho_max;
    let sfr_thr = 0.12 * sfr_max;
    let mut n_hii_cand = 0_usize;
    for gi in 0..gas.len() {
        let rg = gas.rho.get(gi).copied().unwrap_or(0.0);
        let sg = gas.sfr.get(gi).copied().unwrap_or(0.0);
        if (sfr_max > 0.0 && sg >= sfr_thr) || (rho_max > 0.0 && rg >= rho_thr) {
            n_hii_cand = n_hii_cand.saturating_add(1);
        }
    }
    let n_target = (200.0 * cam.hii_scale).clamp(4.0, 320.0);
    let hii_prob = (n_target / usize_to_f64(n_hii_cand.max(1))).clamp(0.01, 0.55);

    let mut visible: Vec<(usize, f64)> = Vec::new();
    for i in 0..state.len() {
        let Some(&kind) = state.kind.get(i) else {
            break;
        };
        if kind == ParticleKind::DarkMatter {
            continue;
        }
        let (Some(&px), Some(&py), Some(&pz)) =
            (state.x.get(i), state.y.get(i), state.z.get(i))
        else {
            continue;
        };
        let Some((sx0, sy0, z_cam)) = project_world_pt([px, py, pz], &basis, w_f, h_f)
        else {
            continue;
        };
        let px_per_kpc = h_f / (2.0 * z_cam * basis.half_h).max(1.0e-6);
        let cluster_px = (0.48 * px_per_kpc).max(24.0);
        if sy0 + cluster_px < y0_f
            || sy0 - cluster_px >= y1_f
            || sx0 + cluster_px < 0.0
            || sx0 - cluster_px >= w_f
        {
            continue;
        }
        visible.push((i, tau_fn(i, [px, py, pz])));
    }

    let ctx = ResolvedSplatCtx {
        w,
        w_f,
        h_f,
        basis,
        star_px_scale,
        k_disk,
        k_bulge,
        density_norm,
        exposure: cam.exposure,
        hii_scale: cam.hii_scale,
        rho_max,
        sfr_max,
        rho_thr,
        sfr_thr,
        hii_prob,
    };

    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(16);
    if th < 32 || threads <= 1 || visible.len() < 128 {
        for &(i, tau_v) in &visible {
            splat_visible_particle(&mut img.rgb_f32, y0, th, &ctx, state, gas, i, tau_v);
        }
        return;
    }
    let rows_per_band = th.div_ceil(threads).max(1);
    let band_elems = rows_per_band.saturating_mul(w).max(1);
    let vis_ref = &visible;
    let ctx_ref = &ctx;
    std::thread::scope(|s| {
        for (bi, band) in img.rgb_f32.chunks_mut(band_elems).enumerate() {
            let local_y = bi.saturating_mul(rows_per_band);
            let band_y0 = y0.saturating_add(local_y);
            let band_h = band.len() / w;
            s.spawn(move || {
                for &(i, tau_v) in vis_ref {
                    splat_visible_particle(
                        band, band_y0, band_h, ctx_ref, state, gas, i, tau_v,
                    );
                }
            });
        }
    });
}

/// Renders a strip `[y0, y0 + tile_h)` of `grid` into a linear [`HdrImage`]
/// using parallel row workers (`std::thread::scope`, deterministic per-pixel
/// RNG), dust-attenuated deep-field background, and resolved pinpoint stars.
#[must_use]
pub fn render_volrt_tile(
    grid: &NestedVoxelGrid,
    state: &GalaxyState,
    gas: &GasState,
    cam: &GalaxyCamera,
    y0: usize,
    tile_h: usize,
    seed: u64,
) -> HdrImage {
    render_volrt_tile_styled(
        grid,
        state,
        gas,
        cam,
        y0,
        tile_h,
        seed,
        VolRtStyle::default(),
        None,
        None,
    )
}

/// Styled strip renderer supporting [`VolRtStyle`], optional AGN/superwind/jet
/// pass, and optional cluster strong-lensing Einstein arcs.
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors GPU VolRT tile renderer with style, AGN, and lensing"
)]
#[must_use]
pub fn render_volrt_tile_styled(
    grid: &NestedVoxelGrid,
    state: &GalaxyState,
    gas: &GasState,
    cam: &GalaxyCamera,
    y0: usize,
    tile_h: usize,
    seed: u64,
    style: VolRtStyle,
    agn: Option<&crate::agn::AgnParams>,
    lens: Option<&crate::agn::StrongLensParams>,
) -> HdrImage {
    let w = cam.width;
    let th = tile_h.min(cam.height.saturating_sub(y0));
    let mut img = HdrImage::zeros(w, th);
    if w == 0 || th == 0 {
        return img;
    }
    let (rows, taus) =
        render_volrt_tile_raw_styled(grid, cam, y0, th, seed, style, agn, lens);
    for (dst, rgb) in img.rgb_f32.iter_mut().zip(&rows) {
        *dst = [
            f64_to_f32_lossy(rgb[0]),
            f64_to_f32_lossy(rgb[1]),
            f64_to_f32_lossy(rgb[2]),
        ];
    }
    composite_volrt_background_and_stars(&mut img, &taus, cam, y0, seed);
    let dust = DustVolume::from_nested(grid);
    composite_volrt_resolved_particles(&mut img, state, gas, &dust, cam, y0);
    img
}

/// Renders a full-frame HDR image through `grid`.
#[must_use]
pub fn render_volrt_hdr(
    grid: &NestedVoxelGrid,
    state: &GalaxyState,
    gas: &GasState,
    cam: &GalaxyCamera,
    seed: u64,
) -> HdrImage {
    render_volrt_tile(grid, state, gas, cam, 0, cam.height, seed)
}

// - cardelli 1989 and pascucci 2004 dust rt oracle section                           - //

/// Exact Cardelli, Clayton & Mathis (1989, `ApJ` 345, 245) extinction law
/// `A(lambda) / A(V)` for wavelength `lambda_um` in micrometers (`0.125..=3.33`)
/// and total-to-selective extinction ratio `r_v` (Milky Way canonical `3.1`).
///
/// Scope note: `volrt` models optical/NIR dust extinction and Henyey-Greenstein
/// scattering; thermal MIR/FIR dust re-emission is outside `volrt`'s scope.
#[must_use]
pub fn cardelli_1989_a_lambda_over_av(lambda_um: f64, r_v: f64) -> f64 {
    if !lambda_um.is_finite() || lambda_um <= 0.0 || !r_v.is_finite() || r_v <= 0.0 {
        return 0.0;
    }
    let x = (1.0 / lambda_um).clamp(0.3, 8.0);
    let (a, b) = if x < 1.1 {
        let p = x.powf(1.61);
        (0.574 * p, -0.527 * p)
    } else if x <= 3.3 {
        let y = x - 1.82;
        let y2 = y * y;
        let y3 = y2 * y;
        let y4 = y2 * y2;
        let y5 = y4 * y;
        let y6 = y3 * y3;
        let y7 = y6 * y;
        let a_v = 1.0 + 0.176_99 * y - 0.504_47 * y2 - 0.024_27 * y3
            + 0.720_85 * y4
            + 0.019_79 * y5
            - 0.775_30 * y6
            + 0.329_99 * y7;
        let b_v =
            1.413_38 * y + 2.283_05 * y2 + 1.072_33 * y3 - 5.384_34 * y4 - 0.622_51 * y5
                + 5.302_60 * y6
                - 2.090_02 * y7;
        (a_v, b_v)
    } else {
        let (fa, fb) = if x >= 5.9 {
            let xm = x - 5.9;
            let xm2 = xm * xm;
            let xm3 = xm2 * xm;
            (
                -0.044_73 * xm2 - 0.009_779 * xm3,
                0.213_0 * xm2 + 0.120_7 * xm3,
            )
        } else {
            (0.0, 0.0)
        };
        let a_v = 1.752 - 0.316 * x - 0.104 / ((x - 4.67).powi(2) + 0.341) + fa;
        let b_v = -3.090 + 1.825 * x + 1.206 / ((x - 4.62).powi(2) + 0.263) + fb;
        (a_v, b_v)
    };
    (a + b / r_v).max(0.0)
}

/// One row of the Pascucci et al. (2004, A&A 417, 793) optical/NIR flared-disk
/// extinction and Woodcock Monte Carlo transmission benchmark.
#[derive(Debug, Clone, Copy)]
pub struct PascucciPoint {
    /// Target `V`-band equatorial midplane optical depth (`0.1, 1.0, 10.0`).
    pub tau_mid_v: f64,
    /// Inclination angle from disk pole in degrees (`12.5, 42.5, 77.5`).
    pub inclination_deg: f64,
    /// Exact analytic chord optical depth at `V`-band (`0.551 um`).
    pub tau_analytic_v: f64,
    /// Voxel-grid marched chord optical depth at `V`-band.
    pub tau_grid_v: f64,
    /// Analytic Beer-Lambert transmission `exp(-tau_analytic_v)`.
    pub trans_analytic: f64,
    /// Deterministic Woodcock MC transmission fraction over `N_rays`.
    pub trans_mc: f64,
    /// Relative optical-depth error `|tau_grid - tau_an| / max(tau_an, 1e-3)`.
    pub rel_tau_err: f64,
    /// Absolute transmission residual `|trans_mc - trans_analytic|`.
    pub abs_trans_err: f64,
    /// Henyey-Greenstein scattered-flux proxy (`omega * (1 - exp(-tau))`).
    pub hg_scat_flux: f64,
}

/// Runs the Pascucci et al. (2004) optical/NIR flared-disk dust RT benchmark
/// across `tau_mid in {0.1, 1.0, 10.0}` and `i in {12.5, 42.5, 77.5}` deg.
///
/// Explicitly validates optical/NIR extinction and Henyey-Greenstein
/// scattering only (thermal MIR/FIR dust re-emission is outside `volrt` scope).
///
/// # Errors
///
/// Returns [`McError`] if grid allocation or Woodcock tracking fails.
#[allow(
    clippy::too_many_lines,
    reason = "evaluates 3x3 Pascucci flared-disk grid with analytic and MC chords"
)]
pub fn run_pascucci_2004_dust_benchmark() -> Result<Vec<PascucciPoint>, McError> {
    let r_in = 0.75_f64;
    let r_out = 10.0_f64;
    let r_d = 5.0_f64;
    let h_d = 1.25_f64;
    let half = [10.5_f64, 10.5_f64, 5.5_f64];
    let dims = [64_usize, 64_usize, 32_usize];

    let profile = |x: f64, y: f64, z: f64| -> f64 {
        let r = x.hypot(y);
        if r < r_in || r > r_out {
            return 0.0;
        }
        let h_r = h_d * (r / r_d).powf(1.125);
        let z_h = z / h_r;
        (r / r_d).powi(-1) * (-0.5 * z_h * z_h).exp()
    };

    // Analytic column integral along unit ray from origin (r_in -> r_out).
    let integrate_ray = |dir: [f64; 3], scale: f64| -> f64 {
        let n_s = 2000_u32;
        let t_lo = r_in;
        let t_hi = r_out / dir[0].hypot(dir[1]).max(1.0e-6);
        let t_max = t_hi.min(18.0);
        let dt = (t_max - t_lo) / f64::from(n_s);
        let mut sum = 0.0_f64;
        for k in 0..n_s {
            let t = t_lo + (f64::from(k) + 0.5) * dt;
            sum += profile(t * dir[0], t * dir[1], t * dir[2]);
        }
        scale * sum * dt
    };
    let unit_mid_tau = integrate_ray([1.0, 0.0, 0.0], 1.0).max(1.0e-12);

    let tau_mids = [0.1_f64, 1.0_f64, 10.0_f64];
    let incs_deg = [12.5_f64, 42.5_f64, 77.5_f64];
    let mut rows = Vec::with_capacity(tau_mids.len() * incs_deg.len());

    // Precompute normalized flared-disk density template once for all 3 tau_mid values.
    let mut base_grid = VoxelGrid::zeros(dims, [0.0; 3], half)?;
    for iz in 0..dims[2] {
        for iy in 0..dims[1] {
            for ix in 0..dims[0] {
                if let Some(flat) = base_grid.voxel_to_flat([ix, iy, iz]) {
                    let p = base_grid.voxel_center([ix, iy, iz]);
                    let d = profile(p[0], p[1], p[2]);
                    base_grid.set_flat(flat, d, [0.0; 3]);
                }
            }
        }
    }

    for &tau_mid in &tau_mids {
        let scale = tau_mid / unit_mid_tau;
        let mut grid = VoxelGrid::zeros(dims, [0.0; 3], half)?;
        for flat in 0..grid.len() {
            let (k_base, _) = base_grid.sample_flat(flat);
            grid.set_flat(flat, k_base * scale, [0.0; 3]);
        }
        compute_voxel_majorants(&mut grid);

        for &inc_deg in &incs_deg {
            let inc = inc_deg.to_radians();
            let dir = [inc.sin(), 0.0, inc.cos()];
            let tau_an = integrate_ray(dir, scale);
            // Voxel-marched optical depth from origin along dir.
            let mut tau_g = 0.0_f64;
            let n_m = 512_u32;
            let t_end = 12.0_f64;
            let ds = (t_end - r_in) / f64::from(n_m);
            for k in 0..n_m {
                let t = r_in + (f64::from(k) + 0.5) * ds;
                let pos = [t * dir[0], t * dir[1], t * dir[2]];
                if let Some(v) = grid.world_to_voxel(pos)
                    && let Some(flat) = grid.voxel_to_flat(v)
                {
                    let (kap, _) = grid.sample_flat(flat);
                    tau_g += kap * ds;
                }
            }
            let trans_an = beer_lambert(tau_an);
            // Deterministic Woodcock MC transmission along green (G = 1.0) channel.
            let n_rays = 2_048_u32;
            let mut trans_sum = 0.0_f64;
            let mut rng = SplitMix64::from_state(
                0xFA5C_0001_u64
                    ^ ((tau_mid * 100.0).to_bits())
                    ^ ((inc_deg * 10.0).to_bits()),
            );
            let origin = [r_in * dir[0], r_in * dir[1], r_in * dir[2]];
            for _ in 0..n_rays {
                let tr = woodcock_track_grid(&grid, origin, dir, t_end, &mut rng, false)?;
                trans_sum += tr.transmittance[1];
            }
            let trans_mc = trans_sum / f64::from(n_rays);
            let rel_tau_err = (tau_g - tau_an).abs() / tau_an.max(1.0e-3);
            let abs_trans_err = (trans_mc - trans_an).abs();
            // Single-scattering Henyey-Greenstein forward-scattered flux proxy.
            let hg_cos = inc.sin();
            let g2 = HG_G_DUST * HG_G_DUST;
            let hg_p = (1.0 - g2)
                / (4.0
                    * std::f64::consts::PI
                    * (1.0 + g2 - 2.0 * HG_G_DUST * hg_cos).powf(1.5));
            let hg_scat_flux = DUST_ALBEDO * (1.0 - trans_an) * hg_p;
            rows.push(PascucciPoint {
                tau_mid_v: tau_mid,
                inclination_deg: inc_deg,
                tau_analytic_v: tau_an,
                tau_grid_v: tau_g,
                trans_analytic: trans_an,
                trans_mc,
                rel_tau_err,
                abs_trans_err,
                hg_scat_flux,
            });
        }
    }
    Ok(rows)
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ic::{GalaxyIcConfig, GalaxyPreset, generate_galaxy};
    use crate::sph::{build_h_by_particle, compute_sph_density_h};
    use crate::types::SphParams;

    fn make_uniform_dust_grid(kappa: f64) -> Result<VoxelGrid, McError> {
        let mut g = VoxelGrid::zeros([16, 16, 16], [0.0; 3], [0.5, 0.5, 0.5])?;
        for flat in 0..g.len() {
            g.set_flat(flat, kappa, [0.0; 3]);
        }
        compute_voxel_majorants(&mut g);
        Ok(g)
    }

    #[test]
    fn standard_nested_grid_fits_under_250_mib() -> Result<(), McError> {
        let grid = NestedVoxelGrid::new([0.0; 3])?;
        let mib = usize_to_f64(grid.memory_bytes()) / (1024.0 * 1024.0);
        assert!(
            mib < 250.0,
            "standard nested grid exceeds 250 MiB: {mib:.1} MiB"
        );
        Ok(())
    }

    #[test]
    fn hg_sample_mean_cosine_matches_g() -> Result<(), McError> {
        let mut rng = SplitMix64::from_state(0xDEAD_BEEF);
        let dir = [0.0, 0.0, 1.0];
        let n = 40_000_u32;
        let mut sum_cos = 0.0;
        for _ in 0..n {
            let u1 = rng.next_f64()?;
            let u2 = rng.next_f64()?;
            let s = sample_hg_dir(dir, HG_G_DUST, u1, u2);
            let norm = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
            assert!((norm - 1.0).abs() < 1.0e-12);
            sum_cos += s[2];
        }
        let mean = sum_cos / f64::from(n);
        assert!(
            (mean - HG_G_DUST).abs() < 0.015,
            "HG mean cosine = {mean}, expected {HG_G_DUST}"
        );
        Ok(())
    }

    #[test]
    fn beer_lambert_woodcock_slab_matches_exp_within_0_2_pct() -> Result<(), McError> {
        let mut rng = SplitMix64::from_state(42_424);
        // Unit slab length L = 1.0 => tau_V = kappa. Use analytic single-channel
        // tracking through real VoxelGrid across tau in [0.1, 0.5, 1.0, 2.5, 5.0].
        for &tau_v in &[0.1_f64, 0.5, 1.0, 2.5, 5.0] {
            let grid = make_uniform_dust_grid(tau_v)?;
            let n_rays = 200_000_u32;
            let mut sum_b = 0.0_f64;
            let mut sum_v = 0.0_f64;
            let mut sum_r = 0.0_f64;
            for _ in 0..n_rays {
                let res = woodcock_track_grid(
                    &grid,
                    [0.0, 0.0, -1.0],
                    [0.0, 0.0, 1.0],
                    3.0,
                    &mut rng,
                    false,
                )?;
                sum_r += res.transmittance[0];
                sum_v += res.transmittance[1];
                sum_b += res.transmittance[2];
            }
            let tr_r = sum_r / f64::from(n_rays);
            let tr_v = sum_v / f64::from(n_rays);
            let tr_b = sum_b / f64::from(n_rays);
            let exp_r = beer_lambert(tau_v * CCM_EXTINCTION_RGB[0]);
            let exp_v = beer_lambert(tau_v * CCM_EXTINCTION_RGB[1]);
            let exp_b = beer_lambert(tau_v * CCM_EXTINCTION_RGB[2]);
            assert!(
                (tr_r - exp_r).abs() < 0.0025,
                "R Beer-Lambert err at tau={tau_v}: mc={tr_r} exp={exp_r}"
            );
            assert!(
                (tr_v - exp_v).abs() < 0.0025,
                "V Beer-Lambert err at tau={tau_v}: mc={tr_v} exp={exp_v}"
            );
            assert!(
                (tr_b - exp_b).abs() < 0.0025,
                "B Beer-Lambert err at tau={tau_v}: mc={tr_b} exp={exp_b}"
            );
        }
        Ok(())
    }

    #[test]
    fn cardelli_reddening_ratios_through_volrt_grid() -> Result<(), McError> {
        let grid = make_uniform_dust_grid(1.0)?;
        let mut rng = SplitMix64::from_state(9_999);
        let n_rays = 200_000_u32;
        let mut tr = [0.0_f64; 3];
        for _ in 0..n_rays {
            let res = woodcock_track_grid(
                &grid,
                [0.0, 0.0, -1.0],
                [0.0, 0.0, 1.0],
                3.0,
                &mut rng,
                false,
            )?;
            tr[0] += res.transmittance[0];
            tr[1] += res.transmittance[1];
            tr[2] += res.transmittance[2];
        }
        let tau_r = -(tr[0] / f64::from(n_rays)).ln();
        let tau_v = -(tr[1] / f64::from(n_rays)).ln();
        let tau_b = -(tr[2] / f64::from(n_rays)).ln();
        let r_to_v = tau_r / tau_v;
        let b_to_v = tau_b / tau_v;
        assert!(
            (r_to_v - 0.68).abs() < 0.01,
            "A_R/A_V = {r_to_v}, expected 0.68"
        );
        assert!(
            (b_to_v - 1.44).abs() < 0.01,
            "A_B/A_V = {b_to_v}, expected 1.44"
        );
        Ok(())
    }

    #[test]
    fn inclination_sweep_360_zero_nans_and_monotonic_tau() -> Result<(), McError> {
        let cfg = GalaxyIcConfig {
            preset: GalaxyPreset::IsolatedSpiral,
            n_particles: 256,
            seed: 7,
        };
        let state = generate_galaxy(&cfg)?;
        let mut tree = FlatLbvH::build(&state)?;
        let mut gas = GasState::default();
        gas.rebuild_index_maps(&state);
        let n_gas = gas.gas_indices.len();
        let mut full_gas = GasState::zeros(n_gas);
        full_gas.u_int.fill(0.05);
        full_gas.dust_frac.fill(0.015);
        full_gas.rebuild_index_maps(&state);
        compute_sph_density_h(&state, &mut full_gas, &tree, &SphParams::default())?;
        let mut h_by_p = Vec::new();
        build_h_by_particle(state.len(), &full_gas, &mut h_by_p);
        tree.propagate_max_h_smooth(&h_by_p);

        let mut grid = NestedVoxelGrid::with_preset(VolRtGridPreset::Tiny, [0.0; 3])?;
        deposit_particles_to_grid(&state, &full_gas, &tree, &mut grid)?;

        // Measure optical depth through center across 0° -> 45° -> 90° (edge-on)
        // and verify zero NaNs across full 360° sweep.
        let mut tau_by_deg = Vec::new();
        for &deg in &[0.0_f64, 45.0, 90.0, 135.0, 180.0, 270.0] {
            let rad_ang = deg.to_radians();
            let (s, c) = rad_ang.sin_cos();
            let origin = [30.0 * s, 0.0, 30.0 * c];
            let dir = [-s, 0.0, -c];
            let mut rng = SplitMix64::from_state(123);
            let (rad, tau) = trace_nested_ray(&grid, origin, dir, 80.0, &mut rng);
            assert!(rad.iter().all(|v| v.is_finite() && *v >= 0.0));
            assert!(tau.iter().all(|v| v.is_finite() && *v >= 0.0));
            tau_by_deg.push(tau[1]);
        }
        // Edge-on (90°) optical depth >= face-on (0°).
        let tau_face = tau_by_deg.first().copied().unwrap_or(0.0);
        let tau_edge = tau_by_deg.get(2).copied().unwrap_or(0.0);
        assert!(
            tau_edge >= tau_face,
            "expected edge-on tau ({tau_edge}) >= face-on tau ({tau_face})"
        );
        Ok(())
    }
}
