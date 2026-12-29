// SPDX-License-Identifier: MIT

//! # 3D GRMHD Fluid Snapshot Loader (`.atgrmhd`) + Synthetic MAD Torus & Jet
//!
//! Zero-`unsafe`, pure-SoA binary format for 3D General Relativistic MHD
//! snapshots in spherical BL/MKS coordinates `(nr, ntheta, nphi)` backed by
//! [`atome_astro_kernel::grid_index`] overflow-checked indexing and strict
//! validation (`sigma_maj >= sigma_tot` on every cell).
//!
//! Includes a built-in synthetic magnetized MAD torus (Fishbone-Moncrief-style
//! profile peaking at `r_center = 8M`) + hollow Blandford-Znajek parabolic jet
//! sheath generator plus real geodesic Woodcock ray-tracing (`render_kerr_grmhd`).

use atome_astro_kernel::bounds::validate_grmhd_header_ints;
use atome_astro_kernel::grid_index::{
    check_majorant_array, checked_grmhd_payload_bytes, grmhd_cell_to_flat,
    grmhd_flat_to_cell,
};
use atome_mc_kernel::error::McError;
use atome_mc_kernel::geometry::Direction;
use atome_mc_kernel::rng::{CounterRng, SplitMix64};

use crate::kerr::{
    KerrMetric, KerrRenderConfig, build_kerr_camera, kerr_adaptive_substep, kerr_derivs,
    kerr_fields, kerr_init_null_momentum, kerr_redshift_factor, kerr_rk4_step,
};
use crate::medium::planck_blackbody_rgb;
use crate::metric::background_sky_rgb;
use crate::ppm::parallel_chunks_worksteal;
use crate::render::FrameBuffer;

// - constants section                                                                - //

/// Magic header bytes for `.atgrmhd` files (`ATOMEGR1`).
pub const ATOMEGR1_MAGIC: &[u8; 8] = b"ATOMEGR1";

/// Format version (currently 1).
pub const ATOMEGR1_VERSION: u32 = 1;

/// Header byte size: `magic(8) + version(4) + nr,nt,np(12) + r_in,r_out(16)`
/// `+ a_spin(8) + reserved(8) = 56` bytes.
pub const ATOMEGR1_HEADER_BYTES: usize = 56;

/// Number of `f64` fields per grid cell: `rho, u, u1, u2, u3, b1, b2, b3,
/// sigma_tot, sigma_maj` = 10 fields.
pub const ATOMEGR1_FIELDS_PER_CELL: usize = 10;

/// Majorant safety margin for IEEE-754 rounding headroom.
const MAJORANT_SAFETY: f64 = 1.000_001;

/// Strict positive floor on every cell majorant.
const MAJORANT_FLOOR: f64 = 1.0e-6;

/// Parses and validates the 56-byte `.atgrmhd` (`ATOMEGR1`) header and
/// payload length without heap allocation.
///
/// Returns `(nr, ntheta, nphi, r_in, r_out, spin)` when the magic,
/// version, integer dimensions, exact payload byte length, and finite
/// geometric bounds (`r_in > 0`, `r_out > r_in`, `|spin| < 1`) are valid.
#[must_use]
pub fn parse_grmhd_header(bytes: &[u8]) -> Option<(usize, usize, usize, f64, f64, f64)> {
    let hdr = bytes.get(0..ATOMEGR1_HEADER_BYTES)?;
    if hdr.get(0..8) != Some(ATOMEGR1_MAGIC.as_slice()) {
        return None;
    }
    let ver_arr: [u8; 4] = hdr.get(8..12)?.try_into().ok()?;
    if u32::from_le_bytes(ver_arr) != ATOMEGR1_VERSION {
        return None;
    }
    let nr_u32 = u32::from_le_bytes(hdr.get(12..16)?.try_into().ok()?);
    let nt_u32 = u32::from_le_bytes(hdr.get(16..20)?.try_into().ok()?);
    let np_u32 = u32::from_le_bytes(hdr.get(20..24)?.try_into().ok()?);
    let payload_len = bytes.len().saturating_sub(ATOMEGR1_HEADER_BYTES);
    let _expected = validate_grmhd_header_ints(nr_u32, nt_u32, np_u32, payload_len)?;
    let r_in = f64::from_le_bytes(hdr.get(24..32)?.try_into().ok()?);
    let r_out = f64::from_le_bytes(hdr.get(32..40)?.try_into().ok()?);
    let spin = f64::from_le_bytes(hdr.get(40..48)?.try_into().ok()?);
    if !r_in.is_finite()
        || !r_out.is_finite()
        || !spin.is_finite()
        || r_in <= 0.0
        || r_out <= r_in
        || spin.abs() >= 1.0
    {
        return None;
    }
    let nr = usize::try_from(nr_u32).ok()?;
    let ntheta = usize::try_from(nt_u32).ok()?;
    let nphi = usize::try_from(np_u32).ok()?;
    Some((nr, ntheta, nphi, r_in, r_out, spin))
}

/// Converts `usize` to `f64` without `as` casts.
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

/// Floors a non-negative `f64` into `[0, max_idx]` without `as` casts.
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

// - grmhd grid section                                                               - //

/// Pure-SoA 3D GRMHD fluid snapshot in spherical BL/MKS coordinates.
#[derive(Debug, Clone)]
pub struct GrmhdGrid {
    /// Number of radial cells.
    pub nr: usize,
    /// Number of polar (`theta`) cells.
    pub ntheta: usize,
    /// Number of azimuthal (`phi`) cells.
    pub nphi: usize,
    /// Inner radial boundary (in units of `M`).
    pub r_in: f64,
    /// Outer radial boundary (in units of `M`).
    pub r_out: f64,
    /// Black hole dimensionless spin `a*` in `[0, 1)`.
    pub spin: f64,
    /// Rest-mass density `rho` per cell.
    pub rho: Vec<f64>,
    /// Internal energy density `u` per cell.
    pub u_int: Vec<f64>,
    /// Contravariant velocity component `u^1` per cell.
    pub u1: Vec<f64>,
    /// Contravariant velocity component `u^2` per cell.
    pub u2: Vec<f64>,
    /// Contravariant velocity component `u^3` per cell.
    pub u3: Vec<f64>,
    /// Magnetic field component `B^1` per cell.
    pub b1: Vec<f64>,
    /// Magnetic field component `B^2` per cell.
    pub b2: Vec<f64>,
    /// Magnetic field component `B^3` per cell.
    pub b3: Vec<f64>,
    /// Total extinction coefficient `sigma_tot` per cell.
    pub sigma_tot: Vec<f64>,
    /// Woodcock majorant `sigma_maj >= sigma_tot` per cell.
    pub sigma_maj: Vec<f64>,
    /// Global maximum `sigma_maj` across the entire grid.
    pub global_sigma_maj: f64,
}

impl GrmhdGrid {
    /// Returns the total number of grid cells.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rho.len()
    }

    /// Returns `true` when the grid has zero cells.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rho.is_empty()
    }

    /// Allocates a zero-initialized pure-SoA GRMHD grid.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Geometry`] on zero dimensions, invalid boundaries,
    /// or cell-count overflow.
    pub fn zeros(
        nr: usize,
        ntheta: usize,
        nphi: usize,
        r_in: f64,
        r_out: f64,
        spin: f64,
    ) -> Result<Self, McError> {
        let n = nr
            .checked_mul(ntheta)
            .and_then(|v| v.checked_mul(nphi))
            .ok_or_else(|| McError::Geometry("GRMHD cell count overflow".into()))?;
        if n == 0 {
            return Err(McError::Geometry("GRMHD dimensions must be > 0".into()));
        }
        if !r_in.is_finite() || !r_out.is_finite() || r_in <= 0.0 || r_out <= r_in {
            return Err(McError::Geometry(
                "GRMHD radial bounds require 0 < r_in < r_out".into(),
            ));
        }
        if !spin.is_finite() || !(0.0..1.0).contains(&spin) {
            return Err(McError::Geometry("GRMHD spin must lie in [0, 1)".into()));
        }
        Ok(Self {
            nr,
            ntheta,
            nphi,
            r_in,
            r_out,
            spin,
            rho: vec![0.0; n],
            u_int: vec![0.0; n],
            u1: vec![0.0; n],
            u2: vec![0.0; n],
            u3: vec![0.0; n],
            b1: vec![0.0; n],
            b2: vec![0.0; n],
            b3: vec![0.0; n],
            sigma_tot: vec![0.0; n],
            sigma_maj: vec![MAJORANT_FLOOR; n],
            global_sigma_maj: MAJORANT_FLOOR,
        })
    }

    /// Checked Fortran-order index `ir + nr * (it + ntheta * ip)`.
    #[must_use]
    pub fn cell_to_flat(&self, ir: usize, it: usize, ip: usize) -> Option<usize> {
        grmhd_cell_to_flat(ir, it, ip, self.nr, self.ntheta, self.nphi)
    }

    /// Checked inverse mapping from flat index to `(ir, it, ip)`.
    #[must_use]
    pub fn flat_to_cell(&self, flat: usize) -> Option<(usize, usize, usize)> {
        grmhd_flat_to_cell(flat, self.nr, self.ntheta, self.nphi)
    }

    /// Spherical coordinates `(r, theta, phi)` of a cell center.
    #[must_use]
    pub fn cell_center(&self, ir: usize, it: usize, ip: usize) -> (f64, f64, f64) {
        let nr_f = usize_to_f64(self.nr.max(1));
        let nt_f = usize_to_f64(self.ntheta.max(1));
        let np_f = usize_to_f64(self.nphi.max(1));
        let r = self.r_in + (self.r_out - self.r_in) * (usize_to_f64(ir) + 0.5) / nr_f;
        let theta = std::f64::consts::PI * (usize_to_f64(it) + 0.5) / nt_f;
        let phi = std::f64::consts::TAU * (usize_to_f64(ip) + 0.5) / np_f;
        (r, theta, phi)
    }

    /// Computes sound per-cell majorants and `global_sigma_maj`.
    pub fn compute_majorants(&mut self) {
        let mut g_max = MAJORANT_FLOOR;
        for (tot, maj) in self.sigma_tot.iter().zip(self.sigma_maj.iter_mut()) {
            let m = (*tot * MAJORANT_SAFETY).max(MAJORANT_FLOOR);
            *maj = m;
            if m > g_max {
                g_max = m;
            }
        }
        self.global_sigma_maj = g_max;
    }

    /// Validates that every cell is finite, non-negative, and satisfies
    /// `sigma_maj >= sigma_tot`.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Tracking`] on any violation.
    pub fn validate_majorants(&self) -> Result<(), McError> {
        if !check_majorant_array(&self.sigma_tot, &self.sigma_maj) {
            return Err(McError::Tracking(
                "GRMHD majorant check failed (non-finite, negative, or maj < tot)".into(),
            ));
        }
        Ok(())
    }

    /// Pure-algebraic `atan` on `[0, 1]` via exact half-angle + 9-term Horner
    /// series (accurate to `< 1e-13`, zero `atan2`/`acos` for CUDA parity).
    #[inline]
    fn poly_atan_unit(z: f64) -> f64 {
        let mut x = z;
        let mut scale = 1.0_f64;
        // Reduce x to [0, ~0.0625] with 4 half-angle steps: atan(x)=2*atan(t).
        for _ in 0..4_u32 {
            x /= 1.0 + (1.0 + x * x).sqrt();
            scale *= 2.0;
        }
        let x2 = x * x;
        let p = 1.0
            + x2 * (-1.0 / 3.0
                + x2 * (1.0 / 5.0
                    + x2 * (-1.0 / 7.0
                        + x2 * (1.0 / 9.0 + x2 * (-1.0 / 11.0 + x2 * (1.0 / 13.0))))));
        scale * x * p
    }

    /// Pure-algebraic `atan2(y, x)` matching `grrt_kerr_grmhd_trace` at `0`-ULP.
    #[inline]
    fn poly_atan2(y: f64, x: f64) -> f64 {
        let ax = x.abs();
        let ay = y.abs();
        if ax == 0.0 && ay == 0.0 {
            return 0.0;
        }
        let frac_pi_2 = std::f64::consts::FRAC_PI_2;
        let pi = std::f64::consts::PI;
        let a = if ay <= ax {
            Self::poly_atan_unit(ay / ax)
        } else {
            frac_pi_2 - Self::poly_atan_unit(ax / ay)
        };
        let s = if x >= 0.0 { a } else { pi - a };
        if y >= 0.0 { s } else { -s }
    }

    /// Samples `(rho, u_int, sigma_tot, sigma_maj)` at Cartesian position `pos`
    /// using cell-centered 8-corner trilinear interpolation in spherical
    /// `(r, theta, phi)` coordinates (`y` = spin axis matching `kerr.rs`).
    #[must_use]
    pub fn sample_cartesian(&self, pos: [f64; 3]) -> Option<(f64, f64, f64, f64)> {
        let r = (pos[0] * pos[0] + pos[1] * pos[1] + pos[2] * pos[2]).sqrt();
        if !r.is_finite() || r < self.r_in || r > self.r_out {
            return None;
        }
        let cos_t = (pos[1] / r.max(1.0e-12)).clamp(-1.0, 1.0);
        let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
        let theta = Self::poly_atan2(sin_t, cos_t);
        let mut phi = Self::poly_atan2(pos[0], pos[2]);
        if phi < 0.0 {
            phi += std::f64::consts::TAU;
        }
        let nr_f = usize_to_f64(self.nr);
        let nt_f = usize_to_f64(self.ntheta);
        let np_f = usize_to_f64(self.nphi);
        let nr_max = self.nr.saturating_sub(1);
        let nt_max = self.ntheta.saturating_sub(1);
        let np_max = self.nphi.saturating_sub(1);

        let fr = ((r - self.r_in) / (self.r_out - self.r_in) * nr_f - 0.5)
            .clamp(0.0, usize_to_f64(nr_max));
        let ir0 = floor_idx(fr, nr_max);
        let ir1 = (ir0 + 1).min(nr_max);
        let wr = (fr - usize_to_f64(ir0)).clamp(0.0, 1.0);

        let ft = ((theta / std::f64::consts::PI) * nt_f - 0.5)
            .clamp(0.0, usize_to_f64(nt_max));
        let it0 = floor_idx(ft, nt_max);
        let it1 = (it0 + 1).min(nt_max);
        let wt = (ft - usize_to_f64(it0)).clamp(0.0, 1.0);

        let mut fp = (phi / std::f64::consts::TAU) * np_f - 0.5;
        if fp < 0.0 {
            fp += np_f;
        }
        if fp >= np_f {
            fp -= np_f;
        }
        let ip0 = floor_idx(fp, np_max);
        let ip1 = if ip0 + 1 < self.nphi { ip0 + 1 } else { 0 };
        let wp = (fp - usize_to_f64(ip0)).clamp(0.0, 1.0);

        let mut acc_rho = 0.0_f64;
        let mut acc_u = 0.0_f64;
        let mut acc_sig = 0.0_f64;
        let mut acc_maj = 0.0_f64;
        for kp in 0_u32..2_u32 {
            let ip = if kp == 0 { ip0 } else { ip1 };
            let w_p = if kp == 0 { 1.0 - wp } else { wp };
            for kt in 0_u32..2_u32 {
                let it = if kt == 0 { it0 } else { it1 };
                let w_pt = w_p * if kt == 0 { 1.0 - wt } else { wt };
                for kr in 0_u32..2_u32 {
                    let ir = if kr == 0 { ir0 } else { ir1 };
                    let w_c = w_pt * if kr == 0 { 1.0 - wr } else { wr };
                    let flat = self.cell_to_flat(ir, it, ip)?;
                    acc_rho += w_c * self.rho.get(flat).copied().unwrap_or(0.0);
                    acc_u += w_c * self.u_int.get(flat).copied().unwrap_or(0.0);
                    acc_sig += w_c * self.sigma_tot.get(flat).copied().unwrap_or(0.0);
                    acc_maj +=
                        w_c * self.sigma_maj.get(flat).copied().unwrap_or(MAJORANT_FLOOR);
                }
            }
        }
        Some((acc_rho, acc_u, acc_sig, acc_maj))
    }

    /// Serializes the grid to `.atgrmhd` little-endian binary format.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Geometry`] on invalid dimensions or overflow.
    pub fn to_bytes(&self) -> Result<Vec<u8>, McError> {
        let n = self.len();
        let payload = checked_grmhd_payload_bytes(
            self.nr,
            self.ntheta,
            self.nphi,
            ATOMEGR1_FIELDS_PER_CELL,
        )
        .ok_or_else(|| McError::Geometry("GRMHD payload size overflow".into()))?;
        let nr_u32 = u32::try_from(self.nr)
            .map_err(|_| McError::Geometry("nr exceeds u32::MAX".into()))?;
        let nt_u32 = u32::try_from(self.ntheta)
            .map_err(|_| McError::Geometry("ntheta exceeds u32::MAX".into()))?;
        let np_u32 = u32::try_from(self.nphi)
            .map_err(|_| McError::Geometry("nphi exceeds u32::MAX".into()))?;

        let total_cap = ATOMEGR1_HEADER_BYTES
            .checked_add(payload)
            .ok_or_else(|| McError::Geometry("ATOMEGR1 total size overflow".into()))?;
        let mut bytes = Vec::with_capacity(total_cap);
        bytes.extend_from_slice(ATOMEGR1_MAGIC);
        bytes.extend_from_slice(&ATOMEGR1_VERSION.to_le_bytes());
        bytes.extend_from_slice(&nr_u32.to_le_bytes());
        bytes.extend_from_slice(&nt_u32.to_le_bytes());
        bytes.extend_from_slice(&np_u32.to_le_bytes());
        bytes.extend_from_slice(&self.r_in.to_le_bytes());
        bytes.extend_from_slice(&self.r_out.to_le_bytes());
        bytes.extend_from_slice(&self.spin.to_le_bytes());
        bytes.extend_from_slice(&[0_u8; 8]);

        for i in 0..n {
            let fields = [
                self.rho.get(i).copied().unwrap_or(0.0),
                self.u_int.get(i).copied().unwrap_or(0.0),
                self.u1.get(i).copied().unwrap_or(0.0),
                self.u2.get(i).copied().unwrap_or(0.0),
                self.u3.get(i).copied().unwrap_or(0.0),
                self.b1.get(i).copied().unwrap_or(0.0),
                self.b2.get(i).copied().unwrap_or(0.0),
                self.b3.get(i).copied().unwrap_or(0.0),
                self.sigma_tot.get(i).copied().unwrap_or(0.0),
                self.sigma_maj.get(i).copied().unwrap_or(MAJORANT_FLOOR),
            ];
            for f in fields {
                bytes.extend_from_slice(&f.to_le_bytes());
            }
        }
        Ok(bytes)
    }

    /// Reads an exact `f64` LE value from `slice` at `offset` and advances it.
    fn read_f64_le(bytes: &[u8], off: &mut usize) -> Result<f64, McError> {
        let end = off
            .checked_add(8)
            .ok_or_else(|| McError::Geometry("offset overflow".into()))?;
        let raw = bytes
            .get(*off..end)
            .ok_or_else(|| McError::Geometry("truncated ATOMEGR1 float".into()))?;
        let arr: [u8; 8] = raw
            .try_into()
            .map_err(|_| McError::Geometry("invalid f64 width".into()))?;
        *off = end;
        let val = f64::from_le_bytes(arr);
        if !val.is_finite() {
            return Err(McError::Geometry("non-finite float in ATOMEGR1".into()));
        }
        Ok(val)
    }

    /// Deserializes and strictly validates a `.atgrmhd` binary snapshot.
    ///
    /// # Errors
    ///
    /// Rejects invalid magic/version, zero/overflowing dimensions, wrong
    /// payload length (truncated or trailing garbage), non-finite/negative
    /// fluid densities, invalid `r_in`/`r_out`/`spin`, or violated majorants.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, McError> {
        let (nr, ntheta, nphi, r_in, r_out, spin) = parse_grmhd_header(bytes)
            .ok_or_else(|| {
                McError::Geometry("invalid or truncated ATOMEGR1 header".into())
            })?;
        let mut grid = Self::zeros(nr, ntheta, nphi, r_in, r_out, spin)?;

        let mut offset = ATOMEGR1_HEADER_BYTES;
        let n = grid.len();
        let mut g_max = MAJORANT_FLOOR;
        for i in 0..n {
            let rho = Self::read_f64_le(bytes, &mut offset)?;
            let u_int = Self::read_f64_le(bytes, &mut offset)?;
            let u1 = Self::read_f64_le(bytes, &mut offset)?;
            let u2 = Self::read_f64_le(bytes, &mut offset)?;
            let u3 = Self::read_f64_le(bytes, &mut offset)?;
            let b1 = Self::read_f64_le(bytes, &mut offset)?;
            let b2 = Self::read_f64_le(bytes, &mut offset)?;
            let b3 = Self::read_f64_le(bytes, &mut offset)?;
            let s_tot = Self::read_f64_le(bytes, &mut offset)?;
            let s_maj = Self::read_f64_le(bytes, &mut offset)?;
            if rho < 0.0 || u_int < 0.0 || s_tot < 0.0 {
                return Err(McError::Geometry(
                    "negative rho, u_int, or sigma_tot in ATOMEGR1".into(),
                ));
            }
            if let Some(d) = grid.rho.get_mut(i) {
                *d = rho;
            }
            if let Some(d) = grid.u_int.get_mut(i) {
                *d = u_int;
            }
            if let Some(d) = grid.u1.get_mut(i) {
                *d = u1;
            }
            if let Some(d) = grid.u2.get_mut(i) {
                *d = u2;
            }
            if let Some(d) = grid.u3.get_mut(i) {
                *d = u3;
            }
            if let Some(d) = grid.b1.get_mut(i) {
                *d = b1;
            }
            if let Some(d) = grid.b2.get_mut(i) {
                *d = b2;
            }
            if let Some(d) = grid.b3.get_mut(i) {
                *d = b3;
            }
            if let Some(d) = grid.sigma_tot.get_mut(i) {
                *d = s_tot;
            }
            if let Some(d) = grid.sigma_maj.get_mut(i) {
                *d = s_maj;
            }
            if s_maj > g_max {
                g_max = s_maj;
            }
        }
        grid.global_sigma_maj = g_max;
        grid.validate_majorants()?;
        Ok(grid)
    }
}

// - synthetic mad torus and jet sheath section                                       - //

/// Configuration for the synthetic MAD torus + parabolic BZ jet sheath.
#[derive(Debug, Clone, Copy)]
pub struct SyntheticMadConfig {
    /// Grid dimensions `(nr, ntheta, nphi)`.
    pub dims: (usize, usize, usize),
    /// Inner radial boundary (ISCO, in units of `M`).
    pub r_in: f64,
    /// Outer radial boundary (in units of `M`).
    pub r_out: f64,
    /// Black hole dimensionless spin `a*`.
    pub spin: f64,
    /// Peak density of the torus at `r_center`.
    pub rho_max: f64,
    /// Torus density-peak radius (in units of `M`, default `8.0`).
    pub r_center: f64,
    /// Torus vertical Gaussian scale height (in units of `M`).
    pub h_width: f64,
    /// Peak magnetic field strength.
    pub b_max: f64,
    /// Parabolic jet sheath base scale `r_0` (in units of `M`).
    pub jet_r0: f64,
    /// Jet sheath peak density.
    pub jet_rho: f64,
}

impl Default for SyntheticMadConfig {
    fn default() -> Self {
        Self {
            dims: (64, 32, 32),
            r_in: 2.2,
            r_out: 50.0,
            spin: 0.998,
            rho_max: 1.0,
            r_center: 8.0,
            h_width: 1.5,
            b_max: 10.0,
            jet_r0: 1.8,
            jet_rho: 0.08,
        }
    }
}

/// Generates a synthetic 3D magnetized MAD torus peaking at `r_center` plus a
/// hollow Blandford-Znajek parabolic jet sheath (`r_sheath ~ r_0 * sqrt(|z|/r_0)`
/// with an evacuated polar spine).
///
/// # Errors
///
/// Returns [`McError::Geometry`] on invalid configuration dimensions.
pub fn generate_synthetic_mad(cfg: &SyntheticMadConfig) -> Result<GrmhdGrid, McError> {
    let (nr, ntheta, nphi) = cfg.dims;
    let mut grid = GrmhdGrid::zeros(nr, ntheta, nphi, cfg.r_in, cfg.r_out, cfg.spin)?;
    let a = cfg.spin;

    for ip in 0..nphi {
        for it in 0..ntheta {
            for ir in 0..nr {
                let Some(flat) = grid.cell_to_flat(ir, it, ip) else {
                    continue;
                };
                let (r, theta, phi) = grid.cell_center(ir, it, ip);
                let (sin_t, cos_t) = theta.sin_cos();
                let r_cyl = r * sin_t;
                let z = r * cos_t;

                // Strictly positive Fishbone-Moncrief-style torus peaking at r_center.
                let r_span = (cfg.r_center - cfg.r_in).max(0.1);
                let radial = if r > cfg.r_in {
                    let x = (r - cfg.r_in) / r_span;
                    x * (1.0 - x).exp()
                } else {
                    0.0
                };
                let z_rel = z / cfg.h_width.max(0.1);
                let vertical = (-0.5 * z_rel * z_rel).exp();
                let twist = 0.85 * r.ln_1p() + 0.35 * z_rel;
                let mri_1 = 0.34 * (1.0 * phi + 1.8 * twist).sin();
                let mri_2 = 0.42 * (2.0 * phi + 2.6 * r.sqrt() + 0.7 * z_rel).sin();
                let mri_3 = 0.28 * (3.0 * phi - 0.9 * r + 1.2 * z_rel).cos();
                let mri_5 = 0.20 * (5.0 * phi + 1.4 * r - 0.8 * z_rel).sin();
                let mri = (0.95 + mri_1 + mri_2 + mri_3 + mri_5).max(0.06);
                let torus_rho = cfg.rho_max * radial * vertical * mri;

                // Hollow parabolic BZ jet sheath (evacuated spine near theta=0).
                let abs_z = z.abs();
                let jet_prof = if abs_z > 1.4 {
                    let r_sheath = cfg.jet_r0 * (abs_z / cfg.jet_r0).powf(0.58);
                    let w_s = (0.22 * r_sheath).max(0.24);
                    let d_s = (r_cyl - r_sheath) / w_s;
                    let helix =
                        1.0 + 0.38 * (2.0 * phi - 0.75 * abs_z + 0.4 * r_cyl).sin();
                    cfg.jet_rho * 0.65 * (-0.5 * d_s * d_s).exp() * helix.max(0.15)
                } else {
                    0.0
                };
                let rho = (torus_rho + jet_prof).max(0.0);
                let jet_norm = jet_prof / cfg.jet_rho.max(1.0e-9);
                let u_int = rho * (0.05 + 0.30 * vertical + 0.95 * jet_norm);

                let omega_k = 1.0 / (r * r.sqrt() + a);
                let b_tor = cfg.b_max * vertical * (torus_rho / cfg.rho_max.max(1.0e-12));
                let b_pol = cfg.b_max * 0.45 * (jet_prof / cfg.jet_rho.max(1.0e-12));
                let sig_tot = 0.45 * rho;

                if let Some(d) = grid.rho.get_mut(flat) {
                    *d = rho;
                }
                if let Some(d) = grid.u_int.get_mut(flat) {
                    *d = u_int;
                }
                if let Some(d) = grid.u1.get_mut(flat) {
                    *d = 0.01 * (r - cfg.r_center) / cfg.r_center;
                }
                if let Some(d) = grid.u2.get_mut(flat) {
                    *d = 0.0;
                }
                if let Some(d) = grid.u3.get_mut(flat) {
                    *d = omega_k;
                }
                if let Some(d) = grid.b1.get_mut(flat) {
                    *d = b_pol * cos_t;
                }
                if let Some(d) = grid.b2.get_mut(flat) {
                    *d = -b_pol * sin_t;
                }
                if let Some(d) = grid.b3.get_mut(flat) {
                    *d = b_tor;
                }
                if let Some(d) = grid.sigma_tot.get_mut(flat) {
                    *d = sig_tot;
                }
            }
        }
    }
    grid.compute_majorants();
    Ok(grid)
}

// - grmhd geodesic ray-tracer section                                                - //

/// Renders a frame through a 3D [`GrmhdGrid`] along Kerr-Schild null geodesics
/// with parallel row workers (`std::thread::scope`, zero `unsafe`).
///
/// # Errors
///
/// Returns [`McError`] on invalid camera or metric parameters.
#[allow(
    clippy::too_many_lines,
    reason = "renders 3D GRMHD grid along Kerr-Schild null geodesics"
)]
pub fn render_kerr_grmhd_frame_cpu(
    cfg: &KerrRenderConfig,
    grid: &GrmhdGrid,
) -> Result<FrameBuffer, McError> {
    let metric = KerrMetric::new(1.0, grid.spin)?;
    let a = metric.a();
    let r_plus = metric.horizon_radius();
    let cam = build_kerr_camera(cfg)?;
    let n_px = cfg
        .width
        .checked_mul(cfg.height)
        .ok_or_else(|| McError::Tracking("GRMHD frame overflow".into()))?;
    let w_f = usize_to_f64(cfg.width.max(1));
    let h_f = usize_to_f64(cfg.height.max(1));
    let eye = [cam.eye.x, cam.eye.y, cam.eye.z];
    let r_cam = (eye[0] * eye[0] + eye[1] * eye[1] + eye[2] * eye[2]).sqrt();
    let mut rgb = vec![[0.0_f64; 3]; n_px];

    let trace_pixel = |px: usize, py: usize| -> ([f64; 3], u64) {
        let pseed = cfg.seed
            ^ (u64::try_from(py)
                .unwrap_or(0)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ u64::try_from(px).unwrap_or(0);
        let mut rng = SplitMix64::from_state(pseed);
        let mut acc = [0.0_f64; 3];
        let mut absorbed = 0_u64;
        for _ in 0..cfg.spp {
            let jx = rng.next_f64().unwrap_or(0.5);
            let jy = rng.next_f64().unwrap_or(0.5);
            let ndc_x = (2.0 * (usize_to_f64(px) + jx) / w_f) - 1.0;
            let ndc_y = 1.0 - (2.0 * (usize_to_f64(py) + jy) / h_f);
            let dx = cam.fwd.u
                + cam.right.u * (ndc_x * cam.half_w)
                + cam.up.u * (ndc_y * cam.half_h);
            let dy = cam.fwd.v
                + cam.right.v * (ndc_x * cam.half_w)
                + cam.up.v * (ndc_y * cam.half_h);
            let dz = cam.fwd.w
                + cam.right.w * (ndc_x * cam.half_w)
                + cam.up.w * (ndc_y * cam.half_h);
            let Ok(dir) = Direction::new(dx, dy, dz) else {
                continue;
            };
            let mut pos = eye;
            let mut mom = kerr_init_null_momentum(pos, [dir.u, dir.v, dir.w], 1.0, a);
            let mut tr = 1.0_f64;
            let mut rad = [0.0_f64; 3];
            let mut hit_h = false;
            for _ in 0..cfg.max_steps {
                let (r_ks, _, _, _, _) = kerr_fields(pos[0], pos[1], pos[2], 1.0, a);
                if r_ks <= r_plus * 1.03 {
                    hit_h = true;
                    absorbed += 1;
                    break;
                }
                if r_ks >= 60.0 {
                    break;
                }
                let ds = kerr_adaptive_substep(r_ks, r_plus, 1.0);
                let (np, nm) = kerr_rk4_step(pos, mom, 1.0, a, ds);
                if let Some((rho, u_int, sig_t, _sig_m)) = grid.sample_cartesian(pos)
                    && (rho > 1.0e-7 || sig_t > 1.0e-7)
                {
                    let alpha_eff = 0.12 * sig_t;
                    let g_raw = kerr_redshift_factor(pos, mom, 1.0, a, r_cam);
                    let g = if g_raw.is_finite() && g_raw > 0.0 {
                        g_raw.clamp(0.15, 2.4)
                    } else {
                        1.0
                    };
                    let u_over_rho = u_int / (rho + 1.0e-4);
                    let t_emit =
                        (2_000.0 + 13_000.0 * u_over_rho).clamp(1_200.0, 22_000.0);
                    let t_obs = (t_emit * g).clamp(800.0, 32_000.0);
                    let bb = planck_blackbody_rgb(t_obs);
                    let j_synch = 0.006_5 * rho * (0.20 + 1.6 * u_over_rho) * g * g;
                    let dtau = alpha_eff * ds;
                    let att = (-dtau).exp();
                    let step_w = if dtau > 1.0e-5 {
                        (1.0 - att) / alpha_eff
                    } else {
                        ds * (1.0 - 0.5 * dtau)
                    };
                    let em = j_synch * step_w;
                    rad[0] += tr * em * bb[0];
                    rad[1] += tr * em * bb[1];
                    rad[2] += tr * em * bb[2];
                    tr *= att;
                    if tr < 1.0e-3 {
                        break;
                    }
                }
                pos = np;
                mom = nm;
            }
            if !hit_h {
                let (v, _) = kerr_derivs(pos, mom, 1.0, a);
                if let Ok(d_out) = Direction::new(v[0], v[1], v[2]) {
                    let sky = background_sky_rgb(&d_out);
                    rad[0] += tr * sky[0];
                    rad[1] += tr * sky[1];
                    rad[2] += tr * sky[2];
                }
            }
            acc[0] += rad[0];
            acc[1] += rad[1];
            acc[2] += rad[2];
        }
        let inv = 1.0 / f64::from(cfg.spp.max(1));
        ([acc[0] * inv, acc[1] * inv, acc[2] * inv], absorbed)
    };

    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(16);
    let chunk = 64_usize;
    let hor_total = std::sync::Mutex::new(0_u64);
    parallel_chunks_worksteal(&mut rgb, chunk, threads, |ci, slice| {
        let base = ci.saturating_mul(chunk);
        let mut local_hor = 0_u64;
        for (loc, dst) in slice.iter_mut().enumerate() {
            let idx = base + loc;
            let (px, abs_c) = trace_pixel(idx % cfg.width, idx / cfg.width);
            *dst = px;
            local_hor += abs_c;
        }
        let mut g = match hor_total.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        *g += local_hor;
    });
    let red_channel_sum: f64 = rgb.iter().map(|c| c[0]).sum();
    let horizon_absorptions: u64 = match hor_total.into_inner() {
        Ok(v) => v,
        Err(poisoned) => poisoned.into_inner(),
    };
    Ok(FrameBuffer {
        width: cfg.width,
        height: cfg.height,
        rgb,
        real_collisions: 0,
        virtual_collisions: 0,
        boundary_events: 0,
        horizon_absorptions,
        red_channel_sum,
        global_red_tally: red_channel_sum,
    })
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grmhd_grid_roundtrip_bytes_and_majorants() -> Result<(), McError> {
        let mut grid = GrmhdGrid::zeros(4, 3, 2, 2.0, 20.0, 0.9)?;
        if let Some(flat) = grid.cell_to_flat(1, 2, 0) {
            if let Some(d) = grid.rho.get_mut(flat) {
                *d = 1.5;
            }
            if let Some(d) = grid.u_int.get_mut(flat) {
                *d = 0.25;
            }
            if let Some(d) = grid.sigma_tot.get_mut(flat) {
                *d = 0.4;
            }
        }
        grid.compute_majorants();
        let bytes = grid.to_bytes()?;
        let loaded = GrmhdGrid::from_bytes(&bytes)?;
        assert_eq!(loaded.nr, 4);
        assert_eq!(loaded.ntheta, 3);
        assert_eq!(loaded.nphi, 2);
        loaded.validate_majorants()?;
        assert_eq!(
            loaded.flat_to_cell(loaded.cell_to_flat(1, 2, 0).unwrap_or(0)),
            Some((1, 2, 0))
        );
        Ok(())
    }

    #[test]
    fn grmhd_rejects_corrupt_headers_and_overflow() {
        assert!(GrmhdGrid::from_bytes(b"BAD").is_err());
        let mut bad = vec![0_u8; ATOMEGR1_HEADER_BYTES];
        if let Some(s) = bad.get_mut(0..8) {
            s.copy_from_slice(ATOMEGR1_MAGIC);
        }
        if let Some(s) = bad.get_mut(8..12) {
            s.copy_from_slice(&ATOMEGR1_VERSION.to_le_bytes());
        }
        // Huge dimensions must fail cleanly with Err (never panic).
        if let Some(s) = bad.get_mut(12..16) {
            s.copy_from_slice(&0xFFFF_u32.to_le_bytes());
        }
        if let Some(s) = bad.get_mut(16..20) {
            s.copy_from_slice(&0xFFFF_u32.to_le_bytes());
        }
        if let Some(s) = bad.get_mut(20..24) {
            s.copy_from_slice(&0xFFFF_u32.to_le_bytes());
        }
        assert!(GrmhdGrid::from_bytes(&bad).is_err());
        // Zero dimension must fail cleanly.
        if let Some(s) = bad.get_mut(12..16) {
            s.copy_from_slice(&0_u32.to_le_bytes());
        }
        assert!(GrmhdGrid::from_bytes(&bad).is_err());
    }

    #[test]
    fn grmhd_synthetic_mad_peaks_at_r_center_with_hollow_jet() -> Result<(), McError> {
        let cfg = SyntheticMadConfig {
            dims: (32, 16, 8),
            r_center: 8.0,
            ..SyntheticMadConfig::default()
        };
        let grid = generate_synthetic_mad(&cfg)?;
        grid.validate_majorants()?;
        let zero4 = (0.0, 0.0, 0.0, 0.0);
        let (rho_inner, _, _, _) =
            grid.sample_cartesian([3.0, 0.0, 0.0]).unwrap_or(zero4);
        let (rho_peak, _, _, _) = grid.sample_cartesian([8.0, 0.0, 0.0]).unwrap_or(zero4);
        assert!(rho_peak > rho_inner, "MAD torus must peak near r=8M");
        let (rho_spine, _, _, _) =
            grid.sample_cartesian([0.05, 16.0, 0.0]).unwrap_or(zero4);
        let r_sh = cfg.jet_r0 * (16.0 / cfg.jet_r0).sqrt();
        let (rho_sheath, _, _, _) =
            grid.sample_cartesian([r_sh, 16.0, 0.0]).unwrap_or(zero4);
        assert!(
            rho_sheath > rho_spine,
            "BZ jet sheath must be hollow along spine"
        );

        let rcfg = KerrRenderConfig {
            width: 12,
            height: 9,
            spp: 1,
            max_steps: 256,
            ..KerrRenderConfig::default()
        };
        let fb = render_kerr_grmhd_frame_cpu(&rcfg, &grid)?;
        assert!(fb.red_channel_sum.is_finite() && fb.red_channel_sum > 0.0);
        Ok(())
    }
}
