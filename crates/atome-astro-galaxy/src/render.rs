// SPDX-License-Identifier: MIT

//! # Multi-population HDR galaxy splatting renderer
//!
//! Renders N-body [`GalaxyState`] snapshots into linear HDR [`HdrImage`]
//! buffers using physically motivated additive Gaussian + Airy-core splatting
//! over a subtle deep-space Milky Way background (`atome_astro_rt::metric`).
//!
//! - [`ParticleKind::Smbh`]: crisp incandescent core + soft accretion halo
//! - [`ParticleKind::Bulge`]: warm amber/gold population-II stars
//! - [`ParticleKind::DiskStar`]: Planckian temperature-to-RGB (`3000K..25000K`)
//! - [`ParticleKind::GasNebula`]: soft H-alpha rose and O-III blue-cyan clouds
//! - [`ParticleKind::DarkMatter`]: translucent indigo halo when enabled

use crate::reduce::canonical_reduce_f64;
use crate::types::{GalaxyState, ParticleKind};
use atome_astro_rt::metric::background_sky_rgb;
use atome_astro_rt::ppm::{HdrImage, f64_to_f32};
use atome_astro_rt::render::FrameBuffer;
use atome_mc_kernel::error::McError;
use atome_mc_kernel::geometry::Direction;

// - camera section                                                                   - //

/// Pinhole orbital camera and population-layer controls for galaxy rendering.
#[derive(Debug, Clone)]
pub struct GalaxyCamera {
    /// Output image width in pixels.
    pub width: usize,
    /// Output image height in pixels.
    pub height: usize,
    /// Camera distance from the galactic origin `(0, 0, 0)`.
    pub distance: f64,
    /// Orbital azimuth angle around the Z axis (radians).
    pub azimuth: f64,
    /// Elevation angle above the XY disk plane (radians).
    pub elevation: f64,
    /// Vertical field of view (radians).
    pub fov_y_rad: f64,
    /// Linear HDR exposure multiplier.
    pub exposure: f64,
    /// Enables translucent indigo dark-matter halo overlay.
    pub show_dark_matter: bool,
    /// Enables deep-space Milky Way and starfield background.
    pub show_background: bool,
    /// Multiplier for discrete H-II star-forming nebula knots (`1.0` default).
    pub hii_scale: f64,
}

impl Default for GalaxyCamera {
    fn default() -> Self {
        Self {
            width: 800,
            height: 600,
            distance: 26.0,
            azimuth: 0.45,
            elevation: 0.52,
            fov_y_rad: 0.78,
            exposure: 1.0,
            show_dark_matter: false,
            show_background: true,
            hii_scale: 1.0,
        }
    }
}

/// Orthonormal pinhole camera basis looking at the galactic origin.
#[derive(Debug, Clone, Copy)]
struct CameraBasis {
    eye: [f64; 3],
    fwd: [f64; 3],
    right: [f64; 3],
    up: [f64; 3],
    half_w: f64,
    half_h: f64,
}

/// Population counts used to keep surface brightness balanced across `N`.
#[derive(Debug, Clone, Copy)]
struct PopWeights {
    bulge: f64,
    disk: f64,
    gas: f64,
    dm: f64,
    smbh: f64,
}

/// Normalizes a 3-vector; returns `None` if zero or non-finite.
#[inline]
#[must_use]
fn normalize3(v: [f64; 3]) -> Option<[f64; 3]> {
    let norm2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if !norm2.is_finite() || norm2 <= 1.0e-24 {
        return None;
    }
    let inv = 1.0 / norm2.sqrt();
    Some([v[0] * inv, v[1] * inv, v[2] * inv])
}

/// Computes the 3D cross product `a x b`.
#[inline]
#[must_use]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Computes the 3D dot product `a . b`.
#[inline]
#[must_use]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Validates camera parameters and returns `(width_f64, height_f64)`.
fn validate_camera(cam: &GalaxyCamera) -> Result<(f64, f64), McError> {
    if cam.width == 0 || cam.height == 0 {
        return Err(McError::Tracking(
            "camera width and height must be positive".into(),
        ));
    }
    let _ = cam
        .width
        .checked_mul(cam.height)
        .ok_or_else(|| McError::Tracking("camera pixel count overflow".into()))?;
    if !cam.distance.is_finite() || cam.distance <= 0.1 {
        return Err(McError::Tracking(
            "camera distance must be finite and > 0.1".into(),
        ));
    }
    if !cam.azimuth.is_finite() || !cam.elevation.is_finite() {
        return Err(McError::Tracking(
            "camera azimuth and elevation must be finite".into(),
        ));
    }
    if !cam.fov_y_rad.is_finite() || cam.fov_y_rad <= 0.05 || cam.fov_y_rad >= 2.8 {
        return Err(McError::Tracking(
            "camera fov_y_rad must lie in (0.05, 2.8)".into(),
        ));
    }
    if !cam.exposure.is_finite() || cam.exposure < 0.0 {
        return Err(McError::Tracking(
            "camera exposure must be finite and non-negative".into(),
        ));
    }
    let w_u32 = u32::try_from(cam.width)
        .map_err(|_| McError::Tracking("camera width exceeds u32".into()))?;
    let h_u32 = u32::try_from(cam.height)
        .map_err(|_| McError::Tracking("camera height exceeds u32".into()))?;
    Ok((f64::from(w_u32), f64::from(h_u32)))
}

/// Builds an orthonormal camera basis pointing toward `(0, 0, 0)`.
fn build_camera_basis(
    cam: &GalaxyCamera,
    w_f: f64,
    h_f: f64,
) -> Result<CameraBasis, McError> {
    let cos_el = cam.elevation.cos();
    let sin_el = cam.elevation.sin();
    let cos_az = cam.azimuth.cos();
    let sin_az = cam.azimuth.sin();
    let eye = [
        cam.distance * cos_el * cos_az,
        cam.distance * cos_el * sin_az,
        cam.distance * sin_el,
    ];
    let fwd = normalize3([-eye[0], -eye[1], -eye[2]])
        .ok_or_else(|| McError::Geometry("degenerate camera forward vector".into()))?;
    let right_raw = if fwd[0].abs() + fwd[1].abs() > 1.0e-6 {
        [fwd[1], -fwd[0], 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let right = normalize3(right_raw)
        .ok_or_else(|| McError::Geometry("degenerate camera right vector".into()))?;
    let up = normalize3(cross3(right, fwd))
        .ok_or_else(|| McError::Geometry("degenerate camera up vector".into()))?;
    let half_h = (cam.fov_y_rad * 0.5).tan();
    let half_w = half_h * (w_f / h_f);
    Ok(CameraBasis {
        eye,
        fwd,
        right,
        up,
        half_w,
        half_h,
    })
}

/// Converts a non-negative `f64` to `usize` in `0..=max_idx` with zero `as` casts.
#[inline]
#[must_use]
fn idx_floor_usize(x: f64, max_idx: usize) -> usize {
    if !x.is_finite() || x <= 0.0 {
        return 0;
    }
    let mut lo = 0_usize;
    let mut hi = max_idx;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        let mid_f = f64::from(u32::try_from(mid).unwrap_or(u32::MAX));
        if x >= mid_f {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// Converts a signed pixel coordinate to `usize` clamped in `0..=max_idx`.
#[inline]
#[must_use]
fn idx_ceil_clamped(x: f64, max_idx: usize) -> usize {
    if !x.is_finite() || x <= 0.0 {
        return 0;
    }
    let rounded = x.ceil();
    idx_floor_usize(rounded, max_idx)
}

// - spectral color section                                                           - //

/// Smoothly interpolates two linear RGB colors.
#[inline]
#[must_use]
fn lerp_rgb(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    let s = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * s,
        a[1] + (b[1] - a[1]) * s,
        a[2] + (b[2] - a[2]) * s,
    ]
}

/// Maps stellar effective temperature (`2500K..28000K`) to linear Planckian RGB.
///
/// Uses a smooth piecewise-linear blackbody chromaticity ramp without `powf`.
#[inline]
#[must_use]
fn planck_temp_to_rgb(temp_k: f64) -> [f64; 3] {
    let t = if temp_k.is_finite() {
        temp_k.clamp(2_500.0, 28_000.0)
    } else {
        6_000.0
    };
    let knots: [(f64, [f64; 3]); 7] = [
        (2_500.0, [1.00, 0.36, 0.10]),
        (3_800.0, [1.00, 0.58, 0.28]),
        (5_200.0, [1.00, 0.80, 0.54]),
        (6_800.0, [1.00, 0.94, 0.86]),
        (10_000.0, [0.85, 0.92, 1.00]),
        (16_000.0, [0.64, 0.80, 1.00]),
        (28_000.0, [0.46, 0.66, 1.00]),
    ];
    for pair in knots.windows(2) {
        if let (Some(&(t0, c0)), Some(&(t1, c1))) = (pair.first(), pair.get(1))
            && t <= t1
        {
            let span = (t1 - t0).max(1.0);
            return lerp_rgb(c0, c1, (t - t0) / span);
        }
    }
    [0.46, 0.66, 1.00]
}

/// Maps ionized gas temperature (`11000K..28000K`) to H-alpha rose or O-III cyan.
#[inline]
#[must_use]
fn nebula_rgb(temp_k: f64, idx: usize) -> [f64; 3] {
    let h_alpha = [1.00, 0.20, 0.50];
    let warm_rose = [0.96, 0.32, 0.66];
    let o_iii = [0.22, 0.72, 1.00];
    let deep_cyan = [0.34, 0.54, 1.00];
    let hot_frac = ((temp_k - 18_500.0) / 9_500.0).clamp(0.0, 1.0);
    if temp_k < 18_500.0 || idx.is_multiple_of(3) {
        let rose_frac = ((temp_k - 11_000.0) / 12_000.0).clamp(0.0, 1.0);
        lerp_rgb(h_alpha, warm_rose, rose_frac)
    } else {
        lerp_rgb(o_iii, deep_cyan, hot_frac)
    }
}

/// Computes population surface-brightness gains so exposure stays balanced vs `N`.
fn compute_pop_weights(state: &GalaxyState, exposure: f64) -> PopWeights {
    let mut n_bulge = 0_u32;
    let mut n_disk = 0_u32;
    let mut n_gas = 0_u32;
    let mut n_dm = 0_u32;
    let mut n_smbh = 0_u32;
    for &k in &state.kind {
        match k {
            ParticleKind::Bulge => n_bulge = n_bulge.saturating_add(1),
            ParticleKind::DiskStar => n_disk = n_disk.saturating_add(1),
            ParticleKind::GasNebula => n_gas = n_gas.saturating_add(1),
            ParticleKind::DarkMatter => n_dm = n_dm.saturating_add(1),
            ParticleKind::Smbh => n_smbh = n_smbh.saturating_add(1),
        }
    }
    let scale = |count: u32, target: f64, base: f64| -> f64 {
        let c = f64::from(count.max(1));
        base * (target / c).clamp(0.002, 6.0) * exposure
    };
    PopWeights {
        bulge: scale(n_bulge, 560.0, 0.34),
        disk: scale(n_disk, 1_400.0, 0.62),
        gas: scale(n_gas, 360.0, 0.105),
        dm: scale(n_dm, 1_600.0, 0.022),
        smbh: scale(n_smbh, 1.0, 3.8).min(5.2 * exposure),
    }
}

// - splatting section                                                                - //

/// Renders subtle deep-space Milky Way dust lanes and starfield background.
fn fill_background(img: &mut HdrImage, basis: &CameraBasis, w_f: f64, h_f: f64) {
    let bg_scale = 0.45_f64;
    for py in 0..img.height {
        let py_f = f64::from(u32::try_from(py).unwrap_or(0));
        let ndc_y = 1.0 - (2.0 * (py_f + 0.5) / h_f);
        let row = py * img.width;
        for px in 0..img.width {
            let px_f = f64::from(u32::try_from(px).unwrap_or(0));
            let ndc_x = (2.0 * (px_f + 0.5) / w_f) - 1.0;
            let dx = basis.fwd[0]
                + basis.right[0] * (ndc_x * basis.half_w)
                + basis.up[0] * (ndc_y * basis.half_h);
            let dy = basis.fwd[1]
                + basis.right[1] * (ndc_x * basis.half_w)
                + basis.up[1] * (ndc_y * basis.half_h);
            let dz = basis.fwd[2]
                + basis.right[2] * (ndc_x * basis.half_w)
                + basis.up[2] * (ndc_y * basis.half_h);
            if let Ok(dir) = Direction::new(dx, dy, dz) {
                let sky = background_sky_rgb(&dir);
                if let Some(dst) = img.rgb_f32.get_mut(row + px) {
                    *dst = [
                        f64_to_f32(sky[0] * bg_scale),
                        f64_to_f32(sky[1] * bg_scale),
                        f64_to_f32(sky[2] * bg_scale),
                    ];
                }
            }
        }
    }
}

/// Gaussian + Airy-core splat kernel parameters for one projected particle.
#[derive(Debug, Clone, Copy)]
struct SplatSpec {
    sigma_core: f64,
    sigma_halo: f64,
    core_amp: f64,
    halo_amp: f64,
    color: [f64; 3],
    max_r_px: f64,
}

/// Frame-invariant projection context passed to [`splat_typed_particle`].
#[derive(Debug, Clone, Copy)]
struct SplatContext {
    px_scale: f64,
    weights: PopWeights,
}

/// Accumulates an additive Gaussian + Airy-core splat onto `img`.
fn splat_particle(img: &mut HdrImage, sx: f64, sy: f64, spec: SplatSpec) {
    let w = img.width;
    let h = img.height;
    let w_max = w.saturating_sub(1);
    let h_max = h.saturating_sub(1);
    let wf = f64::from(u32::try_from(w).unwrap_or(1));
    let hf = f64::from(u32::try_from(h).unwrap_or(1));
    let max_r_px = spec.max_r_px;

    if sx + max_r_px < 0.0
        || sx - max_r_px >= wf
        || sy + max_r_px < 0.0
        || sy - max_r_px >= hf
    {
        return;
    }

    let x0 = idx_floor_usize((sx - max_r_px).max(0.0), w_max);
    let x1 = idx_ceil_clamped((sx + max_r_px).min(wf - 1.0), w_max);
    let y0 = idx_floor_usize((sy - max_r_px).max(0.0), h_max);
    let y1 = idx_ceil_clamped((sy + max_r_px).min(hf - 1.0), h_max);

    let sc = spec.sigma_core.max(0.55);
    let sh = spec.sigma_halo.max(0.85);
    let inv_2sc2 = 0.5 / (sc * sc);
    let inv_2sh2 = 0.5 / (sh * sh);
    let r2_max = max_r_px * max_r_px;
    let x0_dx = f64::from(u32::try_from(x0).unwrap_or(0)) + 0.5 - sx;
    let mut dy = f64::from(u32::try_from(y0).unwrap_or(0)) + 0.5 - sy;

    for py in y0..=y1 {
        let dy2 = dy * dy;
        let row = py * w;
        let mut dx = x0_dx;
        for px in x0..=x1 {
            let r2 = dx * dx + dy2;
            if r2 <= r2_max {
                let core_w = if spec.core_amp > 0.0 {
                    spec.core_amp * (-r2 * inv_2sc2).exp()
                } else {
                    0.0
                };
                let halo_w = if spec.halo_amp > 0.0 {
                    spec.halo_amp * (-r2 * inv_2sh2).exp()
                } else {
                    0.0
                };
                let total = core_w + halo_w;
                if total > 1.0e-7
                    && let Some(dst) = img.rgb_f32.get_mut(row + px)
                {
                    dst[0] = f64_to_f32(f64::from(dst[0]) + total * spec.color[0]);
                    dst[1] = f64_to_f32(f64::from(dst[1]) + total * spec.color[1]);
                    dst[2] = f64_to_f32(f64::from(dst[2]) + total * spec.color[2]);
                }
            }
            dx += 1.0;
        }
        dy += 1.0;
    }
}

/// Dispatches an SMBH core and soft accretion halo splat.
fn splat_smbh(img: &mut HdrImage, sx: f64, sy: f64, ds: f64, ctx: SplatContext) {
    let p = ctx.px_scale;
    let sc = (1.6 * ds).clamp(1.0 * p, 5.0 * p);
    let sh = (8.8 * ds).clamp(3.2 * p, 24.0 * p);
    let max_r_px = (3.4 * sh).min(64.0 * p);
    splat_particle(
        img,
        sx,
        sy,
        SplatSpec {
            sigma_core: sc,
            sigma_halo: sh * 0.48,
            core_amp: ctx.weights.smbh * 1.4,
            halo_amp: 0.0,
            color: [1.00, 0.94, 0.82],
            max_r_px,
        },
    );
    splat_particle(
        img,
        sx,
        sy,
        SplatSpec {
            sigma_core: sc,
            sigma_halo: sh,
            core_amp: 0.0,
            halo_amp: ctx.weights.smbh * 0.20,
            color: [1.00, 0.68, 0.34],
            max_r_px,
        },
    );
}

/// Builds the splat parameters for non-SMBH populations.
fn build_population_spec(
    kind: ParticleKind,
    idx: usize,
    ds: f64,
    lum: f64,
    temp_k: f64,
    ctx: SplatContext,
) -> SplatSpec {
    let p = ctx.px_scale;
    let w = ctx.weights;
    match kind {
        ParticleKind::Bulge => {
            let base_lum = lum.clamp(0.25, 4.0);
            let sc = (1.05 * ds).clamp(0.65 * p, 2.8 * p);
            let sh = (4.8 * ds).clamp(2.2 * p, 14.0 * p);
            let color = lerp_rgb(
                [1.00, 0.72, 0.36],
                planck_temp_to_rgb(temp_k.min(5_600.0)),
                0.35,
            );
            SplatSpec {
                sigma_core: sc,
                sigma_halo: sh,
                core_amp: w.bulge * 0.26 * base_lum,
                halo_amp: w.bulge * 0.042 * base_lum,
                color,
                max_r_px: (3.0 * sh).min(36.0 * p),
            }
        }
        ParticleKind::DiskStar => {
            let base_lum = lum.clamp(0.20, 6.0);
            let boost = (0.75 + 0.14 * base_lum.sqrt()).clamp(0.75, 1.35);
            let sc = (0.85 * ds * boost).clamp(0.55 * p, 2.4 * p);
            let sh = (2.8 * ds * boost).clamp(1.6 * p, 8.5 * p);
            SplatSpec {
                sigma_core: sc,
                sigma_halo: sh,
                core_amp: w.disk * 0.38 * base_lum,
                halo_amp: w.disk * 0.048 * base_lum,
                color: planck_temp_to_rgb(temp_k),
                max_r_px: (3.1 * sh).min(24.0 * p),
            }
        }
        ParticleKind::GasNebula => {
            let base_lum = lum.clamp(0.30, 3.5);
            let sc = (4.8 * ds).clamp(2.4 * p, 14.0 * p);
            let sh = (13.5 * ds).clamp(6.0 * p, 38.0 * p);
            SplatSpec {
                sigma_core: sc,
                sigma_halo: sh,
                core_amp: w.gas * 0.18 * base_lum,
                halo_amp: w.gas * 0.075 * base_lum,
                color: nebula_rgb(temp_k, idx),
                max_r_px: (2.7 * sh).min(68.0 * p),
            }
        }
        ParticleKind::DarkMatter | ParticleKind::Smbh => {
            let sh = (10.5 * ds).clamp(5.0 * p, 28.0 * p);
            SplatSpec {
                sigma_core: 1.0,
                sigma_halo: sh,
                core_amp: 0.0,
                halo_amp: w.dm,
                color: [0.22, 0.24, 0.78],
                max_r_px: (2.4 * sh).min(48.0 * p),
            }
        }
    }
}

/// Renders a multi-population galaxy snapshot to a compact linear [`HdrImage`].
///
/// # Errors
///
/// Returns [`McError`] if `state` fails validation or camera parameters are
/// invalid or degenerate.
pub fn render_galaxy_hdr(
    state: &GalaxyState,
    cam: &GalaxyCamera,
) -> Result<HdrImage, McError> {
    state.validate()?;
    let (w_f, h_f) = validate_camera(cam)?;
    let basis = build_camera_basis(cam, w_f, h_f)?;
    let mut img = HdrImage::zeros(cam.width, cam.height);

    if cam.show_background {
        fill_background(&mut img, &basis, w_f, h_f);
    }

    let ctx = SplatContext {
        px_scale: (h_f / 600.0).max(0.2),
        weights: compute_pop_weights(state, cam.exposure),
    };
    let focal_y = (0.5 * h_f) / basis.half_h;
    let inv_half_w = 0.5 * w_f / basis.half_w;
    let inv_half_h = 0.5 * h_f / basis.half_h;

    let base_focal = focal_y / ctx.px_scale;
    for i in 0..state.len() {
        let kind = state.kind.get(i).copied().unwrap_or(ParticleKind::DiskStar);
        if kind == ParticleKind::DarkMatter && !cam.show_dark_matter {
            continue;
        }
        let px = state.x.get(i).copied().unwrap_or(0.0);
        let py = state.y.get(i).copied().unwrap_or(0.0);
        let pz = state.z.get(i).copied().unwrap_or(0.0);
        let rel = [px - basis.eye[0], py - basis.eye[1], pz - basis.eye[2]];
        let depth = dot3(rel, basis.fwd);
        if !depth.is_finite() || depth <= 0.15 {
            continue;
        }
        let inv_z = 1.0 / depth;
        let sx = 0.5 * w_f + dot3(rel, basis.right) * inv_z * inv_half_w;
        let sy = 0.5 * h_f - dot3(rel, basis.up) * inv_z * inv_half_h;
        let lum = state.lum.get(i).copied().unwrap_or(1.0).max(0.0);
        let temp_k = state.temp_k.get(i).copied().unwrap_or(6_000.0);
        let ds = (base_focal * inv_z / 550.0).clamp(0.45, 2.2) * ctx.px_scale;
        if kind == ParticleKind::Smbh {
            splat_smbh(&mut img, sx, sy, ds, ctx);
        } else {
            let spec = build_population_spec(kind, i, ds, lum, temp_k, ctx);
            splat_particle(&mut img, sx, sy, spec);
        }
    }

    Ok(img)
}

/// Renders a galaxy snapshot to a [`FrameBuffer`] with canonical red reduction.
///
/// # Errors
///
/// Returns [`McError`] if rendering or canonical tally reduction fails.
pub fn render_galaxy_frame(
    state: &GalaxyState,
    cam: &GalaxyCamera,
) -> Result<FrameBuffer, McError> {
    let hdr = render_galaxy_hdr(state, cam)?;
    let mut rgb = Vec::with_capacity(hdr.rgb_f32.len());
    let mut reds = Vec::with_capacity(hdr.rgb_f32.len());
    for &px in &hdr.rgb_f32 {
        let r = f64::from(px[0]);
        let g = f64::from(px[1]);
        let b = f64::from(px[2]);
        rgb.push([r, g, b]);
        reds.push(r);
    }
    let red_sum = canonical_reduce_f64(&reds)?;
    Ok(FrameBuffer {
        width: hdr.width,
        height: hdr.height,
        rgb,
        real_collisions: 0,
        virtual_collisions: 0,
        boundary_events: 0,
        horizon_absorptions: 0,
        red_channel_sum: red_sum,
        global_red_tally: red_sum,
    })
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;

    fn single_particle_state(
        kind: ParticleKind,
        pos: [f64; 3],
        temp_k: f64,
    ) -> GalaxyState {
        GalaxyState {
            x: vec![pos[0]],
            y: vec![pos[1]],
            z: vec![pos[2]],
            vx: vec![0.0],
            vy: vec![0.0],
            vz: vec![0.0],
            ax: vec![0.0],
            ay: vec![0.0],
            az: vec![0.0],
            pot: vec![0.0],
            mass: vec![1.0],
            kind: vec![kind],
            temp_k: vec![temp_k],
            lum: vec![1.0],
            time: 0.0,
        }
    }

    fn total_radiance(img: &HdrImage) -> f64 {
        let mut sum = 0.0_f64;
        for px in &img.rgb_f32 {
            sum += f64::from(px[0]) + f64::from(px[1]) + f64::from(px[2]);
        }
        sum
    }

    #[test]
    fn origin_projects_to_image_center() -> Result<(), McError> {
        let state = single_particle_state(ParticleKind::Smbh, [0.0, 0.0, 0.0], 10_000.0);
        let cam = GalaxyCamera {
            width: 64,
            height: 48,
            show_background: false,
            ..GalaxyCamera::default()
        };
        let img = render_galaxy_hdr(&state, &cam)?;
        let center = img.rgb_f32.get(24 * 64 + 32).copied().unwrap_or([0.0; 3]);
        let corner = img.rgb_f32.first().copied().unwrap_or([1.0; 3]);
        assert!(center[0] > 0.5 && center[1] > 0.4);
        assert!(corner[0] < 1.0e-5 && corner[1] < 1.0e-5 && corner[2] < 1.0e-5);
        Ok(())
    }

    #[test]
    fn frame_buffer_reports_nonzero_canonical_red_sum() -> Result<(), McError> {
        let state =
            single_particle_state(ParticleKind::DiskStar, [0.0, 0.0, 0.0], 14_000.0);
        let cam = GalaxyCamera {
            width: 48,
            height: 36,
            show_background: false,
            ..GalaxyCamera::default()
        };
        let frame = render_galaxy_frame(&state, &cam)?;
        assert!(frame.red_channel_sum > 0.0);
        assert!((frame.red_channel_sum - frame.global_red_tally).abs() <= 1.0e-15);
        Ok(())
    }

    #[test]
    fn dark_matter_layer_respects_toggle() -> Result<(), McError> {
        let state =
            single_particle_state(ParticleKind::DarkMatter, [0.0, 0.0, 0.0], 100.0);
        let cam_off = GalaxyCamera {
            width: 64,
            height: 48,
            show_dark_matter: false,
            show_background: false,
            ..GalaxyCamera::default()
        };
        let cam_on = GalaxyCamera {
            show_dark_matter: true,
            ..cam_off.clone()
        };
        let off = render_galaxy_hdr(&state, &cam_off)?;
        let on = render_galaxy_hdr(&state, &cam_on)?;
        assert!(total_radiance(&off) <= 1.0e-9);
        assert!(total_radiance(&on) > 0.01);
        Ok(())
    }

    #[test]
    fn planck_ramp_shifts_from_red_to_blue() {
        let cool = planck_temp_to_rgb(3_000.0);
        let hot = planck_temp_to_rgb(24_000.0);
        assert!(cool[0] > cool[2]);
        assert!(hot[2] > hot[0]);
    }

    #[test]
    fn nebula_rgb_emits_both_h_alpha_and_o_iii_across_ic_range() {
        let mut saw_h_alpha = false;
        let mut saw_o_iii = false;
        for i in 0..18_usize {
            let t = 11_000.0 + f64::from(u32::try_from(i).unwrap_or(0)) * 1_000.0;
            let c = nebula_rgb(t, i);
            if c[0] > c[2] && c[0] > 0.8 {
                saw_h_alpha = true;
            }
            if c[2] > c[0] && c[2] > 0.8 {
                saw_o_iii = true;
            }
        }
        assert!(saw_h_alpha && saw_o_iii);
    }

    #[test]
    fn render_galaxy_hdr_is_bit_deterministic() -> Result<(), McError> {
        let state =
            single_particle_state(ParticleKind::GasNebula, [0.5, -0.3, 0.2], 16_000.0);
        let cam = GalaxyCamera {
            width: 64,
            height: 48,
            show_background: true,
            ..GalaxyCamera::default()
        };
        let a = render_galaxy_hdr(&state, &cam)?;
        let b = render_galaxy_hdr(&state, &cam)?;
        for (pa, pb) in a.rgb_f32.iter().zip(&b.rgb_f32) {
            for c in 0..3_usize {
                let va = pa.get(c).copied().unwrap_or(0.0).to_bits();
                let vb = pb.get(c).copied().unwrap_or(0.0).to_bits();
                assert_eq!(va, vb);
            }
        }
        Ok(())
    }

    #[test]
    fn out_of_frustum_and_behind_camera_particles_produce_zero_radiance()
    -> Result<(), McError> {
        let cam = GalaxyCamera {
            width: 64,
            height: 48,
            show_background: false,
            ..GalaxyCamera::default()
        };
        let behind =
            single_particle_state(ParticleKind::Smbh, [100.0, 100.0, 100.0], 9_000.0);
        let far =
            single_particle_state(ParticleKind::DiskStar, [0.0, 500.0, 0.0], 6_500.0);
        let img_behind = render_galaxy_hdr(&behind, &cam)?;
        let img_far = render_galaxy_hdr(&far, &cam)?;
        assert!(total_radiance(&img_behind) <= 1.0e-12);
        assert!(total_radiance(&img_far) <= 1.0e-12);
        Ok(())
    }

    #[test]
    fn xy_disk_stays_horizontally_wider_across_azimuths() -> Result<(), McError> {
        let mut x = Vec::new();
        let mut y = Vec::new();
        let mut z = Vec::new();
        for k in 0..16_u32 {
            let phi = std::f64::consts::TAU * f64::from(k) / 16.0;
            x.push(5.0 * phi.cos());
            y.push(5.0 * phi.sin());
            z.push(0.0);
        }
        let n = x.len();
        let state = GalaxyState {
            x,
            y,
            z,
            vx: vec![0.0; n],
            vy: vec![0.0; n],
            vz: vec![0.0; n],
            ax: vec![0.0; n],
            ay: vec![0.0; n],
            az: vec![0.0; n],
            pot: vec![0.0; n],
            mass: vec![1.0; n],
            kind: vec![ParticleKind::DiskStar; n],
            temp_k: vec![6_500.0; n],
            lum: vec![1.5; n],
            time: 0.0,
        };
        let frac = std::f64::consts::FRAC_PI_2;
        for az in [0.0, frac, std::f64::consts::PI, 3.0 * frac] {
            let cam = GalaxyCamera {
                width: 96,
                height: 96,
                distance: 26.0,
                azimuth: az,
                elevation: 0.52,
                show_background: false,
                ..GalaxyCamera::default()
            };
            let img = render_galaxy_hdr(&state, &cam)?;
            let mut min_x = img.width;
            let mut max_x = 0_usize;
            let mut min_y = img.height;
            let mut max_y = 0_usize;
            for py in 0..img.height {
                for px in 0..img.width {
                    let p = img
                        .rgb_f32
                        .get(py * img.width + px)
                        .copied()
                        .unwrap_or([0.0; 3]);
                    if p[0] > 0.05 {
                        min_x = min_x.min(px);
                        max_x = max_x.max(px);
                        min_y = min_y.min(py);
                        max_y = max_y.max(py);
                    }
                }
            }
            let x_span = max_x.saturating_sub(min_x);
            let y_span = max_y.saturating_sub(min_y);
            assert!(
                x_span > y_span,
                "disk tilted vertically at az={az}: x_span={x_span}, y_span={y_span}"
            );
        }
        Ok(())
    }

    #[test]
    fn pop_weights_scale_inversely_at_high_particle_counts() {
        let make_state = |n: usize| GalaxyState {
            x: vec![0.0; n],
            y: vec![0.0; n],
            z: vec![0.0; n],
            vx: vec![0.0; n],
            vy: vec![0.0; n],
            vz: vec![0.0; n],
            ax: vec![0.0; n],
            ay: vec![0.0; n],
            az: vec![0.0; n],
            pot: vec![0.0; n],
            mass: vec![1.0; n],
            kind: vec![ParticleKind::DiskStar; n],
            temp_k: vec![6_000.0; n],
            lum: vec![1.0; n],
            time: 0.0,
        };
        let w4k = compute_pop_weights(&make_state(4_000), 1.0);
        let w40k = compute_pop_weights(&make_state(40_000), 1.0);
        let ratio = w40k.disk / w4k.disk;
        assert!(
            (ratio - 0.1).abs() < 1.0e-6,
            "expected inverse-N ratio ~0.1, got {ratio}"
        );
    }
}
