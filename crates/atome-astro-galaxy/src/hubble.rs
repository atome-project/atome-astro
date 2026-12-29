// SPDX-License-Identifier: MIT

//! # Hubble/JWST-grade grand-design spiral and merger HDR renderer
//!
//! Renders evolved [`GalaxyState`] snapshots with continuous radiative transfer
//! (luminous warm golden-cream bulge, warped grand-design spiral OB arms,
//! ridged filamentary chocolate-rust dust lanes with Cardelli reddening),
//! resolved pinpoint star clusters, glowing coral-rose H-II nebulae, and
//! foreground Milky Way diffraction-spike stars.
//!
//! Supports deterministic, VRAM-bounded horizontal strip rendering
//! ([`render_galaxy_hubble_tile`]) for true `1.43:1` 18K IMAX stills
//! (`18000x12588`) while keeping legacy `render::render_galaxy_hdr` untouched.

use crate::render::GalaxyCamera;
use crate::types::{GalaxyState, ParticleKind};
use atome_astro_rt::metric::background_sky_rgb;
use atome_astro_rt::ppm::{HdrImage, f64_to_f32};
use atome_mc_kernel::error::McError;
use atome_mc_kernel::geometry::Direction;
use atome_mc_kernel::rng::{Allocate, CounterRng, SplitMix64, StreamAllocator};
use std::f64::consts::{PI, TAU};
use std::thread;

// - constants section                                                                - //

/// Logarithmic spiral pitch constant matching `ic::append_disk`.
const SPIRAL_PITCH_B: f64 = 2.35;

/// Inner spiral core scale radius matching `ic::append_disk`.
const SPIRAL_CORE_R: f64 = 0.55;

/// Cardelli Milky Way dust extinction ratios (`R`, `G`, `B`).
const DUST_EXTINCTION_RGB: [f64; 3] = [0.68, 1.00, 1.44];

/// Maximum number of worker threads used during tile shading.
const MAX_RENDER_THREADS: usize = 16;

// - geometry and noise section                                                       - //

/// Orthonormal pinhole camera basis in right-handed Z-up world coordinates.
#[derive(Debug, Clone, Copy)]
struct CamBasis {
    eye: [f64; 3],
    fwd: [f64; 3],
    right: [f64; 3],
    up: [f64; 3],
    half_w: f64,
    half_h: f64,
    inv_half_w: f64,
    inv_half_h: f64,
}

/// Fitted core disk plane for one spiral galaxy (single or merger component).
#[derive(Debug, Clone, Copy)]
struct DiskComponent {
    center: [f64; 3],
    normal: [f64; 3],
    u_axis: [f64; 3],
    v_axis: [f64; 3],
    pitch_b: f64,
    phase_offset: f64,
    scale: f64,
    mass_gain: f64,
}

/// Precomputed read-only scene shared across all threads and tile strips.
#[derive(Debug)]
struct HubbleScene {
    basis: CamBasis,
    exposure: f64,
    show_background: bool,
    seed: u64,
    disks: Vec<DiskComponent>,
    splats: Vec<ProjectedSplat>,
    spikes: Vec<SpikeStar>,
}

/// Compact pre-projected pinpoint star, H-II knot, or DM halo splat.
#[derive(Debug, Clone, Copy)]
struct ProjectedSplat {
    sx: f32,
    sy: f32,
    sigma_core: f32,
    sigma_halo: f32,
    core_amp: f32,
    halo_amp: f32,
    max_r: f32,
    rgb: [f32; 3],
    y0: usize,
    y1: usize,
}

/// Bright foreground Milky Way star rendered with 4-point Hubble spikes.
#[derive(Debug, Clone, Copy)]
struct SpikeStar {
    sx: f64,
    sy: f64,
    core_sigma: f64,
    spike_len: f64,
    intensity: f64,
    rgb: [f64; 3],
}

#[inline]
#[must_use]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
#[must_use]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
#[must_use]
fn normalize3(v: [f64; 3]) -> Option<[f64; 3]> {
    let n2 = dot3(v, v);
    if !n2.is_finite() || n2 <= 1.0e-24 {
        return None;
    }
    let inv = 1.0 / n2.sqrt();
    Some([v[0] * inv, v[1] * inv, v[2] * inv])
}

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

#[inline]
#[must_use]
fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let span = (edge1 - edge0).max(1.0e-9);
    let t = ((x - edge0) / span).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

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

#[inline]
#[must_use]
fn u64_to_unit_f64(h: u64) -> f64 {
    let top = u32::try_from(h >> 40).unwrap_or(0);
    f64::from(top) * (1.0 / 16_777_216.0)
}

#[inline]
#[must_use]
fn hash_2d(ix: i64, iy: i64, seed: u64) -> f64 {
    let mut z = seed
        .wrapping_add(
            u64::from_ne_bytes(ix.to_ne_bytes()).wrapping_mul(0x9E37_79B9_7F4A_7C15),
        )
        .wrapping_add(
            u64::from_ne_bytes(iy.to_ne_bytes()).wrapping_mul(0xBF58_476D_1CE4_E5B9),
        );
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    u64_to_unit_f64(z)
}

#[inline]
#[must_use]
fn floor_i64(x: f64) -> i64 {
    let f = x.floor();
    let mut lo = -1_000_000_i64;
    let mut hi = 1_000_000_i64;
    let fc = f.clamp(-1_000_000.0, 1_000_000.0);
    while lo < hi {
        let mid = lo + (hi - lo + 1) / 2;
        let mid_f = f64::from(i32::try_from(mid).unwrap_or(0));
        if fc >= mid_f {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

#[inline]
#[must_use]
fn value_noise_2d(x: f64, y: f64, seed: u64) -> f64 {
    let ix = floor_i64(x);
    let iy = floor_i64(y);
    let fx = x - f64::from(i32::try_from(ix).unwrap_or(0));
    let fy = y - f64::from(i32::try_from(iy).unwrap_or(0));
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let a = hash_2d(ix, iy, seed);
    let b = hash_2d(ix + 1, iy, seed);
    let c = hash_2d(ix, iy + 1, seed);
    let d = hash_2d(ix + 1, iy + 1, seed);
    let ab = a + (b - a) * ux;
    let cd = c + (d - c) * ux;
    ab + (cd - ab) * uy
}

/// Five-octave rotated fractal Brownian motion returning `[0, 1]`.
#[must_use]
fn fbm5(x: f64, y: f64, seed: u64) -> f64 {
    let mut px = x;
    let mut py = y;
    let mut sum = 0.0_f64;
    let mut amp = 0.5_f64;
    let mut norm = 0.0_f64;
    for oct in 0..5_u64 {
        let n = value_noise_2d(px, py, seed.wrapping_add(oct.wrapping_mul(0x517C_C1B7)));
        sum += amp * n;
        norm += amp;
        let nx = 1.60 * px - 1.20 * py + 1.37;
        let ny = 1.20 * px + 1.60 * py - 0.89;
        px = nx;
        py = ny;
        amp *= 0.52;
    }
    if norm > 0.0 { sum / norm } else { 0.0 }
}

/// Ridged multifractal value emphasizing sharp filamentary dust lanes.
#[must_use]
fn ridged_fbm5(x: f64, y: f64, seed: u64) -> f64 {
    let mut px = x;
    let mut py = y;
    let mut sum = 0.0_f64;
    let mut amp = 0.55_f64;
    let mut norm = 0.0_f64;
    for oct in 0..5_u64 {
        let n = value_noise_2d(px, py, seed.wrapping_add(oct.wrapping_mul(0x9E37_79B9)));
        let r = 1.0 - (2.0 * n - 1.0).abs();
        sum += amp * r * r;
        norm += amp;
        let nx = 1.68 * px - 1.24 * py + 2.11;
        let ny = 1.24 * px + 1.68 * py + 1.43;
        px = nx;
        py = ny;
        amp *= 0.50;
    }
    if norm > 0.0 { sum / norm } else { 0.0 }
}

/// Maps stellar effective temperature (`2500K..28000K`) to linear Planck RGB.
#[inline]
#[must_use]
fn planck_temp_to_rgb(temp_k: f64) -> [f64; 3] {
    let t = if temp_k.is_finite() {
        temp_k.clamp(2_500.0, 28_000.0)
    } else {
        6_000.0
    };
    let knots: [(f64, [f64; 3]); 7] = [
        (2_500.0, [1.00, 0.38, 0.14]),
        (3_900.0, [1.00, 0.62, 0.34]),
        (5_300.0, [1.00, 0.84, 0.62]),
        (7_000.0, [1.00, 0.96, 0.90]),
        (10_500.0, [0.80, 0.90, 1.00]),
        (17_000.0, [0.58, 0.78, 1.00]),
        (28_000.0, [0.42, 0.64, 1.00]),
    ];
    for pair in knots.windows(2) {
        if let (Some(&(t0, c0)), Some(&(t1, c1))) = (pair.first(), pair.get(1))
            && t <= t1
        {
            return lerp_rgb(c0, c1, (t - t0) / (t1 - t0).max(1.0));
        }
    }
    [0.42, 0.64, 1.00]
}

// - camera and disk fitting section                                                  - //

fn build_cam_basis(cam: &GalaxyCamera) -> Result<CamBasis, McError> {
    if cam.width == 0 || cam.height == 0 {
        return Err(McError::Geometry(
            "camera dimensions must be positive".into(),
        ));
    }
    if !cam.distance.is_finite() || cam.distance <= 0.1 {
        return Err(McError::Geometry("camera distance must exceed 0.1".into()));
    }
    if !cam.fov_y_rad.is_finite() || cam.fov_y_rad <= 0.05 || cam.fov_y_rad >= 2.8 {
        return Err(McError::Geometry("camera fov_y_rad out of bounds".into()));
    }
    let w_f = f64::from(u32::try_from(cam.width).unwrap_or(1));
    let h_f = f64::from(u32::try_from(cam.height).unwrap_or(1));
    let (se, ce) = cam.elevation.sin_cos();
    let (sa, ca) = cam.azimuth.sin_cos();
    let eye = [
        cam.distance * ce * ca,
        cam.distance * ce * sa,
        cam.distance * se,
    ];
    let fwd = normalize3([-eye[0], -eye[1], -eye[2]])
        .ok_or_else(|| McError::Geometry("degenerate camera forward".into()))?;
    let world_up = if ce.abs() < 0.05 {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    let right = normalize3(cross3(fwd, world_up))
        .ok_or_else(|| McError::Geometry("degenerate camera right".into()))?;
    let up = normalize3(cross3(right, fwd))
        .ok_or_else(|| McError::Geometry("degenerate camera up".into()))?;
    let half_h = (0.5 * cam.fov_y_rad).tan();
    let half_w = half_h * (w_f / h_f);
    Ok(CamBasis {
        eye,
        fwd,
        right,
        up,
        half_w,
        half_h,
        inv_half_w: 0.5 * w_f / half_w,
        inv_half_h: 0.5 * h_f / half_h,
    })
}

fn make_plane_axes(normal: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let ref_v = if normal[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let u = normalize3(cross3(ref_v, normal)).unwrap_or([1.0, 0.0, 0.0]);
    let v = normalize3(cross3(normal, u)).unwrap_or([0.0, 1.0, 0.0]);
    (u, v)
}

fn fit_disk_component(
    state: &GalaxyState,
    center: [f64; 3],
    max_r: f64,
    scale: f64,
    mass_gain: f64,
) -> DiskComponent {
    let mut lx = 0.0_f64;
    let mut ly = 0.0_f64;
    let mut lz = 0.0_f64;
    let mut wsum = 0.0_f64;

    for i in 0..state.len() {
        let kind = state
            .kind
            .get(i)
            .copied()
            .unwrap_or(ParticleKind::DarkMatter);
        if kind != ParticleKind::DiskStar && kind != ParticleKind::GasNebula {
            continue;
        }
        let rx = state.x.get(i).copied().unwrap_or(0.0) - center[0];
        let ry = state.y.get(i).copied().unwrap_or(0.0) - center[1];
        let rz = state.z.get(i).copied().unwrap_or(0.0) - center[2];
        let r2 = rx * rx + ry * ry + rz * rz;
        if r2 < 0.64 || r2 > max_r * max_r {
            continue;
        }
        let vx = state.vx.get(i).copied().unwrap_or(0.0);
        let vy = state.vy.get(i).copied().unwrap_or(0.0);
        let vz = state.vz.get(i).copied().unwrap_or(0.0);
        let m = state.mass.get(i).copied().unwrap_or(1.0).max(0.0);
        lx += m * (ry * vz - rz * vy);
        ly += m * (rz * vx - rx * vz);
        lz += m * (rx * vy - ry * vx);
        wsum += m;
    }

    let normal = if wsum > 0.0 {
        normalize3([lx, ly, lz]).unwrap_or([0.0, 0.0, 1.0])
    } else {
        [0.0, 0.0, 1.0]
    };
    let (u_axis, v_axis) = make_plane_axes(normal);

    let mut samples: Vec<(f64, f64, f64)> = Vec::new();
    for i in 0..state.len() {
        let kind = state
            .kind
            .get(i)
            .copied()
            .unwrap_or(ParticleKind::DarkMatter);
        if kind != ParticleKind::DiskStar && kind != ParticleKind::GasNebula {
            continue;
        }
        let rel = [
            state.x.get(i).copied().unwrap_or(0.0) - center[0],
            state.y.get(i).copied().unwrap_or(0.0) - center[1],
            state.z.get(i).copied().unwrap_or(0.0) - center[2],
        ];
        let px = dot3(rel, u_axis);
        let py = dot3(rel, v_axis);
        let r = px.hypot(py);
        if !(0.9..=7.8).contains(&r) {
            continue;
        }
        let wt = if kind == ParticleKind::GasNebula {
            2.4
        } else {
            1.0
        };
        samples.push((py.atan2(px), ((r + SPIRAL_CORE_R) / SPIRAL_CORE_R).ln(), wt));
    }

    // Fit pitch_b and phase_offset directly to the evolved particle distribution
    // so continuum OB arms, dust lanes, and H-II knots stay locked at any timestep.
    let mut best_mag2 = -1.0_f64;
    let mut best_b = SPIRAL_PITCH_B;
    let mut best_phi = 0.0_f64;
    for step_b in 0..=28_u32 {
        let b = 1.6 + f64::from(step_b) * 0.14;
        let mut c2 = 0.0_f64;
        let mut s2 = 0.0_f64;
        for &(phi, lr, wt) in &samples {
            let psi = 2.0 * (phi - b * lr);
            let (sp, cp) = psi.sin_cos();
            c2 += wt * cp;
            s2 += wt * sp;
        }
        let mag2 = c2 * c2 + s2 * s2;
        if mag2 > best_mag2 {
            best_mag2 = mag2;
            best_b = b;
            best_phi = 0.5 * s2.atan2(c2);
        }
    }
    DiskComponent {
        center,
        normal,
        u_axis,
        v_axis,
        pitch_b: best_b,
        phase_offset: best_phi,
        scale,
        mass_gain,
    }
}

fn detect_disks(state: &GalaxyState) -> Vec<DiskComponent> {
    let mut smhbs: Vec<[f64; 3]> = Vec::new();
    for i in 0..state.len() {
        if state.kind.get(i).copied() == Some(ParticleKind::Smbh) {
            smhbs.push([
                state.x.get(i).copied().unwrap_or(0.0),
                state.y.get(i).copied().unwrap_or(0.0),
                state.z.get(i).copied().unwrap_or(0.0),
            ]);
        }
    }
    if smhbs.len() >= 2 {
        let mut out = Vec::with_capacity(smhbs.len().min(2));
        for (idx, &c) in smhbs.iter().take(2).enumerate() {
            let scale = if idx == 0 { 0.88 } else { 0.78 };
            let gain = if idx == 0 { 0.88 } else { 0.74 };
            out.push(fit_disk_component(state, c, 5.2, scale, gain));
        }
        out
    } else {
        let c = smhbs.first().copied().unwrap_or([0.0, 0.0, 0.0]);
        vec![fit_disk_component(state, c, 9.0, 1.0, 1.0)]
    }
}

// - continuous radiative transfer section                                            - //

/// Evaluates spiral arm density and ridged dust optical depth at disk `(u, v)`.
#[derive(Debug, Clone, Copy)]
struct DiskSample {
    rad_rgb: [f64; 3],
    tau_dust: f64,
    disk_alpha: f64,
}

fn eval_disk_point(u: f64, v: f64, disk: &DiskComponent, seed: u64) -> DiskSample {
    let r = u.hypot(v) / disk.scale.max(0.2);
    if r > 11.2 {
        return DiskSample {
            rad_rgb: [0.0; 3],
            tau_dust: 0.0,
            disk_alpha: 0.0,
        };
    }
    let phi = v.atan2(u) - disk.phase_offset;
    let pb = disk.pitch_b;

    // Multi-scale organic domain warp so arms and dust spurs curl naturally.
    let w1 = fbm5(u * 0.44 + 3.1, v * 0.44 - 1.7, seed ^ 0x1122_3344) - 0.5;
    let w2 = fbm5(u * 0.44 - 2.3, v * 0.44 + 4.9, seed ^ 0x5566_7788) - 0.5;
    let w3 = fbm5(u * 1.15 + 6.4, v * 1.15 - 4.1, seed ^ 0x7788_99AA) - 0.5;
    let wu = u + w1 * 0.62 + w3 * 0.16;
    let wv = v + w2 * 0.62 + w3 * 0.16;
    let wr = wu.hypot(wv) / disk.scale.max(0.2);
    let wphi = wv.atan2(wu) - disk.phase_offset;

    let log_r = ((wr + SPIRAL_CORE_R) / SPIRAL_CORE_R).ln();
    let theta2 = 2.0 * (wphi - pb * log_r);
    let theta4 = 4.0 * (wphi - (pb * 1.07) * log_r + 0.42);
    let theta6 = 6.0 * (wphi - (pb * 0.94) * log_r - 0.25);

    // Bold grand-design 2-arm OB ridges + feathery secondary/tertiary spurs.
    let arm_wave = 0.5 + 0.5 * theta2.cos();
    let spur_wave = 0.5 + 0.5 * theta4.cos();
    let fine_wave = 0.5 + 0.5 * theta6.cos();
    let arm_primary = arm_wave.powf(2.2);
    let arm_secondary = spur_wave.powf(2.6) * (0.35 + 0.65 * smoothstep(1.1, 3.8, wr));
    let arm_spurs = fine_wave.powf(3.0) * smoothstep(1.6, 5.2, wr) * 0.38;
    let arm_mask = (arm_primary + 0.55 * arm_secondary + arm_spurs).clamp(0.0, 1.65);

    // Dust shock ridge runs along the concave inner edge of each luminous arm.
    let dust_phase = 2.0 * (wphi - pb * log_r + 0.34);
    let dust_band = (0.5 + 0.5 * dust_phase.cos()).powf(1.85);

    // High-frequency crisp filamentary dust web (Hubble/JWST M74 signature).
    let fil_mid = ridged_fbm5(wu * 1.55 + 7.2, wv * 1.55 - 3.9, seed ^ 0xA1B2_C3D4);
    let fil_hi = ridged_fbm5(wu * 3.45 - 5.1, wv * 3.45 + 8.4, seed ^ 0xCAFE_BABE);
    let fil_micro = ridged_fbm5(wu * 6.80 + 2.7, wv * 6.80 - 6.3, seed ^ 0x1234_ABCD);
    let cloud = fbm5(wu * 0.92 + 1.4, wv * 0.92 + 6.3, seed ^ 0xDEAD_BEEF);

    let outer_fade = 1.0 - smoothstep(6.0, 10.8, r);
    let inner_hole = smoothstep(0.32, 1.05, r);
    let exp_disk = (-r / 3.05).exp() * outer_fade;
    let bulge_wing = (-r / 1.32).exp();

    // Rich creamy-gold old disk + blazing cool powdery-blue/white young OB arms.
    let old_col = [1.00, 0.84, 0.62];
    let young_col = lerp_rgb([0.42, 0.69, 1.00], [0.92, 0.96, 1.00], cloud * 0.82);
    let arm_clump = (0.34 + 1.04 * cloud) * (0.52 + 0.78 * fil_mid);
    let old_i = (0.58 * exp_disk + 2.05 * bulge_wing) * (0.70 + 0.42 * cloud);
    let young_i =
        3.15 * arm_mask * arm_clump * (-r / 4.9).exp() * inner_hole * outer_fade;

    // Sparse, intense coral-red H-alpha pockets strictly on shocked dense knots.
    let h_ridge = (arm_primary * (0.5 + 0.5 * (dust_phase - 0.14).cos())).powf(2.4);
    let knot_noise = smoothstep(0.76, 0.94, fil_hi * cloud * 1.48);
    let hii_i = 1.65 * h_ridge * knot_noise * inner_hole * outer_fade * (-r / 6.0).exp();
    let hii_col = [1.00, 0.16, 0.22];

    // Sharp dark chocolate-rust dust lanes curling from nucleus out to arm tips.
    let fil_web = (0.46 * fil_mid + 0.36 * fil_hi + 0.18 * fil_micro).powf(2.25);
    let dust_env = (0.42 + 1.35 * dust_band + 0.58 * spur_wave)
        * smoothstep(0.18, 0.65, r)
        * (1.0 - smoothstep(6.6, 10.2, r));
    let tau_dust = (4.85 * dust_env * fil_web).clamp(0.0, 5.2);

    // Warm cinnamon-rust scattering on thin edges of dark dust filaments.
    let rust_sheen =
        0.24 * tau_dust * (-0.52 * tau_dust).exp() * (0.45 + 0.75 * exp_disk);
    let rust_col = [0.66, 0.28, 0.13];

    // Delicate inner-bulge dust spirals wrapping right toward the blazing nucleus.
    let core_swirl = (0.5 + 0.5 * (2.0 * (phi - (pb + 0.8) * log_r)).cos()).powf(2.8)
        * (1.0 - smoothstep(0.18, 1.8, r));
    let tau_total = (tau_dust + 1.35 * core_swirl * fil_hi).clamp(0.0, 4.8);

    let g = disk.mass_gain;
    let r_c = (old_i * old_col[0]
        + young_i * young_col[0]
        + hii_i * hii_col[0]
        + rust_sheen * rust_col[0])
        * g;
    let g_c = (old_i * old_col[1]
        + young_i * young_col[1]
        + hii_i * hii_col[1]
        + rust_sheen * rust_col[1])
        * g;
    let b_c = (old_i * old_col[2]
        + young_i * young_col[2]
        + hii_i * hii_col[2]
        + rust_sheen * rust_col[2])
        * g;

    DiskSample {
        rad_rgb: [r_c, g_c, b_c],
        tau_dust: tau_total,
        disk_alpha: (exp_disk + arm_mask * outer_fade).clamp(0.0, 1.0),
    }
}

fn eval_pixel_continuum(
    scene: &HubbleScene,
    px: usize,
    py: usize,
    w_f: f64,
    h_f: f64,
) -> [f32; 3] {
    let b = &scene.basis;
    let ndc_x = (2.0 * (f64::from(u32::try_from(px).unwrap_or(0)) + 0.5) / w_f) - 1.0;
    let ndc_y = 1.0 - (2.0 * (f64::from(u32::try_from(py).unwrap_or(0)) + 0.5) / h_f);
    let dx = b.fwd[0] + b.right[0] * (ndc_x * b.half_w) + b.up[0] * (ndc_y * b.half_h);
    let dy = b.fwd[1] + b.right[1] * (ndc_x * b.half_w) + b.up[1] * (ndc_y * b.half_h);
    let dz = b.fwd[2] + b.right[2] * (ndc_x * b.half_w) + b.up[2] * (ndc_y * b.half_h);
    let dir = normalize3([dx, dy, dz]).unwrap_or(b.fwd);

    // Subtle dark velvet charcoal-blue deep sky so the outer arms dissolve cleanly.
    let mut rgb = if scene.show_background {
        if let Ok(d) = Direction::new(dir[0], dir[1], dir[2]) {
            let s = background_sky_rgb(&d);
            [s[0] * 0.16, s[1] * 0.16, s[2] * 0.18]
        } else {
            [0.0; 3]
        }
    } else {
        [0.0; 3]
    };

    for (d_idx, disk) in scene.disks.iter().enumerate() {
        let d_seed = scene
            .seed
            .wrapping_add(u64::try_from(d_idx).unwrap_or(0) * 0x1337_5EED);
        // Analytic closest-approach warm golden-cream 3D central bulge.
        let to_c = [
            disk.center[0] - b.eye[0],
            disk.center[1] - b.eye[1],
            disk.center[2] - b.eye[2],
        ];
        let t_near = dot3(to_c, dir);
        let bulge_behind = if t_near > 0.0 {
            let d2 = (dot3(to_c, to_c) - t_near * t_near).max(0.0);
            let r_b = d2.sqrt() / disk.scale.max(0.2);
            let core_g = 9.5 * (-r_b / 0.28).exp();
            let mid_g = 2.6 * (-r_b / 0.98).exp();
            let halo_g = 0.62 * (-r_b / 2.45).exp();
            let g = disk.mass_gain;
            [
                (core_g * 1.00 + mid_g * 1.00 + halo_g * 0.96) * g,
                (core_g * 0.96 + mid_g * 0.85 + halo_g * 0.74) * g,
                (core_g * 0.90 + mid_g * 0.64 + halo_g * 0.46) * g,
            ]
        } else {
            [0.0; 3]
        };

        // Intersect ray with galactic disk midplane.
        let denom = dot3(dir, disk.normal);
        if denom.abs() > 1.0e-5 {
            let t_hit = dot3(to_c, disk.normal) / denom;
            if t_hit > 0.0 {
                let hit = [
                    b.eye[0] + t_hit * dir[0] - disk.center[0],
                    b.eye[1] + t_hit * dir[1] - disk.center[1],
                    b.eye[2] + t_hit * dir[2] - disk.center[2],
                ];
                let u = dot3(hit, disk.u_axis);
                let v = dot3(hit, disk.v_axis);
                let ds = eval_disk_point(u, v, disk, d_seed);
                let tau = ds.tau_dust;
                let tr = (-tau * DUST_EXTINCTION_RGB[0]).exp();
                let tg = (-tau * DUST_EXTINCTION_RGB[1]).exp();
                let tb = (-tau * DUST_EXTINCTION_RGB[2]).exp();

                // Background + far half of bulge attenuated by filamentary dust.
                let mut behind_r = (rgb[0] + bulge_behind[0] * 0.58) * tr;
                let mut behind_g = (rgb[1] + bulge_behind[1] * 0.58) * tg;
                let mut behind_b = (rgb[2] + bulge_behind[2] * 0.58) * tb;

                // Disk continuum reddened internally by half optical depth.
                let tr_h = (-0.52 * tau * DUST_EXTINCTION_RGB[0]).exp();
                let tg_h = (-0.52 * tau * DUST_EXTINCTION_RGB[1]).exp();
                let tb_h = (-0.52 * tau * DUST_EXTINCTION_RGB[2]).exp();
                behind_r += ds.rad_rgb[0] * tr_h + bulge_behind[0] * 0.42;
                behind_g += ds.rad_rgb[1] * tg_h + bulge_behind[1] * 0.42;
                behind_b += ds.rad_rgb[2] * tb_h + bulge_behind[2] * 0.42;

                rgb = [behind_r, behind_g, behind_b];
                let _ = ds.disk_alpha;
            }
        } else {
            rgb[0] += bulge_behind[0];
            rgb[1] += bulge_behind[1];
            rgb[2] += bulge_behind[2];
        }
    }

    let exp = scene.exposure;
    [
        f64_to_f32(rgb[0] * exp),
        f64_to_f32(rgb[1] * exp),
        f64_to_f32(rgb[2] * exp),
    ]
}

// - pinpoint stars and spikes section                                                - //

fn dust_attenuation_for_pos(
    pos: [f64; 3],
    disks: &[DiskComponent],
    seed: u64,
) -> [f64; 3] {
    let mut att = [1.0_f64; 3];
    for (d_idx, disk) in disks.iter().enumerate() {
        let rel = [
            pos[0] - disk.center[0],
            pos[1] - disk.center[1],
            pos[2] - disk.center[2],
        ];
        let z_off = dot3(rel, disk.normal);
        if z_off < 0.04 {
            let u = dot3(rel, disk.u_axis);
            let v = dot3(rel, disk.v_axis);
            let d_seed =
                seed.wrapping_add(u64::try_from(d_idx).unwrap_or(0) * 0x1337_5EED);
            let tau = eval_disk_point(u, v, disk, d_seed).tau_dust * 0.72;
            att[0] *= (-tau * DUST_EXTINCTION_RGB[0]).exp();
            att[1] *= (-tau * DUST_EXTINCTION_RGB[1]).exp();
            att[2] *= (-tau * DUST_EXTINCTION_RGB[2]).exp();
        }
    }
    att
}

#[derive(Clone, Copy)]
struct SplatPushArgs {
    pos: [f64; 3],
    sigma_core: f64,
    sigma_halo: f64,
    core_amp: f64,
    halo_amp: f64,
    rgb: [f64; 3],
}

fn push_projected_splat(
    out: &mut Vec<ProjectedSplat>,
    scene_basis: &CamBasis,
    width: usize,
    height: usize,
    args: SplatPushArgs,
) {
    let w_f = f64::from(u32::try_from(width).unwrap_or(1));
    let h_f = f64::from(u32::try_from(height).unwrap_or(1));
    let rel = [
        args.pos[0] - scene_basis.eye[0],
        args.pos[1] - scene_basis.eye[1],
        args.pos[2] - scene_basis.eye[2],
    ];
    let depth = dot3(rel, scene_basis.fwd);
    if !depth.is_finite() || depth <= 0.2 {
        return;
    }
    let inv_z = 1.0 / depth;
    let sx = 0.5 * w_f + dot3(rel, scene_basis.right) * inv_z * scene_basis.inv_half_w;
    let sy = 0.5 * h_f - dot3(rel, scene_basis.up) * inv_z * scene_basis.inv_half_h;
    let max_r = (args.sigma_halo * 3.0).max(args.sigma_core * 3.2).max(1.5);
    if sx + max_r < 0.0 || sx - max_r >= w_f || sy + max_r < 0.0 || sy - max_r >= h_f {
        return;
    }
    let h_max = height.saturating_sub(1);
    let y0 = idx_floor_usize((sy - max_r).max(0.0), h_max);
    let y1 = idx_floor_usize((sy + max_r).ceil().min(h_f - 1.0), h_max);
    out.push(ProjectedSplat {
        sx: f64_to_f32(sx),
        sy: f64_to_f32(sy),
        sigma_core: f64_to_f32(args.sigma_core.max(0.42)),
        sigma_halo: f64_to_f32(args.sigma_halo.max(0.75)),
        core_amp: f64_to_f32(args.core_amp),
        halo_amp: f64_to_f32(args.halo_amp),
        max_r: f64_to_f32(max_r),
        rgb: [
            f64_to_f32(args.rgb[0]),
            f64_to_f32(args.rgb[1]),
            f64_to_f32(args.rgb[2]),
        ],
        y0,
        y1,
    });
}

fn build_spike_stars(width: usize, height: usize, seed: u64) -> Vec<SpikeStar> {
    let w_f = f64::from(u32::try_from(width).unwrap_or(1));
    let h_f = f64::from(u32::try_from(height).unwrap_or(1));
    let scale = (h_f / 1_080.0).powf(0.85).clamp(0.24, 3.5);
    let anchors: [(f64, f64, f64, [f64; 3]); 2] = [
        (0.12, 0.80, 0.86, [0.86, 0.93, 1.00]),
        (0.88, 0.22, 0.62, [1.00, 0.92, 0.78]),
    ];
    let _ = seed;
    let mut stars = Vec::with_capacity(anchors.len());
    for (idx, (u, v, mag, rgb)) in anchors.into_iter().enumerate() {
        let star_gain = if idx == 0 { 1.0 } else { 0.62 };
        stars.push(SpikeStar {
            sx: u * w_f,
            sy: v * h_f,
            core_sigma: (0.52 + 0.25 * mag) * scale,
            spike_len: (9.0 + 11.0 * mag) * scale,
            intensity: (1.5 + 2.4 * mag) * star_gain,
            rgb,
        });
    }
    stars
}

#[expect(
    clippy::too_many_lines,
    reason = "per-population dispatch builds pinpoint stars, sub-clusters, and H-II knots"
)]
fn build_splats(
    state: &GalaxyState,
    basis: &CamBasis,
    disks: &[DiskComponent],
    cam: &GalaxyCamera,
    seed: u64,
) -> Vec<ProjectedSplat> {
    let h_f = f64::from(u32::try_from(cam.height).unwrap_or(1));
    // Gentle PSF scaling keeps 18K stars razor-sharp pinpoints rather than blobs.
    let psf_scale = (h_f / 1000.0).sqrt().clamp(0.65, 2.2);
    let n_stars = state
        .kind
        .iter()
        .filter(|&&k| k == ParticleKind::DiskStar || k == ParticleKind::Bulge)
        .count();
    let sub_per_disk: u64 = if cam.width >= 3000 {
        10
    } else if cam.width >= 1000 {
        8
    } else {
        2
    };
    let n_gain = (2_400.0 / f64::from(u32::try_from(n_stars.max(1)).unwrap_or(1)))
        .clamp(0.08, 2.4);
    let exp = cam.exposure;
    let mut splats = Vec::with_capacity(state.len().saturating_mul(6));
    let alloc = StreamAllocator::new(32, u64::try_from(state.len()).unwrap_or(1).max(1));

    for i in 0..state.len() {
        let kind = state.kind.get(i).copied().unwrap_or(ParticleKind::DiskStar);
        if kind == ParticleKind::DarkMatter && !cam.show_dark_matter {
            continue;
        }
        let pos = [
            state.x.get(i).copied().unwrap_or(0.0),
            state.y.get(i).copied().unwrap_or(0.0),
            state.z.get(i).copied().unwrap_or(0.0),
        ];
        let lum = state.lum.get(i).copied().unwrap_or(1.0).clamp(0.15, 6.0);
        let temp_k = state.temp_k.get(i).copied().unwrap_or(6_000.0);
        let att = dust_attenuation_for_pos(pos, disks, seed);

        match kind {
            ParticleKind::Smbh => {
                push_projected_splat(
                    &mut splats,
                    basis,
                    cam.width,
                    cam.height,
                    SplatPushArgs {
                        pos,
                        sigma_core: 2.2 * psf_scale,
                        sigma_halo: 14.0 * psf_scale,
                        core_amp: 2.8 * exp,
                        halo_amp: 0.24 * exp,
                        rgb: [1.00, 0.94, 0.80],
                    },
                );
            }
            ParticleKind::Bulge => {
                let c = planck_temp_to_rgb(temp_k.min(5_400.0));
                push_projected_splat(
                    &mut splats,
                    basis,
                    cam.width,
                    cam.height,
                    SplatPushArgs {
                        pos,
                        sigma_core: 0.60 * psf_scale,
                        sigma_halo: 1.8 * psf_scale,
                        core_amp: 0.34 * n_gain * lum * exp,
                        halo_amp: 0.03 * n_gain * lum * exp,
                        rgb: [c[0] * att[0], c[1] * att[1], c[2] * att[2]],
                    },
                );
            }
            ParticleKind::DiskStar => {
                let c = planck_temp_to_rgb(temp_k);
                let base_amp = 0.42 * n_gain * lum * exp;
                push_projected_splat(
                    &mut splats,
                    basis,
                    cam.width,
                    cam.height,
                    SplatPushArgs {
                        pos,
                        sigma_core: 0.56 * psf_scale,
                        sigma_halo: 1.45 * psf_scale,
                        core_amp: base_amp,
                        halo_amp: 0.04 * base_amp,
                        rgb: [c[0] * att[0], c[1] * att[1], c[2] * att[2]],
                    },
                );
                if sub_per_disk > 0
                    && let Ok(ref al) = alloc
                    && let Ok(range) = al.allocate(3, u64::try_from(i).unwrap_or(0))
                    && let Ok(mut rng) =
                        SplitMix64::from_range(seed ^ 0x57A2_C105, &range)
                {
                    for _ in 0..sub_per_disk {
                        let ox = (rng.next_f64().unwrap_or(0.5) - 0.5) * 0.48;
                        let oy = (rng.next_f64().unwrap_or(0.5) - 0.5) * 0.48;
                        let oz = (rng.next_f64().unwrap_or(0.5) - 0.5) * 0.06;
                        let sp = [pos[0] + ox, pos[1] + oy, pos[2] + oz];
                        let t_sub = if rng.next_f64().unwrap_or(0.5) < 0.74 {
                            11_000.0 + 16_000.0 * rng.next_f64().unwrap_or(0.5)
                        } else {
                            4_200.0 + 3_500.0 * rng.next_f64().unwrap_or(0.5)
                        };
                        let sc = planck_temp_to_rgb(t_sub);
                        let amp =
                            (0.45 + 1.35 * rng.next_f64().unwrap_or(0.4)) * n_gain * exp;
                        let s_att = dust_attenuation_for_pos(sp, disks, seed);
                        push_projected_splat(
                            &mut splats,
                            basis,
                            cam.width,
                            cam.height,
                            SplatPushArgs {
                                pos: sp,
                                sigma_core: 0.42 * psf_scale,
                                sigma_halo: 0.85 * psf_scale,
                                core_amp: amp,
                                halo_amp: 0.03 * amp,
                                rgb: [
                                    sc[0] * s_att[0],
                                    sc[1] * s_att[1],
                                    sc[2] * s_att[2],
                                ],
                            },
                        );
                    }
                }
            }
            ParticleKind::GasNebula => {
                // Promote only ~8% of gas sites inside the spiral disk to punchy
                // coral-red H-II knots (no lonely red dots floating in empty space).
                if !i.is_multiple_of(13) {
                    continue;
                }
                let in_disk = disks.iter().any(|d| {
                    let dx = pos[0] - d.center[0];
                    let dy = pos[1] - d.center[1];
                    let dz = pos[2] - d.center[2];
                    (dx * dx + dy * dy + dz * dz).sqrt() / d.scale.max(0.2) <= 7.8
                });
                if !in_disk {
                    continue;
                }
                let knot_gain = 1.85 * n_gain.clamp(0.28, 2.2) * exp;
                let coral = [1.00, 0.16, 0.22];
                let core = [1.00, 0.72, 0.70];
                push_projected_splat(
                    &mut splats,
                    basis,
                    cam.width,
                    cam.height,
                    SplatPushArgs {
                        pos,
                        sigma_core: 1.9 * psf_scale,
                        sigma_halo: 6.2 * psf_scale,
                        core_amp: 1.15 * knot_gain * lum,
                        halo_amp: 0.18 * knot_gain * lum,
                        rgb: [
                            coral[0] * (0.45 + 0.55 * att[0]),
                            coral[1] * (0.45 + 0.55 * att[1]),
                            coral[2] * (0.45 + 0.55 * att[2]),
                        ],
                    },
                );
                push_projected_splat(
                    &mut splats,
                    basis,
                    cam.width,
                    cam.height,
                    SplatPushArgs {
                        pos,
                        sigma_core: 0.85 * psf_scale,
                        sigma_halo: 2.0 * psf_scale,
                        core_amp: 0.95 * knot_gain * lum,
                        halo_amp: 0.0,
                        rgb: core,
                    },
                );
            }
            ParticleKind::DarkMatter => {
                push_projected_splat(
                    &mut splats,
                    basis,
                    cam.width,
                    cam.height,
                    SplatPushArgs {
                        pos,
                        sigma_core: 2.0 * psf_scale,
                        sigma_halo: 14.0 * psf_scale,
                        core_amp: 0.0,
                        halo_amp: 0.015 * n_gain * exp,
                        rgb: [0.22, 0.26, 0.80],
                    },
                );
            }
        }
    }
    splats
}

fn splat_onto_tile(img: &mut HdrImage, row_start: usize, s: &ProjectedSplat) {
    let w = img.width;
    let th = img.height;
    let row_end = row_start + th;
    if s.y1 < row_start || s.y0 >= row_end {
        return;
    }
    let wf = f64::from(u32::try_from(w).unwrap_or(1));
    let sx = f64::from(s.sx);
    let sy = f64::from(s.sy);
    let mr = f64::from(s.max_r);
    let x0 = idx_floor_usize((sx - mr).max(0.0), w.saturating_sub(1));
    let x1 = idx_floor_usize((sx + mr).ceil().min(wf - 1.0), w.saturating_sub(1));
    let y0 = s.y0.max(row_start);
    let y1 = s.y1.min(row_end.saturating_sub(1));
    let inv_2sc2 = 0.5 / (f64::from(s.sigma_core) * f64::from(s.sigma_core));
    let inv_2sh2 = 0.5 / (f64::from(s.sigma_halo) * f64::from(s.sigma_halo));
    let r2_max = mr * mr;
    let ca = f64::from(s.core_amp);
    let ha = f64::from(s.halo_amp);
    let cr = f64::from(s.rgb[0]);
    let cg = f64::from(s.rgb[1]);
    let cb = f64::from(s.rgb[2]);

    for py in y0..=y1 {
        let dy = f64::from(u32::try_from(py).unwrap_or(0)) + 0.5 - sy;
        let dy2 = dy * dy;
        let row = (py - row_start) * w;
        for px in x0..=x1 {
            let dx = f64::from(u32::try_from(px).unwrap_or(0)) + 0.5 - sx;
            let r2 = dx * dx + dy2;
            if r2 <= r2_max {
                let mut wt = 0.0_f64;
                if ca > 0.0 {
                    wt += ca * (-r2 * inv_2sc2).exp();
                }
                if ha > 0.0 {
                    wt += ha * (-r2 * inv_2sh2).exp();
                }
                if wt > 1.0e-7
                    && let Some(dst) = img.rgb_f32.get_mut(row + px)
                {
                    dst[0] = f64_to_f32(f64::from(dst[0]) + wt * cr);
                    dst[1] = f64_to_f32(f64::from(dst[1]) + wt * cg);
                    dst[2] = f64_to_f32(f64::from(dst[2]) + wt * cb);
                }
            }
        }
    }
}

fn render_spike_star_onto_tile(
    img: &mut HdrImage,
    row_start: usize,
    star: &SpikeStar,
    exposure: f64,
) {
    let w = img.width;
    let th = img.height;
    let wf = f64::from(u32::try_from(w).unwrap_or(1));
    let hf = f64::from(u32::try_from(row_start + th).unwrap_or(1));
    let reach = star.spike_len * 1.15;
    if star.sy + reach < f64::from(u32::try_from(row_start).unwrap_or(0))
        || star.sy - reach >= hf
    {
        return;
    }
    let y0 =
        idx_floor_usize((star.sy - reach).max(0.0), row_start + th - 1).max(row_start);
    let y1 = idx_floor_usize((star.sy + reach).ceil().min(hf - 1.0), row_start + th - 1);
    let x0 = idx_floor_usize((star.sx - reach).max(0.0), w.saturating_sub(1));
    let x1 = idx_floor_usize((star.sx + reach).ceil().min(wf - 1.0), w.saturating_sub(1));
    let inv_2cs2 = 0.5 / (star.core_sigma * star.core_sigma);
    let spike_w = (star.core_sigma * 0.14).max(0.26);
    let inv_2sw2 = 0.5 / (spike_w * spike_w);
    let inv_decay = 1.0 / (star.spike_len * 0.65);
    // Nancy Grace Roman Space Telescope (WFI) 6-axis (12-spike) V-paired PSF.
    let roman_axes: [[f64; 2]; 6] = [
        [0.933_580_426_497_201_7, 0.358_367_949_545_300_3],
        [0.777_145_961_456_970_9, 0.629_320_391_049_837_5],
        [0.156_434_465_040_230_9, 0.987_688_340_595_137_8],
        [-0.156_434_465_040_230_9, 0.987_688_340_595_137_8],
        [-0.777_145_961_456_970_9, 0.629_320_391_049_837_5],
        [-0.933_580_426_497_201_7, 0.358_367_949_545_300_3],
    ];

    for py in y0..=y1 {
        let dy = f64::from(u32::try_from(py).unwrap_or(0)) + 0.5 - star.sy;
        let dy2 = dy * dy;
        let row = (py - row_start) * w;
        for px in x0..=x1 {
            let dx = f64::from(u32::try_from(px).unwrap_or(0)) + 0.5 - star.sx;
            let r2 = dx * dx + dy2;
            let core = (-r2 * inv_2cs2).exp();
            let halo = 0.03 * (-r2 * inv_2cs2 * 0.12).exp();
            let mut sp_sum = 0.0_f64;
            for ax in roman_axes {
                let along = (dx * ax[0] + dy * ax[1]).abs();
                let perp = (-dx * ax[1] + dy * ax[0]).abs();
                sp_sum += (-(perp * perp) * inv_2sw2).exp() * (-along * inv_decay).exp();
            }
            let total = (core + halo + 0.11 * sp_sum) * star.intensity * exposure;
            if total > 1.0e-6
                && let Some(dst) = img.rgb_f32.get_mut(row + px)
            {
                dst[0] = f64_to_f32(f64::from(dst[0]) + total * star.rgb[0]);
                dst[1] = f64_to_f32(f64::from(dst[1]) + total * star.rgb[1]);
                dst[2] = f64_to_f32(f64::from(dst[2]) + total * star.rgb[2]);
            }
        }
    }
}

// - public api section                                                               - //

/// Renders horizontal strip `[row_start, row_start + tile_height)` using the
/// Hubble/JWST-grade grand-design spiral and merger pipeline (`0`-ULP identical
/// across arbitrary tile splits).
///
/// # Errors
///
/// Returns [`McError`] if `state` is invalid, camera parameters fail checks,
/// or the requested strip lies outside `cam.height`.
pub fn render_galaxy_hubble_tile(
    state: &GalaxyState,
    cam: &GalaxyCamera,
    seed: u64,
    row_start: usize,
    tile_height: usize,
) -> Result<HdrImage, McError> {
    state.validate()?;
    if tile_height == 0 || row_start.saturating_add(tile_height) > cam.height {
        return Err(McError::Geometry("galaxy tile strip out of bounds".into()));
    }
    let basis = build_cam_basis(cam)?;
    let disks = detect_disks(state);
    let splats = build_splats(state, &basis, &disks, cam, seed);
    let spikes = build_spike_stars(cam.width, cam.height, seed);
    let scene = HubbleScene {
        basis,
        exposure: cam.exposure,
        show_background: cam.show_background,
        seed,
        disks,
        splats,
        spikes,
    };

    let mut tile = HdrImage::zeros(cam.width, tile_height);
    let w = cam.width;
    let w_f = f64::from(u32::try_from(w).unwrap_or(1));
    let h_f = f64::from(u32::try_from(cam.height).unwrap_or(1));
    let n_threads = thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(MAX_RENDER_THREADS)
        .min(tile_height);
    let rows_per_chunk = tile_height.div_ceil(n_threads).max(1);

    let scene_ref = &scene;
    thread::scope(|scope| {
        for (c_idx, chunk) in tile.rgb_f32.chunks_mut(rows_per_chunk * w).enumerate() {
            let local_y0 = c_idx * rows_per_chunk;
            scope.spawn(move || {
                let n_rows = chunk.len() / w;
                for ly in 0..n_rows {
                    let py = row_start + local_y0 + ly;
                    let off = ly * w;
                    for px in 0..w {
                        if let Some(dst) = chunk.get_mut(off + px) {
                            *dst = eval_pixel_continuum(scene_ref, px, py, w_f, h_f);
                        }
                    }
                }
            });
        }
    });

    for s in &scene.splats {
        splat_onto_tile(&mut tile, row_start, s);
    }
    for star in &scene.spikes {
        render_spike_star_onto_tile(&mut tile, row_start, star, scene.exposure);
    }

    let _ = (PI, TAU);
    Ok(tile)
}

/// Renders a full Hubble-grade galaxy HDR image.
///
/// # Errors
///
/// Returns [`McError`] if `state` or `cam` fail validation.
pub fn render_galaxy_hubble_hdr(
    state: &GalaxyState,
    cam: &GalaxyCamera,
    seed: u64,
) -> Result<HdrImage, McError> {
    render_galaxy_hubble_tile(state, cam, seed, 0, cam.height)
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ic::{GalaxyIcConfig, GalaxyPreset, generate_galaxy};

    #[test]
    fn hubble_dust_reddening_attenuates_blue_more_than_red() {
        const {
            assert!(DUST_EXTINCTION_RGB[2] > DUST_EXTINCTION_RGB[1]);
            assert!(DUST_EXTINCTION_RGB[1] > DUST_EXTINCTION_RGB[0]);
        }
    }

    #[test]
    fn hubble_tile_split_matches_full_frame_bit_exact() -> Result<(), McError> {
        let state = generate_galaxy(&GalaxyIcConfig {
            preset: GalaxyPreset::IsolatedSpiral,
            n_particles: 256,
            seed: 42,
        })?;
        let cam = GalaxyCamera {
            width: 96,
            height: 64,
            distance: 25.0,
            azimuth: 0.35,
            elevation: 1.18,
            fov_y_rad: 0.72,
            exposure: 1.0,
            show_dark_matter: false,
            show_background: true,
            hii_scale: 1.0,
        };
        let full = render_galaxy_hubble_hdr(&state, &cam, 42)?;
        let top = render_galaxy_hubble_tile(&state, &cam, 42, 0, 32)?;
        let bot = render_galaxy_hubble_tile(&state, &cam, 42, 32, 32)?;
        let mut combined = Vec::with_capacity(full.rgb_f32.len());
        combined.extend_from_slice(&top.rgb_f32);
        combined.extend_from_slice(&bot.rgb_f32);
        assert_eq!(full.rgb_f32.len(), combined.len());
        for (a, b) in full.rgb_f32.iter().zip(&combined) {
            assert_eq!(a[0].to_bits(), b[0].to_bits());
            assert_eq!(a[1].to_bits(), b[1].to_bits());
            assert_eq!(a[2].to_bits(), b[2].to_bits());
            assert!(a[0].is_finite() && a[1].is_finite() && a[2].is_finite());
        }
        Ok(())
    }
}
