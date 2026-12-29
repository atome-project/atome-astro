// SPDX-License-Identifier: MIT

//! # Wave-front relativistic Woodcock Monte Carlo renderer
//!
//! Renders heterogeneous 3D relativistic participating media by driving real
//! [`atome_mc_kernel`] primitives directly:
//!
//! - [`StreamAllocator`] + [`SplitMix64`] keyed by `(frame, pixel, sample)`
//! - [`CsTracker`] + [`Sphere`](atome_mc_kernel::geometry::Sphere) CSG shell
//! - [`DeltaTracker`] + checked analytic
//!   [`Majorant`](atome_mc_kernel::woodcock::Majorant) Woodcock null-collisions
//! - [`Compactor`] active-ray wave-front compaction every step
//! - [`TallyStore`] global diagnostic tallies + [`canonical_reduce_f64`]
//!
//! Both [`render_frame_cpu`] and [`render_frame_cuda_emulated`] match the live
//! CUDA C++20 kernels (`crates/atome-astro-rt/kernels/*.cu`) at `0` ULP.

use crate::medium::SchwarzschildDiskCorona;
use crate::metric::{
    adaptive_substep_raw, background_sky_rgb, bend_null_geodesic_direction,
    sample_henyey_greenstein,
};
use crate::ppm::parallel_chunks_worksteal;
use crate::reduce::{REDUCTION_BLOCK_SIZE, canonical_reduce_f64, scheduled_reduce_f64};
use atome_mc_kernel::compact::{Compact, Compactor};
use atome_mc_kernel::error::McError;
use atome_mc_kernel::estimator::{
    Estimator, EstimatorKind, TallyId, TallyKey, TallyStore,
};
use atome_mc_kernel::geometry::{Direction, Geometry, Point};
use atome_mc_kernel::rng::{Allocate, CounterRng, SplitMix64, StreamAllocator};
use atome_mc_kernel::tracking::{CsTracker, ParticleState, Ray, Tracker};
use atome_mc_kernel::woodcock::{DeltaStep, DeltaTracker, TotalXs};

/// Default vertical field of view (radians) for cinematic Gargantua framing.
const DEFAULT_FOV_Y_RAD: f64 = 0.72;

// - types section                                                                    - //

/// Camera and sampling configuration for one rendered frame.
#[derive(Debug, Clone)]
pub struct RenderConfig {
    /// Output image width in pixels.
    pub width: usize,
    /// Output image height in pixels.
    pub height: usize,
    /// Monte Carlo samples per pixel.
    pub spp: u32,
    /// Maximum geodesic/Woodcock steps per ray.
    pub max_steps: u32,
    /// Master counter-PRNG seed.
    pub seed: u64,
    /// Frame batch index for disjoint RNG stream allocation.
    pub frame_index: u64,
    /// Camera orbital radius (in units of `M`; `r_s = 2M`).
    pub camera_radius: f64,
    /// Camera orbital azimuth angle (radians).
    pub camera_azimuth: f64,
    /// Camera elevation above equatorial plane (radians).
    pub camera_elevation: f64,
    /// Vertical field of view (radians).
    pub fov_y_rad: f64,
}

impl Default for RenderConfig {
    fn default() -> Self {
        Self {
            width: 32,
            height: 24,
            spp: 2,
            max_steps: 1024,
            seed: 0xB1AC_401E,
            frame_index: 0,
            camera_radius: 44.0,
            camera_azimuth: 0.35,
            camera_elevation: 0.095,
            fov_y_rad: DEFAULT_FOV_Y_RAD,
        }
    }
}

/// Deterministic floating-point frame buffer and Monte Carlo diagnostics.
#[derive(Debug, Clone)]
pub struct FrameBuffer {
    /// Image width in pixels.
    pub width: usize,
    /// Image height in pixels.
    pub height: usize,
    /// Row-major linear RGB radiance values.
    pub rgb: Vec<[f64; 3]>,
    /// Total accepted (real) Woodcock scattering/emission events.
    pub real_collisions: u64,
    /// Total rejected (virtual) Woodcock null-collisions.
    pub virtual_collisions: u64,
    /// Total geodesic-step or CSG shell boundary events.
    pub boundary_events: u64,
    /// Total rays captured by the event horizon.
    pub horizon_absorptions: u64,
    /// Canonical two-pass 256-lane sum of all pixel red channels.
    pub red_channel_sum: f64,
    /// Global red-channel flux scored through `atome_mc_kernel::estimator::TallyStore`.
    pub global_red_tally: f64,
}

/// Bitwise ULP parity comparison between two rendered frames.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParityReport {
    /// Maximum IEEE-754 ULP distance across all `width * height * 3` channels.
    pub max_ulp_diff: u64,
    /// Number of scalar channels whose bit patterns differ.
    pub mismatched_channels: usize,
    /// Maximum absolute channel difference.
    pub max_abs_diff: f64,
}

/// Camera orthonormal basis built from orbital spherical coordinates.
#[derive(Debug, Clone)]
pub struct CameraBasis {
    /// Camera eye position in Schwarzschild Cartesian coordinates.
    pub eye: Point,
    /// Unit forward look vector pointing toward the origin.
    pub fwd: Direction,
    /// Unit camera-right vector.
    pub right: Direction,
    /// Unit camera-up vector.
    pub up: Direction,
    /// Half horizontal frustum tangent width.
    pub half_w: f64,
    /// Half vertical frustum tangent height.
    pub half_h: f64,
}

/// Per-ray mutable `SoA` wave-front state.
struct RayState {
    particle: ParticleState,
    rng: SplitMix64,
    throughput: [f64; 3],
    radiance: [f64; 3],
    active: bool,
}

// - renderer section                                                                 - //

/// Validates render configuration dimensions and numeric parameters.
pub(crate) fn validate_config(cfg: &RenderConfig) -> Result<usize, McError> {
    if cfg.width == 0 || cfg.height == 0 || cfg.spp == 0 || cfg.max_steps == 0 {
        return Err(McError::Tracking(
            "width, height, spp, and max_steps must be positive".into(),
        ));
    }
    let pixels = cfg
        .width
        .checked_mul(cfg.height)
        .ok_or_else(|| McError::Tracking("pixel count overflow".into()))?;
    let spp_usize = usize::try_from(cfg.spp)
        .map_err(|_| McError::Tracking("spp conversion overflow".into()))?;
    pixels
        .checked_mul(spp_usize)
        .ok_or_else(|| McError::Tracking("ray count overflow".into()))
}

/// Builds a deterministic pinhole camera basis looking at the origin.
///
/// # Errors
///
/// Returns [`McError::Geometry`] if the camera vectors cannot be normalized.
pub fn build_camera(cfg: &RenderConfig) -> Result<CameraBasis, McError> {
    let cos_el = cfg.camera_elevation.cos();
    let sin_el = cfg.camera_elevation.sin();
    let cos_az = cfg.camera_azimuth.cos();
    let sin_az = cfg.camera_azimuth.sin();
    let eye = Point::new(
        cfg.camera_radius * cos_el * cos_az,
        cfg.camera_radius * sin_el,
        cfg.camera_radius * cos_el * sin_az,
    );
    let fwd = Direction::new(-eye.x, -eye.y, -eye.z)?;
    let right = Direction::new(-fwd.w, 0.0, fwd.u)?;
    let up = Direction::new(
        right.v * fwd.w - right.w * fwd.v,
        right.w * fwd.u - right.u * fwd.w,
        right.u * fwd.v - right.v * fwd.u,
    )?;
    let w_f = f64::from(u32::try_from(cfg.width).unwrap_or(1));
    let h_f = f64::from(u32::try_from(cfg.height).unwrap_or(1));
    let half_h = (cfg.fov_y_rad * 0.5).tan();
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

/// Initializes rays for horizontal strip `[row_start, row_start + tile_height)`
/// using global pixel indices and disjoint `StreamAllocator` counter streams so
/// tiled and untiled renders remain bit-identical (`0` ULP).
fn init_ray_wavefront_tile(
    cfg: &RenderConfig,
    cam: &CameraBasis,
    row_start: usize,
    tile_height: usize,
) -> Result<Vec<RayState>, McError> {
    let total_rays = validate_config(cfg)?;
    if tile_height == 0 || row_start.saturating_add(tile_height) > cfg.height {
        return Err(McError::Tracking(
            "tile strip out of bounds for frame height".into(),
        ));
    }
    let stride = u64::from(cfg.max_steps) * 4 + 16;
    let total_u64 = u64::try_from(total_rays)
        .map_err(|_| McError::Rng("ray count exceeds u64".into()))?;
    let allocator = StreamAllocator::new(stride, total_u64)?;
    let w_f = f64::from(u32::try_from(cfg.width).unwrap_or(1));
    let h_f = f64::from(u32::try_from(cfg.height).unwrap_or(1));
    let spp_usize = usize::try_from(cfg.spp).unwrap_or(1);
    let tile_rays = cfg
        .width
        .checked_mul(tile_height)
        .and_then(|p| p.checked_mul(spp_usize))
        .ok_or_else(|| McError::Tracking("tile ray count overflow".into()))?;

    let mut rays = Vec::with_capacity(tile_rays);
    for py in row_start..(row_start + tile_height) {
        let py_f = f64::from(u32::try_from(py).unwrap_or(0));
        for px in 0..cfg.width {
            let px_f = f64::from(u32::try_from(px).unwrap_or(0));
            for s in 0..spp_usize {
                let hist_idx = (py * cfg.width + px) * spp_usize + s;
                let hist_u64 = u64::try_from(hist_idx).unwrap_or(0);
                let range = allocator.allocate(cfg.frame_index, hist_u64)?;
                let mut rng = SplitMix64::from_range(cfg.seed, &range)?;
                let jx = rng.next_f64()?;
                let jy = rng.next_f64()?;
                let ndc_x = (2.0 * (px_f + jx) / w_f) - 1.0;
                let ndc_y = 1.0 - (2.0 * (py_f + jy) / h_f);
                let dx = cam.fwd.u
                    + cam.right.u * (ndc_x * cam.half_w)
                    + cam.up.u * (ndc_y * cam.half_h);
                let dy = cam.fwd.v
                    + cam.right.v * (ndc_x * cam.half_w)
                    + cam.up.v * (ndc_y * cam.half_h);
                let dz = cam.fwd.w
                    + cam.right.w * (ndc_x * cam.half_w)
                    + cam.up.w * (ndc_y * cam.half_h);
                let dir = Direction::new(dx, dy, dz)?;
                let particle = ParticleState::new(cam.eye.clone(), dir, 1.0, 1.0, 0)?;
                rays.push(RayState {
                    particle,
                    rng,
                    throughput: [1.0, 1.0, 1.0],
                    radiance: [0.0, 0.0, 0.0],
                    active: true,
                });
            }
        }
    }
    Ok(rays)
}

/// Zero-allocation scalar Woodcock delta-tracking step matching
/// `atome_mc_kernel::woodcock::DeltaTracker::step` bit-for-bit without
/// allocating a per-step `Majorant` vector on the heap.
#[inline]
fn delta_track_scalar(
    sigma_majorant: f64,
    xs: &SchwarzschildDiskCorona,
    state: &mut atome_mc_kernel::tracking::ParticleState,
    rng: &mut SplitMix64,
    boundary: f64,
    tracker: &mut DeltaTracker,
) -> Result<DeltaStep, McError> {
    if !boundary.is_finite() || boundary < 0.0 {
        return Err(McError::Tracking(
            "delta boundary must be finite and non-negative".into(),
        ));
    }
    if !sigma_majorant.is_finite() || sigma_majorant <= 0.0 {
        return Err(McError::Tracking(
            "delta tracking requires a positive majorant".into(),
        ));
    }
    let draw = rng.next_f64()?;
    let neg_ln = -(1.0 - draw).ln();
    let distance = neg_ln / sigma_majorant;
    if boundary <= distance {
        tracker.record_boundary();
        return Ok(DeltaStep::Boundary { distance: boundary });
    }
    let candidate = state.position.offset(&state.direction, distance);
    let sigma_total = xs.total(&candidate, state.energy)?;
    if !sigma_total.is_finite() || sigma_total < 0.0 {
        return Err(McError::Tracking(
            "total xs must be finite and non-negative".into(),
        ));
    }
    if sigma_total > sigma_majorant {
        return Err(McError::Tracking(
            "majorant violated: total xs exceeds majorant".into(),
        ));
    }
    state.position = candidate;
    if rng.next_f64()? < sigma_total / sigma_majorant {
        tracker.record_real();
        Ok(DeltaStep::Collision { distance })
    } else {
        tracker.record_virtual();
        Ok(DeltaStep::Virtual { distance })
    }
}

/// Advances one active ray by a single Schwarzschild geodesic + Woodcock
/// delta-tracking step using real `CsTracker` and bit-identical zero-alloc
/// scalar Woodcock stepping.
fn step_single_ray(
    ray: &mut RayState,
    medium: &SchwarzschildDiskCorona,
    geo: &Geometry,
    delta_tracker: &mut DeltaTracker,
    horizon_absorptions: &mut u64,
) -> Result<(), McError> {
    let p = &ray.particle.position;
    let r = (p.x * p.x + p.y * p.y + p.z * p.z).sqrt();
    if r <= medium.r_s * 1.001 {
        ray.active = false;
        *horizon_absorptions += 1;
        return Ok(());
    }
    if r >= medium.r_outer {
        let sky = background_sky_rgb(&ray.particle.direction);
        ray.radiance[0] += ray.throughput[0] * sky[0];
        ray.radiance[1] += ray.throughput[1] * sky[1];
        ray.radiance[2] += ray.throughput[2] * sky[2];
        ray.active = false;
        return Ok(());
    }

    let ds = adaptive_substep_raw(r, medium.r_s);
    let query = Ray {
        origin: ray.particle.position.clone(),
        dir: ray.particle.direction.clone(),
    };
    let seg_limit = match CsTracker.distance_to_boundary(geo, &query) {
        Some(hit) if hit.distance < ds => hit.distance,
        _ => ds,
    };

    let sigma_maj = medium.segment_majorant(&ray.particle.position, seg_limit);
    let step = delta_track_scalar(
        sigma_maj,
        medium,
        &mut ray.particle,
        &mut ray.rng,
        seg_limit,
        delta_tracker,
    )?;

    match step {
        DeltaStep::Boundary { distance } => {
            ray.particle.position = ray
                .particle
                .position
                .offset(&ray.particle.direction, distance);
            ray.particle.direction = bend_null_geodesic_direction(
                &ray.particle.position,
                &ray.particle.direction,
                medium.r_s,
                distance,
            )?;
            let np = &ray.particle.position;
            let nr = (np.x * np.x + np.y * np.y + np.z * np.z).sqrt();
            if nr <= medium.r_s * 1.001 {
                ray.active = false;
                *horizon_absorptions += 1;
            } else if nr >= medium.r_outer * 0.999_999 {
                let sky = background_sky_rgb(&ray.particle.direction);
                ray.radiance[0] += ray.throughput[0] * sky[0];
                ray.radiance[1] += ray.throughput[1] * sky[1];
                ray.radiance[2] += ray.throughput[2] * sky[2];
                ray.active = false;
            }
        }
        DeltaStep::Virtual { distance } => {
            ray.particle.direction = bend_null_geodesic_direction(
                &ray.particle.position,
                &ray.particle.direction,
                medium.r_s,
                distance,
            )?;
        }
        DeltaStep::Collision { distance } => {
            ray.particle.direction = bend_null_geodesic_direction(
                &ray.particle.position,
                &ray.particle.direction,
                medium.r_s,
                distance,
            )?;
            let emit = medium
                .local_emission_rgb(&ray.particle.position, &ray.particle.direction);
            let em_weight = 1.0 - medium.albedo;
            ray.radiance[0] += ray.throughput[0] * em_weight * emit[0];
            ray.radiance[1] += ray.throughput[1] * em_weight * emit[1];
            ray.radiance[2] += ray.throughput[2] * em_weight * emit[2];

            ray.throughput[0] *= medium.albedo;
            ray.throughput[1] *= medium.albedo;
            ray.throughput[2] *= medium.albedo;

            let xi1 = ray.rng.next_f64()?;
            let xi2 = ray.rng.next_f64()?;
            ray.particle.direction = sample_henyey_greenstein(
                &ray.particle.direction,
                medium.hg_asymmetry,
                xi1,
                xi2,
            )?;
            let max_th = ray.throughput[0]
                .max(ray.throughput[1])
                .max(ray.throughput[2]);
            if max_th < 1.0e-3 {
                ray.active = false;
            }
        }
    }
    Ok(())
}

/// Finalizes per-pixel radiance arrays and global [`TallyStore`] diagnostics
/// using either ascending or reversed CTA reduction schedule.
fn finalize_frame(
    width: usize,
    height: usize,
    spp: u32,
    rays: &[RayState],
    delta_tracker: &DeltaTracker,
    horizon_absorptions: u64,
    reverse_cta_schedule: bool,
) -> Result<FrameBuffer, McError> {
    let n_pixels = width * height;
    let spp_usize = usize::try_from(spp).unwrap_or(1);
    let inv_spp = 1.0 / f64::from(spp);

    let mut rgb = Vec::with_capacity(n_pixels);
    let mut red_channel = Vec::with_capacity(n_pixels);
    let mut store = TallyStore::with_capacity(3);
    let red_id = TallyId {
        cell: 0,
        reaction: 0,
        energy_bin: 0,
    };

    let mut ch_r = Vec::with_capacity(spp_usize);
    let mut ch_g = Vec::with_capacity(spp_usize);
    let mut ch_b = Vec::with_capacity(spp_usize);

    for p in 0..n_pixels {
        ch_r.clear();
        ch_g.clear();
        ch_b.clear();
        let base = p * spp_usize;
        for s in 0..spp_usize {
            let rad = rays.get(base + s).map_or([0.0; 3], |ray| ray.radiance);
            ch_r.push(rad[0]);
            ch_g.push(rad[1]);
            ch_b.push(rad[2]);
        }
        let r = canonical_reduce_f64(&ch_r)? * inv_spp;
        let g = canonical_reduce_f64(&ch_g)? * inv_spp;
        let b = canonical_reduce_f64(&ch_b)? * inv_spp;
        rgb.push([r, g, b]);
        red_channel.push(r);
        store.track_length(&red_id, r, 1.0, 1.0);
    }

    let red_channel_sum = if reverse_cta_schedule {
        let n_blocks = red_channel.len().div_ceil(REDUCTION_BLOCK_SIZE);
        let sched: Vec<usize> = (0..n_blocks).rev().collect();
        scheduled_reduce_f64(&red_channel, &sched)?
    } else {
        canonical_reduce_f64(&red_channel)?
    };

    let red_key = TallyKey::new(red_id, EstimatorKind::TrackLength);
    let global_red_tally = store.score(&red_key).map_or(0.0, |s| s.value);

    Ok(FrameBuffer {
        width,
        height,
        rgb,
        real_collisions: u64::from(delta_tracker.real_collisions()),
        virtual_collisions: u64::from(delta_tracker.virtual_collisions()),
        boundary_events: u64::from(delta_tracker.boundary_events()),
        horizon_absorptions,
        red_channel_sum,
        global_red_tally,
    })
}

/// Renders one frame on CPU using `atome-mc-kernel` wave-front compaction and
/// canonical two-pass tally reduction.
///
/// # Errors
///
/// Returns [`McError`] on invalid camera/render configuration, RNG exhaustion,
/// or any Woodcock/compaction invariant failure.
pub fn render_frame_cpu(
    cfg: &RenderConfig,
    medium: &SchwarzschildDiskCorona,
) -> Result<FrameBuffer, McError> {
    if cfg
        .width
        .saturating_mul(cfg.height)
        .saturating_mul(usize::try_from(cfg.spp).unwrap_or(1))
        >= 256
    {
        render_schwarzschild_parallel_tile(cfg, medium, 0, cfg.height)
    } else {
        render_wavefront_tile(cfg, medium, 0, cfg.height, false)
    }
}

/// Renders horizontal strip `[row_start, row_start + tile_height)` on CPU with
/// exact global RNG stream indexing (`0`-ULP identical to [`render_frame_cpu`]).
///
/// # Errors
///
/// Returns [`McError`] on invalid bounds, RNG exhaustion, or transport failure.
pub fn render_tile_cpu(
    cfg: &RenderConfig,
    medium: &SchwarzschildDiskCorona,
    row_start: usize,
    tile_height: usize,
) -> Result<FrameBuffer, McError> {
    if cfg
        .width
        .saturating_mul(tile_height)
        .saturating_mul(usize::try_from(cfg.spp).unwrap_or(1))
        >= 256
    {
        render_schwarzschild_parallel_tile(cfg, medium, row_start, tile_height)
    } else {
        render_wavefront_tile(cfg, medium, row_start, tile_height, false)
    }
}

/// Parallel work-stealing ray-at-a-time Schwarzschild driver (`0`-ULP exact
/// match with [`render_wavefront_tile`] under canonical reduction).
fn render_schwarzschild_parallel_tile(
    cfg: &RenderConfig,
    medium: &SchwarzschildDiskCorona,
    row_start: usize,
    tile_height: usize,
) -> Result<FrameBuffer, McError> {
    let cam = build_camera(cfg)?;
    let geo = medium.shell_geometry()?;
    let mut rays = init_ray_wavefront_tile(cfg, &cam, row_start, tile_height)?;
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(16);
    let max_steps = cfg.max_steps;
    let totals =
        std::sync::Mutex::new((0_u64, 0_u64, 0_u64, 0_u64, Option::<McError>::None));

    parallel_chunks_worksteal(&mut rays, 64, threads, |_ci, slice| {
        let mut tr = DeltaTracker::new();
        let mut horiz = 0_u64;
        let mut local_err = None;
        for ray in slice.iter_mut() {
            for _step in 0..max_steps {
                if !ray.active {
                    break;
                }
                if let Err(e) = step_single_ray(ray, medium, &geo, &mut tr, &mut horiz) {
                    local_err = Some(e);
                    break;
                }
            }
            if local_err.is_some() {
                break;
            }
        }
        let mut g = match totals.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        g.0 += u64::from(tr.real_collisions());
        g.1 += u64::from(tr.virtual_collisions());
        g.2 += u64::from(tr.boundary_events());
        g.3 += horiz;
        if g.4.is_none() {
            g.4 = local_err;
        }
    });

    let (real_c, virt_c, bound_c, horizon_absorptions, first_err) =
        match totals.into_inner() {
            Ok(v) => v,
            Err(poisoned) => poisoned.into_inner(),
        };
    if let Some(err) = first_err {
        return Err(err);
    }

    let mut frame = finalize_frame(
        cfg.width,
        tile_height,
        cfg.spp,
        &rays,
        &DeltaTracker::new(),
        horizon_absorptions,
        false,
    )?;
    frame.real_collisions = real_c;
    frame.virtual_collisions = virt_c;
    frame.boundary_events = bound_c;
    Ok(frame)
}

/// Renders one frame through the GPU wave-front emulation path (reversed CTA
/// arrival order for the final 256-lane reduction), mirroring `kernels/*.cu`.
///
/// # Errors
///
/// Returns [`McError`] on invalid configuration or transport failure.
pub fn render_frame_cuda_emulated(
    cfg: &RenderConfig,
    medium: &SchwarzschildDiskCorona,
) -> Result<FrameBuffer, McError> {
    render_wavefront_tile(cfg, medium, 0, cfg.height, true)
}

/// Shared wave-front driver exercising `Compactor` every step.
fn render_wavefront_tile(
    cfg: &RenderConfig,
    medium: &SchwarzschildDiskCorona,
    row_start: usize,
    tile_height: usize,
    reverse_cta_schedule: bool,
) -> Result<FrameBuffer, McError> {
    let cam = build_camera(cfg)?;
    let geo = medium.shell_geometry()?;
    let mut rays = init_ray_wavefront_tile(cfg, &cam, row_start, tile_height)?;
    let mut active_indices: Vec<usize> = (0..rays.len()).collect();
    let mut keep_flags = Vec::with_capacity(rays.len());
    let compactor = Compactor;
    let mut delta_tracker = DeltaTracker::new();
    let mut horizon_absorptions = 0_u64;

    for _step in 0..cfg.max_steps {
        if active_indices.is_empty() {
            break;
        }
        keep_flags.clear();
        for &idx in &active_indices {
            if let Some(ray) = rays.get_mut(idx) {
                step_single_ray(
                    ray,
                    medium,
                    &geo,
                    &mut delta_tracker,
                    &mut horizon_absorptions,
                )?;
                keep_flags.push(ray.active);
            }
        }
        let plan = compactor.plan(&keep_flags)?;
        active_indices = compactor.apply(&plan, &active_indices)?;
    }

    finalize_frame(
        cfg.width,
        tile_height,
        cfg.spp,
        &rays,
        &delta_tracker,
        horizon_absorptions,
        reverse_cta_schedule,
    )
}

// - parity section                                                                   - //

/// Computes exact IEEE-754 ULP distance between two finite `f64` values.
#[inline]
#[must_use]
fn f64_ulp_distance(a: f64, b: f64) -> u64 {
    if a.to_bits() == b.to_bits() {
        return 0;
    }
    let map = |x: f64| -> u64 {
        let bits = x.to_bits();
        if (bits >> 63) != 0 {
            !bits
        } else {
            bits ^ (1_u64 << 63)
        }
    };
    map(a).abs_diff(map(b))
}

/// Compares two frames channel-by-channel for `0`-ULP bitwise identity.
///
/// # Errors
///
/// Returns [`McError::Estimator`] when frame dimensions disagree.
pub fn compare_frames_ulp(
    cpu: &FrameBuffer,
    gpu: &FrameBuffer,
) -> Result<ParityReport, McError> {
    if cpu.width != gpu.width
        || cpu.height != gpu.height
        || cpu.rgb.len() != gpu.rgb.len()
    {
        return Err(McError::Estimator(
            "cannot compare frames with different dimensions".into(),
        ));
    }
    let mut max_ulp_diff = 0_u64;
    let mut mismatched_channels = 0_usize;
    let mut max_abs_diff = 0.0_f64;

    for (a, b) in cpu.rgb.iter().zip(&gpu.rgb) {
        for c in 0..3_usize {
            let va = a.get(c).copied().unwrap_or(0.0);
            let vb = b.get(c).copied().unwrap_or(0.0);
            let ulp = f64_ulp_distance(va, vb);
            if ulp > 0 {
                mismatched_channels += 1;
                if ulp > max_ulp_diff {
                    max_ulp_diff = ulp;
                }
                let diff = (va - vb).abs();
                if diff > max_abs_diff {
                    max_abs_diff = diff;
                }
            }
        }
    }
    Ok(ParityReport {
        max_ulp_diff,
        mismatched_channels,
        max_abs_diff,
    })
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ppm::{encode_ppm_p6, sha256_hex};

    #[test]
    fn cpu_and_cuda_emulated_achieve_zero_ulp_parity() -> Result<(), McError> {
        let medium = SchwarzschildDiskCorona::default();
        let cfg = RenderConfig {
            width: 16,
            height: 12,
            spp: 2,
            max_steps: 384,
            ..RenderConfig::default()
        };
        let cpu = render_frame_cpu(&cfg, &medium)?;
        let gpu = render_frame_cuda_emulated(&cfg, &medium)?;
        let report = compare_frames_ulp(&cpu, &gpu)?;
        assert_eq!(report.max_ulp_diff, 0);
        assert_eq!(report.mismatched_channels, 0);
        assert_eq!(cpu.red_channel_sum.to_bits(), gpu.red_channel_sum.to_bits());
        assert_eq!(
            sha256_hex(&encode_ppm_p6(&cpu)),
            sha256_hex(&encode_ppm_p6(&gpu))
        );
        assert!(cpu.horizon_absorptions > 0);
        assert!(cpu.real_collisions > 0);
        assert!(cpu.virtual_collisions > 0);
        Ok(())
    }

    #[test]
    fn delta_track_scalar_matches_majorant_bit_exact() -> Result<(), McError> {
        use atome_mc_kernel::woodcock::DeltaTracking;
        let medium = SchwarzschildDiskCorona::default();
        let dir = Direction::new(-1.0, 0.15, -0.08)?;
        let pos = Point::new(12.0, 0.2, 0.1);
        let mut p_fast = ParticleState::new(pos.clone(), dir.clone(), 1.0, 1.0, 0)?;
        let mut p_ref = ParticleState::new(pos, dir, 1.0, 1.0, 0)?;
        let alloc = StreamAllocator::new(1024, 1)?;
        let range = alloc.allocate(0, 0)?;
        let mut rng_fast = SplitMix64::from_range(0x1234_5678, &range)?;
        let mut rng_ref = SplitMix64::from_range(0x1234_5678, &range)?;
        let mut t_fast = DeltaTracker::new();
        let mut t_ref = DeltaTracker::new();
        for _ in 0..32 {
            let maj = medium.segment_majorant(&p_ref.position, 0.5);
            let table = SchwarzschildDiskCorona::majorant_table(maj)?;
            let s_fast = delta_track_scalar(
                maj,
                &medium,
                &mut p_fast,
                &mut rng_fast,
                0.5,
                &mut t_fast,
            )?;
            let s_ref =
                t_ref.step(&table, &medium, &mut p_ref, &mut rng_ref, Some(0.5))?;
            assert_eq!(s_fast, s_ref);
            assert_eq!(p_fast.position.x.to_bits(), p_ref.position.x.to_bits());
            assert_eq!(p_fast.position.y.to_bits(), p_ref.position.y.to_bits());
            assert_eq!(p_fast.position.z.to_bits(), p_ref.position.z.to_bits());
        }
        assert_eq!(t_fast.real_collisions(), t_ref.real_collisions());
        assert_eq!(t_fast.virtual_collisions(), t_ref.virtual_collisions());
        assert_eq!(t_fast.boundary_events(), t_ref.boundary_events());
        Ok(())
    }

    #[test]
    fn tiled_cpu_matches_untiled_cpu_zero_ulp() -> Result<(), McError> {
        let medium = SchwarzschildDiskCorona::default();
        let cfg = RenderConfig {
            width: 16,
            height: 12,
            spp: 2,
            max_steps: 256,
            ..RenderConfig::default()
        };
        let full = render_frame_cpu(&cfg, &medium)?;
        let mut stitched_rgb = Vec::with_capacity(cfg.width * cfg.height);
        let mut row = 0_usize;
        while row < cfg.height {
            let th = 5_usize.min(cfg.height - row);
            let tile = render_tile_cpu(&cfg, &medium, row, th)?;
            assert_eq!(tile.height, th);
            stitched_rgb.extend_from_slice(&tile.rgb);
            row += th;
        }
        let stitched = FrameBuffer {
            rgb: stitched_rgb,
            ..full.clone()
        };
        let report = compare_frames_ulp(&full, &stitched)?;
        assert_eq!(report.max_ulp_diff, 0);
        assert_eq!(report.mismatched_channels, 0);
        Ok(())
    }

    #[test]
    fn deterministic_replay_identical_across_runs() -> Result<(), McError> {
        let medium = SchwarzschildDiskCorona::default();
        let cfg = RenderConfig {
            width: 12,
            height: 8,
            spp: 2,
            max_steps: 160,
            ..RenderConfig::default()
        };
        let first = render_frame_cpu(&cfg, &medium)?;
        let second = render_frame_cpu(&cfg, &medium)?;
        assert_eq!(
            sha256_hex(&encode_ppm_p6(&first)),
            sha256_hex(&encode_ppm_p6(&second))
        );
        assert_eq!(
            first.red_channel_sum.to_bits(),
            second.red_channel_sum.to_bits()
        );
        Ok(())
    }

    #[test]
    fn upper_photon_sphere_ray_terminates_before_max_steps() -> Result<(), McError> {
        let medium = SchwarzschildDiskCorona::default();
        let cfg = RenderConfig {
            width: 18_000,
            height: 12_588,
            spp: 1,
            max_steps: 1024,
            camera_radius: 54.0,
            camera_azimuth: 0.35,
            camera_elevation: 0.105,
            fov_y_rad: 0.82,
            ..RenderConfig::default()
        };
        let cam = build_camera(&cfg)?;
        let ndc_y = 0.225_f64;
        let mut pos = cam.eye;
        let mut dir = Direction::new(
            cam.fwd.u + cam.up.u * (ndc_y * cam.half_h),
            cam.fwd.v + cam.up.v * (ndc_y * cam.half_h),
            cam.fwd.w + cam.up.w * (ndc_y * cam.half_h),
        )?;
        let mut terminated_at = None;
        for step in 0..cfg.max_steps {
            let r = (pos.x * pos.x + pos.y * pos.y + pos.z * pos.z).sqrt();
            if r <= medium.r_s * 1.001 || r >= medium.r_outer {
                terminated_at = Some(step);
                break;
            }
            let ds = adaptive_substep_raw(r, medium.r_s);
            pos = pos.offset(&dir, ds);
            dir = bend_null_geodesic_direction(&pos, &dir, medium.r_s, ds)?;
        }
        assert!(
            terminated_at.is_some(),
            "grazing photon-sphere ray stalled at max_steps={}",
            cfg.max_steps
        );
        Ok(())
    }

    #[test]
    fn schwarzschild_parallel_matches_wavefront_zero_ulp() -> Result<(), McError> {
        let medium = SchwarzschildDiskCorona::default();
        let cfg = RenderConfig {
            width: 16,
            height: 16,
            spp: 2,
            max_steps: 128,
            ..RenderConfig::default()
        };
        let par = render_frame_cpu(&cfg, &medium)?;
        let ser = render_wavefront_tile(&cfg, &medium, 0, cfg.height, false)?;
        let report = compare_frames_ulp(&ser, &par)?;
        assert_eq!(report.max_ulp_diff, 0);
        assert_eq!(report.mismatched_channels, 0);
        assert_eq!(par.red_channel_sum.to_bits(), ser.red_channel_sum.to_bits());
        assert_eq!(par.real_collisions, ser.real_collisions);
        assert_eq!(par.virtual_collisions, ser.virtual_collisions);
        assert_eq!(par.boundary_events, ser.boundary_events);
        assert_eq!(par.horizon_absorptions, ser.horizon_absorptions);
        Ok(())
    }
}
