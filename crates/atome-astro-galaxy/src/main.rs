// SPDX-License-Identifier: MIT

//! # atome-galaxy CLI — deterministic N-body galaxy simulator and renderer
//!
//! Supports reproducible physics verification and HDR rendering modes:
//!
//! - `--mode parity`: exact IEEE-754 CPU (and optional `--gpu`) N-body parity
//!   matching `opgraph/cpp/galaxy_emulation_test.cpp` at `0` ULP.
//! - `--mode spiral`: isolated multi-component spiral disk galaxy.
//! - `--mode merger`: prograde two-galaxy major merger with tidal tails.
//! - `--mode hero`: Hubble/JWST-grade 4K grand-design spiral still.
//! - `--mode imax`: true `1.43:1` 18K IMAX (`18000x12588`) tiled spiral still.
//! - `--mode merger-imax`: true `1.43:1` 18K IMAX (`18000x12588`) merger still.
//! - `--mode plummer`: virialized equilibrium Plummer sphere.
//! - `--mode snapshot`: static spiral snapshot render without evolution.

#![forbid(unsafe_code)]
#![deny(clippy::indexing_slicing)]

use atome_astro_galaxy::agn::{AgnParams, StrongLensParams};
use atome_astro_galaxy::diagnostics::compute_morphology_diagnostics;
use atome_astro_galaxy::gravity::compute_conservation;
use atome_astro_galaxy::hubble::{render_galaxy_hubble_hdr, render_galaxy_hubble_tile};
use atome_astro_galaxy::ic::{
    GalaxyIcConfig, GalaxyPreset, MorphologyOpts, generate_galaxy, generate_galaxy_opts,
    generate_parity_cluster,
};
use atome_astro_galaxy::integrator::{
    advance_steps_with_gas, init_gas_state, initialize_accel, simulate_steps,
};
use atome_astro_galaxy::reduce::canonical_reduce_f64;
use atome_astro_galaxy::render::GalaxyCamera;
use atome_astro_galaxy::types::{
    ConservationReport, GalaxyState, GasState, SimParams, SolverKind, SphParams,
};
use atome_astro_galaxy::volrt::{VolRtGridPreset, VolRtStyle};
use atome_astro_rt::cli::{
    AstroCliError, init_logging, parse_global_log_args, report_and_exit,
};
use atome_astro_rt::ppm::{
    HdrImage, ManifestEntry, TelescopeParams, ToneMapMode, apply_telescope_hdr_enhance,
    write_hdr_downsampled_preview_ppm_graded, write_hdr_downsampled_preview_ppm_mode,
    write_hdr_ppm_p6_streaming_graded, write_hdr_ppm_p6_streaming_mode,
    write_results_manifest,
};
use std::env;
use std::f64::consts::TAU;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

// - cli parsing section                                                              - //

/// Default optical bright-pass bloom strength when `--bloom` is enabled.
const DEFAULT_BLOOM_STRENGTH: f64 = 0.14;

/// Default true 1.43:1 IMAX 18K width (pixels).
const IMAX_DEFAULT_WIDTH: usize = 18_000;

/// Default true 1.43:1 IMAX 18K height (pixels).
const IMAX_DEFAULT_HEIGHT: usize = 12_588;

/// Default strip height for memory-bounded tiled IMAX stills.
const AUTO_TILE_HEIGHT: usize = 512;

/// Magic prefix for resumable `.hdrf32` galaxy tile checkpoints.
const TILE_MAGIC: &[u8; 8] = b"ATOMGF33";

/// Header byte size: magic(8) + w,h,y0,th,n(5*4) + seed(8) = 36 bytes.
const TILE_HEADER_BYTES: usize = 36;

/// Default particle count for `--mode parity`.
const PARITY_DEFAULT_PARTICLES: usize = 64;

/// Default integration steps for `--mode parity`.
const PARITY_DEFAULT_STEPS: u32 = 8;

/// Default master PRNG seed for `--mode parity`.
const PARITY_DEFAULT_SEED: u64 = 0x6A1A_4701;

/// Default particle count for galaxy visual modes.
const VISUAL_DEFAULT_PARTICLES: usize = 4_096;

/// Supported simulation/rendering modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Parity,
    LbvhSphParity,
    LbvhBuildParity,
    VolrtParity,
    Spiral,
    Merger,
    GrandDesign,
    Antennae,
    Sombrero,
    Cartwheel,
    BarredSpiral,
    Elliptical,
    Lenticular,
    Irregular,
    Starburst,
    PolarRing,
    CentaurusA,
    Seyfert1,
    Seyfert2,
    Quasar,
    LensedCluster,
    Hero,
    Imax,
    MergerImax,
    Plummer,
    Snapshot,
    Bench,
    Regrade,
    HydroValidate,
    VerifyOracles,
}

impl Mode {
    fn label(self) -> &'static str {
        match self {
            Self::Parity => "parity",
            Self::LbvhSphParity => "lbvh_sph_parity",
            Self::LbvhBuildParity => "lbvh_build_parity",
            Self::VolrtParity => "volrt_parity",
            Self::Spiral => "spiral",
            Self::Merger => "merger",
            Self::GrandDesign => "grand_design",
            Self::Antennae => "antennae",
            Self::Sombrero => "sombrero",
            Self::Cartwheel => "cartwheel",
            Self::BarredSpiral => "barred_spiral",
            Self::Elliptical => "elliptical",
            Self::Lenticular => "lenticular",
            Self::Irregular => "irregular",
            Self::Starburst => "starburst",
            Self::PolarRing => "polar_ring",
            Self::CentaurusA => "centaurus_a",
            Self::Seyfert1 => "seyfert1",
            Self::Seyfert2 => "seyfert2",
            Self::Quasar => "quasar",
            Self::LensedCluster => "lensed_cluster",
            Self::Hero => "galaxy_hero",
            Self::Imax => "galaxy_imax",
            Self::MergerImax => "merger_imax",
            Self::Plummer => "plummer",
            Self::Snapshot => "snapshot",
            Self::Bench => "bench",
            Self::Regrade => "regrade",
            Self::HydroValidate => "hydro-validate",
            Self::VerifyOracles => "verify-oracles",
        }
    }

    fn preset(self) -> GalaxyPreset {
        match self {
            Self::Merger | Self::MergerImax => GalaxyPreset::MajorMerger,
            Self::GrandDesign => GalaxyPreset::GrandDesignSpiral,
            Self::Antennae => GalaxyPreset::AntennaeMerger,
            Self::Sombrero => GalaxyPreset::SombreroEdgeOn,
            Self::Cartwheel => GalaxyPreset::CartwheelRing,
            Self::BarredSpiral => GalaxyPreset::BarredSpiral,
            Self::Elliptical => GalaxyPreset::Elliptical,
            Self::Lenticular => GalaxyPreset::Lenticular,
            Self::Irregular => GalaxyPreset::IrregularDwarf,
            Self::Starburst => GalaxyPreset::StarburstIrregular,
            Self::PolarRing => GalaxyPreset::PolarRing,
            Self::CentaurusA => GalaxyPreset::CentaurusA,
            Self::Seyfert1 => GalaxyPreset::Seyfert1,
            Self::Seyfert2 => GalaxyPreset::Seyfert2,
            Self::Quasar => GalaxyPreset::Quasar,
            Self::LensedCluster => GalaxyPreset::LensedCluster,
            Self::Plummer => GalaxyPreset::PlummerSphere,
            Self::Parity
            | Self::LbvhSphParity
            | Self::LbvhBuildParity
            | Self::VolrtParity
            | Self::Spiral
            | Self::Hero
            | Self::Imax
            | Self::Snapshot
            | Self::Bench
            | Self::Regrade
            | Self::HydroValidate
            | Self::VerifyOracles => GalaxyPreset::IsolatedSpiral,
        }
    }

    fn default_steps(self) -> u32 {
        match self {
            Self::Parity
            | Self::LbvhSphParity
            | Self::LbvhBuildParity
            | Self::VolrtParity
            | Self::Bench
            | Self::Regrade
            | Self::HydroValidate
            | Self::VerifyOracles => PARITY_DEFAULT_STEPS,
            Self::Snapshot => 0,
            Self::Spiral
            | Self::GrandDesign
            | Self::Sombrero
            | Self::BarredSpiral
            | Self::Elliptical
            | Self::Lenticular
            | Self::Irregular
            | Self::Starburst
            | Self::PolarRing
            | Self::CentaurusA
            | Self::Seyfert1
            | Self::Seyfert2
            | Self::Quasar
            | Self::LensedCluster
            | Self::Hero
            | Self::Imax
            | Self::Plummer => 120,
            Self::Merger | Self::MergerImax | Self::Cartwheel => 240,
            Self::Antennae => 480,
        }
    }
}

/// Visual rendering layer and post-processing toggles.
#[derive(Debug, Clone, Copy, Default)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent visual rendering and VolRT CLI toggles"
)]
struct LayerFlags {
    show_dm: bool,
    no_bg: bool,
    bloom: bool,
    volrt: bool,
    imax: bool,
    dual_tonemap: bool,
    save_hdr: bool,
    regrade_all: bool,
}

/// Backend execution and checkpointing toggles.
#[derive(Debug, Clone, Copy, Default)]
struct ExecFlags {
    gpu: bool,
    resume: bool,
}

/// Parsed command-line options for `atome-galaxy`.
#[derive(Debug, Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "tracks independent explicit CLI override flags for IMAX/hero presets"
)]
struct CliOptions {
    mode: Mode,
    particles: Option<usize>,
    steps: Option<u32>,
    dt: f64,
    dt_set: bool,
    softening: f64,
    theta: f64,
    solver: Option<SolverKind>,
    frames: u32,
    width: usize,
    height: usize,
    width_set: bool,
    height_set: bool,
    tile_height: Option<usize>,
    cam_dist: f64,
    cam_el: f64,
    cam_az: f64,
    cam_dist_set: bool,
    cam_el_set: bool,
    fov: f64,
    fov_set: bool,
    exposure: f64,
    hii_scale: f64,
    sharpen: f64,
    sharpen_set: bool,
    bloom_explicit: bool,
    tonemap: ToneMapMode,
    volrt_preset: Option<VolRtGridPreset>,
    ellipticity: f64,
    dust_lane: bool,
    agn_type: Option<String>,
    radio_loud: bool,
    layers: LayerFlags,
    exec: ExecFlags,
    seed: Option<u64>,
    in_hdr: Option<PathBuf>,
    out_dir: Option<PathBuf>,
}

impl Default for CliOptions {
    fn default() -> Self {
        let params = SimParams::default();
        let cam = GalaxyCamera::default();
        Self {
            mode: Mode::Parity,
            particles: None,
            steps: None,
            dt: params.dt,
            dt_set: false,
            softening: params.softening,
            theta: params.theta,
            solver: None,
            frames: 1,
            width: cam.width,
            height: cam.height,
            width_set: false,
            height_set: false,
            tile_height: None,
            cam_dist: cam.distance,
            cam_el: cam.elevation,
            cam_az: cam.azimuth,
            cam_dist_set: false,
            cam_el_set: false,
            fov: cam.fov_y_rad,
            fov_set: false,
            exposure: cam.exposure,
            hii_scale: cam.hii_scale,
            sharpen: 0.0,
            sharpen_set: false,
            bloom_explicit: false,
            tonemap: ToneMapMode::LuptonAsinh,
            volrt_preset: None,
            ellipticity: 0.35,
            dust_lane: true,
            agn_type: None,
            radio_loud: true,
            layers: LayerFlags {
                show_dm: cam.show_dark_matter,
                no_bg: false,
                bloom: false,
                volrt: false,
                imax: false,
                dual_tonemap: false,
                save_hdr: false,
                regrade_all: false,
            },
            exec: ExecFlags::default(),
            seed: None,
            in_hdr: None,
            out_dir: None,
        }
    }
}

fn rt_err(e: impl std::fmt::Display) -> AstroCliError {
    AstroCliError::Runtime(e.to_string())
}

/// Parses a decimal or `0x`-prefixed hexadecimal `u64` seed.
fn parse_u64_seed(raw: &str) -> Result<u64, AstroCliError> {
    if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16)
            .map_err(|e| AstroCliError::Usage(format!("invalid hex seed '{raw}': {e}")))
    } else {
        raw.parse::<u64>()
            .map_err(|e| AstroCliError::Usage(format!("invalid seed '{raw}': {e}")))
    }
}

/// Returns the argument value following a flag at iterator position.
fn next_arg(
    args: &[String],
    idx: &mut usize,
    flag: &str,
) -> Result<String, AstroCliError> {
    *idx += 1;
    args.get(*idx)
        .cloned()
        .ok_or_else(|| AstroCliError::Usage(format!("missing value for {flag}")))
}

/// Parses a `usize` flag value.
fn parse_usize(val: &str, flag: &str) -> Result<usize, AstroCliError> {
    val.parse::<usize>()
        .map_err(|e| AstroCliError::Usage(format!("invalid {flag} value '{val}': {e}")))
}

/// Parses a `u32` flag value.
fn parse_u32(val: &str, flag: &str) -> Result<u32, AstroCliError> {
    val.parse::<u32>()
        .map_err(|e| AstroCliError::Usage(format!("invalid {flag} value '{val}': {e}")))
}

/// Parses a finite `f64` flag value.
fn parse_f64(val: &str, flag: &str) -> Result<f64, AstroCliError> {
    let parsed = val.parse::<f64>().map_err(|e| {
        AstroCliError::Usage(format!("invalid {flag} value '{val}': {e}"))
    })?;
    if !parsed.is_finite() {
        return Err(AstroCliError::Usage(format!(
            "{flag} must be finite, got '{val}'"
        )));
    }
    Ok(parsed)
}

/// Parses `--mode` text into [`Mode`].
fn parse_mode(val: &str) -> Result<Mode, AstroCliError> {
    match val {
        "parity" => Ok(Mode::Parity),
        "lbvh-sph-parity" => Ok(Mode::LbvhSphParity),
        "lbvh-build-parity" => Ok(Mode::LbvhBuildParity),
        "volrt-parity" => Ok(Mode::VolrtParity),
        "spiral" => Ok(Mode::Spiral),
        "merger" => Ok(Mode::Merger),
        "grand-design" => Ok(Mode::GrandDesign),
        "antennae" => Ok(Mode::Antennae),
        "sombrero" => Ok(Mode::Sombrero),
        "cartwheel" => Ok(Mode::Cartwheel),
        "barred-spiral" => Ok(Mode::BarredSpiral),
        "elliptical" => Ok(Mode::Elliptical),
        "lenticular" => Ok(Mode::Lenticular),
        "irregular" => Ok(Mode::Irregular),
        "starburst" => Ok(Mode::Starburst),
        "polar-ring" => Ok(Mode::PolarRing),
        "centaurus-a" => Ok(Mode::CentaurusA),
        "seyfert1" => Ok(Mode::Seyfert1),
        "seyfert2" => Ok(Mode::Seyfert2),
        "quasar" => Ok(Mode::Quasar),
        "lensed-cluster" => Ok(Mode::LensedCluster),
        "hero" => Ok(Mode::Hero),
        "imax" => Ok(Mode::Imax),
        "merger-imax" => Ok(Mode::MergerImax),
        "plummer" => Ok(Mode::Plummer),
        "snapshot" => Ok(Mode::Snapshot),
        "bench" => Ok(Mode::Bench),
        "regrade" => Ok(Mode::Regrade),
        "hydro-validate" => Ok(Mode::HydroValidate),
        "verify-oracles" => Ok(Mode::VerifyOracles),
        _ => Err(AstroCliError::Usage(format!(
            "unknown --mode '{val}' (expected \
             parity|lbvh-sph-parity|volrt-parity|spiral|merger|grand-design|\
             antennae|sombrero|cartwheel|barred-spiral|elliptical|lenticular|\
             irregular|starburst|polar-ring|centaurus-a|seyfert1|seyfert2|\
             quasar|lensed-cluster|hero|imax|merger-imax|plummer|snapshot|\
             bench|regrade|hydro-validate|verify-oracles)"
        ))),
    }
}

/// Parses `--solver` text into [`SolverKind`].
fn parse_solver(val: &str) -> Result<SolverKind, AstroCliError> {
    match val {
        "direct" => Ok(SolverKind::Direct),
        "tree" => Ok(SolverKind::Tree),
        "lbvh" => Ok(SolverKind::Lbvh),
        "sph" => Ok(SolverKind::Sph),
        _ => Err(AstroCliError::Usage(format!(
            "unknown --solver '{val}' (expected direct|tree|lbvh|sph)"
        ))),
    }
}

/// Parses CLI arguments into validated [`CliOptions`].
#[allow(clippy::too_many_lines, reason = "flat CLI flag dispatch table")]
fn parse_args(args: &[String]) -> Result<Option<CliOptions>, AstroCliError> {
    let mut opts = CliOptions::default();
    let mut i = 0_usize;
    while i < args.len() {
        let flag = args.get(i).map_or("", String::as_str);
        match flag {
            "--mode" => opts.mode = parse_mode(&next_arg(args, &mut i, flag)?)?,
            "--particles" => {
                opts.particles = Some(parse_usize(&next_arg(args, &mut i, flag)?, flag)?);
            }
            "--steps" => {
                opts.steps = Some(parse_u32(&next_arg(args, &mut i, flag)?, flag)?);
            }
            "--dt" => {
                opts.dt = parse_f64(&next_arg(args, &mut i, flag)?, flag)?;
                opts.dt_set = true;
            }
            "--softening" => {
                opts.softening = parse_f64(&next_arg(args, &mut i, flag)?, flag)?;
            }
            "--theta" => opts.theta = parse_f64(&next_arg(args, &mut i, flag)?, flag)?,
            "--solver" => {
                opts.solver = Some(parse_solver(&next_arg(args, &mut i, flag)?)?);
            }
            "--frames" => opts.frames = parse_u32(&next_arg(args, &mut i, flag)?, flag)?,
            "--width" => {
                opts.width = parse_usize(&next_arg(args, &mut i, flag)?, flag)?;
                opts.width_set = true;
            }
            "--height" => {
                opts.height = parse_usize(&next_arg(args, &mut i, flag)?, flag)?;
                opts.height_set = true;
            }
            "--tile-height" => {
                let th = parse_usize(&next_arg(args, &mut i, flag)?, flag)?;
                if th == 0 {
                    return Err(AstroCliError::Usage(
                        "--tile-height must be positive".into(),
                    ));
                }
                opts.tile_height = Some(th);
            }
            "--cam-dist" => {
                opts.cam_dist = parse_f64(&next_arg(args, &mut i, flag)?, flag)?;
                opts.cam_dist_set = true;
            }
            "--cam-el" => {
                opts.cam_el = parse_f64(&next_arg(args, &mut i, flag)?, flag)?;
                opts.cam_el_set = true;
            }
            "--cam-az" => opts.cam_az = parse_f64(&next_arg(args, &mut i, flag)?, flag)?,
            "--fov" => {
                opts.fov = parse_f64(&next_arg(args, &mut i, flag)?, flag)?;
                opts.fov_set = true;
            }
            "--exposure" => {
                opts.exposure = parse_f64(&next_arg(args, &mut i, flag)?, flag)?;
            }
            "--tonemap" => {
                let raw = next_arg(args, &mut i, flag)?;
                match raw.as_str() {
                    "asinh" => opts.tonemap = ToneMapMode::LuptonAsinh,
                    "aces" => opts.tonemap = ToneMapMode::AcesFilmic,
                    "jwst" => opts.tonemap = ToneMapMode::JwstInfrared,
                    "bw" => opts.tonemap = ToneMapMode::MonochromeBw,
                    "orange" => opts.tonemap = ToneMapMode::GargantuaOrange,
                    "all" => opts.layers.regrade_all = true,
                    _ => {
                        return Err(AstroCliError::Usage(format!(
                            "unknown --tonemap '{raw}' \
                             (expected asinh|aces|jwst|bw|orange|all)"
                        )));
                    }
                }
            }
            "--show-dm" => opts.layers.show_dm = true,
            "--no-bg" => opts.layers.no_bg = true,
            "--bloom" => {
                opts.layers.bloom = true;
                opts.bloom_explicit = true;
            }
            "--telescope" => {
                if !opts.sharpen_set {
                    opts.sharpen = 1.0;
                }
                if !opts.bloom_explicit {
                    opts.layers.bloom = false;
                }
            }
            "--sharpen" => {
                opts.sharpen = parse_f64(&next_arg(args, &mut i, flag)?, flag)?;
                opts.sharpen_set = true;
            }
            "--volrt" => opts.layers.volrt = true,
            "--imax" => opts.layers.imax = true,
            "--dual-tonemap" => opts.layers.dual_tonemap = true,
            "--save-hdr" => opts.layers.save_hdr = true,
            "--in-hdr" => {
                opts.in_hdr = Some(PathBuf::from(next_arg(args, &mut i, flag)?));
            }
            "--volrt-preset" => {
                let raw = next_arg(args, &mut i, flag)?;
                opts.volrt_preset = Some(match raw.as_str() {
                    "tiny" => VolRtGridPreset::Tiny,
                    "medium" => VolRtGridPreset::Medium,
                    "standard" => VolRtGridPreset::Standard,
                    "high" => VolRtGridPreset::High,
                    _ => {
                        return Err(AstroCliError::Usage(format!(
                            "unknown --volrt-preset '{raw}' \
                             (expected tiny|medium|standard|high)"
                        )));
                    }
                });
            }
            "--ellipticity" => {
                opts.ellipticity = parse_f64(&next_arg(args, &mut i, flag)?, flag)?;
            }
            "--dust-lane" => opts.dust_lane = true,
            "--no-dust-lane" => opts.dust_lane = false,
            "--agn-type" => {
                opts.agn_type = Some(next_arg(args, &mut i, flag)?);
            }
            "--radio-loud" => opts.radio_loud = true,
            "--radio-quiet" => opts.radio_loud = false,
            "--gpu" => opts.exec.gpu = true,
            "--resume" => opts.exec.resume = true,
            "--seed" => opts.seed = Some(parse_u64_seed(&next_arg(args, &mut i, flag)?)?),
            "--out-dir" => {
                opts.out_dir = Some(PathBuf::from(next_arg(args, &mut i, flag)?));
            }
            "--help" | "-h" => return Ok(None),
            other => {
                return Err(AstroCliError::Usage(format!(
                    "unknown argument '{other}'\n\n{}",
                    usage_text()
                )));
            }
        }
        i += 1;
    }
    apply_mode_defaults(&mut opts);
    validate_options(&opts)?;
    Ok(Some(opts))
}

/// Applies Hubble/IMAX framing defaults unless explicitly overridden on CLI.
#[allow(
    clippy::too_many_lines,
    clippy::cognitive_complexity,
    reason = "flat per-mode framing and dt default table"
)]
fn apply_mode_defaults(opts: &mut CliOptions) {
    match opts.mode {
        Mode::Hero => {
            if !opts.width_set {
                opts.width = 3_840;
            }
            if !opts.height_set {
                opts.height = 2_160;
            }
            if !opts.cam_dist_set {
                opts.cam_dist = 29.0;
            }
            if !opts.cam_el_set {
                opts.cam_el = 1.18;
            }
            if !opts.fov_set {
                opts.fov = 0.72;
            }
            opts.layers.bloom = true;
        }
        Mode::Imax | Mode::MergerImax => {
            let is_merger = opts.mode == Mode::MergerImax;
            if !opts.width_set {
                opts.width = IMAX_DEFAULT_WIDTH;
            }
            if !opts.height_set {
                opts.height = IMAX_DEFAULT_HEIGHT;
            }
            if !opts.cam_dist_set {
                opts.cam_dist = if is_merger { 32.0 } else { 29.0 };
            }
            if !opts.cam_el_set {
                opts.cam_el = if is_merger { 0.92 } else { 1.18 };
            }
            if !opts.fov_set {
                opts.fov = 0.72;
            }
            if opts.particles.is_none() {
                opts.particles = Some(65_536);
            }
            opts.layers.bloom = true;
        }
        Mode::Spiral | Mode::GrandDesign => {
            if !opts.cam_dist_set {
                opts.cam_dist = 27.5;
            }
            if !opts.cam_el_set {
                opts.cam_el = 1.32;
            }
            if !opts.fov_set {
                opts.fov = 0.66;
            }
            if !opts.dt_set {
                let eff = f64::from(opts.steps.unwrap_or(120).max(1));
                if eff > 180.0 {
                    opts.dt = (2.7 / eff).clamp(0.004, 0.015);
                }
            }
            opts.hii_scale = 1.0;
        }
        Mode::Sombrero => {
            if !opts.cam_dist_set {
                opts.cam_dist = 32.0;
            }
            if !opts.cam_el_set {
                opts.cam_el = 0.115;
            }
            if !opts.fov_set {
                opts.fov = 0.58;
            }
            if !opts.dt_set {
                let eff = f64::from(opts.steps.unwrap_or(120).max(1));
                opts.dt = (1.8 / eff).clamp(0.002, 0.015);
            }
            opts.hii_scale = 0.0;
        }
        Mode::Antennae => {
            if !opts.cam_dist_set {
                opts.cam_dist = 48.0;
            }
            if !opts.cam_el_set {
                opts.cam_el = 1.25;
            }
            if !opts.fov_set {
                opts.fov = 0.72;
            }
            if !opts.dt_set {
                let eff = f64::from(opts.steps.unwrap_or(480).max(1));
                opts.dt = (28.0 / eff).clamp(0.005, 0.080);
            }
            opts.hii_scale = 1.55;
        }
        Mode::Cartwheel => {
            if !opts.cam_dist_set {
                opts.cam_dist = 24.5;
            }
            if !opts.cam_el_set {
                opts.cam_el = 1.15;
            }
            if !opts.fov_set {
                opts.fov = 0.66;
            }
            if !opts.dt_set {
                let eff = f64::from(opts.steps.unwrap_or(240).max(1));
                opts.dt = (4.5 / eff).clamp(0.005, 0.025);
            }
            opts.hii_scale = 1.15;
        }
        Mode::BarredSpiral => {
            if !opts.cam_dist_set {
                opts.cam_dist = 32.0;
            }
            if !opts.cam_el_set {
                opts.cam_el = 1.28;
            }
            if !opts.fov_set {
                opts.fov = 0.68;
            }
            opts.hii_scale = 1.1;
        }
        Mode::Elliptical => {
            if !opts.cam_dist_set {
                opts.cam_dist = 26.0;
            }
            if !opts.cam_el_set {
                opts.cam_el = 0.45;
            }
            if !opts.fov_set {
                opts.fov = 0.64;
            }
            opts.hii_scale = 0.0;
        }
        Mode::Lenticular => {
            if !opts.cam_dist_set {
                opts.cam_dist = 28.0;
            }
            if !opts.cam_el_set {
                opts.cam_el = 0.22;
            }
            if !opts.fov_set {
                opts.fov = 0.60;
            }
            opts.hii_scale = 0.0;
        }
        Mode::Irregular => {
            if !opts.cam_dist_set {
                opts.cam_dist = 22.0;
            }
            if !opts.cam_el_set {
                opts.cam_el = 1.15;
            }
            if !opts.fov_set {
                opts.fov = 0.68;
            }
            opts.hii_scale = 1.65;
        }
        Mode::Starburst => {
            if !opts.cam_dist_set {
                opts.cam_dist = 26.0;
            }
            if !opts.cam_el_set {
                opts.cam_el = 0.14;
            }
            if !opts.fov_set {
                opts.fov = 0.68;
            }
            opts.hii_scale = 1.85;
        }
        Mode::PolarRing => {
            if !opts.cam_dist_set {
                opts.cam_dist = 27.0;
            }
            if !opts.cam_el_set {
                opts.cam_el = 0.35;
            }
            if !opts.fov_set {
                opts.fov = 0.66;
            }
            opts.hii_scale = 1.15;
        }
        Mode::CentaurusA => {
            if !opts.cam_dist_set {
                opts.cam_dist = 29.0;
            }
            if !opts.cam_el_set {
                opts.cam_el = 0.18;
            }
            if !opts.fov_set {
                opts.fov = 0.68;
            }
            opts.hii_scale = 0.25;
        }
        Mode::Seyfert1 => {
            if !opts.cam_dist_set {
                opts.cam_dist = 31.0;
            }
            if !opts.cam_el_set {
                opts.cam_el = 1.22;
            }
            if !opts.fov_set {
                opts.fov = 0.68;
            }
            opts.hii_scale = 1.15;
        }
        Mode::Seyfert2 => {
            if !opts.cam_dist_set {
                opts.cam_dist = 28.0;
            }
            if !opts.cam_el_set {
                opts.cam_el = 0.18;
            }
            if !opts.fov_set {
                opts.fov = 0.68;
            }
            opts.hii_scale = 1.0;
        }
        Mode::Quasar => {
            if !opts.cam_dist_set {
                opts.cam_dist = 33.0;
            }
            if !opts.cam_el_set {
                opts.cam_el = 0.45;
            }
            if !opts.fov_set {
                opts.fov = 0.72;
            }
            opts.hii_scale = 0.3;
        }
        Mode::LensedCluster => {
            if !opts.cam_dist_set {
                opts.cam_dist = 36.0;
            }
            if !opts.cam_el_set {
                opts.cam_el = 1.35;
            }
            if !opts.fov_set {
                opts.fov = 0.72;
            }
            opts.hii_scale = 0.0;
        }
        Mode::Parity
        | Mode::LbvhSphParity
        | Mode::LbvhBuildParity
        | Mode::VolrtParity
        | Mode::Merger
        | Mode::Plummer
        | Mode::Snapshot
        | Mode::Bench
        | Mode::Regrade
        | Mode::HydroValidate
        | Mode::VerifyOracles => {}
    }
    if opts.layers.imax {
        apply_imax_overrides(opts);
    }
}

/// Applies 18K IMAX resolution, particle count, and bloom defaults when `--imax` is set.
fn apply_imax_overrides(opts: &mut CliOptions) {
    if !opts.width_set {
        opts.width = IMAX_DEFAULT_WIDTH;
    }
    if !opts.height_set {
        opts.height = IMAX_DEFAULT_HEIGHT;
    }
    if opts.particles.is_none() {
        opts.particles = Some(65_536);
    }
    opts.layers.bloom = true;
}

/// Resolves the active `VolRT` preset from CLI flag or safe CPU/GPU defaults.
fn resolve_volrt_preset(opts: &CliOptions) -> VolRtGridPreset {
    if let Some(p) = opts.volrt_preset {
        return p;
    }
    if opts.exec.gpu {
        VolRtGridPreset::Standard
    } else if opts.width <= 320 {
        VolRtGridPreset::Tiny
    } else {
        VolRtGridPreset::Medium
    }
}

/// Validates numeric bounds on parsed [`CliOptions`].
fn validate_options(opts: &CliOptions) -> Result<(), AstroCliError> {
    if opts.width == 0 || opts.height == 0 {
        return Err(AstroCliError::Usage(
            "--width and --height must be positive".into(),
        ));
    }
    if opts.frames == 0 {
        return Err(AstroCliError::Usage("--frames must be positive".into()));
    }
    if let Some(n) = opts.particles
        && n == 0
    {
        return Err(AstroCliError::Usage("--particles must be positive".into()));
    }
    if opts.dt <= 0.0 {
        return Err(AstroCliError::Usage("--dt must be positive".into()));
    }
    if opts.softening <= 0.0 {
        return Err(AstroCliError::Usage("--softening must be positive".into()));
    }
    if opts.theta < 0.0 {
        return Err(AstroCliError::Usage("--theta must be non-negative".into()));
    }
    if opts.cam_dist <= 0.1 {
        return Err(AstroCliError::Usage("--cam-dist must be > 0.1".into()));
    }
    if opts.fov <= 0.05 || opts.fov >= 2.8 {
        return Err(AstroCliError::Usage("--fov must lie in (0.05, 2.8)".into()));
    }
    if opts.exposure < 0.0 {
        return Err(AstroCliError::Usage(
            "--exposure must be non-negative".into(),
        ));
    }
    if opts.sharpen < 0.0 || opts.sharpen > 3.0 {
        return Err(AstroCliError::Usage(
            "--sharpen must lie in [0.0, 3.0]".into(),
        ));
    }
    if opts.ellipticity < 0.0 || opts.ellipticity > 0.7 {
        return Err(AstroCliError::Usage(
            "--ellipticity must lie in [0.0, 0.7]".into(),
        ));
    }
    if let Some(ref raw) = opts.agn_type
        && !matches!(
            raw.as_str(),
            "none" | "seyfert1" | "seyfert2" | "quasar" | "starburst" | "centaurus-a"
        )
    {
        return Err(AstroCliError::Usage(format!(
            "unknown --agn-type '{raw}' \
             (expected none|seyfert1|seyfert2|quasar|starburst|centaurus-a)"
        )));
    }
    if opts.layers.regrade_all
        && matches!(
            opts.mode,
            Mode::Parity
                | Mode::LbvhSphParity
                | Mode::LbvhBuildParity
                | Mode::VolrtParity
                | Mode::Bench
                | Mode::HydroValidate
                | Mode::VerifyOracles
        )
    {
        return Err(AstroCliError::Usage(
            "--tonemap all requires a visual, IMAX, or regrade mode".into(),
        ));
    }
    if opts.mode == Mode::Regrade && opts.in_hdr.is_none() {
        return Err(AstroCliError::Usage(
            "--mode regrade requires --in-hdr <FILE|TILES_DIR>".into(),
        ));
    }
    Ok(())
}

/// Returns concise CLI usage documentation.
fn usage_text() -> &'static str {
    "Usage: atome-galaxy [--mode parity|spiral|merger|grand-design|antennae|\
     sombrero|cartwheel|barred-spiral|elliptical|lenticular|irregular|starburst|\
     polar-ring|centaurus-a|seyfert1|seyfert2|quasar|lensed-cluster|hero|imax|\
     merger-imax|plummer|snapshot|bench|regrade|hydro-validate|verify-oracles]\n\
     \x20 [--particles N] [--steps N] [--dt F] [--softening F] [--theta F]\n\
     \x20 [--solver direct|tree|lbvh|sph] [--frames N] [--width N] [--height N]\n\
     \x20 [--tile-height N] [--tonemap asinh|aces|jwst|bw|orange|all] [--dual-tonemap]\n\
     \x20 [--save-hdr] [--in-hdr PATH] [--imax]\n\
     \x20 [--volrt] [--volrt-preset tiny|medium|standard|high]\n\
     \x20 [--ellipticity F] [--dust-lane|--no-dust-lane]\n\
     \x20 [--agn-type none|seyfert1|seyfert2|quasar|starburst|centaurus-a]\n\
     \x20 [--radio-loud|--radio-quiet]\n\
     \x20 [--cam-dist F] [--cam-el F] [--cam-az F] [--fov F] [--exposure F]\n\
     \x20 [--show-dm] [--no-bg] [--bloom] [--telescope] [--sharpen F]\n\
     \x20 [--gpu] [--resume] [--seed HEX|DEC] [--out-dir DIR]"
}

// - execution section                                                                - //

/// Computes a canonical red-channel sum across an HDR image.
fn hdr_red_sum(img: &atome_astro_rt::ppm::HdrImage) -> Result<f64, AstroCliError> {
    let mut reds = Vec::with_capacity(img.rgb_f32.len());
    for px in &img.rgb_f32 {
        reds.push(f64::from(px[0]));
    }
    canonical_reduce_f64(&reds)
        .map_err(|e| AstroCliError::Usage(format!("canonical red reduce failed: {e}")))
}

/// Prints a line to stdout.
#[expect(
    clippy::print_stdout,
    reason = "CLI binary reports parity digests and telemetry on stdout"
)]
fn out_line(msg: &str) {
    println!("{msg}");
}

/// Persistent GPU visual-mode session keeping particle state on device.
#[cfg(feature = "cuda")]
struct GpuVisualSession {
    rt: atome_mc_cuda::driver::CudaRuntime,
    cache: atome_mc_cuda::driver::PtxDiskCache,
    direct: Option<atome_astro_galaxy::gpu::GpuGalaxySolver>,
    tree_sph: Option<atome_astro_galaxy::gpu::GpuTreeSphRunner>,
    volrt_renderer: Option<atome_astro_galaxy::gpu::GpuVolrtRenderer>,
}

#[cfg(feature = "cuda")]
impl GpuVisualSession {
    fn new(
        state: &GalaxyState,
        params: &SimParams,
        solver: SolverKind,
    ) -> Result<Self, AstroCliError> {
        use atome_astro_galaxy::gpu::{GpuGalaxySolver, GpuTreeSphRunner};
        use atome_mc_cuda::driver::{CudaRuntime, PtxDiskCache};

        let rt = CudaRuntime::try_init(0)
            .map_err(|e| rt_err(format!("CUDA init failed: {e}")))?;
        let cache = PtxDiskCache::from_env_or_temp("atome_astro_galaxy_cli");
        let (direct, tree_sph) = match solver {
            SolverKind::Lbvh | SolverKind::Sph => (
                None,
                Some(
                    GpuTreeSphRunner::new(&rt, &cache)
                        .map_err(|e| rt_err(format!("tree/sph init: {e}")))?,
                ),
            ),
            SolverKind::Direct | SolverKind::Tree => {
                let mut d = GpuGalaxySolver::new(&rt, &cache)
                    .map_err(|e| rt_err(format!("solver init: {e}")))?;
                d.upload_state(&rt, state)
                    .map_err(|e| rt_err(format!("GPU upload: {e}")))?;
                d.initialize_accel(&rt, params)
                    .map_err(|e| rt_err(format!("GPU init accel: {e}")))?;
                (Some(d), None)
            }
        };
        Ok(Self {
            rt,
            cache,
            direct,
            tree_sph,
            volrt_renderer: None,
        })
    }

    fn advance_and_download(
        session: &mut Self,
        state: &mut GalaxyState,
        gas: &mut GasState,
        params: &SimParams,
        sph_params: &SphParams,
        solver: SolverKind,
        steps: u32,
    ) -> Result<ConservationReport, AstroCliError> {
        if let Some(runner) = session.tree_sph.as_mut() {
            match solver {
                SolverKind::Sph => {
                    let _t = runner
                        .step_sph_n(&session.rt, state, gas, params, sph_params, steps)
                        .map_err(|e| rt_err(format!("GPU step_sph_n: {e}")))?;
                }
                _ => {
                    let _t = runner
                        .step_lbvh_n(&session.rt, state, params, steps)
                        .map_err(|e| rt_err(format!("GPU step_lbvh_n: {e}")))?;
                }
            }
        } else if let Some(direct) = session.direct.as_mut() {
            let _energy = direct
                .step_kdk_n(&session.rt, params, steps)
                .map_err(|e| rt_err(format!("GPU step_kdk_n: {e}")))?;
            direct
                .download_state(&session.rt, state)
                .map_err(|e| rt_err(format!("GPU download: {e}")))?;
            state.time += f64::from(steps) * params.dt;
        }
        compute_conservation(state)
            .map_err(|e| rt_err(format!("conservation failed: {e}")))
    }

    fn ensure_volrt_renderer(&mut self) -> Result<(), AstroCliError> {
        if self.volrt_renderer.is_none() {
            let r = atome_astro_galaxy::gpu::GpuVolrtRenderer::new(&self.rt, &self.cache)
                .map_err(|e| rt_err(format!("VolRT init: {e}")))?;
            self.volrt_renderer = Some(r);
        }
        Ok(())
    }
}

/// Stub GPU visual-mode session when compiled without `--features cuda`.
#[cfg(not(feature = "cuda"))]
struct GpuVisualSession;

#[cfg(not(feature = "cuda"))]
impl GpuVisualSession {
    fn new(
        _state: &GalaxyState,
        _params: &SimParams,
        _solver: SolverKind,
    ) -> Result<Self, AstroCliError> {
        Err(AstroCliError::GpuUnavailable(
            "--gpu requires compiling with `--features cuda`".into(),
        ))
    }

    fn advance_and_download(
        _session: &mut Self,
        _state: &mut GalaxyState,
        _gas: &mut GasState,
        _params: &SimParams,
        _sph_params: &SphParams,
        _solver: SolverKind,
        _steps: u32,
    ) -> Result<ConservationReport, AstroCliError> {
        Err(AstroCliError::GpuUnavailable(
            "--gpu requires compiling with `--features cuda`".into(),
        ))
    }
}

/// Runs optional CUDA parity verification against CPU reference results.
#[cfg(feature = "cuda")]
fn run_gpu_parity_check(
    n: usize,
    steps: u32,
    seed: u64,
    params: &SimParams,
    cpu_energy: f64,
    cpu_pos_sum: f64,
    cpu_ms: f64,
) -> Result<(), AstroCliError> {
    use atome_astro_galaxy::gpu::GpuGalaxySolver;
    use atome_mc_cuda::driver::{CudaRuntime, PtxDiskCache};

    let rt =
        CudaRuntime::try_init(0).map_err(|e| rt_err(format!("CUDA init failed: {e}")))?;
    let cache = PtxDiskCache::from_env_or_temp("atome_astro_galaxy_cli");
    let mut solver = GpuGalaxySolver::new(&rt, &cache)
        .map_err(|e| rt_err(format!("solver init: {e}")))?;
    let mut gpu_state = generate_parity_cluster(n, seed)
        .map_err(|e| rt_err(format!("parity IC: {e}")))?;

    let t0 = Instant::now();
    solver
        .upload_state(&rt, &gpu_state)
        .map_err(|e| rt_err(format!("GPU upload: {e}")))?;
    solver
        .initialize_accel(&rt, params)
        .map_err(|e| rt_err(format!("GPU init accel: {e}")))?;
    let gpu_energy = if steps > 0 {
        solver
            .step_kdk_n(&rt, params, steps)
            .map_err(|e| rt_err(format!("GPU step_kdk_n: {e}")))?
    } else {
        let rep = compute_conservation(&gpu_state)
            .map_err(|e| rt_err(format!("conservation: {e}")))?;
        rep.total_energy
    };
    solver
        .download_state(&rt, &mut gpu_state)
        .map_err(|e| rt_err(format!("GPU download: {e}")))?;
    let gpu_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    let gpu_pos_sum = canonical_reduce_f64(&gpu_state.x)
        .map_err(|e| rt_err(format!("GPU pos reduce: {e}")))?;
    let max_abs_diff = (gpu_energy - cpu_energy)
        .abs()
        .max((gpu_pos_sum - cpu_pos_sum).abs());
    let speedup = if gpu_ms > 0.0 { cpu_ms / gpu_ms } else { 0.0 };

    out_line(&format!(
        "GALAXY_GPU_ENERGY_BITS=0x{:016x}",
        gpu_energy.to_bits()
    ));
    out_line(&format!(
        "GALAXY_GPU_POS_BITS=0x{:016x}",
        gpu_pos_sum.to_bits()
    ));
    out_line(&format!(
        "GALAXY_GPU_MAX_ABS_DIFF={max_abs_diff:.3e} cpu_ms={cpu_ms:.2} \
         gpu_ms={gpu_ms:.2} speedup={speedup:.2}x"
    ));
    if max_abs_diff > 1.0e-12 {
        return Err(AstroCliError::GateFailed(format!(
            "GPU parity mismatch: max_abs_diff={max_abs_diff:.3e} > 1.0e-12"
        )));
    }
    Ok(())
}

/// Rejects `--gpu` when compiled without the `cuda` Cargo feature.
#[cfg(not(feature = "cuda"))]
fn run_gpu_parity_check(
    _n: usize,
    _steps: u32,
    _seed: u64,
    _params: &SimParams,
    _cpu_energy: f64,
    _cpu_pos_sum: f64,
    _cpu_ms: f64,
) -> Result<(), AstroCliError> {
    Err(AstroCliError::GpuUnavailable(
        "--gpu requires compiling with `--features cuda`".into(),
    ))
}

/// Executes `--mode parity` and emits bit-exact energy and position digests.
fn run_parity_mode(opts: &CliOptions) -> Result<(), AstroCliError> {
    let n = opts.particles.unwrap_or(PARITY_DEFAULT_PARTICLES);
    let steps = opts.steps.unwrap_or(PARITY_DEFAULT_STEPS);
    let seed = opts.seed.unwrap_or(PARITY_DEFAULT_SEED);
    let params = SimParams {
        g_const: 1.0,
        softening: opts.softening,
        dt: opts.dt,
        theta: opts.theta,
    };

    let t0 = Instant::now();
    let mut state = generate_parity_cluster(n, seed)
        .map_err(|e| rt_err(format!("parity IC failed: {e}")))?;
    let report = simulate_steps(&mut state, &params, SolverKind::Direct, steps)
        .map_err(|e| rt_err(format!("simulate_steps failed: {e}")))?;
    let pos_sum = canonical_reduce_f64(&state.x)
        .map_err(|e| rt_err(format!("pos reduce failed: {e}")))?;
    let cpu_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    out_line(&format!(
        "GALAXY_CPU_ENERGY_BITS=0x{:016x}",
        report.total_energy.to_bits()
    ));
    out_line(&format!("GALAXY_CPU_POS_BITS=0x{:016x}", pos_sum.to_bits()));
    out_line(&format!(
        "mode=parity n={n} steps={steps} virial={:.4} elapsed_ms={cpu_ms:.2}",
        report.virial_ratio
    ));

    if opts.exec.gpu {
        run_gpu_parity_check(
            n,
            steps,
            seed,
            &params,
            report.total_energy,
            pos_sum,
            cpu_ms,
        )?;
    }
    Ok(())
}

/// Computes SHA-256 hex digest of an existing file (used by `--resume`).
fn file_sha256_hex(path: &Path) -> Result<String, AstroCliError> {
    let bytes = fs::read(path)
        .map_err(|e| rt_err(format!("failed to read '{}': {e}", path.display())))?;
    Ok(atome_astro_rt::ppm::sha256_hex(&bytes))
}

/// Shared visual-mode runtime configuration passed to frame helpers.
struct VisualContext<'a> {
    opts: &'a CliOptions,
    params: SimParams,
    solver: SolverKind,
    seed: u64,
    out_dir: PathBuf,
    bloom_strength: f64,
    init_energy: f64,
}

/// Returns physically tuned cold-ISM SPH parameters for showcase modes,
/// leaving `SphParams::default()` untouched for parity and benchmark suites.
fn sph_params_for_mode(mode: Mode) -> SphParams {
    match mode {
        Mode::Sombrero | Mode::Lenticular | Mode::CentaurusA => SphParams {
            h_min: 0.12,
            t_min: 1.0e-4,
            t_warm: 6.0e-4,
            t_cool: 0.25,
            ..SphParams::default()
        },
        Mode::Antennae
        | Mode::GrandDesign
        | Mode::Cartwheel
        | Mode::BarredSpiral
        | Mode::Irregular
        | Mode::Starburst
        | Mode::PolarRing
        | Mode::Seyfert1
        | Mode::Seyfert2 => SphParams {
            h_min: 0.10,
            t_min: 1.0e-3,
            t_warm: 4.0e-3,
            ..SphParams::default()
        },
        Mode::Parity
        | Mode::LbvhSphParity
        | Mode::LbvhBuildParity
        | Mode::VolrtParity
        | Mode::Spiral
        | Mode::Merger
        | Mode::Elliptical
        | Mode::Quasar
        | Mode::LensedCluster
        | Mode::Hero
        | Mode::Imax
        | Mode::MergerImax
        | Mode::Plummer
        | Mode::Snapshot
        | Mode::Bench
        | Mode::Regrade
        | Mode::HydroValidate
        | Mode::VerifyOracles => SphParams::default(),
    }
}

/// Selects physical [`VolRtStyle`] and optional AGN/strong-lensing overlays.
fn style_and_overlays(
    opts: &CliOptions,
) -> (VolRtStyle, Option<AgnParams>, Option<StrongLensParams>) {
    let style = match opts.mode {
        Mode::Sombrero => VolRtStyle::sombrero(),
        Mode::Elliptical
        | Mode::Lenticular
        | Mode::CentaurusA
        | Mode::Quasar
        | Mode::LensedCluster => VolRtStyle::smooth_spheroid(),
        Mode::Starburst | Mode::Irregular | Mode::Antennae => VolRtStyle::starburst(),
        _ => VolRtStyle::default(),
    };
    let agn = if let Some(ref raw) = opts.agn_type {
        match raw.as_str() {
            "seyfert1" => Some(AgnParams::seyfert1()),
            "seyfert2" => Some(AgnParams::seyfert2()),
            "quasar" => Some(AgnParams::quasar(opts.radio_loud)),
            "starburst" => Some(AgnParams::starburst_superwind()),
            "centaurus-a" => Some(AgnParams::centaurus_a()),
            _ => None,
        }
    } else {
        match opts.mode {
            Mode::Starburst => Some(AgnParams::starburst_superwind()),
            Mode::CentaurusA => Some(AgnParams::centaurus_a()),
            Mode::Seyfert1 => Some(AgnParams::seyfert1()),
            Mode::Seyfert2 => Some(AgnParams::seyfert2()),
            Mode::Quasar => Some(AgnParams::quasar(opts.radio_loud)),
            _ => None,
        }
    };
    let lens = if opts.mode == Mode::LensedCluster {
        Some(StrongLensParams::cluster())
    } else {
        None
    };
    (style, agn, lens)
}

/// Initializes gas internal energy matching the target galaxy mode's ISM phase.
fn init_gas_for_mode(state: &GalaxyState, mode: Mode) -> GasState {
    let mut gas = init_gas_state(state);
    match mode {
        Mode::Sombrero | Mode::Lenticular | Mode::CentaurusA => {
            gas.u_int.fill(4.0e-4);
        }
        Mode::Antennae
        | Mode::GrandDesign
        | Mode::Cartwheel
        | Mode::BarredSpiral
        | Mode::Irregular
        | Mode::Starburst
        | Mode::PolarRing
        | Mode::Seyfert1
        | Mode::Seyfert2 => {
            gas.u_int.fill(2.5e-3);
        }
        _ => {}
    }
    gas
}

/// Advances simulation state by `delta_steps` on CPU or GPU.
fn step_visual_state(
    state: &mut GalaxyState,
    gas: &mut GasState,
    ctx: &VisualContext<'_>,
    gpu_session: &mut Option<GpuVisualSession>,
    delta_steps: u32,
) -> Result<Option<ConservationReport>, AstroCliError> {
    if delta_steps == 0 {
        return Ok(None);
    }
    let sph_params = sph_params_for_mode(ctx.opts.mode);
    let rep = if let Some(gpu) = gpu_session.as_mut() {
        GpuVisualSession::advance_and_download(
            gpu,
            state,
            gas,
            &ctx.params,
            &sph_params,
            ctx.solver,
            delta_steps,
        )?
    } else {
        advance_steps_with_gas(
            state,
            gas,
            &ctx.params,
            &sph_params,
            ctx.solver,
            delta_steps,
        )
        .map_err(|e| rt_err(format!("advance_steps failed: {e}")))?
    };
    Ok(Some(rep))
}

/// Ensures `gas` holds valid SPH densities and `tree.max_h_smooth` is built.
fn prepare_volrt_inputs(
    state: &GalaxyState,
    gas: &mut GasState,
) -> Result<atome_astro_galaxy::lbvh::FlatLbvH, AstroCliError> {
    use atome_astro_galaxy::lbvh::FlatLbvH;
    use atome_astro_galaxy::sph::{build_h_by_particle, compute_sph_density_h};

    let mut tree =
        FlatLbvH::build(state).map_err(|e| rt_err(format!("LBVH build failed: {e}")))?;
    if gas.is_empty() {
        *gas = init_gas_state(state);
    }
    let sph_p = SphParams::default();
    if gas.rho.iter().all(|&r| r <= 0.0) && !gas.is_empty() {
        compute_sph_density_h(state, gas, &tree, &sph_p)
            .map_err(|e| rt_err(format!("SPH density failed: {e}")))?;
    }
    let mut h_by_p = Vec::new();
    build_h_by_particle(state.len(), gas, &mut h_by_p);
    tree.propagate_max_h_smooth(&h_by_p);
    Ok(tree)
}

/// Companion tone-mapping mode emitted alongside the primary when `--dual-tonemap`
/// is set (single GPU/CPU render pass -> both `asinh` and `aces` PPMs).
fn companion_tonemap(tm: ToneMapMode) -> (ToneMapMode, &'static str) {
    match tm {
        ToneMapMode::LuptonAsinh => (ToneMapMode::AcesFilmic, "aces"),
        ToneMapMode::AcesFilmic
        | ToneMapMode::GargantuaOrange
        | ToneMapMode::JwstInfrared
        | ToneMapMode::MonochromeBw => (ToneMapMode::LuptonAsinh, "asinh"),
    }
}

/// Maps a [`ToneMapMode`] to its short CLI/filename suffix.
fn tonemap_tag(tm: ToneMapMode) -> &'static str {
    match tm {
        ToneMapMode::LuptonAsinh => "asinh",
        ToneMapMode::AcesFilmic => "aces",
        ToneMapMode::GargantuaOrange => "orange",
        ToneMapMode::JwstInfrared => "jwst",
        ToneMapMode::MonochromeBw => "bw",
    }
}

/// Renders one frame (or resumes existing PPM), prints telemetry, and builds manifest.
#[allow(
    clippy::too_many_lines,
    reason = "single-pass render with optional resume and dual-tonemap manifest emission"
)]
fn render_and_record_frame(
    state: &GalaxyState,
    gas: &mut GasState,
    ctx: &VisualContext<'_>,
    gpu_session: &mut Option<GpuVisualSession>,
    frame_idx: u32,
    rep: &ConservationReport,
    entries: &mut Vec<ManifestEntry>,
) -> Result<(), AstroCliError> {
    let opts = ctx.opts;
    let filename = if opts.frames == 1 {
        format!("{}.ppm", opts.mode.label())
    } else {
        format!("galaxy_{frame_idx:04}.ppm")
    };
    let path = ctx.out_dir.join(&filename);
    let (alt_tm, alt_tag) = companion_tonemap(opts.tonemap);
    let alt_filename = filename.strip_suffix(".ppm").map_or_else(
        || format!("{filename}_{alt_tag}.ppm"),
        |stem| format!("{stem}_{alt_tag}.ppm"),
    );
    let alt_path = ctx.out_dir.join(&alt_filename);
    let frac = if opts.frames > 1 {
        f64::from(frame_idx) / f64::from(opts.frames)
    } else {
        0.0
    };
    let cam = GalaxyCamera {
        width: opts.width,
        height: opts.height,
        distance: opts.cam_dist,
        azimuth: opts.cam_az + frac * TAU * 0.25,
        elevation: opts.cam_el,
        fov_y_rad: opts.fov,
        exposure: opts.exposure,
        show_dark_matter: opts.layers.show_dm,
        show_background: !opts.layers.no_bg,
        hii_scale: opts.hii_scale,
    };

    let can_resume = opts.exec.resume
        && path.exists()
        && (!opts.layers.dual_tonemap || alt_path.exists());
    let (sha, red_sum, alt_sha_opt) = if can_resume {
        let alt_s = if opts.layers.dual_tonemap {
            Some(file_sha256_hex(&alt_path)?)
        } else {
            None
        };
        (file_sha256_hex(&path)?, 0.0, alt_s)
    } else {
        let hdr = if opts.layers.volrt {
            let preset = resolve_volrt_preset(opts);
            let tree = prepare_volrt_inputs(state, gas)?;
            let (style, agn, lens) = style_and_overlays(opts);
            render_volrt_full_frame(
                state,
                gas,
                &tree,
                &cam,
                ctx.seed,
                preset,
                style,
                agn.as_ref(),
                lens.as_ref(),
                gpu_session,
            )?
        } else {
            render_galaxy_hubble_hdr(state, &cam, ctx.seed)
                .map_err(|e| rt_err(format!("render failed: {e}")))?
        };
        if opts.layers.save_hdr {
            let hdr_stem = filename.strip_suffix(".ppm").unwrap_or(&filename);
            let hdr_path = ctx.out_dir.join(format!("{hdr_stem}.hdrf32"));
            let hdr_bytes = encode_tile_header(
                hdr.width,
                hdr.height,
                0,
                hdr.height,
                state.len(),
                ctx.seed,
            );
            save_tile_checkpoint(&hdr_path, &hdr_bytes, &hdr.rgb_f32)?;
            out_line(&format!("SAVE_HDR file={}", hdr_path.display()));
        }
        let red = hdr_red_sum(&hdr)?;
        let tele = if opts.sharpen > 0.0 {
            Some(TelescopeParams::telescope(opts.sharpen))
        } else {
            None
        };
        let digest = write_hdr_ppm_p6_streaming_graded(
            &path,
            &hdr,
            ctx.bloom_strength,
            opts.tonemap,
            tele,
        )
        .map_err(|e| rt_err(format!("write PPM '{}' failed: {e}", path.display())))?;
        let alt_s = if opts.layers.dual_tonemap {
            let a = write_hdr_ppm_p6_streaming_graded(
                &alt_path,
                &hdr,
                ctx.bloom_strength,
                alt_tm,
                tele,
            )
            .map_err(|e| {
                rt_err(format!("write PPM '{}' failed: {e}", alt_path.display()))
            })?;
            out_line(&format!(
                "ALT_TONEMAP file={alt_filename} mode={alt_tag} sha256={a}"
            ));
            Some(a)
        } else {
            None
        };
        (digest, red, alt_s)
    };

    let de_rel = if ctx.init_energy.abs() > 1.0e-30 {
        (rep.total_energy - ctx.init_energy) / ctx.init_energy.abs()
    } else {
        0.0
    };
    out_line(&format!(
        "frame={filename} dE/E={de_rel:+.3e} virial={:.3} sha256={sha}",
        rep.virial_ratio
    ));

    let red_bits = red_sum.to_bits();
    entries.push(ManifestEntry {
        filename,
        mode: opts.mode.label().to_owned(),
        dims: (opts.width, opts.height),
        spp: 1,
        seed: ctx.seed,
        ppm_sha256: sha,
        red_bits,
    });
    if let Some(alt_sha) = alt_sha_opt {
        entries.push(ManifestEntry {
            filename: alt_filename,
            mode: format!("{}-{alt_tag}", opts.mode.label()),
            dims: (opts.width, opts.height),
            spp: 1,
            seed: ctx.seed,
            ppm_sha256: alt_sha,
            red_bits,
        });
    }
    Ok(())
}

/// Dispatches a full `VolRT` frame on GPU when available, else CPU.
#[allow(
    clippy::too_many_arguments,
    reason = "passes style, AGN, lensing, and optional GPU session cleanly"
)]
fn render_volrt_full_frame(
    state: &GalaxyState,
    gas: &GasState,
    tree: &atome_astro_galaxy::lbvh::FlatLbvH,
    cam: &GalaxyCamera,
    seed: u64,
    preset: VolRtGridPreset,
    style: VolRtStyle,
    agn: Option<&AgnParams>,
    lens: Option<&StrongLensParams>,
    gpu_session: &mut Option<GpuVisualSession>,
) -> Result<HdrImage, AstroCliError> {
    #[cfg(feature = "cuda")]
    if let Some(gpu) = gpu_session.as_mut() {
        gpu.ensure_volrt_renderer()?;
        let renderer = gpu
            .volrt_renderer
            .as_ref()
            .ok_or_else(|| AstroCliError::Runtime("missing VolRT renderer".to_owned()))?;
        let (mut scene, dep_t) =
            atome_astro_galaxy::gpu::GpuVolrtScene::upload_and_deposit(
                &gpu.rt, renderer, state, gas, tree, preset,
            )
            .map_err(|e| rt_err(format!("GPU VolRT deposit failed: {e}")))?;
        let (img, ren_ms) = scene
            .render_tile_styled(
                &gpu.rt, renderer, state, gas, cam, 0, cam.height, seed, style, agn, lens,
            )
            .map_err(|e| rt_err(format!("GPU VolRT render failed: {e}")))?;
        out_line(&format!(
            "VOLRT_GPU preset={preset:?} voxels={} deposit_ms={:.2} \
             majorant_ms={:.2} render_ms={ren_ms:.2}",
            scene.total_voxels, dep_t.deposit_ms, dep_t.majorant_ms
        ));
        return Ok(img);
    }
    let _ = gpu_session;
    let mut grid =
        atome_astro_galaxy::volrt::NestedVoxelGrid::with_preset(preset, [0.0; 3])
            .map_err(|e| rt_err(format!("VolRT grid alloc failed: {e}")))?;
    atome_astro_galaxy::volrt::deposit_particles_to_grid(state, gas, tree, &mut grid)
        .map_err(|e| rt_err(format!("VolRT deposit failed: {e}")))?;
    Ok(atome_astro_galaxy::volrt::render_volrt_tile_styled(
        &grid, state, gas, cam, 0, cam.height, seed, style, agn, lens,
    ))
}

/// Executes `spiral`, `merger`, `plummer`, or `snapshot` rendering modes.
#[allow(
    clippy::too_many_lines,
    reason = "visual simulation loop with optional GPU session and resume skip"
)]
fn run_visual_mode(opts: &CliOptions) -> Result<(), AstroCliError> {
    let n = opts.particles.unwrap_or(VISUAL_DEFAULT_PARTICLES);
    let total_steps = opts.steps.unwrap_or_else(|| opts.mode.default_steps());
    let seed = opts.seed.unwrap_or(0xA70E_6A1A_0001_u64);
    let solver = opts.solver.unwrap_or(if opts.exec.gpu || n <= 512 {
        SolverKind::Direct
    } else {
        SolverKind::Tree
    });
    let params = SimParams {
        g_const: 1.0,
        softening: opts.softening,
        dt: opts.dt,
        theta: opts.theta,
    };
    let out_dir = opts
        .out_dir
        .clone()
        .unwrap_or_else(|| PathBuf::from("export").join(opts.mode.label()));
    fs::create_dir_all(&out_dir).map_err(|e| {
        rt_err(format!(
            "create out_dir '{}' failed: {e}",
            out_dir.display()
        ))
    })?;

    let t_start = Instant::now();
    let cfg = GalaxyIcConfig {
        preset: opts.mode.preset(),
        n_particles: n,
        seed,
    };
    let morph_opts = MorphologyOpts {
        ellipticity: opts.ellipticity,
        dust_lane: opts.dust_lane,
        radio_loud: opts.radio_loud,
    };
    let mut state = generate_galaxy_opts(&cfg, &morph_opts)
        .map_err(|e| rt_err(format!("generate_galaxy failed: {e}")))?;
    let mut gas = init_gas_for_mode(&state, opts.mode);
    let mut gpu_session = if opts.exec.gpu {
        let sess = GpuVisualSession::new(&state, &params, solver)?;
        // Populate initial gravitational potential on host so dE/E telemetry is physical.
        if state.pot.iter().all(|&p| p == 0.0) {
            initialize_accel(&mut state, &params, SolverKind::Lbvh)
                .map_err(|e| rt_err(format!("init accel failed: {e}")))?;
        }
        Some(sess)
    } else {
        initialize_accel(&mut state, &params, solver)
            .map_err(|e| rt_err(format!("init accel failed: {e}")))?;
        None
    };
    let mut last_rep = compute_conservation(&state)
        .map_err(|e| rt_err(format!("initial conservation failed: {e}")))?;
    let ctx = VisualContext {
        opts,
        params,
        solver,
        seed,
        out_dir,
        bloom_strength: if opts.layers.bloom {
            DEFAULT_BLOOM_STRENGTH
        } else {
            0.0
        },
        init_energy: last_rep.total_energy,
    };

    let mut entries = Vec::with_capacity(usize::try_from(opts.frames).unwrap_or(1));
    let mut steps_done = 0_u32;
    let skip_step_on_resume = if opts.frames == 1 && opts.exec.resume {
        let filename = format!("{}.ppm", opts.mode.label());
        let path = ctx.out_dir.join(&filename);
        let (_, alt_tag) = companion_tonemap(opts.tonemap);
        let alt_path = ctx
            .out_dir
            .join(format!("{}_{alt_tag}.ppm", opts.mode.label()));
        path.exists() && (!opts.layers.dual_tonemap || alt_path.exists())
    } else {
        false
    };
    for frame_idx in 0..opts.frames {
        let target = if opts.frames == 1 {
            total_steps
        } else {
            let num = u64::from(total_steps) * u64::from(frame_idx + 1);
            u32::try_from(num / u64::from(opts.frames)).unwrap_or(total_steps)
        };
        let delta = if skip_step_on_resume {
            0
        } else {
            target.saturating_sub(steps_done)
        };
        if let Some(rep) =
            step_visual_state(&mut state, &mut gas, &ctx, &mut gpu_session, delta)?
        {
            last_rep = rep;
            steps_done = target;
        }
        render_and_record_frame(
            &state,
            &mut gas,
            &ctx,
            &mut gpu_session,
            frame_idx,
            &last_rep,
            &mut entries,
        )?;
    }

    write_results_manifest(&ctx.out_dir.join("manifest.txt"), &entries)
        .map_err(|e| rt_err(format!("write manifest failed: {e}")))?;
    let diag = compute_morphology_diagnostics(opts.mode.preset(), &state, &gas, None);
    out_line(&diag.summary_line());
    fs::write(
        ctx.out_dir.join("morphology_diagnostics.json"),
        diag.to_json(),
    )
    .map_err(|e| AstroCliError::io("write morphology_diagnostics.json", e))?;
    let backend = if gpu_session.is_some() {
        "cuda"
    } else {
        match solver {
            SolverKind::Direct => "direct",
            SolverKind::Tree => "tree",
            SolverKind::Lbvh => "lbvh",
            SolverKind::Sph => "sph",
        }
    };
    out_line(&format!(
        "done mode={} solver={backend} n={n} steps={steps_done} frames={} \
         elapsed_ms={:.1} out={}",
        opts.mode.label(),
        opts.frames,
        t_start.elapsed().as_secs_f64() * 1_000.0,
        ctx.out_dir.display()
    ));
    Ok(())
}

fn encode_tile_header(
    width: usize,
    height: usize,
    row_start: usize,
    tile_h: usize,
    n_particles: usize,
    seed: u64,
) -> [u8; TILE_HEADER_BYTES] {
    let mut hdr = [0_u8; TILE_HEADER_BYTES];
    if let Some(dst) = hdr.get_mut(0..8) {
        dst.copy_from_slice(TILE_MAGIC);
    }
    let fields = [
        u32::try_from(width).unwrap_or(0).to_le_bytes(),
        u32::try_from(height).unwrap_or(0).to_le_bytes(),
        u32::try_from(row_start).unwrap_or(0).to_le_bytes(),
        u32::try_from(tile_h).unwrap_or(0).to_le_bytes(),
        u32::try_from(n_particles).unwrap_or(0).to_le_bytes(),
    ];
    for (idx, bytes) in fields.iter().enumerate() {
        let off = 8 + idx * 4;
        if let Some(dst) = hdr.get_mut(off..off + 4) {
            dst.copy_from_slice(bytes);
        }
    }
    if let Some(dst) = hdr.get_mut(28..36) {
        dst.copy_from_slice(&seed.to_le_bytes());
    }
    hdr
}

fn load_tile_checkpoint(
    path: &Path,
    expected_hdr: &[u8; TILE_HEADER_BYTES],
    dst_slice: &mut [[f32; 3]],
) -> bool {
    let expected_payload = dst_slice.len().saturating_mul(12);
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    let expected_len = u64::try_from(TILE_HEADER_BYTES + expected_payload).unwrap_or(0);
    if meta.len() != expected_len {
        return false;
    }
    let Ok(file) = File::open(path) else {
        return false;
    };
    let mut reader = BufReader::with_capacity(1024 * 1024, file);
    let mut hdr = [0_u8; TILE_HEADER_BYTES];
    if reader.read_exact(&mut hdr).is_err() || &hdr != expected_hdr {
        return false;
    }
    let mut buf = [0_u8; 12];
    for px in dst_slice.iter_mut() {
        if reader.read_exact(&mut buf).is_err() {
            return false;
        }
        *px = [
            f32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]),
            f32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]),
            f32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]),
        ];
    }
    true
}

fn save_tile_checkpoint(
    path: &Path,
    hdr: &[u8; TILE_HEADER_BYTES],
    src_slice: &[[f32; 3]],
) -> Result<(), AstroCliError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(rt_err)?;
    }
    let tmp = path.with_extension("hdrf32.tmp");
    let file = File::create(&tmp).map_err(rt_err)?;
    let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, file);
    writer.write_all(hdr).map_err(rt_err)?;
    for px in src_slice {
        writer.write_all(&px[0].to_le_bytes()).map_err(rt_err)?;
        writer.write_all(&px[1].to_le_bytes()).map_err(rt_err)?;
        writer.write_all(&px[2].to_le_bytes()).map_err(rt_err)?;
    }
    writer.flush().map_err(rt_err)?;
    drop(writer);
    fs::rename(&tmp, path).map_err(rt_err)
}

/// Executes resumable tiled 18K IMAX Hubble rendering (`imax` or `merger-imax`).
#[expect(
    clippy::too_many_lines,
    reason = "sequential tile loop, resume checkpointing, bloom, preview, and manifest"
)]
fn run_imax_mode(opts: &CliOptions) -> Result<(), AstroCliError> {
    let n = opts.particles.unwrap_or(65_536);
    let total_steps = opts.steps.unwrap_or_else(|| opts.mode.default_steps());
    let seed = opts.seed.unwrap_or(0xA70E_6A1A_0001_u64);
    let solver = opts.solver.unwrap_or(if opts.exec.gpu || n <= 512 {
        SolverKind::Direct
    } else {
        SolverKind::Tree
    });
    let params = SimParams {
        g_const: 1.0,
        softening: opts.softening,
        dt: opts.dt,
        theta: opts.theta,
    };
    let out_dir = opts
        .out_dir
        .clone()
        .unwrap_or_else(|| PathBuf::from("export").join(opts.mode.label()));
    fs::create_dir_all(&out_dir).map_err(|e| {
        rt_err(format!(
            "create out_dir '{}' failed: {e}",
            out_dir.display()
        ))
    })?;

    let morph_opts = MorphologyOpts {
        ellipticity: opts.ellipticity,
        dust_lane: opts.dust_lane,
        radio_loud: opts.radio_loud,
    };
    let (style, agn, lens) = style_and_overlays(opts);
    let mut state = generate_galaxy_opts(
        &GalaxyIcConfig {
            preset: opts.mode.preset(),
            n_particles: n,
            seed,
        },
        &morph_opts,
    )
    .map_err(|e| rt_err(format!("generate_galaxy failed: {e}")))?;
    let mut gas = init_gas_for_mode(&state, opts.mode);
    let sph_params = sph_params_for_mode(opts.mode);
    let mut gpu_session = if opts.exec.gpu {
        let sess = GpuVisualSession::new(&state, &params, solver)?;
        // Populate initial gravitational potential on host so dE/E telemetry is physical.
        if state.pot.iter().all(|&p| p == 0.0) {
            initialize_accel(&mut state, &params, SolverKind::Lbvh)
                .map_err(|e| rt_err(format!("init accel failed: {e}")))?;
        }
        Some(sess)
    } else {
        initialize_accel(&mut state, &params, solver)
            .map_err(|e| rt_err(format!("init accel failed: {e}")))?;
        None
    };
    let rep = if let Some(gpu) = gpu_session.as_mut() {
        GpuVisualSession::advance_and_download(
            gpu,
            &mut state,
            &mut gas,
            &params,
            &sph_params,
            solver,
            total_steps,
        )?
    } else {
        advance_steps_with_gas(
            &mut state,
            &mut gas,
            &params,
            &sph_params,
            solver,
            total_steps,
        )
        .map_err(|e| rt_err(format!("advance_steps failed: {e}")))?
    };

    let cam = GalaxyCamera {
        width: opts.width,
        height: opts.height,
        distance: opts.cam_dist,
        azimuth: opts.cam_az,
        elevation: opts.cam_el,
        fov_y_rad: opts.fov,
        exposure: opts.exposure,
        show_dark_matter: opts.layers.show_dm,
        show_background: !opts.layers.no_bg,
        hii_scale: opts.hii_scale,
    };
    let tile_h = opts
        .tile_height
        .unwrap_or(AUTO_TILE_HEIGHT)
        .min(cam.height)
        .max(1);
    let n_tiles = cam.height.div_ceil(tile_h);
    let mut img = HdrImage::zeros(cam.width, cam.height);
    let t_total = Instant::now();
    let label = opts.mode.label().to_ascii_uppercase();

    // Build nested VolRT scene ONCE before the tile loop when --volrt is enabled.
    let cpu_volrt_grid = if opts.layers.volrt && !opts.exec.gpu {
        let preset = resolve_volrt_preset(opts);
        let tree = prepare_volrt_inputs(&state, &mut gas)?;
        let mut g =
            atome_astro_galaxy::volrt::NestedVoxelGrid::with_preset(preset, [0.0; 3])
                .map_err(|e| rt_err(format!("VolRT grid alloc failed: {e}")))?;
        atome_astro_galaxy::volrt::deposit_particles_to_grid(&state, &gas, &tree, &mut g)
            .map_err(|e| rt_err(format!("VolRT deposit failed: {e}")))?;
        Some(g)
    } else {
        None
    };
    #[cfg(feature = "cuda")]
    let mut gpu_volrt_scene = if opts.layers.volrt && opts.exec.gpu {
        let preset = resolve_volrt_preset(opts);
        let tree = prepare_volrt_inputs(&state, &mut gas)?;
        if let Some(gpu) = gpu_session.as_mut() {
            gpu.ensure_volrt_renderer()?;
            let renderer = gpu.volrt_renderer.as_ref().ok_or_else(|| {
                AstroCliError::Runtime("missing VolRT renderer".to_owned())
            })?;
            let (sc, dep_t) = atome_astro_galaxy::gpu::GpuVolrtScene::upload_and_deposit(
                &gpu.rt, renderer, &state, &gas, &tree, preset,
            )
            .map_err(|e| rt_err(format!("GPU VolRT deposit failed: {e}")))?;
            out_line(&format!(
                "{label}_VOLRT_DEPOSIT preset={preset:?} voxels={} \
                 deposit_ms={:.2} majorant_ms={:.2}",
                sc.total_voxels, dep_t.deposit_ms, dep_t.majorant_ms
            ));
            Some(sc)
        } else {
            None
        }
    } else {
        None
    };

    for t_idx in 0..n_tiles {
        let row_start = t_idx * tile_h;
        let th = tile_h.min(cam.height - row_start);
        let row_end = row_start + th;
        let px_start = row_start * cam.width;
        let px_end = row_end * cam.width;
        let hdr = encode_tile_header(cam.width, cam.height, row_start, th, n, seed);
        let ckpt = out_dir
            .join("tiles")
            .join(format!("tile_{t_idx:04}_y{row_start:05}_h{th:04}.hdrf32"));

        if opts.exec.resume
            && let Some(dst) = img.rgb_f32.get_mut(px_start..px_end)
            && load_tile_checkpoint(&ckpt, &hdr, dst)
        {
            out_line(&format!(
                "{label} tile={:02}/{n_tiles:02} rows={row_start}..{row_end} \
                 SKIP(resume)",
                t_idx + 1
            ));
            continue;
        }
        let t0 = Instant::now();
        let tile = if let Some(ref g) = cpu_volrt_grid {
            atome_astro_galaxy::volrt::render_volrt_tile_styled(
                g,
                &state,
                &gas,
                &cam,
                row_start,
                th,
                seed,
                style,
                agn.as_ref(),
                lens.as_ref(),
            )
        } else {
            #[cfg(feature = "cuda")]
            if let (Some(sc), Some(gpu)) =
                (gpu_volrt_scene.as_mut(), gpu_session.as_ref())
                && let Some(renderer) = gpu.volrt_renderer.as_ref()
            {
                let (im, _ms) = sc
                    .render_tile_styled(
                        &gpu.rt,
                        renderer,
                        &state,
                        &gas,
                        &cam,
                        row_start,
                        th,
                        seed,
                        style,
                        agn.as_ref(),
                        lens.as_ref(),
                    )
                    .map_err(|e| rt_err(format!("GPU VolRT tile failed: {e}")))?;
                im
            } else {
                render_galaxy_hubble_tile(&state, &cam, seed, row_start, th)
                    .map_err(|e| rt_err(format!("render tile failed: {e}")))?
            }
            #[cfg(not(feature = "cuda"))]
            {
                render_galaxy_hubble_tile(&state, &cam, seed, row_start, th)
                    .map_err(|e| rt_err(format!("render tile failed: {e}")))?
            }
        };
        if let Some(dst) = img.rgb_f32.get_mut(px_start..px_end) {
            dst.copy_from_slice(&tile.rgb_f32);
            save_tile_checkpoint(&ckpt, &hdr, dst)?;
        }
        out_line(&format!(
            "{label} tile={:02}/{n_tiles:02} rows={row_start}..{row_end} dt={:.2}s",
            t_idx + 1,
            t0.elapsed().as_secs_f64()
        ));
    }

    let bloom_strength = if opts.layers.bloom {
        DEFAULT_BLOOM_STRENGTH
    } else {
        0.0
    };
    let stem = match opts.mode {
        Mode::Imax | Mode::MergerImax => opts.mode.label().to_owned(),
        _ => format!("{}_imax", opts.mode.label()),
    };
    let red_bits = hdr_red_sum(&img)?.to_bits();
    let tele = if opts.sharpen > 0.0 {
        Some(TelescopeParams::telescope(opts.sharpen))
    } else {
        None
    };
    let mut entries = Vec::new();
    if opts.layers.regrade_all {
        let all_modes = [
            ToneMapMode::LuptonAsinh,
            ToneMapMode::AcesFilmic,
            ToneMapMode::JwstInfrared,
            ToneMapMode::MonochromeBw,
        ];
        out_line(&format!(
            "{label} dims={}x{} n={n} steps={total_steps} virial={:.3} \
             elapsed_s={:.2} red_bits=0x{red_bits:016x} tonemap=all",
            cam.width,
            cam.height,
            rep.virial_ratio,
            t_total.elapsed().as_secs_f64()
        ));
        for tm in all_modes {
            let tag = tonemap_tag(tm);
            let tm_name = format!("{stem}_{tag}_18k.ppm");
            let tm_sha = write_hdr_ppm_p6_streaming_graded(
                &out_dir.join(&tm_name),
                &img,
                bloom_strength,
                tm,
                tele,
            )
            .map_err(|e| rt_err(format!("write {tag} PPM failed: {e}")))?;
            out_line(&format!(
                "{label}_TONEMAP mode={tag} file={tm_name} sha256={tm_sha}"
            ));
            entries.push(ManifestEntry {
                filename: tm_name,
                mode: format!("{}-{tag}", opts.mode.label()),
                dims: (cam.width, cam.height),
                spp: 1,
                seed,
                ppm_sha256: tm_sha,
                red_bits,
            });
            if cam.width > 4_096 {
                let prev_name = format!("{stem}_{tag}_preview_4k.ppm");
                let (pw, ph, psha) = write_hdr_downsampled_preview_ppm_graded(
                    &out_dir.join(&prev_name),
                    &img,
                    bloom_strength,
                    4_096,
                    tm,
                    tele,
                )
                .map_err(|e| rt_err(format!("write {tag} preview PPM failed: {e}")))?;
                out_line(&format!(
                    "{label}_PREVIEW mode={tag} dims={pw}x{ph} sha256={psha}"
                ));
                entries.push(ManifestEntry {
                    filename: prev_name,
                    mode: format!("{}-{tag}-preview", opts.mode.label()),
                    dims: (pw, ph),
                    spp: 1,
                    seed,
                    ppm_sha256: psha,
                    red_bits,
                });
            }
        }
    } else {
        let out_name = format!("{stem}_18k.ppm");
        let sha = write_hdr_ppm_p6_streaming_graded(
            &out_dir.join(&out_name),
            &img,
            bloom_strength,
            opts.tonemap,
            tele,
        )
        .map_err(|e| rt_err(format!("write PPM failed: {e}")))?;
        out_line(&format!(
            "{label} dims={}x{} n={n} steps={total_steps} virial={:.3} \
             elapsed_s={:.2} red_bits=0x{red_bits:016x} sha256={sha}",
            cam.width,
            cam.height,
            rep.virial_ratio,
            t_total.elapsed().as_secs_f64()
        ));
        entries.push(ManifestEntry {
            filename: out_name,
            mode: opts.mode.label().to_owned(),
            dims: (cam.width, cam.height),
            spp: 1,
            seed,
            ppm_sha256: sha,
            red_bits,
        });
        if cam.width > 4_096 {
            let prev_name = format!("{stem}_preview_4k.ppm");
            let (pw, ph, psha) = write_hdr_downsampled_preview_ppm_graded(
                &out_dir.join(&prev_name),
                &img,
                bloom_strength,
                4_096,
                opts.tonemap,
                tele,
            )
            .map_err(|e| rt_err(format!("write preview PPM failed: {e}")))?;
            out_line(&format!("{label}_PREVIEW dims={pw}x{ph} sha256={psha}"));
            entries.push(ManifestEntry {
                filename: prev_name,
                mode: format!("{}-preview", opts.mode.label()),
                dims: (pw, ph),
                spp: 1,
                seed,
                ppm_sha256: psha,
                red_bits,
            });
        }
        if opts.layers.dual_tonemap {
            let (alt_tm, alt_tag) = companion_tonemap(opts.tonemap);
            let alt_out_name = format!("{stem}_{alt_tag}_18k.ppm");
            let alt_sha = write_hdr_ppm_p6_streaming_graded(
                &out_dir.join(&alt_out_name),
                &img,
                bloom_strength,
                alt_tm,
                tele,
            )
            .map_err(|e| rt_err(format!("write alt PPM failed: {e}")))?;
            out_line(&format!(
                "{label}_ALT_TONEMAP mode={alt_tag} file={alt_out_name} sha256={alt_sha}"
            ));
            entries.push(ManifestEntry {
                filename: alt_out_name,
                mode: format!("{}-{alt_tag}", opts.mode.label()),
                dims: (cam.width, cam.height),
                spp: 1,
                seed,
                ppm_sha256: alt_sha,
                red_bits,
            });
            if cam.width > 4_096 {
                let alt_prev_name = format!("{stem}_{alt_tag}_preview_4k.ppm");
                let (pw, ph, psha) = write_hdr_downsampled_preview_ppm_graded(
                    &out_dir.join(&alt_prev_name),
                    &img,
                    bloom_strength,
                    4_096,
                    alt_tm,
                    tele,
                )
                .map_err(|e| rt_err(format!("write alt preview PPM failed: {e}")))?;
                out_line(&format!(
                    "{label}_ALT_PREVIEW mode={alt_tag} dims={pw}x{ph} sha256={psha}"
                ));
                entries.push(ManifestEntry {
                    filename: alt_prev_name,
                    mode: format!("{}-{alt_tag}-preview", opts.mode.label()),
                    dims: (pw, ph),
                    spp: 1,
                    seed,
                    ppm_sha256: psha,
                    red_bits,
                });
            }
        }
    }
    write_results_manifest(&out_dir.join("manifest.txt"), &entries)
        .map_err(|e| rt_err(format!("write manifest failed: {e}")))?;
    let diag = compute_morphology_diagnostics(
        opts.mode.preset(),
        &state,
        &gas,
        cpu_volrt_grid.as_ref(),
    );
    out_line(&diag.summary_line());
    fs::write(out_dir.join("morphology_diagnostics.json"), diag.to_json())
        .map_err(|e| AstroCliError::io("write morphology_diagnostics.json", e))?;
    Ok(())
}

/// Runs deterministic LBVH + SPH CPU parity digests for `opgraph` comparison.
fn run_lbvh_sph_parity() -> Result<(), AstroCliError> {
    use atome_astro_galaxy::lbvh::{FlatLbvH, LbvhWorkspace};
    use atome_astro_galaxy::sph::{
        apply_sph_cool_sfr, build_h_by_particle, compute_sph_density_h,
        compute_sph_hydro_forces,
    };
    use atome_astro_galaxy::types::{GasState, ParticleKind, SphParams};
    let n = 64_usize;
    let mut state = generate_parity_cluster(n, 0x5048_2026)
        .map_err(|e| rt_err(format!("parity cluster failed: {e}")))?;
    state.kind.fill(ParticleKind::GasNebula);
    let mut ws = LbvhWorkspace::new();
    let mut tree = FlatLbvH::default();
    tree.rebuild_into(&state, &mut ws)
        .map_err(|e| rt_err(format!("LBVH build failed: {e}")))?;
    tree.compute_accel(&mut state, 1.0, 0.01, 0.5);
    let tree_ax_sum = canonical_reduce_f64(&state.ax)
        .map_err(|e| rt_err(format!("reduce tree ax failed: {e}")))?;
    let compact_q = atome_astro_galaxy::lbvh::CompactQuadLbvh::from_flat_lbvh(&tree);
    let compact_p = atome_astro_galaxy::lbvh::CompactParticlesF32::from_state(&state);
    let (qax, _qay, _qaz, _qpot, _qopen) =
        compact_q.eval_gravity_quad_f32(&compact_p, 1.0, 0.01, 0.65);
    let tree_quad_ax_sum = canonical_reduce_f64(&qax)
        .map_err(|e| rt_err(format!("reduce tree quad ax failed: {e}")))?;

    let mut gas = GasState::zeros(n);
    gas.u_int.fill(0.1);
    gas.rebuild_index_maps(&state);
    let sph_p = SphParams::default();
    compute_sph_density_h(&state, &mut gas, &tree, &sph_p)
        .map_err(|e| rt_err(format!("SPH density failed: {e}")))?;
    let mut h_by_p = Vec::new();
    build_h_by_particle(n, &gas, &mut h_by_p);
    tree.propagate_max_h_smooth(&h_by_p);
    let mut ax_h = vec![0.0_f64; n];
    let mut ay_h = vec![0.0_f64; n];
    let mut az_h = vec![0.0_f64; n];
    let mut du = vec![0.0_f64; n];
    compute_sph_hydro_forces(
        &state, &gas, &tree, &sph_p, &mut ax_h, &mut ay_h, &mut az_h, &mut du,
    )
    .map_err(|e| rt_err(format!("SPH forces failed: {e}")))?;
    let rho_sum = canonical_reduce_f64(&gas.rho)
        .map_err(|e| rt_err(format!("reduce rho failed: {e}")))?;
    let h_sum = canonical_reduce_f64(&gas.h_smooth)
        .map_err(|e| rt_err(format!("reduce h failed: {e}")))?;
    let fx_sum = canonical_reduce_f64(&ax_h)
        .map_err(|e| rt_err(format!("reduce ax_h failed: {e}")))?;
    let du_sum = canonical_reduce_f64(&du)
        .map_err(|e| rt_err(format!("reduce du failed: {e}")))?;
    gas.du_dt = du;
    apply_sph_cool_sfr(&mut gas, &sph_p, 0.01)
        .map_err(|e| rt_err(format!("SPH cool failed: {e}")))?;
    let u_sum = canonical_reduce_f64(&gas.u_int)
        .map_err(|e| rt_err(format!("reduce u failed: {e}")))?;
    out_line(&format!(
        "GALAXY_TREE_CPU_AX_BITS=0x{:016x}",
        tree_ax_sum.to_bits()
    ));
    out_line(&format!(
        "GALAXY_TREE_CPU_QUAD_AX_BITS=0x{:016x}",
        tree_quad_ax_sum.to_bits()
    ));
    out_line(&format!(
        "GALAXY_SPH_CPU_RHO_BITS=0x{:016x}",
        rho_sum.to_bits()
    ));
    out_line(&format!("GALAXY_SPH_CPU_H_BITS=0x{:016x}", h_sum.to_bits()));
    out_line(&format!(
        "GALAXY_SPH_CPU_FX_BITS=0x{:016x}",
        fx_sum.to_bits()
    ));
    out_line(&format!(
        "GALAXY_SPH_CPU_DU_BITS=0x{:016x}",
        du_sum.to_bits()
    ));
    out_line(&format!("GALAXY_SPH_CPU_U_BITS=0x{:016x}", u_sum.to_bits()));
    Ok(())
}

/// Runs deterministic Karras (2012) LBVH build CPU parity digests.
fn run_lbvh_build_parity() -> Result<(), AstroCliError> {
    use atome_astro_galaxy::lbvh::{
        FlatLbvH, build_karras_aabbs_cpu, build_karras_topology_cpu, morton_codes_cpu,
    };
    let n = 64_usize;
    let state = generate_parity_cluster(n, PARITY_DEFAULT_SEED)
        .map_err(|e| rt_err(format!("parity cluster failed: {e}")))?;
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut min_z = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut max_z = f64::NEG_INFINITY;
    for ((&px, &py), &pz) in state.x.iter().zip(&state.y).zip(&state.z) {
        min_x = min_x.min(px);
        min_y = min_y.min(py);
        min_z = min_z.min(pz);
        max_x = max_x.max(px);
        max_y = max_y.max(py);
        max_z = max_z.max(pz);
    }
    let span = (max_x - min_x)
        .max(max_y - min_y)
        .max(max_z - min_z)
        .max(1.0e-12);
    let scale = f64::from(atome_astro_kernel::morton::MORTON_MAX_COORD) / span;
    let codes =
        morton_codes_cpu(&state.x, &state.y, &state.z, [min_x, min_y, min_z], scale);
    let mut morton_hash = 0_u64;
    for (i, &c) in codes.iter().enumerate() {
        let w = u64::try_from(i).unwrap_or(0).wrapping_add(1);
        morton_hash ^= c.wrapping_mul(w.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    }

    let ref_tree =
        FlatLbvH::build(&state).map_err(|e| rt_err(format!("LBVH build failed: {e}")))?;
    let (left, right) = build_karras_topology_cpu(&ref_tree.sorted_codes)
        .map_err(|e| rt_err(format!("Karras topology failed: {e}")))?;
    let mut topo_hash = 0_u64;
    for (i, (&l, &r)) in left.iter().zip(&right).enumerate() {
        let iw = u64::try_from(i).unwrap_or(0).wrapping_add(1);
        topo_hash = topo_hash
            .wrapping_mul(1_099_511_628_211)
            .wrapping_add(u64::from(l) ^ (u64::from(r) << 17) ^ iw);
    }

    let data = build_karras_aabbs_cpu(&state, &ref_tree.sorted_indices, &left, &right)
        .map_err(|e| rt_err(format!("Karras AABBs failed: {e}")))?;
    let aabb_sum = canonical_reduce_f64(&data.aabb_min_x)
        .map_err(|e| rt_err(format!("reduce min_x failed: {e}")))?
        + canonical_reduce_f64(&data.aabb_max_z)
            .map_err(|e| rt_err(format!("reduce max_z failed: {e}")))?;
    let com_sum = canonical_reduce_f64(&data.com_x)
        .map_err(|e| rt_err(format!("reduce com_x failed: {e}")))?
        + canonical_reduce_f64(&data.node_mass)
            .map_err(|e| rt_err(format!("reduce mass failed: {e}")))?;

    out_line(&format!(
        "GALAXY_LBVH_BUILD_CPU_MORTON_BITS=0x{morton_hash:016x}"
    ));
    out_line(&format!(
        "GALAXY_LBVH_BUILD_CPU_TOPO_BITS=0x{topo_hash:016x}"
    ));
    out_line(&format!(
        "GALAXY_LBVH_BUILD_CPU_AABB_BITS=0x{:016x}",
        aabb_sum.to_bits()
    ));
    out_line(&format!(
        "GALAXY_LBVH_BUILD_CPU_COM_BITS=0x{:016x}",
        com_sum.to_bits()
    ));
    Ok(())
}

/// Runs deterministic `VolRT` CPU parity digests for `opgraph` comparison.
#[allow(
    clippy::too_many_lines,
    reason = "computes deposit, majorant, Woodcock, and nested VolRT parity digests"
)]
fn run_volrt_parity() -> Result<(), AstroCliError> {
    use atome_astro_galaxy::lbvh::FlatLbvH;
    use atome_astro_galaxy::sph::{build_h_by_particle, compute_sph_density_h};
    use atome_astro_galaxy::types::{GasState, ParticleKind, SphParams};
    use atome_astro_galaxy::volrt::{
        VoxelGrid, compute_voxel_majorants, deposit_to_single_grid, woodcock_track_grid,
    };
    use atome_mc_kernel::rng::SplitMix64;
    let n = 64_usize;
    let mut state = generate_parity_cluster(n, 0x564F_4C52)
        .map_err(|e| rt_err(format!("parity cluster failed: {e}")))?;
    for (i, k) in state.kind.iter_mut().enumerate() {
        *k = if i % 4 == 0 {
            ParticleKind::GasNebula
        } else if i % 4 == 1 {
            ParticleKind::Bulge
        } else {
            ParticleKind::DiskStar
        };
    }
    let mut tree =
        FlatLbvH::build(&state).map_err(|e| rt_err(format!("LBVH build failed: {e}")))?;
    let mut gas_tmp = GasState::default();
    gas_tmp.rebuild_index_maps(&state);
    let ng = gas_tmp.gas_indices.len();
    let mut gas = GasState::zeros(ng);
    gas.u_int.fill(0.05);
    gas.dust_frac.fill(0.2);
    gas.gas_indices = gas_tmp.gas_indices;
    gas.particle_to_gas = gas_tmp.particle_to_gas;
    compute_sph_density_h(&state, &mut gas, &tree, &SphParams::default())
        .map_err(|e| rt_err(format!("SPH density failed: {e}")))?;
    let mut h_by_p = Vec::new();
    build_h_by_particle(n, &gas, &mut h_by_p);
    tree.propagate_max_h_smooth(&h_by_p);
    let mut grid = VoxelGrid::zeros([8, 8, 8], [0.0; 3], [6.0; 3])
        .map_err(|e| rt_err(format!("grid alloc failed: {e}")))?;
    deposit_to_single_grid(&state, &gas, &gas.particle_to_gas, &tree, &mut grid);
    compute_voxel_majorants(&mut grid);

    let kappa_f64: Vec<f64> = grid.kappa_dust.iter().map(|&v| f64::from(v)).collect();
    let jr_f64: Vec<f64> = grid.j_emit_r.iter().map(|&v| f64::from(v)).collect();
    let k_sum = canonical_reduce_f64(&kappa_f64)
        .map_err(|e| rt_err(format!("reduce kappa failed: {e}")))?;
    let jr_sum = canonical_reduce_f64(&jr_f64)
        .map_err(|e| rt_err(format!("reduce jr failed: {e}")))?;
    let sm_sum = canonical_reduce_f64(&grid.block_sigma_max)
        .map_err(|e| rt_err(format!("reduce sigma failed: {e}")))?;
    let mut rng = SplitMix64::from_state(0x1234_5678_9ABC_DEF0);
    let tr = woodcock_track_grid(
        &grid,
        [0.0, 0.0, -8.0],
        [0.0, 0.0, 1.0],
        20.0,
        &mut rng,
        false,
    )
    .map_err(|e| rt_err(format!("track failed: {e}")))?;

    let nested = atome_astro_galaxy::volrt::NestedVoxelGrid {
        inner: grid.clone(),
        outer: grid.clone(),
    };
    let ncam = GalaxyCamera {
        width: 8,
        height: 6,
        distance: 20.0,
        azimuth: 0.4,
        elevation: 0.7,
        fov_y_rad: 0.72,
        exposure: 1.0,
        show_dark_matter: false,
        show_background: false,
        hii_scale: 1.0,
    };
    let (nr, nt) = atome_astro_galaxy::volrt::render_volrt_tile_raw(
        &nested,
        &ncam,
        0,
        6,
        0x564F_4C52,
    );
    let mut nested_sum = 0.0_f64;
    for px in &nr {
        nested_sum += px[0] + px[1] + px[2];
    }

    let agn_u: [f64; 24] = [
        1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 16.0, 14.0, 0.62, 8.5, 11.5, 0.58, 0.16, 0.95,
        0.90, 1.00, 0.16, 0.28, 5.5, 0.7, 2.6, 18.0, 4.2,
    ];
    let lens_u: [f64; 8] = [1.0, 5.4, 0.42, 0.24, 0.06, 0.0, 0.0, 0.0];
    let basis = atome_astro_galaxy::volrt::volrt_camera_basis(&ncam);
    let mut agn_sum = 0.0_f64;
    for ly in 0..6_usize {
        for lx in 0..8_usize {
            let dir = atome_astro_galaxy::volrt::volrt_ray_dir(&basis, lx, ly, 8, 6);
            let tau = nt.get(ly * 8 + lx).copied().unwrap_or([0.0; 3]);
            let a_rgb = atome_astro_galaxy::agn::eval_agn_ray_packed(
                &agn_u,
                basis.eye,
                dir,
                basis.max_dist,
                tau,
            );
            let l_rgb = atome_astro_galaxy::agn::eval_strong_lens_arcs(
                &lens_u,
                basis.eye,
                dir,
                basis.right,
                basis.up,
                basis.fwd,
            );
            agn_sum += a_rgb[0] + l_rgb[0] + a_rgb[1] + l_rgb[1] + a_rgb[2] + l_rgb[2];
        }
    }

    out_line(&format!(
        "GALAXY_VOLRT_CPU_KAPPA_BITS=0x{:016x}",
        k_sum.to_bits()
    ));
    out_line(&format!(
        "GALAXY_VOLRT_CPU_JR_BITS=0x{:016x}",
        jr_sum.to_bits()
    ));
    out_line(&format!(
        "GALAXY_VOLRT_CPU_SIGMA_BITS=0x{:016x}",
        sm_sum.to_bits()
    ));
    out_line(&format!(
        "GALAXY_VOLRT_CPU_TR0_BITS=0x{:016x}",
        tr.transmittance[0].to_bits()
    ));
    out_line(&format!(
        "GALAXY_VOLRT_CPU_NESTED_BITS=0x{:016x}",
        nested_sum.to_bits()
    ));
    out_line(&format!(
        "GALAXY_VOLRT_CPU_AGN_BITS=0x{:016x}",
        agn_sum.to_bits()
    ));
    Ok(())
}

/// One row of the galaxy performance benchmark report.
struct GalBenchRow {
    name: &'static str,
    backend: &'static str,
    n_particles: usize,
    steps: u32,
    wall_ms: f64,
    ms_per_step: f64,
    lbvh_ms: f64,
    grav_ms: f64,
    dens_ms: f64,
    force_ms: f64,
    cool_ms: f64,
    throughput: f64,
    unit: &'static str,
}

#[allow(
    clippy::too_many_lines,
    reason = "runs deterministic galaxy CPU/GPU benchmark suite and emits CSV/JSON"
)]
fn run_galaxy_bench_mode(opts: &CliOptions) -> Result<(), AstroCliError> {
    use atome_astro_galaxy::lbvh::{
        FlatLbvH, LbvhWorkspace, build_karras_aabbs_cpu, build_karras_topology_cpu,
        morton_codes_cpu,
    };
    use atome_astro_galaxy::sph::{
        advance_hydro_kdk_step, build_h_by_particle, compute_sph_density_h,
    };
    use atome_astro_galaxy::volrt::{
        NestedVoxelGrid, deposit_particles_to_grid, render_volrt_tile_raw,
    };
    use atome_astro_kernel::morton::MORTON_MAX_COORD;

    let params = SimParams::default();
    let sph_p = SphParams::default();
    let seed = opts.seed.unwrap_or(0xB34C_6A1A_0001_u64);
    let mut rows: Vec<GalBenchRow> = Vec::new();
    let record = |rows: &mut Vec<GalBenchRow>, r: GalBenchRow| {
        out_line(&format!(
            "GAL_BENCH name={} backend={} n={} steps={} wall_ms={:.2} \
             ms_step={:.2} lbvh={:.2} grav={:.2} dens={:.2} force={:.2} \
             cool={:.2} thr={:.3} {}",
            r.name,
            r.backend,
            r.n_particles,
            r.steps,
            r.wall_ms,
            r.ms_per_step,
            r.lbvh_ms,
            r.grav_ms,
            r.dens_ms,
            r.force_ms,
            r.cool_ms,
            r.throughput,
            r.unit
        ));
        rows.push(r);
    };

    let make_spiral = |n: usize| -> Result<GalaxyState, AstroCliError> {
        generate_galaxy(&GalaxyIcConfig {
            preset: GalaxyPreset::GrandDesignSpiral,
            n_particles: n,
            seed,
        })
        .map_err(|e| rt_err(format!("bench IC failed: {e}")))
    };

    // 1. Direct O(N^2) CPU (N=2048).
    {
        let n = 2_048_usize;
        let steps = 3_u32;
        let mut s = make_spiral(n)?;
        initialize_accel(&mut s, &params, SolverKind::Direct).map_err(rt_err)?;
        let t0 = Instant::now();
        let _ =
            simulate_steps(&mut s, &params, SolverKind::Direct, steps).map_err(rt_err)?;
        let w = t0.elapsed().as_secs_f64() * 1_000.0;
        let mps = w / f64::from(steps);
        record(
            &mut rows,
            GalBenchRow {
                name: "direct_nbody",
                backend: "cpu",
                n_particles: n,
                steps,
                wall_ms: w,
                ms_per_step: mps,
                lbvh_ms: 0.0,
                grav_ms: mps,
                dens_ms: 0.0,
                force_ms: 0.0,
                cool_ms: 0.0,
                throughput: 1_000.0 / mps.max(1.0e-6),
                unit: "steps/s",
            },
        );
    }

    // 2. LBVH Gravity CPU (N=4096).
    {
        let n = 4_096_usize;
        let steps = 3_u32;
        let mut s = make_spiral(n)?;
        let mut ws = LbvhWorkspace::new();
        let mut tree = FlatLbvH::default();
        let eps2 = params.softening * params.softening;
        let (mut lb_ms, mut gr_ms) = (0.0_f64, 0.0_f64);
        let t_all = Instant::now();
        for _ in 0..steps {
            let tb = Instant::now();
            tree.rebuild_into(&s, &mut ws).map_err(rt_err)?;
            lb_ms += tb.elapsed().as_secs_f64() * 1_000.0;
            let tg = Instant::now();
            tree.compute_accel(&mut s, params.g_const, eps2, params.theta);
            gr_ms += tg.elapsed().as_secs_f64() * 1_000.0;
        }
        let w = t_all.elapsed().as_secs_f64() * 1_000.0;
        let st = f64::from(steps);
        record(
            &mut rows,
            GalBenchRow {
                name: "lbvh_gravity",
                backend: "cpu",
                n_particles: n,
                steps,
                wall_ms: w,
                ms_per_step: w / st,
                lbvh_ms: lb_ms / st,
                grav_ms: gr_ms / st,
                dens_ms: 0.0,
                force_ms: 0.0,
                cool_ms: 0.0,
                throughput: 1_000.0 / (w / st).max(1.0e-6),
                unit: "steps/s",
            },
        );
        // Mixed-precision f32/f64 quadrupole benchmark (theta = 0.65).
        let t_q = Instant::now();
        let mut q_open = 0_u64;
        for _ in 0..steps {
            let cq = atome_astro_galaxy::lbvh::CompactQuadLbvh::from_flat_lbvh(&tree);
            let cp = atome_astro_galaxy::lbvh::CompactParticlesF32::from_state(&s);
            let (_ax, _ay, _az, _pot, op) =
                cq.eval_gravity_quad_f32(&cp, params.g_const, eps2, 0.65);
            q_open += op;
        }
        let qw = t_q.elapsed().as_secs_f64() * 1_000.0;
        let _ = q_open;
        record(
            &mut rows,
            GalBenchRow {
                name: "lbvh_quad_f32_gravity",
                backend: "cpu",
                n_particles: n,
                steps,
                wall_ms: qw,
                ms_per_step: qw / st,
                lbvh_ms: 0.0,
                grav_ms: qw / st,
                dens_ms: 0.0,
                force_ms: 0.0,
                cool_ms: 0.0,
                throughput: 1_000.0 / (qw / st).max(1.0e-6),
                unit: "steps/s",
            },
        );
    }

    // 3. Coupled LBVH + SPH CPU (N=2048, 3 steps).
    {
        let n = 2_048_usize;
        let steps = 3_u32;
        let mut s = make_spiral(n)?;
        let mut g = init_gas_state(&s);
        let mut ws = LbvhWorkspace::new();
        let mut tree = FlatLbvH::default();
        let eps2 = params.softening * params.softening;
        let t0 = Instant::now();
        for _ in 0..steps {
            advance_hydro_kdk_step(
                &mut s,
                &mut g,
                &mut tree,
                &mut ws,
                &sph_p,
                params.g_const,
                eps2,
                params.theta,
                params.dt,
                true,
                true,
            )
            .map_err(rt_err)?;
        }
        let w = t0.elapsed().as_secs_f64() * 1_000.0;
        let mps = w / f64::from(steps);
        record(
            &mut rows,
            GalBenchRow {
                name: "sph_coupled",
                backend: "cpu",
                n_particles: n,
                steps,
                wall_ms: w,
                ms_per_step: mps,
                lbvh_ms: 0.0,
                grav_ms: 0.0,
                dens_ms: 0.0,
                force_ms: 0.0,
                cool_ms: 0.0,
                throughput: 1_000.0 / mps.max(1.0e-6),
                unit: "steps/s",
            },
        );
    }

    // 4. Karras CPU build benchmark (N=4096).
    {
        let n = 4_096_usize;
        let s = make_spiral(n)?;
        let ref_tree = FlatLbvH::build(&s).map_err(rt_err)?;
        let t0 = Instant::now();
        let _codes = morton_codes_cpu(
            &s.x,
            &s.y,
            &s.z,
            [
                ref_tree.aabb_min_x.first().copied().unwrap_or(-1.0),
                ref_tree.aabb_min_y.first().copied().unwrap_or(-1.0),
                ref_tree.aabb_min_z.first().copied().unwrap_or(-1.0),
            ],
            f64::from(MORTON_MAX_COORD) / 100.0,
        );
        let (l, r) = build_karras_topology_cpu(&ref_tree.sorted_codes).map_err(rt_err)?;
        let _ = build_karras_aabbs_cpu(&s, &ref_tree.sorted_indices, &l, &r)
            .map_err(rt_err)?;
        let w = t0.elapsed().as_secs_f64() * 1_000.0;
        record(
            &mut rows,
            GalBenchRow {
                name: "karras_build",
                backend: "cpu",
                n_particles: n,
                steps: 1,
                wall_ms: w,
                ms_per_step: w,
                lbvh_ms: w,
                grav_ms: 0.0,
                dens_ms: 0.0,
                force_ms: 0.0,
                cool_ms: 0.0,
                throughput: (f64::from(u32::try_from(n).unwrap_or(1)) / 1.0e3)
                    / (w / 1_000.0).max(1.0e-6),
                unit: "kpart/s",
            },
        );
    }

    // 5. VolRT Medium CPU (deposit + render 640x360).
    {
        let n = 2_048_usize;
        let s = make_spiral(n)?;
        let mut g = init_gas_state(&s);
        let mut tree = FlatLbvH::build(&s).map_err(rt_err)?;
        compute_sph_density_h(&s, &mut g, &tree, &sph_p).map_err(rt_err)?;
        let mut h_by_p = Vec::new();
        build_h_by_particle(n, &g, &mut h_by_p);
        tree.propagate_max_h_smooth(&h_by_p);
        let mut grid = NestedVoxelGrid::with_preset(VolRtGridPreset::Tiny, [0.0; 3])
            .map_err(rt_err)?;
        let td = Instant::now();
        deposit_particles_to_grid(&s, &g, &tree, &mut grid).map_err(rt_err)?;
        let dep_ms = td.elapsed().as_secs_f64() * 1_000.0;
        let cam = GalaxyCamera {
            width: 320,
            height: 180,
            distance: 28.0,
            azimuth: 0.35,
            elevation: 1.05,
            fov_y_rad: 0.72,
            exposure: 1.0,
            show_dark_matter: false,
            show_background: false,
            hii_scale: 1.0,
        };
        let tr = Instant::now();
        let _ = render_volrt_tile_raw(&grid, &cam, 0, cam.height, seed);
        let ren_ms = tr.elapsed().as_secs_f64() * 1_000.0;
        let w = dep_ms + ren_ms;
        record(
            &mut rows,
            GalBenchRow {
                name: "volrt_tiny_320x180",
                backend: "cpu",
                n_particles: n,
                steps: 1,
                wall_ms: w,
                ms_per_step: ren_ms,
                lbvh_ms: 0.0,
                grav_ms: 0.0,
                dens_ms: dep_ms,
                force_ms: 0.0,
                cool_ms: 0.0,
                throughput: (320.0 * 180.0 / 1.0e6) / (ren_ms / 1_000.0).max(1.0e-6),
                unit: "mrays/s",
            },
        );
    }

    // 6. Hubble 2D splat CPU (1280x720, N=4096).
    {
        let n = 4_096_usize;
        let s = make_spiral(n)?;
        let cam = GalaxyCamera {
            width: 1_280,
            height: 720,
            distance: 29.0,
            azimuth: 0.35,
            elevation: 1.18,
            fov_y_rad: 0.72,
            exposure: 1.0,
            show_dark_matter: false,
            show_background: true,
            hii_scale: 1.0,
        };
        let t0 = Instant::now();
        let _ = render_galaxy_hubble_hdr(&s, &cam, seed).map_err(rt_err)?;
        let w = t0.elapsed().as_secs_f64() * 1_000.0;
        record(
            &mut rows,
            GalBenchRow {
                name: "hubble_splat_720p",
                backend: "cpu",
                n_particles: n,
                steps: 1,
                wall_ms: w,
                ms_per_step: w,
                lbvh_ms: 0.0,
                grav_ms: 0.0,
                dens_ms: 0.0,
                force_ms: 0.0,
                cool_ms: 0.0,
                throughput: (1_280.0 * 720.0 / 1.0e6) / (w / 1_000.0).max(1.0e-6),
                unit: "mpx/s",
            },
        );
    }

    #[cfg(not(feature = "cuda"))]
    if opts.exec.gpu {
        return Err(AstroCliError::GpuUnavailable(
            "--gpu requires rebuilding atome-galaxy with --features cuda".into(),
        ));
    }

    #[cfg(feature = "cuda")]
    if opts.exec.gpu {
        use atome_astro_galaxy::gpu::{
            GpuGalaxySolver, GpuTreeSphRunner, GpuVolrtRenderer, GpuVolrtScene,
        };
        use atome_mc_cuda::driver::{CudaRuntime, PtxDiskCache};
        let rt = CudaRuntime::try_init(0).map_err(rt_err)?;
        let cache = PtxDiskCache::from_env_or_temp("atome_astro_galaxy_bench");

        // GPU Direct O(N^2) (N=2048 & N=16384).
        let mut dsolver = GpuGalaxySolver::new(&rt, &cache).map_err(rt_err)?;
        for &n in &[2_048_usize, 16_384_usize] {
            let steps = 5_u32;
            let s = make_spiral(n)?;
            dsolver.upload_state(&rt, &s).map_err(rt_err)?;
            dsolver.initialize_accel(&rt, &params).map_err(rt_err)?;
            let t0 = Instant::now();
            let _ = dsolver.step_kdk_n(&rt, &params, steps).map_err(rt_err)?;
            let w = t0.elapsed().as_secs_f64() * 1_000.0;
            let mps = w / f64::from(steps);
            record(
                &mut rows,
                GalBenchRow {
                    name: "direct_nbody",
                    backend: "gpu",
                    n_particles: n,
                    steps,
                    wall_ms: w,
                    ms_per_step: mps,
                    lbvh_ms: 0.0,
                    grav_ms: mps,
                    dens_ms: 0.0,
                    force_ms: 0.0,
                    cool_ms: 0.0,
                    throughput: 1_000.0 / mps.max(1.0e-6),
                    unit: "steps/s",
                },
            );
        }

        // GPU LBVH & Coupled SPH (per-phase!).
        let mut runner = GpuTreeSphRunner::new(&rt, &cache).map_err(rt_err)?;
        for &n in &[4_096_usize, 16_384_usize, 65_536_usize] {
            let steps = 5_u32;
            let mut s = make_spiral(n)?;
            let tim = runner
                .step_lbvh_n_timed(&rt, &mut s, &params, steps, true)
                .map_err(rt_err)?;
            let st = f64::from(steps);
            record(
                &mut rows,
                GalBenchRow {
                    name: "lbvh_gravity",
                    backend: "gpu",
                    n_particles: n,
                    steps,
                    wall_ms: tim.total_ms,
                    ms_per_step: tim.total_ms / st,
                    lbvh_ms: tim.lbvh_build_ms / st,
                    grav_ms: tim.gravity_ms / st,
                    dens_ms: 0.0,
                    force_ms: 0.0,
                    cool_ms: 0.0,
                    throughput: 1_000.0 / (tim.total_ms / st).max(1.0e-6),
                    unit: "steps/s",
                },
            );
        }
        let quad_params = SimParams {
            theta: 0.65,
            ..params
        };
        let q_vram_mib = f64::from(
            u32::try_from(atome_astro_galaxy::lbvh::CompactQuadLbvh::vram_bytes_for_n(
                2_000_000,
            ))
            .unwrap_or(0),
        ) / (1_024.0 * 1_024.0);
        out_line(&format!("QUAD_VRAM_2M_MIB={q_vram_mib:.1}"));
        for &n in &[4_096_usize, 16_384_usize, 65_536_usize] {
            let steps = 5_u32;
            let mut s = make_spiral(n)?;
            let tim = runner
                .step_lbvh_quad_f32_n_timed(&rt, &mut s, &quad_params, steps, true)
                .map_err(rt_err)?;
            let st = f64::from(steps);
            record(
                &mut rows,
                GalBenchRow {
                    name: "lbvh_quad_f32_gravity",
                    backend: "gpu",
                    n_particles: n,
                    steps,
                    wall_ms: tim.total_ms,
                    ms_per_step: tim.total_ms / st,
                    lbvh_ms: tim.lbvh_build_ms / st,
                    grav_ms: tim.gravity_ms / st,
                    dens_ms: 0.0,
                    force_ms: 0.0,
                    cool_ms: 0.0,
                    throughput: 1_000.0 / (tim.total_ms / st).max(1.0e-6),
                    unit: "steps/s",
                },
            );
        }
        for &n in &[4_096_usize, 16_384_usize, 65_536_usize] {
            let steps = 3_u32;
            let mut s = make_spiral(n)?;
            let mut g = init_gas_state(&s);
            let tim = runner
                .step_sph_n_timed(&rt, &mut s, &mut g, &params, &sph_p, steps, true)
                .map_err(rt_err)?;
            let st = f64::from(steps);
            record(
                &mut rows,
                GalBenchRow {
                    name: "sph_coupled",
                    backend: "gpu",
                    n_particles: n,
                    steps,
                    wall_ms: tim.total_ms,
                    ms_per_step: tim.total_ms / st,
                    lbvh_ms: tim.lbvh_build_ms / st,
                    grav_ms: tim.gravity_ms / st,
                    dens_ms: tim.sph_density_ms / st,
                    force_ms: tim.sph_forces_ms / st,
                    cool_ms: tim.sph_cool_ms / st,
                    throughput: 1_000.0 / (tim.total_ms / st).max(1.0e-6),
                    unit: "steps/s",
                },
            );
        }

        // GPU 3D VolRT (Standard & High @ 1920x1080, N=16384).
        let vren = GpuVolrtRenderer::new(&rt, &cache).map_err(rt_err)?;
        let n_v = 16_384_usize;
        let s = make_spiral(n_v)?;
        let mut g = init_gas_state(&s);
        let tree = prepare_volrt_inputs(&s, &mut g)?;
        let cam_v = GalaxyCamera {
            width: 1_920,
            height: 1_080,
            distance: 28.0,
            azimuth: 0.35,
            elevation: 1.05,
            fov_y_rad: 0.72,
            exposure: 1.0,
            show_dark_matter: false,
            show_background: true,
            hii_scale: 1.0,
        };
        for (pname, preset) in [
            ("volrt_standard_1080p", VolRtGridPreset::Standard),
            ("volrt_high_1080p", VolRtGridPreset::High),
        ] {
            let (mut sc, dep) =
                GpuVolrtScene::upload_and_deposit(&rt, &vren, &s, &g, &tree, preset)
                    .map_err(rt_err)?;
            if preset == VolRtGridPreset::Standard {
                let (_ri, _rt, raw_ms) = sc
                    .render_tile_raw(&rt, &vren, &cam_v, 0, cam_v.height, seed)
                    .map_err(rt_err)?;
                record(
                    &mut rows,
                    GalBenchRow {
                        name: "volrt_standard_raw_1080p",
                        backend: "gpu",
                        n_particles: n_v,
                        steps: 1,
                        wall_ms: dep.total_ms + raw_ms,
                        ms_per_step: raw_ms,
                        lbvh_ms: 0.0,
                        grav_ms: 0.0,
                        dens_ms: dep.deposit_ms,
                        force_ms: dep.majorant_ms,
                        cool_ms: 0.0,
                        throughput: (1_920.0 * 1_080.0 / 1.0e6)
                            / (raw_ms / 1_000.0).max(1.0e-6),
                        unit: "mrays/s",
                    },
                );
            }
            let (_im, ren_ms) = sc
                .render_tile(&rt, &vren, &s, &g, &cam_v, 0, cam_v.height, seed)
                .map_err(rt_err)?;
            record(
                &mut rows,
                GalBenchRow {
                    name: pname,
                    backend: "gpu",
                    n_particles: n_v,
                    steps: 1,
                    wall_ms: dep.total_ms + ren_ms,
                    ms_per_step: ren_ms,
                    lbvh_ms: 0.0,
                    grav_ms: 0.0,
                    dens_ms: dep.deposit_ms,
                    force_ms: dep.majorant_ms,
                    cool_ms: 0.0,
                    throughput: (1_920.0 * 1_080.0 / 1.0e6)
                        / (ren_ms / 1_000.0).max(1.0e-6),
                    unit: "mrays/s",
                },
            );
        }
    }

    if let Some(dir) = &opts.out_dir {
        use std::fmt::Write as _;
        fs::create_dir_all(dir).map_err(rt_err)?;
        let mut csv = String::from(
            "name,backend,particles,steps,wall_ms,ms_per_step,lbvh_ms,grav_ms,\
             dens_ms,force_ms,cool_ms,throughput,unit\n",
        );
        let mut json = String::from("[\n");
        for (idx, r) in rows.iter().enumerate() {
            let _ = writeln!(
                csv,
                "{},{},{},{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.4},{}",
                r.name,
                r.backend,
                r.n_particles,
                r.steps,
                r.wall_ms,
                r.ms_per_step,
                r.lbvh_ms,
                r.grav_ms,
                r.dens_ms,
                r.force_ms,
                r.cool_ms,
                r.throughput,
                r.unit
            );
            let comma = if idx + 1 < rows.len() { "," } else { "" };
            let _ = writeln!(
                json,
                "  {{\"name\":\"{}\",\"backend\":\"{}\",\"particles\":{},\
                 \"steps\":{},\"wall_ms\":{:.3},\"ms_per_step\":{:.3},\
                 \"lbvh_ms\":{:.3},\"grav_ms\":{:.3},\"dens_ms\":{:.3},\
                 \"force_ms\":{:.3},\"cool_ms\":{:.3},\"throughput\":{:.4},\
                 \"unit\":\"{}\"}}{comma}",
                r.name,
                r.backend,
                r.n_particles,
                r.steps,
                r.wall_ms,
                r.ms_per_step,
                r.lbvh_ms,
                r.grav_ms,
                r.dens_ms,
                r.force_ms,
                r.cool_ms,
                r.throughput,
                r.unit
            );
        }
        json.push_str("]\n");
        fs::write(dir.join("bench_galaxy.csv"), csv).map_err(rt_err)?;
        fs::write(dir.join("bench_galaxy.json"), json).map_err(rt_err)?;
    }
    Ok(())
}

/// Reads a 36-byte `.hdrf32` header supporting galaxy (`ATOMGF33`/`ATOMGF32`)
/// and black-hole (`ATOMEF32`) checkpoint formats.
fn parse_hdrf32_header(
    hdr: &[u8; TILE_HEADER_BYTES],
) -> Option<(usize, usize, usize, usize, u64)> {
    let magic = hdr.get(0..8)?;
    if magic != b"ATOMGF33" && magic != b"ATOMGF32" && magic != b"ATOMEF32" {
        return None;
    }
    let read_u32 = |off: usize| -> Option<usize> {
        let arr: [u8; 4] = hdr.get(off..off + 4)?.try_into().ok()?;
        usize::try_from(u32::from_le_bytes(arr)).ok()
    };
    let w = read_u32(8)?;
    let h = read_u32(12)?;
    let y0 = read_u32(16)?;
    let th = read_u32(20)?;
    let sb: [u8; 8] = hdr.get(28..36)?.try_into().ok()?;
    let seed = u64::from_le_bytes(sb);
    if w == 0 || h == 0 || th == 0 || y0.saturating_add(th) > h {
        return None;
    }
    Some((w, h, y0, th, seed))
}

/// Loads one `.hdrf32` file or assembles a directory of `tile_*.hdrf32` strips
/// into a linear [`HdrImage`] for fast local Mac regrading.
#[allow(
    clippy::too_many_lines,
    reason = "loads single .hdrf32 or assembles tile directory strips"
)]
fn load_hdr_any(path: &Path) -> Result<(HdrImage, String, u64), AstroCliError> {
    if path.is_dir() {
        let mut tiles = Vec::new();
        let rd = fs::read_dir(path)
            .map_err(|e| rt_err(format!("read_dir '{}' failed: {e}", path.display())))?;
        for entry in rd {
            let entry = entry.map_err(rt_err)?;
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) == Some("hdrf32") {
                tiles.push(p);
            }
        }
        tiles.sort();
        if tiles.is_empty() {
            return Err(AstroCliError::Runtime(format!(
                "no .hdrf32 tiles found in '{}'",
                path.display()
            )));
        }
        let mut img_opt: Option<HdrImage> = None;
        let mut seed_out = 0_u64;
        for tp in &tiles {
            let file = File::open(tp)
                .map_err(|e| rt_err(format!("open '{}' failed: {e}", tp.display())))?;
            let meta_len = file.metadata().map_err(rt_err)?.len();
            let mut reader = BufReader::with_capacity(4 * 1024 * 1024, file);
            let mut hdr = [0_u8; TILE_HEADER_BYTES];
            reader.read_exact(&mut hdr).map_err(rt_err)?;
            let (w, h, y0, th, seed) = parse_hdrf32_header(&hdr).ok_or_else(|| {
                rt_err(format!("invalid hdrf32 header in '{}'", tp.display()))
            })?;
            let expected = u64::try_from(
                TILE_HEADER_BYTES + w.saturating_mul(th).saturating_mul(12),
            )
            .unwrap_or(0);
            if meta_len != expected {
                return Err(AstroCliError::GateFailed(format!(
                    "size mismatch in '{}': got {meta_len}, expected {expected}",
                    tp.display()
                )));
            }
            let img = img_opt.get_or_insert_with(|| {
                seed_out = seed;
                HdrImage::zeros(w, h)
            });
            if img.width != w || img.height != h {
                return Err(AstroCliError::GateFailed(format!(
                    "dimension mismatch in '{}'",
                    tp.display()
                )));
            }
            let px0 = y0.saturating_mul(w);
            let px1 = y0.saturating_add(th).saturating_mul(w);
            let dst = img.rgb_f32.get_mut(px0..px1).ok_or_else(|| {
                AstroCliError::Runtime("tile row range out of bounds".to_owned())
            })?;
            let mut buf = [0_u8; 12];
            for px in dst.iter_mut() {
                reader.read_exact(&mut buf).map_err(rt_err)?;
                *px = [
                    f32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]),
                    f32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]),
                    f32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]),
                ];
            }
        }
        let stem = path
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| *s != "tiles")
            .or_else(|| {
                path.parent()
                    .and_then(Path::file_name)
                    .and_then(|s| s.to_str())
            })
            .unwrap_or("regrade")
            .to_owned();
        let img = img_opt
            .ok_or_else(|| AstroCliError::Runtime("no valid tiles loaded".to_owned()))?;
        return Ok((img, stem, seed_out));
    }

    let file = File::open(path)
        .map_err(|e| rt_err(format!("open '{}' failed: {e}", path.display())))?;
    let meta_len = file.metadata().map_err(rt_err)?.len();
    let mut reader = BufReader::with_capacity(4 * 1024 * 1024, file);
    let mut hdr = [0_u8; TILE_HEADER_BYTES];
    reader.read_exact(&mut hdr).map_err(rt_err)?;
    let (w, _h, _y0, th, seed) = parse_hdrf32_header(&hdr).ok_or_else(|| {
        rt_err(format!("invalid hdrf32 header in '{}'", path.display()))
    })?;
    let expected =
        u64::try_from(TILE_HEADER_BYTES + w.saturating_mul(th).saturating_mul(12))
            .unwrap_or(0);
    if meta_len != expected {
        return Err(AstroCliError::GateFailed(format!(
            "size mismatch in '{}': got {meta_len}, expected {expected}",
            path.display()
        )));
    }
    let mut img = HdrImage::zeros(w, th);
    let mut buf = [0_u8; 12];
    for px in &mut img.rgb_f32 {
        reader.read_exact(&mut buf).map_err(rt_err)?;
        *px = [
            f32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]),
            f32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]),
            f32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]),
        ];
    }
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("regrade")
        .to_owned();
    Ok((img, stem, seed))
}

/// Regrades a saved `.hdrf32` file or 18K `tiles/` folder into one or all
/// tone-mapping looks (`asinh`, `aces`, `jwst`, `bw`, `orange`) in seconds.
fn run_regrade_mode(opts: &CliOptions) -> Result<(), AstroCliError> {
    let in_path = opts.in_hdr.as_deref().ok_or_else(|| {
        AstroCliError::Usage("--mode regrade requires --in-hdr".to_owned())
    })?;
    let t0 = Instant::now();
    let (mut img, stem, seed) = load_hdr_any(in_path)?;
    if (opts.exposure - 1.0).abs() > 1.0e-12 {
        let e = atome_astro_rt::ppm::f64_to_f32(opts.exposure);
        for px in &mut img.rgb_f32 {
            px[0] *= e;
            px[1] *= e;
            px[2] *= e;
        }
    }
    if opts.sharpen > 0.0 {
        let tp = TelescopeParams::telescope(opts.sharpen);
        img = apply_telescope_hdr_enhance(&img, tp);
    }
    let out_dir = opts.out_dir.clone().unwrap_or_else(|| {
        in_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf()
    });
    fs::create_dir_all(&out_dir).map_err(|e| {
        rt_err(format!(
            "create out_dir '{}' failed: {e}",
            out_dir.display()
        ))
    })?;
    let bloom = if opts.layers.bloom {
        DEFAULT_BLOOM_STRENGTH
    } else {
        0.0
    };
    let modes: Vec<ToneMapMode> = if opts.layers.regrade_all {
        vec![
            ToneMapMode::LuptonAsinh,
            ToneMapMode::AcesFilmic,
            ToneMapMode::JwstInfrared,
            ToneMapMode::MonochromeBw,
        ]
    } else {
        vec![opts.tonemap]
    };
    let red_bits = hdr_red_sum(&img)?.to_bits();
    let mut entries = Vec::with_capacity(modes.len() * 2);
    for tm in modes {
        let tag = tonemap_tag(tm);
        let name = format!("{stem}_{tag}.ppm");
        let sha = write_hdr_ppm_p6_streaming_mode(&out_dir.join(&name), &img, bloom, tm)
            .map_err(|e| rt_err(format!("write '{name}' failed: {e}")))?;
        out_line(&format!(
            "REGRADE mode={tag} file={name} dims={}x{} sha256={sha}",
            img.width, img.height
        ));
        entries.push(ManifestEntry {
            filename: name,
            mode: format!("regrade-{tag}"),
            dims: (img.width, img.height),
            spp: 1,
            seed,
            ppm_sha256: sha,
            red_bits,
        });
        if img.width > 4_096 {
            let prev = format!("{stem}_{tag}_preview_4k.ppm");
            let (pw, ph, psha) = write_hdr_downsampled_preview_ppm_mode(
                &out_dir.join(&prev),
                &img,
                bloom,
                4_096,
                tm,
            )
            .map_err(|e| rt_err(format!("write preview '{prev}' failed: {e}")))?;
            out_line(&format!(
                "REGRADE_PREVIEW mode={tag} file={prev} dims={pw}x{ph} sha256={psha}"
            ));
            entries.push(ManifestEntry {
                filename: prev,
                mode: format!("regrade-{tag}-preview"),
                dims: (pw, ph),
                spp: 1,
                seed,
                ppm_sha256: psha,
                red_bits,
            });
        }
    }
    write_results_manifest(&out_dir.join("manifest_regrade.txt"), &entries)
        .map_err(|e| rt_err(format!("write manifest failed: {e}")))?;
    out_line(&format!(
        "done mode=regrade dims={}x{} sharpen={:.2} elapsed_s={:.2} out={}",
        img.width,
        img.height,
        opts.sharpen,
        t0.elapsed().as_secs_f64(),
        out_dir.display()
    ));
    Ok(())
}

/// Runs periodic-box 3D Sod (< 2.5%) and Sedov-Taylor (< 3%) hydro gates.
fn run_hydro_validate_mode(opts: &CliOptions) -> Result<(), AstroCliError> {
    use atome_astro_galaxy::periodic_hydro::{
        run_periodic_sedov_3d_gate, run_periodic_sod_3d_gate,
    };
    let sod = run_periodic_sod_3d_gate();
    out_line(&format!(
        "HYDRO_SOD n={} steps={} t={:.4} l1_rho={:.5} l1_p={:.5} status={}",
        sod.n_particles,
        sod.steps,
        sod.t_end,
        sod.l1_rho,
        sod.l1_pressure,
        if sod.passed { "PASS" } else { "FAIL" }
    ));
    let sedov = run_periodic_sedov_3d_gate(20);
    out_line(&format!(
        "HYDRO_SEDOV n={} r1={:.4}(ex={:.4}) r2={:.4}(ex={:.4}) exp={:.4} \
         dE={:.3e} status={}",
        sedov.n_particles,
        sedov.r1_meas,
        sedov.r1_exact,
        sedov.r2_meas,
        sedov.r2_exact,
        sedov.exponent,
        sedov.rel_energy_err,
        if sedov.passed { "PASS" } else { "FAIL" }
    ));
    if let Some(dir) = &opts.out_dir {
        fs::create_dir_all(dir).map_err(rt_err)?;
        let json = format!(
            "{{\n  \"sod\": {{\"n\":{},\"steps\":{},\"t\":{:.5},\"l1_rho\":{:.6},\
             \"l1_p\":{:.6},\"passed\":{}}},\n  \
             \"sedov\": {{\"n\":{},\"r1\":{:.6},\"r1_exact\":{:.6},\"r2\":{:.6},\
             \"r2_exact\":{:.6},\"exponent\":{:.6},\"rel_energy_err\":{:.6e},\
             \"passed\":{}}}\n}}\n",
            sod.n_particles,
            sod.steps,
            sod.t_end,
            sod.l1_rho,
            sod.l1_pressure,
            sod.passed,
            sedov.n_particles,
            sedov.r1_meas,
            sedov.r1_exact,
            sedov.r2_meas,
            sedov.r2_exact,
            sedov.exponent,
            sedov.rel_energy_err,
            sedov.passed,
        );
        fs::write(dir.join("hydro_validation.json"), json).map_err(rt_err)?;
    }
    if !sod.passed || !sedov.passed {
        return Err(AstroCliError::GateFailed(
            "periodic hydro validation gate failed".into(),
        ));
    }
    Ok(())
}

/// Runs all 4 galaxy quantitative external oracles (Oracles 3–6).
#[allow(
    clippy::too_many_lines,
    reason = "prints and writes CSV tables for all 4 galaxy quantitative oracles"
)]
fn run_verify_oracles_mode(opts: &CliOptions) -> Result<(), AstroCliError> {
    use std::fmt::Write as _;
    let rep = atome_astro_galaxy::oracles::run_galaxy_oracles().map_err(rt_err)?;
    for s in &rep.sod {
        out_line(&format!(
            "ORACLE_SOD m={} txr={} n={} l1_rho={:.5} l2_rho={:.5} \
             l1_p={:.5} l2_p={:.5} l1_v={:.5} status={}",
            s.m_side,
            s.tiles_x_r,
            s.n_particles,
            s.l1_rho,
            s.l2_rho,
            s.l1_pressure,
            s.l2_pressure,
            s.l1_vel,
            if s.passed { "PASS" } else { "FAIL" }
        ));
    }
    for s in &rep.sedov {
        out_line(&format!(
            "ORACLE_SEDOV n_side={} n={} r1={:.4}(ex={:.4}) r2={:.4}(ex={:.4}) \
             exp={:.4} dE={:.3e} l1_rho={:.4} l2_rho={:.4} l1_p={:.4} status={}",
            s.n_side,
            s.n_particles,
            s.r1_meas,
            s.r1_exact,
            s.r2_meas,
            s.r2_exact,
            s.exponent,
            s.rel_energy_err,
            s.l1_rho_profile,
            s.l2_rho_profile,
            s.l1_p_profile,
            if s.passed { "PASS" } else { "FAIL" }
        ));
    }
    for g in &rep.gravity_cdf {
        out_line(&format!(
            "ORACLE_GRAVITY_CDF solver={} theta={:.1} p50={:.3e} p90={:.3e} \
             p95={:.3e} p99={:.3e} max={:.3e} rms={:.3e}",
            g.solver, g.theta, g.p50, g.p90, g.p95, g.p99, g.max_err, g.rms_err
        ));
    }
    for c in &rep.ccm89 {
        out_line(&format!(
            "ORACLE_DUST_CCM89 band={} lam_um={:.3} a_av={:.4} ref={:.4} err={:.2e}",
            c.band, c.lambda_um, c.a_over_av, c.ref_a_over_av, c.abs_err
        ));
    }
    for p in &rep.pascucci {
        out_line(&format!(
            "ORACLE_DUST_PASCUCCI tau_mid={:.1} inc={:.1} tau_an={:.4} \
             tau_g={:.4} rel_tau={:.4} t_an={:.4} t_mc={:.4} abs_t={:.4}",
            p.tau_mid_v,
            p.inclination_deg,
            p.tau_analytic_v,
            p.tau_grid_v,
            p.rel_tau_err,
            p.trans_analytic,
            p.trans_mc,
            p.abs_trans_err
        ));
    }
    out_line(&format!(
        "ORACLE_GALAXY_SUMMARY sod_ok={} sod_ord={:.3} sedov_ok={} \
         grav_ok={} dust_ok={} status={}",
        rep.sod_ok,
        rep.sod_order_rho,
        rep.sedov_ok,
        rep.gravity_ok,
        rep.dust_ok,
        if rep.passed { "PASS" } else { "FAIL" }
    ));
    if let Some(dir) = &opts.out_dir {
        fs::create_dir_all(dir).map_err(rt_err)?;
        let mut sod_csv = String::from(
            "m_side,tiles_x_r,n_particles,steps,t_end,l1_rho,l2_rho,\
             l1_pressure,l2_pressure,l1_vel,passed\n",
        );
        for s in &rep.sod {
            let _ = writeln!(
                sod_csv,
                "{},{},{},{},{:.5},{:.6},{:.6},{:.6},{:.6},{:.6},{}",
                s.m_side,
                s.tiles_x_r,
                s.n_particles,
                s.steps,
                s.t_end,
                s.l1_rho,
                s.l2_rho,
                s.l1_pressure,
                s.l2_pressure,
                s.l1_vel,
                s.passed
            );
        }
        fs::write(dir.join("oracle_sod_convergence.csv"), sod_csv).map_err(rt_err)?;

        let mut sed_csv = String::from(
            "n_side,n_particles,r1_meas,r1_exact,r2_meas,r2_exact,exponent,\
             rel_energy_err,l1_rho_profile,l2_rho_profile,l1_p_profile,passed\n",
        );
        for s in &rep.sedov {
            let _ = writeln!(
                sed_csv,
                "{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6e},{:.6},{:.6},{:.6},{}",
                s.n_side,
                s.n_particles,
                s.r1_meas,
                s.r1_exact,
                s.r2_meas,
                s.r2_exact,
                s.exponent,
                s.rel_energy_err,
                s.l1_rho_profile,
                s.l2_rho_profile,
                s.l1_p_profile,
                s.passed
            );
        }
        fs::write(dir.join("oracle_sedov_convergence.csv"), sed_csv).map_err(rt_err)?;

        let mut g_csv =
            String::from("solver,theta,n_particles,p50,p90,p95,p99,max_err,rms_err\n");
        for g in &rep.gravity_cdf {
            let _ = writeln!(
                g_csv,
                "{},{:.2},{},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e}",
                g.solver,
                g.theta,
                g.n_particles,
                g.p50,
                g.p90,
                g.p95,
                g.p99,
                g.max_err,
                g.rms_err
            );
        }
        fs::write(dir.join("oracle_gravity_cdf.csv"), g_csv).map_err(rt_err)?;

        let mut d_csv = String::from(
            "tau_mid_v,inclination_deg,tau_analytic_v,tau_grid_v,\
             trans_analytic,trans_mc,rel_tau_err,abs_trans_err,hg_scat_flux\n",
        );
        for p in &rep.pascucci {
            let _ = writeln!(
                d_csv,
                "{:.2},{:.2},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6e}",
                p.tau_mid_v,
                p.inclination_deg,
                p.tau_analytic_v,
                p.tau_grid_v,
                p.trans_analytic,
                p.trans_mc,
                p.rel_tau_err,
                p.abs_trans_err,
                p.hg_scat_flux
            );
        }
        fs::write(dir.join("oracle_dust_pascucci.csv"), d_csv).map_err(rt_err)?;
    }
    if !rep.passed {
        return Err(AstroCliError::GateFailed(
            "galaxy quantitative oracle suite failed".into(),
        ));
    }
    Ok(())
}

/// Binary entry point returning structured exit codes.
fn main() -> ExitCode {
    let raw_args: Vec<String> = env::args().skip(1).collect();
    let (log_cfg, rest_args) = match parse_global_log_args(&raw_args) {
        Ok(pair) => pair,
        Err(err) => return report_and_exit(&err),
    };
    if let Err(err) = init_logging(&log_cfg) {
        return report_and_exit(&err);
    }
    let opts = match parse_args(&rest_args) {
        Ok(Some(o)) => o,
        Ok(None) => {
            out_line(usage_text());
            return ExitCode::SUCCESS;
        }
        Err(err) => return report_and_exit(&err),
    };
    let result = match opts.mode {
        Mode::Parity => run_parity_mode(&opts),
        Mode::LbvhSphParity => run_lbvh_sph_parity(),
        Mode::LbvhBuildParity => run_lbvh_build_parity(),
        Mode::VolrtParity => run_volrt_parity(),
        Mode::Bench => run_galaxy_bench_mode(&opts),
        Mode::Regrade => run_regrade_mode(&opts),
        Mode::HydroValidate => run_hydro_validate_mode(&opts),
        Mode::VerifyOracles => run_verify_oracles_mode(&opts),
        Mode::Imax | Mode::MergerImax => run_imax_mode(&opts),
        Mode::Spiral
        | Mode::Merger
        | Mode::GrandDesign
        | Mode::Antennae
        | Mode::Sombrero
        | Mode::Cartwheel
        | Mode::BarredSpiral
        | Mode::Elliptical
        | Mode::Lenticular
        | Mode::Irregular
        | Mode::Starburst
        | Mode::PolarRing
        | Mode::CentaurusA
        | Mode::Seyfert1
        | Mode::Seyfert2
        | Mode::Quasar
        | Mode::LensedCluster
        | Mode::Hero
        | Mode::Plummer
        | Mode::Snapshot => {
            if opts.layers.imax {
                run_imax_mode(&opts)
            } else {
                run_visual_mode(&opts)
            }
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => report_and_exit(&err),
    }
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_ok(items: &[String]) -> Result<CliOptions, String> {
        parse_args(items)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| "unexpected --help".to_owned())
    }

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn parses_defaults_to_parity() -> Result<(), String> {
        let opts = parse_ok(&[])?;
        assert_eq!(opts.mode, Mode::Parity);
        assert_eq!(opts.frames, 1);
        assert!(!opts.layers.bloom);
        assert!(!opts.layers.show_dm);
        assert!(!opts.layers.no_bg);
        assert!(!opts.exec.gpu);
        assert!(!opts.exec.resume);
        Ok(())
    }

    #[test]
    fn parses_visual_flags_and_hex_seed() -> Result<(), String> {
        let parsed = parse_ok(&args(&[
            "--mode",
            "merger",
            "--particles",
            "2048",
            "--steps",
            "180",
            "--dt",
            "0.01",
            "--softening",
            "0.05",
            "--theta",
            "0.6",
            "--solver",
            "tree",
            "--frames",
            "4",
            "--width",
            "640",
            "--height",
            "480",
            "--cam-dist",
            "32.0",
            "--cam-el",
            "0.4",
            "--cam-az",
            "1.1",
            "--fov",
            "0.8",
            "--exposure",
            "1.25",
            "--show-dm",
            "--no-bg",
            "--bloom",
            "--resume",
            "--seed",
            "0xDEADBEEF",
            "--out-dir",
            "/tmp/test_galaxy_out",
        ]))?;
        assert_eq!(parsed.mode, Mode::Merger);
        assert_eq!(parsed.particles, Some(2_048));
        assert_eq!(parsed.steps, Some(180));
        assert_eq!(parsed.solver, Some(SolverKind::Tree));
        assert_eq!(parsed.frames, 4);
        assert!(parsed.layers.show_dm);
        assert!(parsed.layers.no_bg);
        assert!(parsed.layers.bloom);
        assert!(parsed.exec.resume);
        assert_eq!(parsed.seed, Some(0xDEAD_BEEF));

        let hero = parse_ok(&args(&["--mode", "hero"]))?;
        assert_eq!(hero.mode, Mode::Hero);
        assert_eq!((hero.width, hero.height), (3_840, 2_160));
        assert!(hero.layers.bloom);

        let imax = parse_ok(&args(&["--mode", "imax"]))?;
        assert_eq!(imax.mode, Mode::Imax);
        assert_eq!((imax.width, imax.height), (18_000, 12_588));
        assert!(imax.layers.bloom);

        let mimax = parse_ok(&args(&[
            "--mode",
            "merger-imax",
            "--tile-height",
            "256",
            "--tonemap",
            "aces",
            "--dual-tonemap",
        ]))?;
        assert_eq!(mimax.mode, Mode::MergerImax);
        assert_eq!(mimax.tile_height, Some(256));
        assert_eq!(mimax.tonemap, ToneMapMode::AcesFilmic);
        assert!(mimax.layers.dual_tonemap);
        Ok(())
    }

    #[test]
    fn parses_jwst_bw_and_regrade_flags() -> Result<(), String> {
        let jwst = parse_ok(&args(&[
            "--mode",
            "grand-design",
            "--tonemap",
            "jwst",
            "--save-hdr",
        ]))?;
        assert_eq!(jwst.tonemap, ToneMapMode::JwstInfrared);
        assert!(jwst.layers.save_hdr);

        let bw = parse_ok(&args(&["--mode", "sombrero", "--tonemap", "bw"]))?;
        assert_eq!(bw.tonemap, ToneMapMode::MonochromeBw);

        let reg = parse_ok(&args(&[
            "--mode",
            "regrade",
            "--in-hdr",
            "/tmp/fake.hdrf32",
            "--tonemap",
            "all",
            "--bloom",
        ]))?;
        assert_eq!(reg.mode, Mode::Regrade);
        assert!(reg.layers.regrade_all);
        assert!(reg.layers.bloom);
        assert_eq!(reg.in_hdr, Some(PathBuf::from("/tmp/fake.hdrf32")));

        let gal_all = parse_ok(&args(&["--mode", "barred-spiral", "--tonemap", "all"]))?;
        assert!(gal_all.layers.regrade_all);
        let gal_imax_all = parse_ok(&args(&[
            "--mode",
            "barred-spiral",
            "--imax",
            "--tonemap",
            "all",
        ]))?;
        assert!(gal_imax_all.layers.regrade_all);
        assert!(parse_args(&args(&["--mode", "parity", "--tonemap", "all"])).is_err());
        Ok(())
    }

    #[test]
    fn parses_telescope_and_sharpen_flags() -> Result<(), String> {
        let tele = parse_ok(&args(&[
            "--mode",
            "regrade",
            "--in-hdr",
            "/tmp/fake.hdrf32",
            "--bloom",
            "--telescope",
        ]))?;
        assert!((tele.sharpen - 1.0).abs() < 1.0e-12);
        assert!(tele.layers.bloom);

        let tele_nobloom = parse_ok(&args(&[
            "--mode",
            "regrade",
            "--in-hdr",
            "/tmp/fake.hdrf32",
            "--telescope",
        ]))?;
        assert!((tele_nobloom.sharpen - 1.0).abs() < 1.0e-12);
        assert!(!tele_nobloom.layers.bloom);

        let custom = parse_ok(&args(&[
            "--mode",
            "regrade",
            "--in-hdr",
            "/tmp/fake.hdrf32",
            "--sharpen",
            "1.4",
            "--telescope",
        ]))?;
        assert!((custom.sharpen - 1.4).abs() < 1.0e-12);

        assert!(
            parse_args(&args(&[
                "--mode",
                "regrade",
                "--in-hdr",
                "/tmp/x",
                "--sharpen",
                "-0.1"
            ]))
            .is_err()
        );
        assert!(
            parse_args(&args(&[
                "--mode",
                "regrade",
                "--in-hdr",
                "/tmp/x",
                "--sharpen",
                "3.5"
            ]))
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn sombrero_and_antennae_use_cold_ism_and_epoch_scaled_dt() -> Result<(), String> {
        let som_360 = parse_ok(&args(&["--mode", "sombrero", "--steps", "360"]))?;
        assert!((som_360.dt - 1.8 / 360.0).abs() < 1.0e-12);
        assert!((som_360.cam_el - 0.115).abs() < 1.0e-12);
        let som_sph = sph_params_for_mode(Mode::Sombrero);
        assert!(som_sph.t_warm < 1.0e-3 && som_sph.h_min >= 0.10);

        let ant_360 = parse_ok(&args(&["--mode", "antennae", "--steps", "360"]))?;
        assert!((ant_360.dt - 28.0 / 360.0).abs() < 1.0e-12);
        assert!(ant_360.dt <= 0.080);
        assert!((ant_360.cam_dist - 48.0).abs() < 1.0e-12);
        let ant_sph = sph_params_for_mode(Mode::Antennae);
        assert!(ant_sph.t_warm < 1.0e-2 && ant_sph.h_min >= 0.10);

        // Parity mode preserves untouched SphParams::default().
        assert_eq!(sph_params_for_mode(Mode::Parity), SphParams::default());
        Ok(())
    }

    #[test]
    fn parses_all_11_new_galaxy_catalog_modes_and_flags() -> Result<(), String> {
        let modes = [
            ("barred-spiral", Mode::BarredSpiral),
            ("elliptical", Mode::Elliptical),
            ("lenticular", Mode::Lenticular),
            ("irregular", Mode::Irregular),
            ("starburst", Mode::Starburst),
            ("polar-ring", Mode::PolarRing),
            ("centaurus-a", Mode::CentaurusA),
            ("seyfert1", Mode::Seyfert1),
            ("seyfert2", Mode::Seyfert2),
            ("quasar", Mode::Quasar),
            ("lensed-cluster", Mode::LensedCluster),
        ];
        for (name, expected) in modes {
            let opts = parse_ok(&args(&["--mode", name]))?;
            assert_eq!(opts.mode, expected);
        }
        let custom = parse_ok(&args(&[
            "--mode",
            "quasar",
            "--ellipticity",
            "0.5",
            "--no-dust-lane",
            "--agn-type",
            "seyfert2",
            "--radio-quiet",
        ]))?;
        assert!((custom.ellipticity - 0.5).abs() < 1.0e-12);
        assert!(!custom.dust_lane);
        assert_eq!(custom.agn_type.as_deref(), Some("seyfert2"));
        assert!(!custom.radio_loud);
        assert!(
            parse_args(&args(&["--mode", "elliptical", "--ellipticity", "0.9"])).is_err()
        );
        assert!(
            parse_args(&args(&["--mode", "quasar", "--agn-type", "invalid"])).is_err()
        );
        Ok(())
    }

    #[test]
    fn rejects_invalid_flags_and_bounds() {
        assert!(parse_args(&args(&["--mode", "invalid"])).is_err());
        assert!(parse_args(&args(&["--solver", "fast"])).is_err());
        assert!(parse_args(&args(&["--particles", "0"])).is_err());
        assert!(parse_args(&args(&["--width", "0"])).is_err());
        assert!(parse_args(&args(&["--frames", "0"])).is_err());
        assert!(parse_args(&args(&["--dt", "-0.1"])).is_err());
        assert!(parse_args(&args(&["--fov", "3.0"])).is_err());
        assert!(parse_args(&args(&["--seed", "not_a_number"])).is_err());
        assert!(parse_args(&args(&["--unknown"])).is_err());
    }
}
