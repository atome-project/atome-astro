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

use atome_astro_galaxy::gravity::compute_conservation;
use atome_astro_galaxy::hubble::{render_galaxy_hubble_hdr, render_galaxy_hubble_tile};
use atome_astro_galaxy::ic::{
    GalaxyIcConfig, GalaxyPreset, generate_galaxy, generate_parity_cluster,
};
use atome_astro_galaxy::integrator::{advance_steps, initialize_accel, simulate_steps};
use atome_astro_galaxy::reduce::canonical_reduce_f64;
use atome_astro_galaxy::render::GalaxyCamera;
use atome_astro_galaxy::types::{ConservationReport, GalaxyState, SimParams, SolverKind};
use atome_astro_rt::ppm::{
    HdrImage, ManifestEntry, ToneMapMode, write_hdr_downsampled_preview_ppm_mode,
    write_hdr_ppm_p6_streaming_mode, write_results_manifest,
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
const DEFAULT_BLOOM_STRENGTH: f64 = 0.55;

/// Default true 1.43:1 IMAX 18K width (pixels).
const IMAX_DEFAULT_WIDTH: usize = 18_000;

/// Default true 1.43:1 IMAX 18K height (pixels).
const IMAX_DEFAULT_HEIGHT: usize = 12_588;

/// Default strip height for memory-bounded tiled IMAX stills.
const AUTO_TILE_HEIGHT: usize = 512;

/// Magic prefix for resumable `.hdrf32` galaxy tile checkpoints.
const TILE_MAGIC: &[u8; 8] = b"ATOMGF32";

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
    Spiral,
    Merger,
    Hero,
    Imax,
    MergerImax,
    Plummer,
    Snapshot,
}

impl Mode {
    fn label(self) -> &'static str {
        match self {
            Self::Parity => "parity",
            Self::Spiral => "spiral",
            Self::Merger => "merger",
            Self::Hero => "galaxy_hero",
            Self::Imax => "galaxy_imax",
            Self::MergerImax => "merger_imax",
            Self::Plummer => "plummer",
            Self::Snapshot => "snapshot",
        }
    }

    fn preset(self) -> GalaxyPreset {
        match self {
            Self::Merger | Self::MergerImax => GalaxyPreset::MajorMerger,
            Self::Plummer => GalaxyPreset::PlummerSphere,
            Self::Parity | Self::Spiral | Self::Hero | Self::Imax | Self::Snapshot => {
                GalaxyPreset::IsolatedSpiral
            }
        }
    }

    fn default_steps(self) -> u32 {
        match self {
            Self::Parity => PARITY_DEFAULT_STEPS,
            Self::Snapshot => 0,
            Self::Spiral | Self::Hero | Self::Imax | Self::Plummer => 120,
            Self::Merger | Self::MergerImax => 240,
        }
    }
}

/// Visual rendering layer and post-processing toggles.
#[derive(Debug, Clone, Copy, Default)]
struct LayerFlags {
    show_dm: bool,
    no_bg: bool,
    bloom: bool,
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
    tonemap: ToneMapMode,
    layers: LayerFlags,
    exec: ExecFlags,
    seed: Option<u64>,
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
            tonemap: ToneMapMode::LuptonAsinh,
            layers: LayerFlags {
                show_dm: cam.show_dark_matter,
                no_bg: false,
                bloom: false,
            },
            exec: ExecFlags::default(),
            seed: None,
            out_dir: None,
        }
    }
}

/// Parses a decimal or `0x`-prefixed hexadecimal `u64` seed.
fn parse_u64_seed(raw: &str) -> Result<u64, String> {
    if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).map_err(|e| format!("invalid hex seed '{raw}': {e}"))
    } else {
        raw.parse::<u64>()
            .map_err(|e| format!("invalid seed '{raw}': {e}"))
    }
}

/// Returns the argument value following a flag at iterator position.
fn next_arg(args: &[String], idx: &mut usize, flag: &str) -> Result<String, String> {
    *idx += 1;
    args.get(*idx)
        .cloned()
        .ok_or_else(|| format!("missing value for {flag}"))
}

/// Parses a `usize` flag value.
fn parse_usize(val: &str, flag: &str) -> Result<usize, String> {
    val.parse::<usize>()
        .map_err(|e| format!("invalid {flag} value '{val}': {e}"))
}

/// Parses a `u32` flag value.
fn parse_u32(val: &str, flag: &str) -> Result<u32, String> {
    val.parse::<u32>()
        .map_err(|e| format!("invalid {flag} value '{val}': {e}"))
}

/// Parses a finite `f64` flag value.
fn parse_f64(val: &str, flag: &str) -> Result<f64, String> {
    let parsed = val
        .parse::<f64>()
        .map_err(|e| format!("invalid {flag} value '{val}': {e}"))?;
    if !parsed.is_finite() {
        return Err(format!("{flag} must be finite, got '{val}'"));
    }
    Ok(parsed)
}

/// Parses `--mode` text into [`Mode`].
fn parse_mode(val: &str) -> Result<Mode, String> {
    match val {
        "parity" => Ok(Mode::Parity),
        "spiral" => Ok(Mode::Spiral),
        "merger" => Ok(Mode::Merger),
        "hero" => Ok(Mode::Hero),
        "imax" => Ok(Mode::Imax),
        "merger-imax" => Ok(Mode::MergerImax),
        "plummer" => Ok(Mode::Plummer),
        "snapshot" => Ok(Mode::Snapshot),
        _ => Err(format!(
            "unknown --mode '{val}' (expected \
             parity|spiral|merger|hero|imax|merger-imax|plummer|snapshot)"
        )),
    }
}

/// Parses `--solver` text into [`SolverKind`].
fn parse_solver(val: &str) -> Result<SolverKind, String> {
    match val {
        "direct" => Ok(SolverKind::Direct),
        "tree" => Ok(SolverKind::Tree),
        _ => Err(format!("unknown --solver '{val}' (expected direct|tree)")),
    }
}

/// Parses CLI arguments into validated [`CliOptions`].
fn parse_args(args: &[String]) -> Result<CliOptions, String> {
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
            "--dt" => opts.dt = parse_f64(&next_arg(args, &mut i, flag)?, flag)?,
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
                    return Err("--tile-height must be positive".into());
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
                opts.tonemap = match raw.as_str() {
                    "asinh" => ToneMapMode::LuptonAsinh,
                    "aces" => ToneMapMode::AcesFilmic,
                    _ => {
                        return Err(format!(
                            "unknown --tonemap '{raw}' (expected asinh|aces)"
                        ));
                    }
                };
            }
            "--show-dm" => opts.layers.show_dm = true,
            "--no-bg" => opts.layers.no_bg = true,
            "--bloom" => opts.layers.bloom = true,
            "--gpu" => opts.exec.gpu = true,
            "--resume" => opts.exec.resume = true,
            "--seed" => opts.seed = Some(parse_u64_seed(&next_arg(args, &mut i, flag)?)?),
            "--out-dir" => {
                opts.out_dir = Some(PathBuf::from(next_arg(args, &mut i, flag)?));
            }
            "--help" | "-h" => return Err(usage_text().to_owned()),
            other => {
                return Err(format!("unknown argument '{other}'\n\n{}", usage_text()));
            }
        }
        i += 1;
    }
    apply_mode_defaults(&mut opts);
    validate_options(&opts)?;
    Ok(opts)
}

/// Applies Hubble/IMAX framing defaults unless explicitly overridden on CLI.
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
        Mode::Spiral => {
            if !opts.cam_dist_set {
                opts.cam_dist = 25.0;
            }
            if !opts.cam_el_set {
                opts.cam_el = 1.10;
            }
        }
        Mode::Parity | Mode::Merger | Mode::Plummer | Mode::Snapshot => {}
    }
}

/// Validates numeric bounds on parsed [`CliOptions`].
fn validate_options(opts: &CliOptions) -> Result<(), String> {
    if opts.width == 0 || opts.height == 0 {
        return Err("--width and --height must be positive".into());
    }
    if opts.frames == 0 {
        return Err("--frames must be positive".into());
    }
    if let Some(n) = opts.particles
        && n == 0
    {
        return Err("--particles must be positive".into());
    }
    if opts.dt <= 0.0 {
        return Err("--dt must be positive".into());
    }
    if opts.softening <= 0.0 {
        return Err("--softening must be positive".into());
    }
    if opts.theta < 0.0 {
        return Err("--theta must be non-negative".into());
    }
    if opts.cam_dist <= 0.1 {
        return Err("--cam-dist must be > 0.1".into());
    }
    if opts.fov <= 0.05 || opts.fov >= 2.8 {
        return Err("--fov must lie in (0.05, 2.8)".into());
    }
    if opts.exposure < 0.0 {
        return Err("--exposure must be non-negative".into());
    }
    Ok(())
}

/// Returns concise CLI usage documentation.
fn usage_text() -> &'static str {
    "Usage: atome-galaxy [--mode parity|spiral|merger|hero|imax|merger-imax|\
     plummer|snapshot]\n\
     \x20 [--particles N] [--steps N] [--dt F] [--softening F] [--theta F]\n\
     \x20 [--solver direct|tree] [--frames N] [--width N] [--height N]\n\
     \x20 [--tile-height N] [--tonemap asinh|aces]\n\
     \x20 [--cam-dist F] [--cam-el F] [--cam-az F] [--fov F] [--exposure F]\n\
     \x20 [--show-dm] [--no-bg] [--bloom] [--gpu] [--resume]\n\
     \x20 [--seed HEX|DEC] [--out-dir DIR]"
}

// - execution section                                                                - //

/// Computes a canonical red-channel sum across an HDR image.
fn hdr_red_sum(img: &atome_astro_rt::ppm::HdrImage) -> Result<f64, String> {
    let mut reds = Vec::with_capacity(img.rgb_f32.len());
    for px in &img.rgb_f32 {
        reds.push(f64::from(px[0]));
    }
    canonical_reduce_f64(&reds).map_err(|e| format!("canonical red reduce failed: {e}"))
}

/// Prints a line to stdout.
#[expect(
    clippy::print_stdout,
    reason = "CLI binary reports parity digests and telemetry on stdout"
)]
fn out_line(msg: &str) {
    println!("{msg}");
}

/// Prints an error line to stderr.
#[expect(
    clippy::print_stderr,
    reason = "CLI binary reports usage and runtime errors on stderr"
)]
fn err_line(msg: &str) {
    eprintln!("{msg}");
}

/// Persistent GPU visual-mode session keeping particle state on device.
#[cfg(feature = "cuda")]
struct GpuVisualSession {
    rt: atome_mc_cuda::driver::CudaRuntime,
    solver: atome_astro_galaxy::gpu::GpuGalaxySolver,
}

#[cfg(feature = "cuda")]
impl GpuVisualSession {
    fn new(state: &GalaxyState, params: &SimParams) -> Result<Self, String> {
        use atome_astro_galaxy::gpu::GpuGalaxySolver;
        use atome_mc_cuda::driver::{CudaRuntime, PtxDiskCache};

        let rt =
            CudaRuntime::try_init(0).map_err(|e| format!("CUDA init failed: {e}"))?;
        let cache = PtxDiskCache::from_env_or_temp("atome_astro_galaxy_cli");
        let mut solver =
            GpuGalaxySolver::new(&rt, &cache).map_err(|e| format!("solver init: {e}"))?;
        solver
            .upload_state(&rt, state)
            .map_err(|e| format!("GPU upload: {e}"))?;
        solver
            .initialize_accel(&rt, params)
            .map_err(|e| format!("GPU init accel: {e}"))?;
        Ok(Self { rt, solver })
    }

    fn advance_and_download(
        session: &mut Self,
        state: &mut GalaxyState,
        params: &SimParams,
        steps: u32,
    ) -> Result<ConservationReport, String> {
        let _energy = session
            .solver
            .step_kdk_n(&session.rt, params, steps)
            .map_err(|e| format!("GPU step_kdk_n: {e}"))?;
        session
            .solver
            .download_state(&session.rt, state)
            .map_err(|e| format!("GPU download: {e}"))?;
        state.time += f64::from(steps) * params.dt;
        compute_conservation(state).map_err(|e| format!("conservation failed: {e}"))
    }
}

/// Stub GPU visual-mode session when compiled without `--features cuda`.
#[cfg(not(feature = "cuda"))]
struct GpuVisualSession;

#[cfg(not(feature = "cuda"))]
impl GpuVisualSession {
    fn new(_state: &GalaxyState, _params: &SimParams) -> Result<Self, String> {
        Err("--gpu requires compiling with `--features cuda`".into())
    }

    fn advance_and_download(
        _session: &mut Self,
        _state: &mut GalaxyState,
        _params: &SimParams,
        _steps: u32,
    ) -> Result<ConservationReport, String> {
        Err("--gpu requires compiling with `--features cuda`".into())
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
) -> Result<(), String> {
    use atome_astro_galaxy::gpu::GpuGalaxySolver;
    use atome_mc_cuda::driver::{CudaRuntime, PtxDiskCache};

    let rt = CudaRuntime::try_init(0).map_err(|e| format!("CUDA init failed: {e}"))?;
    let cache = PtxDiskCache::from_env_or_temp("atome_astro_galaxy_cli");
    let mut solver =
        GpuGalaxySolver::new(&rt, &cache).map_err(|e| format!("solver init: {e}"))?;
    let mut gpu_state =
        generate_parity_cluster(n, seed).map_err(|e| format!("parity IC: {e}"))?;

    let t0 = Instant::now();
    solver
        .upload_state(&rt, &gpu_state)
        .map_err(|e| format!("GPU upload: {e}"))?;
    solver
        .initialize_accel(&rt, params)
        .map_err(|e| format!("GPU init accel: {e}"))?;
    let gpu_energy = if steps > 0 {
        solver
            .step_kdk_n(&rt, params, steps)
            .map_err(|e| format!("GPU step_kdk_n: {e}"))?
    } else {
        let rep =
            compute_conservation(&gpu_state).map_err(|e| format!("conservation: {e}"))?;
        rep.total_energy
    };
    solver
        .download_state(&rt, &mut gpu_state)
        .map_err(|e| format!("GPU download: {e}"))?;
    let gpu_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    let gpu_pos_sum =
        canonical_reduce_f64(&gpu_state.x).map_err(|e| format!("GPU pos reduce: {e}"))?;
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
        return Err(format!(
            "GPU parity mismatch: max_abs_diff={max_abs_diff:.3e} > 1.0e-12"
        ));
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
) -> Result<(), String> {
    Err("--gpu requires compiling with `--features cuda`".into())
}

/// Executes `--mode parity` and emits bit-exact energy and position digests.
fn run_parity_mode(opts: &CliOptions) -> Result<(), String> {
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
    let mut state =
        generate_parity_cluster(n, seed).map_err(|e| format!("parity IC failed: {e}"))?;
    let report = simulate_steps(&mut state, &params, SolverKind::Direct, steps)
        .map_err(|e| format!("simulate_steps failed: {e}"))?;
    let pos_sum =
        canonical_reduce_f64(&state.x).map_err(|e| format!("pos reduce failed: {e}"))?;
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
fn file_sha256_hex(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path)
        .map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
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

/// Advances simulation state by `delta_steps` on CPU (`advance_steps`) or GPU.
fn step_visual_state(
    state: &mut GalaxyState,
    ctx: &VisualContext<'_>,
    gpu_session: &mut Option<GpuVisualSession>,
    delta_steps: u32,
) -> Result<Option<ConservationReport>, String> {
    if delta_steps == 0 {
        return Ok(None);
    }
    let rep = if let Some(gpu) = gpu_session.as_mut() {
        GpuVisualSession::advance_and_download(gpu, state, &ctx.params, delta_steps)?
    } else {
        advance_steps(state, &ctx.params, ctx.solver, delta_steps)
            .map_err(|e| format!("advance_steps failed: {e}"))?
    };
    Ok(Some(rep))
}

/// Renders one frame (or resumes existing PPM), prints telemetry, and builds manifest.
fn render_and_record_frame(
    state: &GalaxyState,
    ctx: &VisualContext<'_>,
    frame_idx: u32,
    rep: &ConservationReport,
) -> Result<ManifestEntry, String> {
    let opts = ctx.opts;
    let filename = if opts.frames == 1 {
        format!("{}.ppm", opts.mode.label())
    } else {
        format!("galaxy_{frame_idx:04}.ppm")
    };
    let path = ctx.out_dir.join(&filename);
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
    };

    let (sha, red_sum) = if opts.exec.resume && path.exists() {
        (file_sha256_hex(&path)?, 0.0)
    } else {
        let hdr = render_galaxy_hubble_hdr(state, &cam, ctx.seed)
            .map_err(|e| format!("render failed: {e}"))?;
        let red = hdr_red_sum(&hdr)?;
        let digest = write_hdr_ppm_p6_streaming_mode(
            &path,
            &hdr,
            ctx.bloom_strength,
            opts.tonemap,
        )
        .map_err(|e| format!("write PPM '{}' failed: {e}", path.display()))?;
        (digest, red)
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

    Ok(ManifestEntry {
        filename,
        mode: opts.mode.label().to_owned(),
        dims: (opts.width, opts.height),
        spp: 1,
        seed: ctx.seed,
        ppm_sha256: sha,
        red_bits: red_sum.to_bits(),
    })
}

/// Executes `spiral`, `merger`, `plummer`, or `snapshot` rendering modes.
fn run_visual_mode(opts: &CliOptions) -> Result<(), String> {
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
    fs::create_dir_all(&out_dir)
        .map_err(|e| format!("create out_dir '{}' failed: {e}", out_dir.display()))?;

    let t_start = Instant::now();
    let cfg = GalaxyIcConfig {
        preset: opts.mode.preset(),
        n_particles: n,
        seed,
    };
    let mut state =
        generate_galaxy(&cfg).map_err(|e| format!("generate_galaxy failed: {e}"))?;
    let mut gpu_session = if opts.exec.gpu {
        Some(GpuVisualSession::new(&state, &params)?)
    } else {
        initialize_accel(&mut state, &params, solver)
            .map_err(|e| format!("init accel failed: {e}"))?;
        None
    };
    let mut last_rep = compute_conservation(&state)
        .map_err(|e| format!("initial conservation failed: {e}"))?;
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
    for frame_idx in 0..opts.frames {
        let target = if opts.frames == 1 {
            total_steps
        } else {
            let num = u64::from(total_steps) * u64::from(frame_idx + 1);
            u32::try_from(num / u64::from(opts.frames)).unwrap_or(total_steps)
        };
        let delta = target.saturating_sub(steps_done);
        if let Some(rep) = step_visual_state(&mut state, &ctx, &mut gpu_session, delta)? {
            last_rep = rep;
            steps_done = target;
        }
        entries.push(render_and_record_frame(&state, &ctx, frame_idx, &last_rep)?);
    }

    write_results_manifest(&ctx.out_dir.join("manifest.txt"), &entries)
        .map_err(|e| format!("write manifest failed: {e}"))?;
    let backend = if gpu_session.is_some() {
        "cuda"
    } else {
        match solver {
            SolverKind::Direct => "direct",
            SolverKind::Tree => "tree",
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
) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let tmp = path.with_extension("hdrf32.tmp");
    let file = File::create(&tmp).map_err(|e| e.to_string())?;
    let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, file);
    writer.write_all(hdr).map_err(|e| e.to_string())?;
    for px in src_slice {
        writer
            .write_all(&px[0].to_le_bytes())
            .map_err(|e| e.to_string())?;
        writer
            .write_all(&px[1].to_le_bytes())
            .map_err(|e| e.to_string())?;
        writer
            .write_all(&px[2].to_le_bytes())
            .map_err(|e| e.to_string())?;
    }
    writer.flush().map_err(|e| e.to_string())?;
    drop(writer);
    fs::rename(&tmp, path).map_err(|e| e.to_string())
}

/// Executes resumable tiled 18K IMAX Hubble rendering (`imax` or `merger-imax`).
#[expect(
    clippy::too_many_lines,
    reason = "sequential tile loop, resume checkpointing, bloom, preview, and manifest"
)]
fn run_imax_mode(opts: &CliOptions) -> Result<(), String> {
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
    fs::create_dir_all(&out_dir)
        .map_err(|e| format!("create out_dir '{}' failed: {e}", out_dir.display()))?;

    let mut state = generate_galaxy(&GalaxyIcConfig {
        preset: opts.mode.preset(),
        n_particles: n,
        seed,
    })
    .map_err(|e| format!("generate_galaxy failed: {e}"))?;
    let rep = if opts.exec.gpu {
        let mut gpu = GpuVisualSession::new(&state, &params)?;
        GpuVisualSession::advance_and_download(
            &mut gpu,
            &mut state,
            &params,
            total_steps,
        )?
    } else {
        initialize_accel(&mut state, &params, solver)
            .map_err(|e| format!("init accel failed: {e}"))?;
        advance_steps(&mut state, &params, solver, total_steps)
            .map_err(|e| format!("advance_steps failed: {e}"))?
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
        let tile = render_galaxy_hubble_tile(&state, &cam, seed, row_start, th)
            .map_err(|e| format!("render tile failed: {e}"))?;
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
    let out_name = format!("{}_18k.ppm", opts.mode.label());
    let red_bits = hdr_red_sum(&img)?.to_bits();
    let sha = write_hdr_ppm_p6_streaming_mode(
        &out_dir.join(&out_name),
        &img,
        bloom_strength,
        opts.tonemap,
    )
    .map_err(|e| format!("write PPM failed: {e}"))?;
    out_line(&format!(
        "{label} dims={}x{} n={n} steps={total_steps} virial={:.3} \
         elapsed_s={:.2} red_bits=0x{red_bits:016x} sha256={sha}",
        cam.width,
        cam.height,
        rep.virial_ratio,
        t_total.elapsed().as_secs_f64()
    ));
    let mut entries = vec![ManifestEntry {
        filename: out_name,
        mode: opts.mode.label().to_owned(),
        dims: (cam.width, cam.height),
        spp: 1,
        seed,
        ppm_sha256: sha,
        red_bits,
    }];
    if cam.width > 4_096 {
        let prev_name = format!("{}_preview_4k.ppm", opts.mode.label());
        let (pw, ph, psha) = write_hdr_downsampled_preview_ppm_mode(
            &out_dir.join(&prev_name),
            &img,
            bloom_strength,
            4_096,
            opts.tonemap,
        )
        .map_err(|e| format!("write preview PPM failed: {e}"))?;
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
    write_results_manifest(&out_dir.join("manifest.txt"), &entries)
        .map_err(|e| format!("write manifest failed: {e}"))?;
    Ok(())
}

/// Binary entry point returning structured exit codes.
fn main() -> ExitCode {
    let raw_args: Vec<String> = env::args().skip(1).collect();
    let opts = match parse_args(&raw_args) {
        Ok(o) => o,
        Err(msg) => {
            err_line(&msg);
            return ExitCode::FAILURE;
        }
    };
    let result = match opts.mode {
        Mode::Parity => run_parity_mode(&opts),
        Mode::Imax | Mode::MergerImax => run_imax_mode(&opts),
        Mode::Spiral | Mode::Merger | Mode::Hero | Mode::Plummer | Mode::Snapshot => {
            run_visual_mode(&opts)
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            err_line(&format!("error: {msg}"));
            ExitCode::FAILURE
        }
    }
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn parses_defaults_to_parity() -> Result<(), String> {
        let opts = parse_args(&[])?;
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
        let parsed = parse_args(&args(&[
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

        let hero = parse_args(&args(&["--mode", "hero"]))?;
        assert_eq!(hero.mode, Mode::Hero);
        assert_eq!((hero.width, hero.height), (3_840, 2_160));
        assert!(hero.layers.bloom);

        let imax = parse_args(&args(&["--mode", "imax"]))?;
        assert_eq!(imax.mode, Mode::Imax);
        assert_eq!((imax.width, imax.height), (18_000, 12_588));
        assert!(imax.layers.bloom);

        let mimax = parse_args(&args(&[
            "--mode",
            "merger-imax",
            "--tile-height",
            "256",
            "--tonemap",
            "aces",
        ]))?;
        assert_eq!(mimax.mode, Mode::MergerImax);
        assert_eq!(mimax.tile_height, Some(256));
        assert_eq!(mimax.tonemap, ToneMapMode::AcesFilmic);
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
