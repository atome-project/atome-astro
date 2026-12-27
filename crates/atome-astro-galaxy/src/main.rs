// SPDX-License-Identifier: MIT

//! # atome-galaxy CLI — deterministic N-body galaxy simulator and renderer
//!
//! Supports reproducible physics verification and HDR rendering modes:
//!
//! - `--mode parity`: exact IEEE-754 CPU (and optional `--gpu`) N-body parity
//!   matching `opgraph/cpp/galaxy_emulation_test.cpp` at `0` ULP.
//! - `--mode spiral`: isolated multi-component spiral disk galaxy.
//! - `--mode merger`: prograde two-galaxy major merger with tidal tails.
//! - `--mode plummer`: virialized equilibrium Plummer sphere.
//! - `--mode snapshot`: static spiral snapshot render without evolution.

#![forbid(unsafe_code)]
#![deny(clippy::indexing_slicing)]

use atome_astro_galaxy::gravity::compute_conservation;
use atome_astro_galaxy::ic::{
    GalaxyIcConfig, GalaxyPreset, generate_galaxy, generate_parity_cluster,
};
use atome_astro_galaxy::integrator::{advance_steps, initialize_accel, simulate_steps};
use atome_astro_galaxy::reduce::canonical_reduce_f64;
use atome_astro_galaxy::render::{GalaxyCamera, render_galaxy_hdr};
use atome_astro_galaxy::types::{ConservationReport, GalaxyState, SimParams, SolverKind};
use atome_astro_rt::ppm::{
    ManifestEntry, write_hdr_ppm_p6_streaming, write_results_manifest,
};
use std::env;
use std::f64::consts::TAU;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

// - cli parsing section                                                              - //

/// Default optical bright-pass bloom strength when `--bloom` is enabled.
const DEFAULT_BLOOM_STRENGTH: f64 = 0.55;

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
    Plummer,
    Snapshot,
}

impl Mode {
    fn label(self) -> &'static str {
        match self {
            Self::Parity => "parity",
            Self::Spiral => "spiral",
            Self::Merger => "merger",
            Self::Plummer => "plummer",
            Self::Snapshot => "snapshot",
        }
    }

    fn preset(self) -> GalaxyPreset {
        match self {
            Self::Merger => GalaxyPreset::MajorMerger,
            Self::Plummer => GalaxyPreset::PlummerSphere,
            Self::Parity | Self::Spiral | Self::Snapshot => GalaxyPreset::IsolatedSpiral,
        }
    }

    fn default_steps(self) -> u32 {
        match self {
            Self::Parity => PARITY_DEFAULT_STEPS,
            Self::Snapshot => 0,
            Self::Spiral | Self::Plummer => 120,
            Self::Merger => 240,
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
    cam_dist: f64,
    cam_el: f64,
    cam_az: f64,
    fov: f64,
    exposure: f64,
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
            cam_dist: cam.distance,
            cam_el: cam.elevation,
            cam_az: cam.azimuth,
            fov: cam.fov_y_rad,
            exposure: cam.exposure,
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
        "plummer" => Ok(Mode::Plummer),
        "snapshot" => Ok(Mode::Snapshot),
        _ => Err(format!(
            "unknown --mode '{val}' (expected parity|spiral|merger|plummer|snapshot)"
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
            "--width" => opts.width = parse_usize(&next_arg(args, &mut i, flag)?, flag)?,
            "--height" => {
                opts.height = parse_usize(&next_arg(args, &mut i, flag)?, flag)?;
            }
            "--cam-dist" => {
                opts.cam_dist = parse_f64(&next_arg(args, &mut i, flag)?, flag)?;
            }
            "--cam-el" => opts.cam_el = parse_f64(&next_arg(args, &mut i, flag)?, flag)?,
            "--cam-az" => opts.cam_az = parse_f64(&next_arg(args, &mut i, flag)?, flag)?,
            "--fov" => opts.fov = parse_f64(&next_arg(args, &mut i, flag)?, flag)?,
            "--exposure" => {
                opts.exposure = parse_f64(&next_arg(args, &mut i, flag)?, flag)?;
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
    validate_options(&opts)?;
    Ok(opts)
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
    "Usage: atome-galaxy [--mode parity|spiral|merger|plummer|snapshot]\n\
     \x20 [--particles N] [--steps N] [--dt F] [--softening F] [--theta F]\n\
     \x20 [--solver direct|tree] [--frames N] [--width N] [--height N]\n\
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
        let hdr =
            render_galaxy_hdr(state, &cam).map_err(|e| format!("render failed: {e}"))?;
        let red = hdr_red_sum(&hdr)?;
        let digest = write_hdr_ppm_p6_streaming(&path, &hdr, ctx.bloom_strength)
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
        Mode::Spiral | Mode::Merger | Mode::Plummer | Mode::Snapshot => {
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
