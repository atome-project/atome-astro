// SPDX-License-Identifier: MIT

//! # atome-astro CLI — deterministic astrophysics & cosmology renderer
//!
//! Supports four reproducible rendering modes whose frames and SHA-256
//! provenance manifests can be archived directly into `atome-results`:
//!
//! - `--mode hero`: single high-resolution cinematic still (`hero.ppm`).
//! - `--mode imax`: true `1.43:1` 18K IMAX (`18000x12588`) tiled resumable still
//!   with 5-octave pyramid HDR bloom and 4K preview (`imax_18k.ppm`).
//! - `--mode orbit`: orbital camera flyaround sequence around a Schwarzschild
//!   accretion disk + corona with subtle Interstellar elevation nod.
//! - `--mode convergence`: sample-count sweep (`1, 2, 4, ..., spp`) illustrating
//!   Monte Carlo variance reduction.
//! - `--mode parity`: CPU vs. GPU `0`-ULP/1e-9 verification + 3-panel triptych
//!   (`CPU | GPU | 100x Residual`).

#![forbid(unsafe_code)]
#![deny(clippy::indexing_slicing)]

use atome_astro_rt::cli::{
    AstroCliError, init_logging, parse_global_log_args, report_and_exit,
};
use atome_astro_rt::gpu::DEFAULT_STEPS_PER_LAUNCH;
use atome_astro_rt::grmhd::{
    GrmhdGrid, SyntheticMadConfig, generate_synthetic_mad, render_kerr_grmhd_frame_cpu,
};
use atome_astro_rt::kerr::{
    KerrDiskCorona, KerrMetric, KerrRenderConfig, render_kerr_frame_cpu,
    render_kerr_frame_cuda_emulated, render_kerr_tile_cpu,
};
use atome_astro_rt::medium::SchwarzschildDiskCorona;
use atome_astro_rt::pol::{
    FREQ_230_GHZ, FaradayCoefficients, PolarizedAbsorption, PolarizedEmission,
    StokesVector, encode_evpa_overlay_ppm, parallel_transport_step,
    polarized_transfer_step, render_kerr_pol_frame_cpu,
};
use atome_astro_rt::ppm::{
    HdrImage, ManifestEntry, ToneMapMode, encode_parity_triptych_ppm, encode_ppm_p6,
    encode_ppm_p6_with_mode, f64_to_f32, sha256_hex,
    write_hdr_downsampled_preview_ppm_mode, write_hdr_ppm_p6_streaming_mode,
    write_ppm_file, write_results_manifest,
};
use atome_astro_rt::render::{
    FrameBuffer, RenderConfig, compare_frames_ulp, render_frame_cpu,
    render_frame_cuda_emulated, render_tile_cpu,
};
use std::env;
use std::f64::consts::TAU;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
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

/// Default strip height for VRAM-bounded tiled stills.
const AUTO_TILE_HEIGHT: usize = 512;

/// Pixel count above which `--mode hero` enables tiled strip rendering.
const AUTO_TILE_PIXEL_THRESHOLD: usize = 12_000_000;

/// Magic prefix for resumable `.hdrf32` tile checkpoints.
const TILE_MAGIC: &[u8; 8] = b"ATOMEF32";

/// Header byte size: magic(8) + w,h,y0,th,spp(5*4) + seed(8) = 36 bytes.
const TILE_HEADER_BYTES: usize = 36;

/// Supported deterministic rendering modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Hero,
    Imax,
    Orbit,
    Convergence,
    Parity,
    Kerr,
    KerrImax,
    KerrOrbit,
    KerrLive,
    KerrConvergence,
    KerrParity,
    KerrGrmhd,
    KerrPol,
    KerrPolParity,
    KerrPolEhtBench,
    VerifyOracles,
    Bench,
}

/// Parsed command-line options.
#[derive(Debug, Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "tracks independent CLI toggles and explicit IMAX override flags"
)]
struct CliOptions {
    mode: Mode,
    width: usize,
    height: usize,
    width_set: bool,
    height_set: bool,
    spp: u32,
    frames: u32,
    frames_set: bool,
    max_steps: u32,
    seed: u64,
    gpu: bool,
    bloom: bool,
    resume: bool,
    tile_height: Option<usize>,
    chunk_spp: Option<u32>,
    steps_per_launch: u32,
    cam_el: f64,
    cam_radius: f64,
    fov_y_rad: f64,
    cam_el_set: bool,
    cam_radius_set: bool,
    fov_set: bool,
    spin: f64,
    duration: f64,
    disk_time: f64,
    t_peak_k: Option<f64>,
    tonemap: Option<ToneMapMode>,
    tonemap_list: Vec<ToneMapMode>,
    out_dir: Option<PathBuf>,
    slow_light: bool,
    flare: bool,
    flare_radius: f64,
    flare_phase: f64,
    flare_width: f64,
    flare_temp_k: f64,
    grmhd_grid: Option<PathBuf>,
    synthetic_mad: bool,
    freq_ghz: f64,
    dual_tonemap: bool,
}

impl Default for CliOptions {
    fn default() -> Self {
        let rc = RenderConfig::default();
        Self {
            mode: Mode::Parity,
            width: rc.width,
            height: rc.height,
            width_set: false,
            height_set: false,
            spp: rc.spp,
            frames: 8,
            frames_set: false,
            max_steps: rc.max_steps,
            seed: rc.seed,
            gpu: false,
            bloom: false,
            resume: false,
            tile_height: None,
            chunk_spp: None,
            steps_per_launch: DEFAULT_STEPS_PER_LAUNCH,
            cam_el: rc.camera_elevation,
            cam_radius: rc.camera_radius,
            fov_y_rad: rc.fov_y_rad,
            cam_el_set: false,
            cam_radius_set: false,
            fov_set: false,
            spin: 0.998,
            duration: 50.0,
            disk_time: 0.0,
            t_peak_k: None,
            tonemap: None,
            tonemap_list: Vec::new(),
            out_dir: None,
            slow_light: false,
            flare: false,
            flare_radius: 2.2,
            flare_phase: 0.0,
            flare_width: 0.35,
            flare_temp_k: 14_000.0,
            grmhd_grid: None,
            synthetic_mad: false,
            freq_ghz: FREQ_230_GHZ,
            dual_tonemap: false,
        }
    }
}

/// Parses hexadecimal (`0x...`) or decimal `u64` seeds.
fn parse_u64(raw: &str) -> Result<u64, AstroCliError> {
    if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16)
            .map_err(|_| AstroCliError::Usage(format!("invalid hex u64 argument: {raw}")))
    } else {
        raw.parse::<u64>().map_err(|_| {
            AstroCliError::Usage(format!("invalid decimal u64 argument: {raw}"))
        })
    }
}

/// Parses finite `f64` camera arguments.
fn parse_f64(flag: &str, raw: &str) -> Result<f64, AstroCliError> {
    let v = raw
        .parse::<f64>()
        .map_err(|_| AstroCliError::Usage(format!("invalid {flag} '{raw}'")))?;
    if !v.is_finite() {
        return Err(AstroCliError::Usage(format!(
            "{flag} must be finite, got '{raw}'"
        )));
    }
    Ok(v)
}

/// Applies one `--flag value` pair to `opts`.
#[expect(clippy::too_many_lines, reason = "flat CLI flag dispatch table")]
fn apply_cli_value(
    opts: &mut CliOptions,
    flag: &str,
    val: &str,
) -> Result<(), AstroCliError> {
    match flag {
        "--mode" => {
            opts.mode = match val {
                "hero" => Mode::Hero,
                "imax" => Mode::Imax,
                "orbit" => Mode::Orbit,
                "convergence" => Mode::Convergence,
                "parity" => Mode::Parity,
                "kerr" => Mode::Kerr,
                "kerr-imax" => Mode::KerrImax,
                "kerr-orbit" => Mode::KerrOrbit,
                "kerr-live" => Mode::KerrLive,
                "kerr-convergence" => Mode::KerrConvergence,
                "kerr-parity" => Mode::KerrParity,
                "kerr-grmhd" => Mode::KerrGrmhd,
                "kerr-pol" => Mode::KerrPol,
                "kerr-pol-parity" => Mode::KerrPolParity,
                "kerr-pol-eht-bench" => Mode::KerrPolEhtBench,
                "verify-oracles" => Mode::VerifyOracles,
                "bench" => Mode::Bench,
                _ => {
                    return Err(AstroCliError::Usage(format!("unknown mode '{val}'")));
                }
            };
        }
        "--width" => {
            opts.width = val
                .parse::<usize>()
                .map_err(|_| AstroCliError::Usage(format!("invalid --width '{val}'")))?;
            opts.width_set = true;
        }
        "--height" => {
            opts.height = val
                .parse::<usize>()
                .map_err(|_| AstroCliError::Usage(format!("invalid --height '{val}'")))?;
            opts.height_set = true;
        }
        "--tile-height" => {
            let th = val.parse::<usize>().map_err(|_| {
                AstroCliError::Usage(format!("invalid --tile-height '{val}'"))
            })?;
            if th == 0 {
                opts.tile_height = None;
            } else {
                opts.tile_height = Some(th);
            }
        }
        "--spp" => {
            opts.spp = val
                .parse::<u32>()
                .map_err(|_| AstroCliError::Usage(format!("invalid --spp '{val}'")))?;
        }
        "--frames" => {
            opts.frames = val
                .parse::<u32>()
                .map_err(|_| AstroCliError::Usage(format!("invalid --frames '{val}'")))?;
            opts.frames_set = true;
        }
        "--max-steps" => {
            opts.max_steps = val.parse::<u32>().map_err(|_| {
                AstroCliError::Usage(format!("invalid --max-steps '{val}'"))
            })?;
        }
        "--chunk-spp" => {
            let c = val.parse::<u32>().map_err(|_| {
                AstroCliError::Usage(format!("invalid --chunk-spp '{val}'"))
            })?;
            if c == 0 {
                return Err(AstroCliError::Usage("--chunk-spp must be >= 1".into()));
            }
            opts.chunk_spp = Some(c);
        }
        "--steps-per-launch" => {
            let s = val.parse::<u32>().map_err(|_| {
                AstroCliError::Usage(format!("invalid --steps-per-launch '{val}'"))
            })?;
            if s == 0 {
                return Err(AstroCliError::Usage(
                    "--steps-per-launch must be >= 1".into(),
                ));
            }
            opts.steps_per_launch = s;
        }
        "--cam-el" => {
            opts.cam_el = parse_f64("--cam-el", val)?;
            opts.cam_el_set = true;
        }
        "--cam-radius" => {
            let r = parse_f64("--cam-radius", val)?;
            if r <= 2.5 {
                return Err(AstroCliError::Usage("--cam-radius must be > 2.5".into()));
            }
            opts.cam_radius = r;
            opts.cam_radius_set = true;
        }
        "--fov" => {
            let f = parse_f64("--fov", val)?;
            if f <= 0.05 || f >= 2.8 {
                return Err(AstroCliError::Usage(
                    "--fov must lie in (0.05, 2.8) radians".into(),
                ));
            }
            opts.fov_y_rad = f;
            opts.fov_set = true;
        }
        "--spin" => {
            let s = parse_f64("--spin", val)?;
            if !(0.0..1.0).contains(&s) {
                return Err(AstroCliError::Usage("--spin must lie in [0.0, 1.0)".into()));
            }
            opts.spin = s;
        }
        "--duration" => {
            let d = parse_f64("--duration", val)?;
            if d < 0.0 {
                return Err(AstroCliError::Usage("--duration must be >= 0".into()));
            }
            opts.duration = d;
        }
        "--disk-time" => {
            opts.disk_time = parse_f64("--disk-time", val)?;
        }
        "--t-peak" => {
            let t = parse_f64("--t-peak", val)?;
            if t <= 100.0 {
                return Err(AstroCliError::Usage("--t-peak must be > 100 K".into()));
            }
            opts.t_peak_k = Some(t);
        }
        "--tonemap" => {
            let list = parse_tonemap_list(val)?;
            opts.tonemap = list.first().copied();
            opts.tonemap_list = list;
        }
        "--seed" => opts.seed = parse_u64(val)?,
        "--out-dir" => opts.out_dir = Some(PathBuf::from(val)),
        "--flare-radius" => {
            let r = parse_f64("--flare-radius", val)?;
            if r <= 0.0 {
                return Err(AstroCliError::Usage("--flare-radius must be > 0".into()));
            }
            opts.flare_radius = r;
        }
        "--flare-phase" => {
            opts.flare_phase = parse_f64("--flare-phase", val)?;
        }
        "--flare-width" => {
            let w = parse_f64("--flare-width", val)?;
            if w <= 0.0 {
                return Err(AstroCliError::Usage("--flare-width must be > 0".into()));
            }
            opts.flare_width = w;
        }
        "--flare-temp" => {
            let t = parse_f64("--flare-temp", val)?;
            if t <= 100.0 {
                return Err(AstroCliError::Usage("--flare-temp must be > 100 K".into()));
            }
            opts.flare_temp_k = t;
        }
        "--grmhd-grid" => {
            opts.grmhd_grid = Some(PathBuf::from(val));
        }
        "--freq" => {
            let fq = parse_f64("--freq", val)?;
            if fq <= 0.0 {
                return Err(AstroCliError::Usage("--freq must be > 0 GHz".into()));
            }
            opts.freq_ghz = fq;
        }
        _ => return Err(AstroCliError::Usage(format!("unknown flag '{flag}'"))),
    }
    Ok(())
}

/// Parses CLI arguments; returns `Ok(None)` when `--help` is requested.
fn parse_cli(args: &[String]) -> Result<Option<CliOptions>, AstroCliError> {
    let mut opts = CliOptions::default();
    let mut i = 0_usize;
    while i < args.len() {
        let Some(flag) = args.get(i) else {
            break;
        };
        match flag.as_str() {
            "--help" | "-h" => return Ok(None),
            "--gpu" => opts.gpu = true,
            "--bloom" => opts.bloom = true,
            "--resume" => opts.resume = true,
            "--slow-light" => opts.slow_light = true,
            "--flare" => opts.flare = true,
            "--synthetic-mad" => opts.synthetic_mad = true,
            "--dual-tonemap" => opts.dual_tonemap = true,
            _ => {
                let val = args.get(i + 1).ok_or_else(|| {
                    AstroCliError::Usage(format!("missing value for {flag}"))
                })?;
                apply_cli_value(&mut opts, flag, val)?;
                i += 2;
                continue;
            }
        }
        i += 1;
    }
    if matches!(opts.mode, Mode::Imax | Mode::KerrImax) {
        if !opts.width_set {
            opts.width = IMAX_DEFAULT_WIDTH;
        }
        if !opts.height_set {
            opts.height = IMAX_DEFAULT_HEIGHT;
        }
        if !opts.cam_radius_set {
            opts.cam_radius = if opts.mode == Mode::KerrImax {
                36.0
            } else {
                54.0
            };
        }
        if !opts.cam_el_set {
            opts.cam_el = if opts.mode == Mode::KerrImax {
                0.045
            } else {
                0.105
            };
        }
        if !opts.fov_set {
            opts.fov_y_rad = if opts.mode == Mode::KerrImax {
                0.72
            } else {
                0.82
            };
        }
        opts.bloom = true;
    } else if matches!(
        opts.mode,
        Mode::Kerr | Mode::KerrLive | Mode::KerrGrmhd | Mode::KerrPol
    ) {
        if !opts.cam_radius_set {
            opts.cam_radius = 36.0;
        }
        if !opts.cam_el_set {
            opts.cam_el = 0.045;
        }
        if !opts.fov_set {
            opts.fov_y_rad = 0.72;
        }
        if opts.mode == Mode::KerrLive && !opts.frames_set {
            opts.frames = 240;
        }
    }
    Ok(Some(opts))
}

fn rt_err(e: impl std::fmt::Display) -> AstroCliError {
    AstroCliError::Runtime(e.to_string())
}

// - cli execution section                                                            - //

/// Parses a single `--tonemap` token into [`ToneMapMode`].
fn parse_single_tonemap(val: &str) -> Result<ToneMapMode, AstroCliError> {
    match val {
        "asinh" => Ok(ToneMapMode::LuptonAsinh),
        "aces" => Ok(ToneMapMode::AcesFilmic),
        "orange" => Ok(ToneMapMode::GargantuaOrange),
        "jwst" => Ok(ToneMapMode::JwstInfrared),
        "bw" => Ok(ToneMapMode::MonochromeBw),
        _ => Err(AstroCliError::Usage(format!(
            "unknown --tonemap '{val}' (expected asinh|aces|orange|jwst|bw)"
        ))),
    }
}

/// Parses a single or comma-separated `--tonemap` list, deduplicating in order.
fn parse_tonemap_list(raw: &str) -> Result<Vec<ToneMapMode>, AstroCliError> {
    let mut out = Vec::new();
    for tok in raw.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        let tm = parse_single_tonemap(t)?;
        if !out.contains(&tm) {
            out.push(tm);
        }
    }
    if out.is_empty() {
        return Err(AstroCliError::Usage(
            "--tonemap must specify at least one mode (asinh|aces|orange|jwst|bw)".into(),
        ));
    }
    Ok(out)
}

/// Maps a [`ToneMapMode`] to its short CLI/subdirectory tag.
fn tonemap_tag(tm: ToneMapMode) -> &'static str {
    match tm {
        ToneMapMode::LuptonAsinh => "asinh",
        ToneMapMode::AcesFilmic => "aces",
        ToneMapMode::GargantuaOrange => "orange",
        ToneMapMode::JwstInfrared => "jwst",
        ToneMapMode::MonochromeBw => "bw",
    }
}

#[allow(
    clippy::print_stdout,
    reason = "CLI binary prints help summary to stdout"
)]
fn print_usage() {
    println!("atome-astro — verified astrophysics & cosmology Monte Carlo renderer");
    println!(
        "usage: atome-astro [--mode hero|imax|orbit|convergence|parity|\
         kerr|kerr-imax|kerr-orbit|kerr-live|kerr-convergence|kerr-parity|\
         kerr-grmhd|kerr-pol|kerr-pol-parity|kerr-pol-eht-bench|\
         verify-oracles|bench] [--width N] [--height N]"
    );
    println!(
        "                   [--spp N] [--frames N] [--max-steps N] \
         [--seed HEX|DEC] [--gpu] [--bloom] [--resume]"
    );
    println!(
        "                   [--tile-height N] [--chunk-spp N] \
         [--steps-per-launch N] [--cam-el F] [--cam-radius F] [--fov F]"
    );
    println!(
        "                   [--spin F] [--duration T] [--disk-time T] \
         [--t-peak K] [--tonemap asinh|aces|orange|jwst|bw[,...]] [--out-dir DIR]"
    );
    println!(
        "                   [--slow-light] [--flare] [--flare-radius F] \
         [--flare-phase F] [--flare-width F] [--flare-temp K] \
         [--grmhd-grid FILE] [--synthetic-mad] [--freq GHZ] [--dual-tonemap]"
    );
}

#[cfg(feature = "cuda")]
struct GpuCtx {
    rt: atome_mc_cuda::driver::CudaRuntime,
    renderer: atome_astro_rt::gpu::GpuRenderer,
    postproc: atome_astro_rt::gpu::GpuPostProc,
}

#[cfg(feature = "cuda")]
#[allow(
    clippy::print_stdout,
    reason = "CLI binary reports active GPU device provenance"
)]
fn init_gpu_ctx(enabled: bool) -> Result<Option<GpuCtx>, AstroCliError> {
    if !enabled {
        return Ok(None);
    }
    let rt = atome_mc_cuda::driver::CudaRuntime::try_init(0).map_err(|e| {
        AstroCliError::GpuUnavailable(format!("failed to initialize CUDA device 0: {e}"))
    })?;
    let cache = atome_mc_cuda::driver::PtxDiskCache::from_env_or_temp("atome_astro_cli");
    let renderer = atome_astro_rt::gpu::GpuRenderer::new(&rt, &cache).map_err(|e| {
        AstroCliError::GpuUnavailable(format!("failed to build GPU renderer: {e}"))
    })?;
    let postproc = atome_astro_rt::gpu::GpuPostProc::new(&rt, &cache).map_err(|e| {
        AstroCliError::GpuUnavailable(format!("failed to build GPU postproc: {e}"))
    })?;
    println!(
        "ASTRO_GPU_DEVICE={} ({})",
        rt.info.name,
        rt.info.arch.sm_tag()
    );
    Ok(Some(GpuCtx {
        rt,
        renderer,
        postproc,
    }))
}

#[cfg(not(feature = "cuda"))]
struct GpuCtx;

#[cfg(not(feature = "cuda"))]
fn init_gpu_ctx(enabled: bool) -> Result<Option<GpuCtx>, AstroCliError> {
    if enabled {
        return Err(AstroCliError::GpuUnavailable(
            "--gpu requires building atome-astro with --features cuda".into(),
        ));
    }
    Ok(None)
}

fn render_with_backend(
    cfg: &RenderConfig,
    medium: &SchwarzschildDiskCorona,
    opts: &CliOptions,
    gpu_ctx: Option<&mut GpuCtx>,
) -> Result<FrameBuffer, AstroCliError> {
    #[cfg(feature = "cuda")]
    if let Some(ctx) = gpu_ctx {
        let exec = atome_astro_rt::gpu::GpuExecOptions {
            steps_per_launch: opts.steps_per_launch,
            chunk_spp_override: opts.chunk_spp,
        };
        return ctx
            .renderer
            .render_frame(cfg, medium, &ctx.rt, &exec)
            .map_err(rt_err);
    }
    let _ = (gpu_ctx, opts);
    render_frame_cpu(cfg, medium).map_err(rt_err)
}

fn render_tile_with_backend(
    cfg: &RenderConfig,
    medium: &SchwarzschildDiskCorona,
    opts: &CliOptions,
    gpu_ctx: Option<&mut GpuCtx>,
    row_start: usize,
    tile_height: usize,
) -> Result<FrameBuffer, AstroCliError> {
    #[cfg(feature = "cuda")]
    if let Some(ctx) = gpu_ctx {
        let exec = atome_astro_rt::gpu::GpuExecOptions {
            steps_per_launch: opts.steps_per_launch,
            chunk_spp_override: opts.chunk_spp,
        };
        return ctx
            .renderer
            .render_tile(cfg, medium, &ctx.rt, &exec, row_start, tile_height)
            .map_err(rt_err);
    }
    let _ = (gpu_ctx, opts);
    render_tile_cpu(cfg, medium, row_start, tile_height).map_err(rt_err)
}

fn encode_tile_header(
    width: usize,
    height: usize,
    row_start: usize,
    tile_h: usize,
    spp: u32,
    seed: u64,
) -> [u8; TILE_HEADER_BYTES] {
    let mut hdr = [0_u8; TILE_HEADER_BYTES];
    if let Some(dst) = hdr.get_mut(0..8) {
        dst.copy_from_slice(TILE_MAGIC);
    }
    let w_b = u32::try_from(width).unwrap_or(0).to_le_bytes();
    let h_b = u32::try_from(height).unwrap_or(0).to_le_bytes();
    let y_b = u32::try_from(row_start).unwrap_or(0).to_le_bytes();
    let th_b = u32::try_from(tile_h).unwrap_or(0).to_le_bytes();
    let sp_b = spp.to_le_bytes();
    let sd_b = seed.to_le_bytes();
    if let Some(dst) = hdr.get_mut(8..12) {
        dst.copy_from_slice(&w_b);
    }
    if let Some(dst) = hdr.get_mut(12..16) {
        dst.copy_from_slice(&h_b);
    }
    if let Some(dst) = hdr.get_mut(16..20) {
        dst.copy_from_slice(&y_b);
    }
    if let Some(dst) = hdr.get_mut(20..24) {
        dst.copy_from_slice(&th_b);
    }
    if let Some(dst) = hdr.get_mut(24..28) {
        dst.copy_from_slice(&sp_b);
    }
    if let Some(dst) = hdr.get_mut(28..36) {
        dst.copy_from_slice(&sd_b);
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
        let r = f32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
        let g = f32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
        let b = f32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]);
        *px = [r, g, b];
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
    fs::rename(&tmp, path).map_err(rt_err)?;
    Ok(())
}

#[allow(
    clippy::print_stdout,
    reason = "CLI binary reports tiled IMAX progress, throughput, and SHA-256"
)]
#[expect(
    clippy::too_many_lines,
    reason = "sequential tile loop, resume checkpointing, streaming bloom, and manifest"
)]
fn run_tiled_still(
    opts: &CliOptions,
    medium: &SchwarzschildDiskCorona,
    mut gpu_ctx: Option<&mut GpuCtx>,
    label: &str,
    out_filename: &str,
) -> Result<(), AstroCliError> {
    let cfg = make_render_cfg(opts, opts.spp, 0);
    let tile_h = opts
        .tile_height
        .unwrap_or(AUTO_TILE_HEIGHT)
        .min(cfg.height)
        .max(1);
    let n_tiles = cfg.height.div_ceil(tile_h);
    let has_gpu = gpu_ctx.is_some();
    let mut img = HdrImage::zeros(cfg.width, cfg.height);
    let t_total = Instant::now();
    let mut rendered_rows = 0_usize;
    let mut rendered_s = 0.0_f64;

    for t_idx in 0..n_tiles {
        let row_start = t_idx * tile_h;
        let th = tile_h.min(cfg.height - row_start);
        let row_end = row_start + th;
        let px_start = row_start * cfg.width;
        let px_end = row_end * cfg.width;
        let hdr =
            encode_tile_header(cfg.width, cfg.height, row_start, th, cfg.spp, cfg.seed);
        let ckpt_path = opts.out_dir.as_ref().map(|d| {
            d.join("tiles")
                .join(format!("tile_{t_idx:04}_y{row_start:05}_h{th:04}.hdrf32"))
        });

        let mut loaded = false;
        if opts.resume
            && let Some(p) = &ckpt_path
            && let Some(dst) = img.rgb_f32.get_mut(px_start..px_end)
            && load_tile_checkpoint(p, &hdr, dst)
        {
            println!(
                "{label} tile={:02}/{n_tiles:02} rows={row_start}..{row_end} \
                 SKIP(resume)",
                t_idx + 1
            );
            loaded = true;
        }
        if loaded {
            continue;
        }

        let t0 = Instant::now();
        let tile = render_tile_with_backend(
            &cfg,
            medium,
            opts,
            gpu_ctx.as_deref_mut(),
            row_start,
            th,
        )?;
        let dt = t0.elapsed().as_secs_f64();
        if let Some(dst) = img.rgb_f32.get_mut(px_start..px_end) {
            for (d, &src) in dst.iter_mut().zip(&tile.rgb) {
                *d = [f64_to_f32(src[0]), f64_to_f32(src[1]), f64_to_f32(src[2])];
            }
            if let Some(p) = &ckpt_path {
                save_tile_checkpoint(p, &hdr, dst)?;
            }
        }
        rendered_rows += th;
        rendered_s += dt;
        let tile_rays = f64::from(u32::try_from(cfg.width).unwrap_or(1))
            * f64::from(u32::try_from(th).unwrap_or(1))
            * f64::from(cfg.spp);
        let mrays_s = if dt > 0.0 {
            (tile_rays / 1.0e6) / dt
        } else {
            0.0
        };
        let rem_rows = cfg.height.saturating_sub(row_end);
        let eta_s = if rendered_rows > 0 {
            (rendered_s / f64::from(u32::try_from(rendered_rows).unwrap_or(1)))
                * f64::from(u32::try_from(rem_rows).unwrap_or(0))
        } else {
            0.0
        };
        println!(
            "{label} tile={:02}/{n_tiles:02} rows={row_start}..{row_end} \
             dt={dt:.2}s mrays_s={mrays_s:.2} eta={eta_s:.0}s",
            t_idx + 1
        );
        // Best-effort stdout flush so interactive progress lines appear promptly.
        let _ = io::stdout().flush();
    }

    let elapsed_s = t_total.elapsed().as_secs_f64();
    let total_rays = f64::from(u32::try_from(cfg.width).unwrap_or(1))
        * f64::from(u32::try_from(cfg.height).unwrap_or(1))
        * f64::from(cfg.spp);
    let mrays_s = if elapsed_s > 0.0 {
        (total_rays / 1.0e6) / elapsed_s
    } else {
        0.0
    };
    let bloom_strength = if opts.bloom {
        DEFAULT_BLOOM_STRENGTH
    } else {
        0.0
    };
    let mut red_sum = 0.0_f64;
    for px in &img.rgb_f32 {
        red_sum += f64::from(px[0]);
    }
    let red_bits = red_sum.to_bits();

    if let Some(dir) = &opts.out_dir {
        let tm = active_tonemap(opts);
        let full_path = dir.join(out_filename);
        let sha = write_hdr_ppm_p6_streaming_mode(&full_path, &img, bloom_strength, tm)
            .map_err(rt_err)?;
        println!(
            "{label} dims={}x{} spp={} tile_h={tile_h} bloom={} \
             elapsed_s={elapsed_s:.2} mrays_s={mrays_s:.2} \
             red_bits=0x{red_bits:016x} sha256={sha}",
            cfg.width, cfg.height, cfg.spp, opts.bloom
        );
        let mut entries = vec![ManifestEntry {
            filename: out_filename.into(),
            mode: if has_gpu {
                format!("{}-gpu", label.to_ascii_lowercase())
            } else {
                label.to_ascii_lowercase()
            },
            dims: (cfg.width, cfg.height),
            spp: cfg.spp,
            seed: cfg.seed,
            ppm_sha256: sha,
            red_bits,
        }];
        if cfg.width > 4096 {
            let prev_name = "imax_preview_4k.ppm";
            let (pw, ph, psha) = write_hdr_downsampled_preview_ppm_mode(
                &dir.join(prev_name),
                &img,
                bloom_strength,
                4096,
                tm,
            )
            .map_err(rt_err)?;
            println!("{label}_PREVIEW dims={pw}x{ph} sha256={psha}");
            entries.push(ManifestEntry {
                filename: prev_name.into(),
                mode: format!("{}-preview", label.to_ascii_lowercase()),
                dims: (pw, ph),
                spp: cfg.spp,
                seed: cfg.seed,
                ppm_sha256: psha,
                red_bits,
            });
        }
        write_results_manifest(&dir.join("manifest.txt"), &entries).map_err(rt_err)?;
    } else {
        println!(
            "{label} dims={}x{} spp={} tile_h={tile_h} bloom={} \
             elapsed_s={elapsed_s:.2} mrays_s={mrays_s:.2} \
             red_bits=0x{red_bits:016x}",
            cfg.width, cfg.height, cfg.spp, opts.bloom
        );
    }
    Ok(())
}

fn active_tonemap(opts: &CliOptions) -> ToneMapMode {
    opts.tonemap.unwrap_or(match opts.mode {
        Mode::Hero
        | Mode::Imax
        | Mode::Orbit
        | Mode::Kerr
        | Mode::KerrImax
        | Mode::KerrOrbit
        | Mode::KerrLive
        | Mode::KerrGrmhd
        | Mode::KerrPol => ToneMapMode::LuptonAsinh,
        Mode::Convergence
        | Mode::Parity
        | Mode::KerrConvergence
        | Mode::KerrParity
        | Mode::KerrPolParity
        | Mode::KerrPolEhtBench
        | Mode::VerifyOracles
        | Mode::Bench => ToneMapMode::AcesFilmic,
    })
}

fn encode_display_ppm(frame: &FrameBuffer, bloom: bool, mode: ToneMapMode) -> Vec<u8> {
    let strength = if bloom { DEFAULT_BLOOM_STRENGTH } else { 0.0 };
    encode_ppm_p6_with_mode(frame, strength, mode)
}

#[cfg_attr(
    not(feature = "cuda"),
    allow(
        clippy::unnecessary_wraps,
        reason = "propagates GPU postproc errors when built with --features cuda"
    )
)]
fn encode_display_ppm_with_backend(
    frame: &FrameBuffer,
    bloom: bool,
    mode: ToneMapMode,
    gpu_ctx: Option<&GpuCtx>,
) -> Result<Vec<u8>, AstroCliError> {
    #[cfg(feature = "cuda")]
    if let Some(ctx) = gpu_ctx
        && frame.width.saturating_mul(frame.height) <= 25_000_000
    {
        let strength = if bloom { DEFAULT_BLOOM_STRENGTH } else { 0.0 };
        let mut hdr = HdrImage::zeros(frame.width, frame.height);
        for (dst, src) in hdr.rgb_f32.iter_mut().zip(&frame.rgb) {
            *dst = [f64_to_f32(src[0]), f64_to_f32(src[1]), f64_to_f32(src[2])];
        }
        let rgb_u8 = ctx
            .postproc
            .encode_hdr_rgb_u8(&ctx.rt, &hdr, strength, mode)?;
        let mut out = format!("P6\n{} {}\n255\n", frame.width, frame.height).into_bytes();
        out.extend_from_slice(&rgb_u8);
        return Ok(out);
    }
    let _ = gpu_ctx;
    Ok(encode_display_ppm(frame, bloom, mode))
}

fn make_render_cfg(opts: &CliOptions, spp: u32, frame_index: u64) -> RenderConfig {
    RenderConfig {
        width: opts.width,
        height: opts.height,
        spp,
        max_steps: opts.max_steps,
        seed: opts.seed,
        frame_index,
        camera_radius: opts.cam_radius,
        camera_azimuth: 0.35,
        camera_elevation: opts.cam_el,
        fov_y_rad: opts.fov_y_rad,
    }
}

#[allow(
    clippy::print_stdout,
    reason = "CLI binary prints deterministic parity report to stdout"
)]
fn run_parity(
    opts: &CliOptions,
    medium: &SchwarzschildDiskCorona,
    gpu_ctx: Option<&mut GpuCtx>,
) -> Result<(), AstroCliError> {
    let cfg = make_render_cfg(opts, opts.spp, 0);
    let t_cpu = Instant::now();
    let cpu = render_frame_cpu(&cfg, medium).map_err(rt_err)?;
    let cpu_s = t_cpu.elapsed().as_secs_f64();

    let has_gpu = gpu_ctx.is_some();
    let t_gpu = Instant::now();
    let gpu = match gpu_ctx {
        Some(ctx) => render_with_backend(&cfg, medium, opts, Some(ctx))?,
        None => render_frame_cuda_emulated(&cfg, medium).map_err(rt_err)?,
    };
    let gpu_s = t_gpu.elapsed().as_secs_f64();

    let report = compare_frames_ulp(&cpu, &gpu).map_err(rt_err)?;
    if has_gpu {
        if !report.max_abs_diff.is_finite() || report.max_abs_diff > 1.0e-9 {
            return Err(AstroCliError::GateFailed(format!(
                "live GPU parity exceeded 1e-9: max_ulp={} max_abs_diff={:.3e}",
                report.max_ulp_diff, report.max_abs_diff
            )));
        }
    } else if report.max_ulp_diff != 0 || report.mismatched_channels != 0 {
        return Err(AstroCliError::GateFailed(format!(
            "parity failed: max_ulp={} mismatched={}",
            report.max_ulp_diff, report.mismatched_channels
        )));
    }

    let cpu_ppm = encode_ppm_p6(&cpu);
    let cpu_sha = sha256_hex(&cpu_ppm);
    let gpu_ppm = encode_ppm_p6(&gpu);
    let gpu_sha = sha256_hex(&gpu_ppm);
    let red_bits = cpu.red_channel_sum.to_bits();
    let gpu_red_bits = gpu.red_channel_sum.to_bits();
    println!("ASTRO_CPU_PPM_SHA256={cpu_sha}");
    println!("ASTRO_CPU_RED_BITS=0x{red_bits:016x}");
    if has_gpu {
        println!("ASTRO_GPU_PPM_SHA256={gpu_sha}");
        println!("ASTRO_GPU_RED_BITS=0x{gpu_red_bits:016x}");
        let speedup = if gpu_s > 0.0 { cpu_s / gpu_s } else { 0.0 };
        println!("ASTRO_SPEEDUP cpu_s={cpu_s:.4} gpu_s={gpu_s:.4} speedup={speedup:.2}x");
    }
    println!(
        "ASTRO_PARITY_ULP={} max_abs_diff={:.3e} real={} virtual={} \
         boundary={} horizon={}",
        report.max_ulp_diff,
        report.max_abs_diff,
        cpu.real_collisions,
        cpu.virtual_collisions,
        cpu.boundary_events,
        cpu.horizon_absorptions
    );

    if let Some(dir) = &opts.out_dir {
        let triptych = encode_parity_triptych_ppm(&cpu, &gpu);
        let tri_sha = sha256_hex(&triptych);
        write_ppm_file(&dir.join("parity_cpu.ppm"), &cpu_ppm).map_err(rt_err)?;
        let mut entries = vec![
            ManifestEntry {
                filename: "parity_cpu.ppm".into(),
                mode: "parity".into(),
                dims: (cfg.width, cfg.height),
                spp: cfg.spp,
                seed: cfg.seed,
                ppm_sha256: cpu_sha,
                red_bits,
            },
            ManifestEntry {
                filename: "parity_triptych.ppm".into(),
                mode: "parity-triptych".into(),
                dims: (cfg.width * 3, cfg.height),
                spp: cfg.spp,
                seed: cfg.seed,
                ppm_sha256: tri_sha,
                red_bits,
            },
        ];
        if has_gpu {
            write_ppm_file(&dir.join("parity_gpu.ppm"), &gpu_ppm).map_err(rt_err)?;
            entries.insert(
                1,
                ManifestEntry {
                    filename: "parity_gpu.ppm".into(),
                    mode: "parity-gpu".into(),
                    dims: (cfg.width, cfg.height),
                    spp: cfg.spp,
                    seed: cfg.seed,
                    ppm_sha256: gpu_sha,
                    red_bits: gpu_red_bits,
                },
            );
        }
        write_ppm_file(&dir.join("parity_triptych.ppm"), &triptych).map_err(rt_err)?;
        write_results_manifest(&dir.join("manifest.txt"), &entries).map_err(rt_err)?;
    }
    Ok(())
}

#[allow(
    clippy::print_stdout,
    reason = "CLI binary reports hero still telemetry and digest to stdout"
)]
fn run_hero(
    opts: &CliOptions,
    medium: &SchwarzschildDiskCorona,
    gpu_ctx: Option<&mut GpuCtx>,
) -> Result<(), AstroCliError> {
    let n_pixels = opts.width.saturating_mul(opts.height);
    if opts.tile_height.is_some() || n_pixels > AUTO_TILE_PIXEL_THRESHOLD {
        return run_tiled_still(opts, medium, gpu_ctx, "HERO", "hero.ppm");
    }
    let cfg = make_render_cfg(opts, opts.spp, 0);
    let has_gpu = gpu_ctx.is_some();
    let t0 = Instant::now();
    #[cfg_attr(
        not(feature = "cuda"),
        allow(unused_mut, reason = "mutably borrowed only under cuda feature")
    )]
    let mut gpu_ctx = gpu_ctx;
    let frame = render_with_backend(&cfg, medium, opts, gpu_ctx.as_deref_mut())?;
    let elapsed_s = t0.elapsed().as_secs_f64();
    let rays = f64::from(u32::try_from(cfg.width).unwrap_or(1))
        * f64::from(u32::try_from(cfg.height).unwrap_or(1))
        * f64::from(cfg.spp);
    let mrays_s = if elapsed_s > 0.0 {
        (rays / 1.0e6) / elapsed_s
    } else {
        0.0
    };
    let ppm = encode_display_ppm_with_backend(
        &frame,
        opts.bloom,
        active_tonemap(opts),
        gpu_ctx.as_deref(),
    )?;
    let sha = sha256_hex(&ppm);
    let red_bits = frame.red_channel_sum.to_bits();
    println!(
        "HERO dims={}x{} spp={} bloom={} elapsed_s={elapsed_s:.2} \
         mrays_s={mrays_s:.2} red_bits=0x{red_bits:016x} sha256={sha}",
        cfg.width, cfg.height, cfg.spp, opts.bloom
    );
    if let Some(dir) = &opts.out_dir {
        write_ppm_file(&dir.join("hero.ppm"), &ppm).map_err(rt_err)?;
        let entries = vec![ManifestEntry {
            filename: "hero.ppm".into(),
            mode: if has_gpu {
                "hero-gpu".into()
            } else {
                "hero".into()
            },
            dims: (cfg.width, cfg.height),
            spp: cfg.spp,
            seed: cfg.seed,
            ppm_sha256: sha,
            red_bits,
        }];
        write_results_manifest(&dir.join("manifest.txt"), &entries).map_err(rt_err)?;
    }
    Ok(())
}

fn valid_existing_ppm(path: &std::path::Path, w: usize, h: usize) -> Option<String> {
    let bytes = fs::read(path).ok()?;
    let hdr = format!("P6\n{w} {h}\n255\n");
    let expected = hdr.len().checked_add(w.checked_mul(h)?.checked_mul(3)?)?;
    if bytes.len() == expected && bytes.starts_with(hdr.as_bytes()) {
        Some(sha256_hex(&bytes))
    } else {
        None
    }
}

#[allow(
    clippy::print_stdout,
    reason = "CLI binary reports rendered frame digests and ETA to stdout"
)]
fn run_orbit(
    opts: &CliOptions,
    medium: &SchwarzschildDiskCorona,
    mut gpu_ctx: Option<&mut GpuCtx>,
) -> Result<(), AstroCliError> {
    if opts.frames == 0 {
        return Err(AstroCliError::Usage("--frames must be at least 1".into()));
    }
    let has_gpu = gpu_ctx.is_some();
    let total_f = f64::from(opts.frames);
    let rays_per_frame = f64::from(u32::try_from(opts.width).unwrap_or(1))
        * f64::from(u32::try_from(opts.height).unwrap_or(1))
        * f64::from(opts.spp);
    let mut entries = Vec::with_capacity(usize::try_from(opts.frames).unwrap_or(1));
    let mut rendered_count = 0_u32;
    let mut rendered_secs = 0.0_f64;

    for f in 0..opts.frames {
        let phase = TAU * (f64::from(f) / total_f);
        let angle = 0.35 + phase;
        let elev = opts.cam_el + 0.045 * phase.sin();
        let filename = format!("orbit_{f:04}.ppm");

        if opts.resume
            && let Some(dir) = &opts.out_dir
            && let Some(sha) =
                valid_existing_ppm(&dir.join(&filename), opts.width, opts.height)
        {
            println!(
                "ORBIT frame={f:04}/{} SKIP(resume) sha256={sha}",
                opts.frames
            );
            entries.push(ManifestEntry {
                filename,
                mode: if has_gpu {
                    "orbit-gpu-resumed".into()
                } else {
                    "orbit-resumed".into()
                },
                dims: (opts.width, opts.height),
                spp: opts.spp,
                seed: opts.seed,
                ppm_sha256: sha,
                red_bits: 0,
            });
            continue;
        }

        let mut cfg = make_render_cfg(opts, opts.spp, u64::from(f));
        cfg.camera_azimuth = angle;
        cfg.camera_elevation = elev;
        let t0 = Instant::now();
        let frame = render_with_backend(&cfg, medium, opts, gpu_ctx.as_deref_mut())?;
        let dt = t0.elapsed().as_secs_f64();
        rendered_count = rendered_count.saturating_add(1);
        rendered_secs += dt;
        let mrays_s = if dt > 0.0 {
            (rays_per_frame / 1.0e6) / dt
        } else {
            0.0
        };
        let avg_dt = rendered_secs / f64::from(rendered_count);
        let rem = opts.frames.saturating_sub(f + 1);
        let eta_s = avg_dt * f64::from(rem);

        let ppm = encode_display_ppm(&frame, opts.bloom, active_tonemap(opts));
        let sha = sha256_hex(&ppm);
        let red_bits = frame.red_channel_sum.to_bits();
        println!(
            "ORBIT frame={f:04}/{} az={angle:.4} el={elev:.4} dt={dt:.2}s \
             mrays_s={mrays_s:.2} eta={eta_s:.0}s red_bits=0x{red_bits:016x} \
             sha256={sha}",
            opts.frames
        );
        if let Some(dir) = &opts.out_dir {
            write_ppm_file(&dir.join(&filename), &ppm).map_err(rt_err)?;
        }
        entries.push(ManifestEntry {
            filename,
            mode: if has_gpu {
                "orbit-gpu".into()
            } else {
                "orbit".into()
            },
            dims: (cfg.width, cfg.height),
            spp: cfg.spp,
            seed: cfg.seed,
            ppm_sha256: sha,
            red_bits,
        });
        if let Some(dir) = &opts.out_dir
            && (f + 1) % 10 == 0
        {
            write_results_manifest(&dir.join("manifest.txt"), &entries)
                .map_err(rt_err)?;
        }
    }
    if let Some(dir) = &opts.out_dir {
        write_results_manifest(&dir.join("manifest.txt"), &entries).map_err(rt_err)?;
    }
    Ok(())
}

#[allow(
    clippy::print_stdout,
    reason = "CLI binary reports convergence sweep digests to stdout"
)]
fn run_convergence(
    opts: &CliOptions,
    medium: &SchwarzschildDiskCorona,
    mut gpu_ctx: Option<&mut GpuCtx>,
) -> Result<(), AstroCliError> {
    let has_gpu = gpu_ctx.is_some();
    let mut spp_levels = Vec::new();
    let mut cur = 1_u32;
    while cur < opts.spp {
        spp_levels.push(cur);
        cur = cur.saturating_mul(2);
    }
    spp_levels.push(opts.spp.max(1));

    let mut entries = Vec::with_capacity(spp_levels.len());
    for (idx, &spp) in spp_levels.iter().enumerate() {
        let cfg = make_render_cfg(opts, spp, u64::try_from(idx).unwrap_or(0));
        let frame = render_with_backend(&cfg, medium, opts, gpu_ctx.as_deref_mut())?;
        let ppm = encode_display_ppm(&frame, opts.bloom, active_tonemap(opts));
        let sha = sha256_hex(&ppm);
        let red_bits = frame.red_channel_sum.to_bits();
        let filename = format!("convergence_{idx:04}_spp{spp}.ppm");
        println!(
            "CONVERGENCE spp={spp} red_sum={:.9} red_bits=0x{red_bits:016x} \
             sha256={sha}",
            frame.red_channel_sum
        );
        if let Some(dir) = &opts.out_dir {
            write_ppm_file(&dir.join(&filename), &ppm).map_err(rt_err)?;
        }
        entries.push(ManifestEntry {
            filename,
            mode: if has_gpu {
                "convergence-gpu".into()
            } else {
                "convergence".into()
            },
            dims: (cfg.width, cfg.height),
            spp,
            seed: cfg.seed,
            ppm_sha256: sha,
            red_bits,
        });
    }
    if let Some(dir) = &opts.out_dir {
        write_results_manifest(&dir.join("manifest.txt"), &entries).map_err(rt_err)?;
    }
    Ok(())
}

fn make_kerr_medium(opts: &CliOptions) -> Result<KerrDiskCorona, AstroCliError> {
    let metric = KerrMetric::new(1.0, opts.spin).map_err(rt_err)?;
    let mut medium = KerrDiskCorona::from_metric(&metric);
    if let Some(t) = opts.t_peak_k {
        medium.t_peak_k = t;
    }
    medium.disk_time = opts.disk_time;
    Ok(medium)
}

fn make_kerr_cfg(opts: &CliOptions, max_steps: u32) -> KerrRenderConfig {
    let base = KerrRenderConfig::default();
    KerrRenderConfig {
        width: opts.width,
        height: opts.height,
        spp: opts.spp,
        max_steps,
        seed: opts.seed,
        frame_index: 0,
        camera_radius: if opts.cam_radius_set {
            opts.cam_radius
        } else {
            base.camera_radius
        },
        camera_azimuth: base.camera_azimuth,
        camera_elevation: if opts.cam_el_set {
            opts.cam_el
        } else {
            base.camera_elevation
        },
        fov_y_rad: if opts.fov_set {
            opts.fov_y_rad
        } else {
            base.fov_y_rad
        },
        slow_light: opts.slow_light,
        flare: opts.flare,
        flare_radius: opts.flare_radius,
        flare_phase: opts.flare_phase,
        flare_width: opts.flare_width,
        flare_temp_k: opts.flare_temp_k,
    }
}

fn render_kerr_tile_with_backend(
    cfg: &KerrRenderConfig,
    medium: &KerrDiskCorona,
    opts: &CliOptions,
    gpu_ctx: Option<&mut GpuCtx>,
    row_start: usize,
    tile_height: usize,
) -> Result<FrameBuffer, AstroCliError> {
    #[cfg(feature = "cuda")]
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut gpu_ctx = gpu_ctx;
    #[cfg(feature = "cuda")]
    if let Some(ctx) = gpu_ctx.as_deref_mut() {
        let exec = atome_astro_rt::gpu::GpuExecOptions {
            steps_per_launch: opts.steps_per_launch,
            chunk_spp_override: opts.chunk_spp,
        };
        if cfg.slow_light || cfg.flare {
            return ctx
                .renderer
                .render_kerr_slowlight_tile(
                    cfg,
                    medium,
                    &ctx.rt,
                    &exec,
                    row_start,
                    tile_height,
                )
                .map_err(rt_err);
        }
        return ctx
            .renderer
            .render_kerr_tile(cfg, medium, &ctx.rt, &exec, row_start, tile_height)
            .map_err(rt_err);
    }
    let _ = (gpu_ctx, opts);
    render_kerr_tile_cpu(cfg, medium, row_start, tile_height).map_err(rt_err)
}

#[allow(
    clippy::print_stdout,
    reason = "CLI binary prints deterministic Kerr parity report to stdout"
)]
#[expect(
    clippy::too_many_lines,
    reason = "Kerr parity mirrors Schwarzschild run_parity with triptych and manifest"
)]
fn run_kerr_parity(
    opts: &CliOptions,
    gpu_ctx: Option<&mut GpuCtx>,
) -> Result<(), AstroCliError> {
    let medium = make_kerr_medium(opts)?;
    let max_steps = if opts.max_steps == 1024 {
        512
    } else {
        opts.max_steps
    };
    let cfg = make_kerr_cfg(opts, max_steps);
    let t_cpu = Instant::now();
    let cpu = render_kerr_frame_cpu(&cfg, &medium).map_err(rt_err)?;
    let cpu_s = t_cpu.elapsed().as_secs_f64();

    let has_gpu = gpu_ctx.is_some();
    let t_gpu = Instant::now();
    let gpu = match gpu_ctx {
        Some(ctx) => {
            render_kerr_tile_with_backend(&cfg, &medium, opts, Some(ctx), 0, cfg.height)?
        }
        None => render_kerr_frame_cuda_emulated(&cfg, &medium).map_err(rt_err)?,
    };
    let gpu_s = t_gpu.elapsed().as_secs_f64();

    let report = compare_frames_ulp(&cpu, &gpu).map_err(rt_err)?;
    if has_gpu {
        if !report.max_abs_diff.is_finite() || report.max_abs_diff > 1.0e-9 {
            return Err(AstroCliError::GateFailed(format!(
                "Kerr live GPU parity failed: max_ulp={} max_abs_diff={:.3e}",
                report.max_ulp_diff, report.max_abs_diff
            )));
        }
    } else if report.max_ulp_diff != 0 || report.mismatched_channels != 0 {
        return Err(AstroCliError::GateFailed(format!(
            "Kerr parity failed: max_ulp={} mismatched={}",
            report.max_ulp_diff, report.mismatched_channels
        )));
    }

    let cpu_ppm = encode_ppm_p6(&cpu);
    let cpu_sha = sha256_hex(&cpu_ppm);
    let gpu_ppm = encode_ppm_p6(&gpu);
    let gpu_sha = sha256_hex(&gpu_ppm);
    let red_bits = cpu.red_channel_sum.to_bits();
    let gpu_red_bits = gpu.red_channel_sum.to_bits();
    println!("KERR_CPU_PPM_SHA256={cpu_sha}");
    println!("KERR_CPU_RED_BITS=0x{red_bits:016x}");
    if has_gpu {
        println!("KERR_GPU_PPM_SHA256={gpu_sha}");
        println!("KERR_GPU_RED_BITS=0x{gpu_red_bits:016x}");
        let speedup = if gpu_s > 0.0 { cpu_s / gpu_s } else { 0.0 };
        println!("KERR_SPEEDUP cpu_s={cpu_s:.4} gpu_s={gpu_s:.4} speedup={speedup:.2}x");
    }
    println!(
        "KERR_PARITY_ULP={} max_abs_diff={:.3e} spin={:.3} real={} virtual={} \
         boundary={} horizon={}",
        report.max_ulp_diff,
        report.max_abs_diff,
        medium.spin,
        cpu.real_collisions,
        cpu.virtual_collisions,
        cpu.boundary_events,
        cpu.horizon_absorptions
    );

    if let Some(dir) = &opts.out_dir {
        let triptych = encode_parity_triptych_ppm(&cpu, &gpu);
        let tri_sha = sha256_hex(&triptych);
        write_ppm_file(&dir.join("kerr_parity_cpu.ppm"), &cpu_ppm).map_err(rt_err)?;
        let mut entries = vec![
            ManifestEntry {
                filename: "kerr_parity_cpu.ppm".into(),
                mode: "kerr-parity".into(),
                dims: (cfg.width, cfg.height),
                spp: cfg.spp,
                seed: cfg.seed,
                ppm_sha256: cpu_sha,
                red_bits,
            },
            ManifestEntry {
                filename: "kerr_parity_triptych.ppm".into(),
                mode: "kerr-parity-triptych".into(),
                dims: (cfg.width * 3, cfg.height),
                spp: cfg.spp,
                seed: cfg.seed,
                ppm_sha256: tri_sha,
                red_bits,
            },
        ];
        if has_gpu {
            write_ppm_file(&dir.join("kerr_parity_gpu.ppm"), &gpu_ppm).map_err(rt_err)?;
            entries.insert(
                1,
                ManifestEntry {
                    filename: "kerr_parity_gpu.ppm".into(),
                    mode: "kerr-parity-gpu".into(),
                    dims: (cfg.width, cfg.height),
                    spp: cfg.spp,
                    seed: cfg.seed,
                    ppm_sha256: gpu_sha,
                    red_bits: gpu_red_bits,
                },
            );
        }
        write_ppm_file(&dir.join("kerr_parity_triptych.ppm"), &triptych)
            .map_err(rt_err)?;
        write_results_manifest(&dir.join("manifest.txt"), &entries).map_err(rt_err)?;
    }
    Ok(())
}

#[allow(
    clippy::print_stdout,
    reason = "CLI binary reports rendered Kerr orbit digests and ETA to stdout"
)]
#[expect(
    clippy::too_many_lines,
    reason = "Kerr orbit mirrors Schwarzschild run_orbit with resume and telemetry"
)]
fn run_kerr_orbit(
    opts: &CliOptions,
    mut gpu_ctx: Option<&mut GpuCtx>,
) -> Result<(), AstroCliError> {
    if opts.frames == 0 {
        return Err(AstroCliError::Usage("--frames must be at least 1".into()));
    }
    let medium = make_kerr_medium(opts)?;
    let max_steps = opts.max_steps.max(1536);
    let has_gpu = gpu_ctx.is_some();
    let total_f = f64::from(opts.frames);
    let rays_per_frame = f64::from(u32::try_from(opts.width).unwrap_or(1))
        * f64::from(u32::try_from(opts.height).unwrap_or(1))
        * f64::from(opts.spp);
    let mut entries = Vec::with_capacity(usize::try_from(opts.frames).unwrap_or(1));
    let mut rendered_count = 0_u32;
    let mut rendered_secs = 0.0_f64;

    for f in 0..opts.frames {
        let phase = TAU * (f64::from(f) / total_f);
        let base = KerrRenderConfig::default();
        let angle = base.camera_azimuth + phase;
        let elev = opts.cam_el + 0.045 * phase.sin();
        let filename = format!("kerr_orbit_{f:04}.ppm");

        if opts.resume
            && let Some(dir) = &opts.out_dir
            && let Some(sha) =
                valid_existing_ppm(&dir.join(&filename), opts.width, opts.height)
        {
            println!(
                "KERR_ORBIT frame={f:04}/{} SKIP(resume) sha256={sha}",
                opts.frames
            );
            entries.push(ManifestEntry {
                filename,
                mode: if has_gpu {
                    "kerr-orbit-gpu-resumed".into()
                } else {
                    "kerr-orbit-resumed".into()
                },
                dims: (opts.width, opts.height),
                spp: opts.spp,
                seed: opts.seed,
                ppm_sha256: sha,
                red_bits: 0,
            });
            continue;
        }

        let mut cfg = make_kerr_cfg(opts, max_steps);
        cfg.frame_index = u64::from(f);
        cfg.camera_azimuth = angle;
        cfg.camera_elevation = elev;
        let t0 = Instant::now();
        let frame = render_kerr_tile_with_backend(
            &cfg,
            &medium,
            opts,
            gpu_ctx.as_deref_mut(),
            0,
            cfg.height,
        )?;
        let dt = t0.elapsed().as_secs_f64();
        rendered_count = rendered_count.saturating_add(1);
        rendered_secs += dt;
        let mrays_s = if dt > 0.0 {
            (rays_per_frame / 1.0e6) / dt
        } else {
            0.0
        };
        let avg_dt = rendered_secs / f64::from(rendered_count);
        let rem = opts.frames.saturating_sub(f + 1);
        let eta_s = avg_dt * f64::from(rem);

        let ppm = encode_display_ppm(&frame, opts.bloom, active_tonemap(opts));
        let sha = sha256_hex(&ppm);
        let red_bits = frame.red_channel_sum.to_bits();
        println!(
            "KERR_ORBIT frame={f:04}/{} az={angle:.4} el={elev:.4} dt={dt:.2}s \
             mrays_s={mrays_s:.2} eta={eta_s:.0}s red_bits=0x{red_bits:016x} \
             sha256={sha}",
            opts.frames
        );
        if let Some(dir) = &opts.out_dir {
            write_ppm_file(&dir.join(&filename), &ppm).map_err(rt_err)?;
        }
        entries.push(ManifestEntry {
            filename,
            mode: if has_gpu {
                "kerr-orbit-gpu".into()
            } else {
                "kerr-orbit".into()
            },
            dims: (cfg.width, cfg.height),
            spp: cfg.spp,
            seed: cfg.seed,
            ppm_sha256: sha,
            red_bits,
        });
        if let Some(dir) = &opts.out_dir
            && (f + 1) % 10 == 0
        {
            write_results_manifest(&dir.join("manifest.txt"), &entries)
                .map_err(rt_err)?;
        }
    }
    if let Some(dir) = &opts.out_dir {
        write_results_manifest(&dir.join("manifest.txt"), &entries).map_err(rt_err)?;
    }
    Ok(())
}

#[allow(
    clippy::print_stdout,
    clippy::too_many_lines,
    clippy::cognitive_complexity,
    reason = "single-pass multi-tonemap Kerr live loop with unbuffered frame telemetry"
)]
fn run_kerr_live(
    opts: &CliOptions,
    mut gpu_ctx: Option<&mut GpuCtx>,
) -> Result<(), AstroCliError> {
    if opts.frames == 0 {
        return Err(AstroCliError::Usage("--frames must be at least 1".into()));
    }
    let tonemaps: Vec<ToneMapMode> = if opts.tonemap_list.len() > 1 {
        opts.tonemap_list.clone()
    } else {
        vec![active_tonemap(opts)]
    };
    let multi = tonemaps.len() > 1;
    let frame_path = |dir: &Path, tm: ToneMapMode, name: &str| -> PathBuf {
        if multi {
            dir.join(tonemap_tag(tm)).join(name)
        } else {
            dir.join(name)
        }
    };
    if let Some(dir) = &opts.out_dir
        && multi
    {
        for &tm in &tonemaps {
            fs::create_dir_all(dir.join(tonemap_tag(tm))).map_err(rt_err)?;
        }
    }

    let mut medium = make_kerr_medium(opts)?;
    let max_steps = opts.max_steps.max(1536);
    let has_gpu = gpu_ctx.is_some();
    let total_f = f64::from(opts.frames);
    let rays_per_frame = f64::from(u32::try_from(opts.width).unwrap_or(1))
        * f64::from(u32::try_from(opts.height).unwrap_or(1))
        * f64::from(opts.spp);
    let mut entries =
        Vec::with_capacity(usize::try_from(opts.frames).unwrap_or(1) * tonemaps.len());
    let mut per_tm_entries: Vec<Vec<ManifestEntry>> = (0..tonemaps.len())
        .map(|_| Vec::with_capacity(usize::try_from(opts.frames).unwrap_or(1)))
        .collect();
    let mut rendered_count = 0_u32;
    let mut rendered_secs = 0.0_f64;

    for f in 0..opts.frames {
        let disk_t = opts.disk_time + opts.duration * (f64::from(f) / total_f);
        medium.disk_time = disk_t;
        let filename = format!("kerr_live_{f:04}.ppm");

        if opts.resume
            && let Some(dir) = &opts.out_dir
        {
            let mut resumed_shas = Vec::with_capacity(tonemaps.len());
            for &tm in &tonemaps {
                if let Some(sha) = valid_existing_ppm(
                    &frame_path(dir, tm, &filename),
                    opts.width,
                    opts.height,
                ) {
                    resumed_shas.push(sha);
                } else {
                    break;
                }
            }
            if resumed_shas.len() == tonemaps.len() {
                let first_sha = resumed_shas.first().map_or("", String::as_str);
                println!(
                    "KERR_LIVE frame={f:04}/{} t={disk_t:.3} SKIP(resume) \
                     sha256={first_sha}",
                    opts.frames
                );
                // Best-effort stdout flush so interactive progress lines appear promptly.
                let _ = io::stdout().flush();
                for (ti, (&tm, sha)) in tonemaps.iter().zip(resumed_shas).enumerate() {
                    let entry = ManifestEntry {
                        filename: if multi {
                            format!("{}/{filename}", tonemap_tag(tm))
                        } else {
                            filename.clone()
                        },
                        mode: if has_gpu {
                            format!("kerr-live-gpu-resumed-{}", tonemap_tag(tm))
                        } else {
                            format!("kerr-live-resumed-{}", tonemap_tag(tm))
                        },
                        dims: (opts.width, opts.height),
                        spp: opts.spp,
                        seed: opts.seed,
                        ppm_sha256: sha,
                        red_bits: 0,
                    };
                    if multi && let Some(bucket) = per_tm_entries.get_mut(ti) {
                        bucket.push(ManifestEntry {
                            filename: filename.clone(),
                            ..entry.clone()
                        });
                    }
                    entries.push(entry);
                }
                continue;
            }
        }

        // Fixed camera and frame_index=0 lock background stars and shadow RNG.
        // Trace ONCE on GPU/CPU, then encode all requested tonemaps in memory.
        let mut cfg = make_kerr_cfg(opts, max_steps);
        cfg.frame_index = 0;
        let t0 = Instant::now();
        let frame = render_kerr_tile_with_backend(
            &cfg,
            &medium,
            opts,
            gpu_ctx.as_deref_mut(),
            0,
            cfg.height,
        )?;
        let dt = t0.elapsed().as_secs_f64();
        rendered_count = rendered_count.saturating_add(1);
        rendered_secs += dt;
        let mrays_s = if dt > 0.0 {
            (rays_per_frame / 1.0e6) / dt
        } else {
            0.0
        };
        let avg_dt = rendered_secs / f64::from(rendered_count);
        let rem = opts.frames.saturating_sub(f + 1);
        let eta_s = avg_dt * f64::from(rem);

        let red_bits = frame.red_channel_sum.to_bits();
        let mut primary_sha = String::new();
        for (ti, &tm) in tonemaps.iter().enumerate() {
            let ppm = encode_display_ppm_with_backend(
                &frame,
                opts.bloom,
                tm,
                gpu_ctx.as_deref(),
            )?;
            let sha = sha256_hex(&ppm);
            if ti == 0 {
                primary_sha.clone_from(&sha);
            }
            if let Some(dir) = &opts.out_dir {
                write_ppm_file(&frame_path(dir, tm, &filename), &ppm).map_err(rt_err)?;
            }
            let entry = ManifestEntry {
                filename: if multi {
                    format!("{}/{filename}", tonemap_tag(tm))
                } else {
                    filename.clone()
                },
                mode: if has_gpu {
                    format!("kerr-live-gpu-{}", tonemap_tag(tm))
                } else {
                    format!("kerr-live-{}", tonemap_tag(tm))
                },
                dims: (cfg.width, cfg.height),
                spp: cfg.spp,
                seed: cfg.seed,
                ppm_sha256: sha,
                red_bits,
            };
            if multi && let Some(bucket) = per_tm_entries.get_mut(ti) {
                bucket.push(ManifestEntry {
                    filename: filename.clone(),
                    ..entry.clone()
                });
            }
            entries.push(entry);
        }
        println!(
            "KERR_LIVE frame={f:04}/{} t={disk_t:.3} dt={dt:.2}s \
             mrays_s={mrays_s:.2} eta={eta_s:.0}s tonemaps={} \
             red_bits=0x{red_bits:016x} sha256={primary_sha}",
            opts.frames,
            tonemaps.len()
        );
        // Best-effort stdout flush so interactive progress lines appear promptly.
        let _ = io::stdout().flush();

        if let Some(dir) = &opts.out_dir
            && (f + 1) % 10 == 0
        {
            write_results_manifest(&dir.join("manifest.txt"), &entries)
                .map_err(rt_err)?;
            if multi {
                for (&tm, bucket) in tonemaps.iter().zip(&per_tm_entries) {
                    write_results_manifest(
                        &dir.join(tonemap_tag(tm)).join("manifest.txt"),
                        bucket,
                    )
                    .map_err(rt_err)?;
                }
            }
        }
    }
    if let Some(dir) = &opts.out_dir {
        write_results_manifest(&dir.join("manifest.txt"), &entries).map_err(rt_err)?;
        if multi {
            for (&tm, bucket) in tonemaps.iter().zip(&per_tm_entries) {
                write_results_manifest(
                    &dir.join(tonemap_tag(tm)).join("manifest.txt"),
                    bucket,
                )
                .map_err(rt_err)?;
            }
        }
    }
    Ok(())
}

#[allow(
    clippy::print_stdout,
    reason = "CLI binary reports Kerr convergence sweep digests to stdout"
)]
fn run_kerr_convergence(
    opts: &CliOptions,
    mut gpu_ctx: Option<&mut GpuCtx>,
) -> Result<(), AstroCliError> {
    let medium = make_kerr_medium(opts)?;
    let max_steps = opts.max_steps.max(1536);
    let has_gpu = gpu_ctx.is_some();
    let mut spp_levels = Vec::new();
    let mut cur = 1_u32;
    while cur < opts.spp {
        spp_levels.push(cur);
        cur = cur.saturating_mul(2);
    }
    spp_levels.push(opts.spp.max(1));

    let mut entries = Vec::with_capacity(spp_levels.len());
    for (idx, &spp) in spp_levels.iter().enumerate() {
        let mut cfg = make_kerr_cfg(opts, max_steps);
        cfg.spp = spp;
        cfg.frame_index = u64::try_from(idx).unwrap_or(0);
        let frame = render_kerr_tile_with_backend(
            &cfg,
            &medium,
            opts,
            gpu_ctx.as_deref_mut(),
            0,
            cfg.height,
        )?;
        let ppm = encode_display_ppm(&frame, opts.bloom, active_tonemap(opts));
        let sha = sha256_hex(&ppm);
        let red_bits = frame.red_channel_sum.to_bits();
        let filename = format!("kerr_convergence_{idx:04}_spp{spp}.ppm");
        println!(
            "KERR_CONVERGENCE spp={spp} red_sum={:.9} red_bits=0x{red_bits:016x} \
             sha256={sha}",
            frame.red_channel_sum
        );
        if let Some(dir) = &opts.out_dir {
            write_ppm_file(&dir.join(&filename), &ppm).map_err(rt_err)?;
        }
        entries.push(ManifestEntry {
            filename,
            mode: if has_gpu {
                "kerr-convergence-gpu".into()
            } else {
                "kerr-convergence".into()
            },
            dims: (cfg.width, cfg.height),
            spp,
            seed: cfg.seed,
            ppm_sha256: sha,
            red_bits,
        });
    }
    if let Some(dir) = &opts.out_dir {
        write_results_manifest(&dir.join("manifest.txt"), &entries).map_err(rt_err)?;
    }
    Ok(())
}

#[allow(
    clippy::print_stdout,
    reason = "CLI binary reports Kerr render progress and SHA-256 to stdout"
)]
#[expect(
    clippy::too_many_lines,
    reason = "resumable tiled Kerr still runner mirrors run_tiled_still"
)]
fn run_kerr_still(
    opts: &CliOptions,
    mut gpu_ctx: Option<&mut GpuCtx>,
    label: &str,
    out_name: &str,
) -> Result<(), AstroCliError> {
    let medium = make_kerr_medium(opts)?;
    let max_steps = opts.max_steps.max(1536);
    let cfg = make_kerr_cfg(opts, max_steps);
    let tile_h = opts
        .tile_height
        .unwrap_or(AUTO_TILE_HEIGHT)
        .min(cfg.height)
        .max(1);
    let n_tiles = cfg.height.div_ceil(tile_h);
    let has_gpu = gpu_ctx.is_some();
    let mut img = HdrImage::zeros(cfg.width, cfg.height);
    let t_total = Instant::now();
    let mut rendered_rows = 0_usize;
    let mut rendered_s = 0.0_f64;

    for t_idx in 0..n_tiles {
        let row_start = t_idx * tile_h;
        let th = tile_h.min(cfg.height - row_start);
        let row_end = row_start + th;
        let px_start = row_start * cfg.width;
        let px_end = row_end * cfg.width;
        let hdr =
            encode_tile_header(cfg.width, cfg.height, row_start, th, cfg.spp, cfg.seed);
        let ckpt_path = opts.out_dir.as_ref().map(|d| {
            d.join("tiles")
                .join(format!("tile_{t_idx:04}_y{row_start:05}_h{th:04}.hdrf32"))
        });

        let mut loaded = false;
        if opts.resume
            && let Some(p) = &ckpt_path
            && let Some(dst) = img.rgb_f32.get_mut(px_start..px_end)
            && load_tile_checkpoint(p, &hdr, dst)
        {
            println!(
                "{label} tile={:02}/{n_tiles:02} rows={row_start}..{row_end} \
                 SKIP(resume)",
                t_idx + 1
            );
            loaded = true;
        }
        if loaded {
            continue;
        }

        let t0 = Instant::now();
        let tile = render_kerr_tile_with_backend(
            &cfg,
            &medium,
            opts,
            gpu_ctx.as_deref_mut(),
            row_start,
            th,
        )?;
        let dt = t0.elapsed().as_secs_f64();
        if let Some(dst) = img.rgb_f32.get_mut(px_start..px_end) {
            for (d, &src) in dst.iter_mut().zip(&tile.rgb) {
                *d = [f64_to_f32(src[0]), f64_to_f32(src[1]), f64_to_f32(src[2])];
            }
            if let Some(p) = &ckpt_path {
                save_tile_checkpoint(p, &hdr, dst)?;
            }
        }
        rendered_rows += th;
        rendered_s += dt;
        let tile_rays = f64::from(u32::try_from(cfg.width).unwrap_or(1))
            * f64::from(u32::try_from(th).unwrap_or(1))
            * f64::from(cfg.spp);
        let mrays_s = if dt > 0.0 {
            (tile_rays / 1.0e6) / dt
        } else {
            0.0
        };
        let rem_rows = cfg.height.saturating_sub(row_end);
        let eta_s = if rendered_rows > 0 {
            (rendered_s / f64::from(u32::try_from(rendered_rows).unwrap_or(1)))
                * f64::from(u32::try_from(rem_rows).unwrap_or(0))
        } else {
            0.0
        };
        println!(
            "{label} tile={:02}/{n_tiles:02} rows={row_start}..{row_end} \
             dt={dt:.2}s mrays_s={mrays_s:.2} eta={eta_s:.0}s",
            t_idx + 1
        );
        // Best-effort stdout flush so interactive progress lines appear promptly.
        let _ = io::stdout().flush();
    }

    let elapsed_s = t_total.elapsed().as_secs_f64();
    let total_rays = f64::from(u32::try_from(cfg.width).unwrap_or(1))
        * f64::from(u32::try_from(cfg.height).unwrap_or(1))
        * f64::from(cfg.spp);
    let mrays_s = if elapsed_s > 0.0 {
        (total_rays / 1.0e6) / elapsed_s
    } else {
        0.0
    };
    let mut red_sum = 0.0_f64;
    for px in &img.rgb_f32 {
        red_sum += f64::from(px[0]);
    }
    let red_bits = red_sum.to_bits();
    let bloom_strength = if opts.bloom {
        DEFAULT_BLOOM_STRENGTH
    } else {
        0.0
    };
    let tm = active_tonemap(opts);
    if let Some(dir) = &opts.out_dir {
        let sha = write_hdr_ppm_p6_streaming_mode(
            &dir.join(out_name),
            &img,
            bloom_strength,
            tm,
        )
        .map_err(rt_err)?;
        println!(
            "{label} dims={}x{} spp={} spin={:.3} t_peak={:.0}K bloom={} \
             elapsed_s={elapsed_s:.2} mrays_s={mrays_s:.2} \
             red_bits=0x{red_bits:016x} sha256={sha}",
            cfg.width, cfg.height, cfg.spp, medium.spin, medium.t_peak_k, opts.bloom
        );
        let mut entries = vec![ManifestEntry {
            filename: out_name.into(),
            mode: if has_gpu {
                format!("{}-gpu", label.to_ascii_lowercase())
            } else {
                label.to_ascii_lowercase()
            },
            dims: (cfg.width, cfg.height),
            spp: cfg.spp,
            seed: cfg.seed,
            ppm_sha256: sha,
            red_bits,
        }];
        if cfg.width > 4096 {
            let prev_name = "kerr_imax_preview_4k.ppm";
            let (pw, ph, psha) = write_hdr_downsampled_preview_ppm_mode(
                &dir.join(prev_name),
                &img,
                bloom_strength,
                4096,
                tm,
            )
            .map_err(rt_err)?;
            println!("{label}_PREVIEW dims={pw}x{ph} sha256={psha}");
            entries.push(ManifestEntry {
                filename: prev_name.into(),
                mode: format!("{}-preview", label.to_ascii_lowercase()),
                dims: (pw, ph),
                spp: cfg.spp,
                seed: cfg.seed,
                ppm_sha256: psha,
                red_bits,
            });
        }
        write_results_manifest(&dir.join("manifest.txt"), &entries).map_err(rt_err)?;
        if opts.dual_tonemap {
            let alt_tm = if tm == ToneMapMode::GargantuaOrange {
                ToneMapMode::LuptonAsinh
            } else {
                ToneMapMode::GargantuaOrange
            };
            let alt_tag = if alt_tm == ToneMapMode::GargantuaOrange {
                "orange"
            } else {
                "asinh"
            };
            let alt_name = out_name.strip_suffix(".ppm").map_or_else(
                || format!("{out_name}_{alt_tag}.ppm"),
                |stem| format!("{stem}_{alt_tag}.ppm"),
            );
            let alt_sha = write_hdr_ppm_p6_streaming_mode(
                &dir.join(&alt_name),
                &img,
                bloom_strength,
                alt_tm,
            )
            .map_err(rt_err)?;
            println!("{label}_DUAL tm={alt_tag} file={alt_name} sha256={alt_sha}");
            if cfg.width > 4096 {
                let alt_prev = format!("kerr_imax_preview_4k_{alt_tag}.ppm");
                let (pw, ph, psha) = write_hdr_downsampled_preview_ppm_mode(
                    &dir.join(&alt_prev),
                    &img,
                    bloom_strength,
                    4096,
                    alt_tm,
                )
                .map_err(rt_err)?;
                println!(
                    "{label}_DUAL_PREVIEW tm={alt_tag} dims={pw}x{ph} \
                     file={alt_prev} sha256={psha}"
                );
            }
        }
    } else {
        println!(
            "{label} dims={}x{} spp={} spin={:.3} t_peak={:.0}K bloom={} \
             elapsed_s={elapsed_s:.2} mrays_s={mrays_s:.2} \
             red_bits=0x{red_bits:016x}",
            cfg.width, cfg.height, cfg.spp, medium.spin, medium.t_peak_k, opts.bloom
        );
    }
    Ok(())
}

#[allow(
    clippy::print_stdout,
    clippy::needless_pass_by_value,
    reason = "CLI binary reports GRMHD render metrics to stdout"
)]
fn run_kerr_grmhd(
    opts: &CliOptions,
    gpu_ctx: Option<&mut GpuCtx>,
) -> Result<(), AstroCliError> {
    let grid = if let Some(path) = &opts.grmhd_grid {
        let bytes = fs::read(path).map_err(rt_err)?;
        GrmhdGrid::from_bytes(&bytes).map_err(rt_err)?
    } else {
        let cfg_m = SyntheticMadConfig {
            dims: (96, 48, 48),
            r_in: 1.4,
            r_out: 36.0,
            spin: opts.spin,
            ..SyntheticMadConfig::default()
        };
        generate_synthetic_mad(&cfg_m).map_err(rt_err)?
    };
    grid.validate_majorants().map_err(rt_err)?;
    let max_steps = opts.max_steps.max(512);
    let cfg = make_kerr_cfg(opts, max_steps);
    let t0 = Instant::now();
    #[cfg_attr(
        not(feature = "cuda"),
        allow(unused_mut, reason = "mutably borrowed only under cuda feature")
    )]
    let mut gpu_ctx = gpu_ctx;
    #[cfg(feature = "cuda")]
    let frame = if let Some(ctx) = gpu_ctx.as_deref_mut() {
        ctx.renderer
            .render_kerr_grmhd_frame(&cfg, &grid, &ctx.rt)
            .map_err(rt_err)?
    } else {
        render_kerr_grmhd_frame_cpu(&cfg, &grid).map_err(rt_err)?
    };
    #[cfg(not(feature = "cuda"))]
    let frame = { render_kerr_grmhd_frame_cpu(&cfg, &grid).map_err(rt_err)? };
    let dt = t0.elapsed().as_secs_f64();
    let tm = active_tonemap(opts);
    let ppm =
        encode_display_ppm_with_backend(&frame, opts.bloom, tm, gpu_ctx.as_deref())?;
    let sha = sha256_hex(&ppm);
    let red_bits = frame.red_channel_sum.to_bits();
    let src_tag = if opts.grmhd_grid.is_some() {
        "file"
    } else {
        "synthetic-mad"
    };
    println!(
        "KERR_GRMHD src={src_tag} dims={}x{} spin={:.3} dt={dt:.2}s \
         red_bits=0x{red_bits:016x} sha256={sha}",
        cfg.width, cfg.height, grid.spin
    );
    if let Some(dir) = &opts.out_dir {
        write_ppm_file(&dir.join("kerr_grmhd.ppm"), &ppm).map_err(rt_err)?;
        let mut entries = vec![ManifestEntry {
            filename: "kerr_grmhd.ppm".into(),
            mode: "kerr-grmhd".into(),
            dims: (cfg.width, cfg.height),
            spp: cfg.spp,
            seed: cfg.seed,
            ppm_sha256: sha,
            red_bits,
        }];
        if opts.dual_tonemap {
            let (alt_tm, alt_tag) = if tm == ToneMapMode::GargantuaOrange {
                (ToneMapMode::LuptonAsinh, "asinh")
            } else {
                (ToneMapMode::GargantuaOrange, "orange")
            };
            let alt_name = format!("kerr_grmhd_{alt_tag}.ppm");
            let alt_ppm = encode_display_ppm(&frame, opts.bloom, alt_tm);
            let alt_sha = sha256_hex(&alt_ppm);
            write_ppm_file(&dir.join(&alt_name), &alt_ppm).map_err(rt_err)?;
            println!("KERR_GRMHD_DUAL tm={alt_tag} file={alt_name} sha256={alt_sha}");
            entries.push(ManifestEntry {
                filename: alt_name,
                mode: format!("kerr-grmhd-{alt_tag}"),
                dims: (cfg.width, cfg.height),
                spp: cfg.spp,
                seed: cfg.seed,
                ppm_sha256: alt_sha,
                red_bits,
            });
        }
        write_results_manifest(&dir.join("manifest.txt"), &entries).map_err(rt_err)?;
    }
    Ok(())
}

#[allow(
    clippy::print_stdout,
    clippy::needless_pass_by_value,
    reason = "CLI binary reports polarized GRRT metrics to stdout"
)]
fn run_kerr_pol(
    opts: &CliOptions,
    gpu_ctx: Option<&mut GpuCtx>,
) -> Result<(), AstroCliError> {
    let max_steps = opts.max_steps.max(512);
    let cfg = make_kerr_cfg(opts, max_steps);
    let t0 = Instant::now();
    #[cfg(feature = "cuda")]
    let map = if let Some(ctx) = gpu_ctx {
        let cache =
            atome_mc_cuda::driver::PtxDiskCache::from_env_or_temp("atome_astro_cli");
        let pol = atome_astro_rt::gpu::GpuKerrPolSolver::new(&ctx.rt, &cache)
            .map_err(rt_err)?;
        pol.render_kerr_pol_frame(&ctx.rt, &cfg, opts.spin, opts.freq_ghz)
            .map_err(rt_err)?
    } else {
        render_kerr_pol_frame_cpu(&cfg, opts.spin, opts.freq_ghz).map_err(rt_err)?
    };
    #[cfg(not(feature = "cuda"))]
    let map = {
        let _ = gpu_ctx;
        render_kerr_pol_frame_cpu(&cfg, opts.spin, opts.freq_ghz).map_err(rt_err)?
    };
    let dt = t0.elapsed().as_secs_f64();
    let flux = map.total_flux();
    let m_lin = map.unresolved_linear_fraction();
    let v_circ = map.unresolved_circular_fraction();
    let (b2_re, b2_im) = map.compute_beta2_mode();
    let ppm = encode_evpa_overlay_ppm(&map);
    let sha = sha256_hex(&ppm);
    println!(
        "KERR_POL dims={}x{} freq_ghz={:.1} spin={:.3} dt={dt:.2}s flux={flux:.6e} \
         m_lin={m_lin:.6} v_circ={v_circ:.6} beta2=({b2_re:.6},{b2_im:.6}) sha256={sha}",
        cfg.width, cfg.height, opts.freq_ghz, opts.spin
    );
    if let Some(dir) = &opts.out_dir {
        write_ppm_file(&dir.join("kerr_pol_evpa.ppm"), &ppm).map_err(rt_err)?;
        // Write raw linear Stokes (I, Q, U, V) f32 map with ATOMEIQU header.
        fs::create_dir_all(dir).map_err(rt_err)?;
        let stokes_path = dir.join("kerr_pol_stokes.hdrf32");
        let file = File::create(&stokes_path).map_err(rt_err)?;
        let mut w = BufWriter::new(file);
        w.write_all(b"ATOMEIQU").map_err(rt_err)?;
        w.write_all(&u32::try_from(map.width).unwrap_or(0).to_le_bytes())
            .map_err(rt_err)?;
        w.write_all(&u32::try_from(map.height).unwrap_or(0).to_le_bytes())
            .map_err(rt_err)?;
        w.write_all(&f64_to_f32(map.freq_ghz).to_le_bytes())
            .map_err(rt_err)?;
        for s in &map.pixels {
            for c in [s.i, s.q, s.u, s.v] {
                w.write_all(&f64_to_f32(c).to_le_bytes()).map_err(rt_err)?;
            }
        }
        w.flush().map_err(rt_err)?;
        let entries = [ManifestEntry {
            filename: "kerr_pol_evpa.ppm".into(),
            mode: "kerr-pol".into(),
            dims: (cfg.width, cfg.height),
            spp: cfg.spp,
            seed: cfg.seed,
            ppm_sha256: sha,
            red_bits: flux.to_bits(),
        }];
        write_results_manifest(&dir.join("manifest.txt"), &entries).map_err(rt_err)?;
    }
    Ok(())
}

#[allow(
    clippy::print_stdout,
    clippy::too_many_lines,
    clippy::needless_pass_by_value,
    reason = "CLI prints EHT Gold 2020 polarized cross-benchmark report"
)]
fn run_kerr_pol_eht_bench(
    opts: &CliOptions,
    gpu_ctx: Option<&mut GpuCtx>,
) -> Result<(), AstroCliError> {
    let size = if opts.width_set {
        opts.width.max(16)
    } else {
        48
    };
    let spin = if (opts.spin - 0.998).abs() < 1.0e-6 {
        0.9375
    } else {
        opts.spin
    };
    #[cfg(feature = "cuda")]
    let gpu_map = if let Some(ctx) = gpu_ctx {
        let cache = atome_mc_cuda::driver::PtxDiskCache::from_env_or_temp(
            "atome_astro_eht_bench",
        );
        let pol = atome_astro_rt::gpu::GpuKerrPolSolver::new(&ctx.rt, &cache)
            .map_err(rt_err)?;
        let cfg = KerrRenderConfig {
            width: size,
            height: size,
            spp: 1,
            max_steps: 384,
            camera_radius: 36.0,
            camera_elevation: 1.274,
            fov_y_rad: 0.56,
            ..KerrRenderConfig::default()
        };
        Some(
            pol.render_kerr_pol_frame(&ctx.rt, &cfg, spin, FREQ_230_GHZ)
                .map_err(rt_err)?,
        )
    } else {
        None
    };
    #[cfg(not(feature = "cuda"))]
    let gpu_map: Option<atome_astro_rt::pol::StokesMap> = {
        let _ = gpu_ctx;
        None
    };

    let rep =
        atome_astro_rt::pol::run_eht_gold_2020_benchmark(spin, size, gpu_map.as_ref())
            .map_err(rt_err)?;
    for f in &rep.freqs {
        let w_d = if f.ring_diameter_m > 0.0 {
            f.ring_width_m / f.ring_diameter_m
        } else {
            0.0
        };
        let b2_mag = f.beta2.0.hypot(f.beta2.1);
        let b2_arg = f.beta2.1.atan2(f.beta2.0);
        println!(
            "EHT_GOLD freq={:.0}GHz flux={:.4e} m_lin={:.5} v_circ={:.5} \
             beta2=({:.4},{:.4}) |b2|={:.4} arg={:.4} d_ring={:.2}M \
             w_ring={:.2}M w/d={:.3} max_viol={:.2e}",
            f.freq_ghz,
            f.total_flux,
            f.m_lin,
            f.v_circ,
            f.beta2.0,
            f.beta2.1,
            b2_mag,
            b2_arg,
            f.ring_diameter_m,
            f.ring_width_m,
            w_d,
            f.max_phys_violation
        );
    }
    println!(
        "EHT_GOLD_SUMMARY spin={:.4} size={} pw_drift={:.3e} faraday_err={:.3e} \
         gpu_diff={:?} status={}",
        rep.spin,
        rep.size,
        rep.pw_max_rel_drift,
        rep.faraday_max_err,
        rep.gpu_max_abs_diff,
        if rep.passed { "PASS" } else { "FAIL" }
    );
    if let Some(dir) = &opts.out_dir {
        fs::create_dir_all(dir).map_err(rt_err)?;
        let gpu_json = rep
            .gpu_max_abs_diff
            .map_or_else(|| "null".to_owned(), |d| format!("{d:.6e}"));
        let fmt_f = |f: &atome_astro_rt::pol::EhtFreqSummary| -> String {
            let wd = if f.ring_diameter_m > 0.0 {
                f.ring_width_m / f.ring_diameter_m
            } else {
                0.0
            };
            format!(
                "{{\"freq_ghz\":{:.0},\"flux\":{:.6e},\"m_lin\":{:.6},\
                 \"v_circ\":{:.6},\"d_ring_m\":{:.3},\"ring_width_m\":{:.3},\
                 \"width_to_diameter\":{:.4},\"beta2_re\":{:.6},\
                 \"beta2_im\":{:.6},\"beta2_mag\":{:.6},\
                 \"beta2_arg_rad\":{:.6}}}",
                f.freq_ghz,
                f.total_flux,
                f.m_lin,
                f.v_circ,
                f.ring_diameter_m,
                f.ring_width_m,
                wd,
                f.beta2.0,
                f.beta2.1,
                f.beta2.0.hypot(f.beta2.1),
                f.beta2.1.atan2(f.beta2.0),
            )
        };
        let json = format!(
            "{{\n  \"spin\": {:.4},\n  \"size\": {},\n  \
             \"pw_max_rel_drift\": {:.6e},\n  \"faraday_max_err\": {:.6e},\n  \
             \"gpu_max_abs_diff\": {gpu_json},\n  \"passed\": {},\n  \
             \"freqs\": [\n    {},\n    {},\n    {}\n  ]\n}}\n",
            rep.spin,
            rep.size,
            rep.pw_max_rel_drift,
            rep.faraday_max_err,
            rep.passed,
            fmt_f(&rep.freqs[0]),
            fmt_f(&rep.freqs[1]),
            fmt_f(&rep.freqs[2]),
        );
        fs::write(dir.join("eht_gold_2020_bench.json"), json).map_err(rt_err)?;
    }
    if !rep.passed {
        return Err(AstroCliError::GateFailed(
            "EHT Gold (2020) polarized cross-benchmark failed".into(),
        ));
    }
    Ok(())
}

#[allow(
    clippy::print_stdout,
    clippy::too_many_lines,
    reason = "CLI binary prints and writes black-hole external oracle summary"
)]
fn run_verify_oracles(opts: &CliOptions) -> Result<(), AstroCliError> {
    use std::fmt::Write as _;
    let size = if opts.width_set {
        opts.width.max(32)
    } else {
        48
    };
    let rep = atome_astro_rt::oracles::run_black_hole_oracles(size).map_err(rt_err)?;
    for s in &rep.bardeen {
        println!(
            "ORACLE_BARDEEN spin={:.3} angles={} max_rel_err={:.3e} \
             rms_rel_err={:.3e} alpha_left={:.4} alpha_right={:.4} status={}",
            s.spin,
            s.n_angles,
            s.max_rel_err,
            s.rms_rel_err,
            s.alpha_left_m,
            s.alpha_right_m,
            if s.passed { "PASS" } else { "FAIL" }
        );
    }
    let eht = &rep.eht_gold;
    for f in &eht.freqs {
        let wd = if f.ring_diameter_m > 0.0 {
            f.ring_width_m / f.ring_diameter_m
        } else {
            0.0
        };
        println!(
            "ORACLE_EHT_GOLD freq={:.0}GHz flux={:.4e} m_lin={:.5} v_circ={:.5} \
             beta2_mag={:.4} d_ring={:.3}M w_ring={:.3}M w/d={:.3} \
             max_viol={:.2e}",
            f.freq_ghz,
            f.total_flux,
            f.m_lin,
            f.v_circ,
            f.beta2.0.hypot(f.beta2.1),
            f.ring_diameter_m,
            f.ring_width_m,
            wd,
            f.max_phys_violation
        );
    }
    println!(
        "ORACLE_BH_SUMMARY bardeen_ok={} eht_ok={} pw_drift={:.3e} \
         faraday_err={:.3e} status={}",
        rep.bardeen.iter().all(|s| s.passed),
        eht.passed,
        eht.pw_max_rel_drift,
        eht.faraday_max_err,
        if rep.passed { "PASS" } else { "FAIL" }
    );
    if let Some(dir) = &opts.out_dir {
        fs::create_dir_all(dir).map_err(rt_err)?;
        let mut csv = String::from(
            "spin,n_angles,max_rel_err,rms_rel_err,alpha_left_m,alpha_right_m,passed\n",
        );
        for s in &rep.bardeen {
            let _ = writeln!(
                csv,
                "{:.3},{},{:.6e},{:.6e},{:.6},{:.6},{}",
                s.spin,
                s.n_angles,
                s.max_rel_err,
                s.rms_rel_err,
                s.alpha_left_m,
                s.alpha_right_m,
                s.passed
            );
        }
        fs::write(dir.join("oracle_bardeen_shadow.csv"), csv).map_err(rt_err)?;
        let mut eht_csv = String::from(
            "freq_ghz,flux,m_lin,v_circ,d_ring_m,ring_width_m,width_to_diameter,\
             beta2_re,beta2_im,beta2_mag,beta2_arg_rad,max_phys_violation\n",
        );
        for f in &eht.freqs {
            let wd = if f.ring_diameter_m > 0.0 {
                f.ring_width_m / f.ring_diameter_m
            } else {
                0.0
            };
            let _ = writeln!(
                eht_csv,
                "{:.0},{:.6e},{:.6},{:.6},{:.4},{:.4},{:.4},{:.6},{:.6},{:.6},\
                 {:.6},{:.3e}",
                f.freq_ghz,
                f.total_flux,
                f.m_lin,
                f.v_circ,
                f.ring_diameter_m,
                f.ring_width_m,
                wd,
                f.beta2.0,
                f.beta2.1,
                f.beta2.0.hypot(f.beta2.1),
                f.beta2.1.atan2(f.beta2.0),
                f.max_phys_violation
            );
        }
        fs::write(dir.join("oracle_eht_gold.csv"), eht_csv).map_err(rt_err)?;
    }
    if !rep.passed {
        return Err(AstroCliError::GateFailed(
            "black-hole quantitative oracle suite failed".into(),
        ));
    }
    Ok(())
}

#[allow(
    clippy::print_stdout,
    reason = "CLI binary prints deterministic polarized parity digests to stdout"
)]
fn run_kerr_pol_parity() {
    let mut s_acc = 0.0_f64;
    let mut f_acc = 0.0_f64;
    let n = 64_usize;
    for idx in 0..n {
        let t = f64::from(u32::try_from(idx).unwrap_or(0)) * 0.031_25;
        let s0 = StokesVector::new(1.0 + 0.1 * t, 0.4 - 0.05 * t, 0.2 * t, -0.05);
        let em = PolarizedEmission {
            j_i: 0.35 + 0.02 * t,
            j_q: 0.12,
            j_u: -0.04,
            j_v: 0.01,
        };
        let ab = PolarizedAbsorption {
            alpha_i: 0.08 + 0.01 * t,
            alpha_q: 0.02,
            alpha_u: -0.01,
            alpha_v: 0.005,
        };
        let fa = FaradayCoefficients {
            rho_q: 0.15 + 0.01 * t,
            rho_u: -0.03,
            rho_v: 0.42 + 0.02 * t,
        };
        let s1 = polarized_transfer_step(&s0, &em, &ab, &fa, 0.125);
        s_acc += s1.i + 1.5 * s1.q + 2.25 * s1.u + 3.125 * s1.v;

        let pos = [5.5 + 0.1 * t, 1.2 - 0.05 * t, 4.0 + 0.08 * t];
        let k = [1.0, -0.2, 0.05, -0.85];
        let f = [0.05, 0.7, 0.2, -0.15];
        let f1 = parallel_transport_step(f, k, pos, 1.0, 0.9, 0.025);
        f_acc += f1[0] + 1.5 * f1[1] + 2.25 * f1[2] + 3.125 * f1[3];
    }
    println!("KERR_POL_CPU_STOKES_BITS=0x{:016x}", s_acc.to_bits());
    println!("KERR_POL_CPU_F_BITS=0x{:016x}", f_acc.to_bits());
    let cfg = KerrRenderConfig {
        width: 16,
        height: 16,
        spp: 1,
        max_steps: 384,
        camera_radius: 36.0,
        camera_elevation: 1.274,
        fov_y_rad: 0.56,
        ..KerrRenderConfig::default()
    };
    if let Ok(map) =
        atome_astro_rt::pol::render_kerr_pol_frame_cpu(&cfg, 0.9375, FREQ_230_GHZ)
    {
        let mut t_acc = 0.0_f64;
        for s in &map.pixels {
            t_acc += s.i + 1.5 * s.q + 2.25 * s.u + 3.125 * s.v;
        }
        println!("KERR_POL_CPU_TRACE_SUM={t_acc:.17e}");
    }
}

struct BhBenchRow {
    name: &'static str,
    backend: &'static str,
    width: usize,
    height: usize,
    spp: u32,
    max_steps: u32,
    wall_ms: f64,
    throughput: f64,
    unit: &'static str,
}

#[allow(
    clippy::print_stdout,
    clippy::too_many_lines,
    reason = "CLI binary runs black hole CPU/GPU benchmark suite and prints rows"
)]
fn run_bh_bench(
    opts: &CliOptions,
    medium: &SchwarzschildDiskCorona,
    mut gpu_ctx: Option<&mut GpuCtx>,
) -> Result<(), AstroCliError> {
    let mut rows: Vec<BhBenchRow> = Vec::new();
    let emit = |rows: &mut Vec<BhBenchRow>, r: BhBenchRow| {
        println!(
            "BH_BENCH name={} backend={} dims={}x{} spp={} steps={} \
             wall_ms={:.2} thr={:.4} {}",
            r.name,
            r.backend,
            r.width,
            r.height,
            r.spp,
            r.max_steps,
            r.wall_ms,
            r.throughput,
            r.unit
        );
        rows.push(r);
    };
    let rays_m = |w: usize, h: usize, spp: u32| -> f64 {
        f64::from(u32::try_from(w).unwrap_or(1))
            * f64::from(u32::try_from(h).unwrap_or(1))
            * f64::from(spp)
            / 1.0e6
    };

    // 1. Schwarzschild GRRT CPU (256x144 @ 4 spp).
    let schw_small = RenderConfig {
        width: 256,
        height: 144,
        spp: 4,
        max_steps: 512,
        seed: opts.seed,
        frame_index: 0,
        camera_radius: 54.0,
        camera_azimuth: 0.35,
        camera_elevation: 0.105,
        fov_y_rad: 0.82,
    };
    {
        let t0 = Instant::now();
        let _ = render_frame_cpu(&schw_small, medium).map_err(rt_err)?;
        let ms = t0.elapsed().as_secs_f64() * 1_000.0;
        let mr = rays_m(256, 144, 4) / (ms / 1_000.0).max(1.0e-6);
        emit(
            &mut rows,
            BhBenchRow {
                name: "schwarzschild_grrt",
                backend: "cpu",
                width: 256,
                height: 144,
                spp: 4,
                max_steps: 512,
                wall_ms: ms,
                throughput: mr,
                unit: "mrays/s",
            },
        );
    }

    // 2. Kerr a*=0.998 GRRT CPU (256x144 @ 4 spp).
    let kerr_med = make_kerr_medium(opts)?;
    let kerr_small = KerrRenderConfig {
        width: 256,
        height: 144,
        spp: 4,
        max_steps: 512,
        seed: opts.seed,
        frame_index: 0,
        camera_radius: 36.0,
        camera_elevation: 0.045,
        fov_y_rad: 0.72,
        ..KerrRenderConfig::default()
    };
    {
        let t0 = Instant::now();
        let _ = render_kerr_frame_cpu(&kerr_small, &kerr_med).map_err(rt_err)?;
        let ms = t0.elapsed().as_secs_f64() * 1_000.0;
        let mr = rays_m(256, 144, 4) / (ms / 1_000.0).max(1.0e-6);
        emit(
            &mut rows,
            BhBenchRow {
                name: "kerr_grrt",
                backend: "cpu",
                width: 256,
                height: 144,
                spp: 4,
                max_steps: 512,
                wall_ms: ms,
                throughput: mr,
                unit: "mrays/s",
            },
        );
    }

    // 3. Kerr slow-light + ISCO flare CPU (256x144 @ 4 spp).
    {
        let mut fl_cfg = kerr_small.clone();
        fl_cfg.slow_light = true;
        fl_cfg.flare = true;
        let t0 = Instant::now();
        let _ = render_kerr_frame_cpu(&fl_cfg, &kerr_med).map_err(rt_err)?;
        let ms = t0.elapsed().as_secs_f64() * 1_000.0;
        let mr = rays_m(256, 144, 4) / (ms / 1_000.0).max(1.0e-6);
        emit(
            &mut rows,
            BhBenchRow {
                name: "kerr_slowlight_flare",
                backend: "cpu",
                width: 256,
                height: 144,
                spp: 4,
                max_steps: 512,
                wall_ms: ms,
                throughput: mr,
                unit: "mrays/s",
            },
        );
    }

    // 4. Kerr 3D GRMHD synthetic MAD CPU (256x144 @ 2 spp).
    {
        let cfg_m = SyntheticMadConfig {
            dims: (96, 48, 48),
            r_in: 1.4,
            r_out: 36.0,
            spin: opts.spin,
            ..SyntheticMadConfig::default()
        };
        let grid = generate_synthetic_mad(&cfg_m).map_err(rt_err)?;
        let mut g_cfg = kerr_small.clone();
        g_cfg.spp = 2;
        let t0 = Instant::now();
        let _ = render_kerr_grmhd_frame_cpu(&g_cfg, &grid).map_err(rt_err)?;
        let ms = t0.elapsed().as_secs_f64() * 1_000.0;
        let mr = rays_m(256, 144, 2) / (ms / 1_000.0).max(1.0e-6);
        emit(
            &mut rows,
            BhBenchRow {
                name: "kerr_grmhd_mad",
                backend: "cpu",
                width: 256,
                height: 144,
                spp: 2,
                max_steps: 512,
                wall_ms: ms,
                throughput: mr,
                unit: "mrays/s",
            },
        );
    }

    // 5. Kerr 4-Stokes polarized 230 GHz CPU (128x128).
    {
        let mut p_cfg = kerr_small.clone();
        p_cfg.width = 128;
        p_cfg.height = 128;
        p_cfg.spp = 1;
        let t0 = Instant::now();
        let _ =
            render_kerr_pol_frame_cpu(&p_cfg, opts.spin, FREQ_230_GHZ).map_err(rt_err)?;
        let ms = t0.elapsed().as_secs_f64() * 1_000.0;
        let mr = rays_m(128, 128, 1) / (ms / 1_000.0).max(1.0e-6);
        emit(
            &mut rows,
            BhBenchRow {
                name: "kerr_pol_230ghz",
                backend: "cpu",
                width: 128,
                height: 128,
                spp: 1,
                max_steps: 512,
                wall_ms: ms,
                throughput: mr,
                unit: "mrays/s",
            },
        );
    }

    // 6. Post-processing bloom + tonemap + PPM P6 encode (1280x720).
    {
        let img = HdrImage::zeros(1_280, 720);
        let t0 = Instant::now();
        let tmp = std::env::temp_dir().join("atome_bh_bench_pp.ppm");
        let _ = write_hdr_ppm_p6_streaming_mode(
            &tmp,
            &img,
            DEFAULT_BLOOM_STRENGTH,
            ToneMapMode::GargantuaOrange,
        )
        .map_err(rt_err)?;
        let ms = t0.elapsed().as_secs_f64() * 1_000.0;
        // Best-effort temp file cleanup after streaming benchmark.
        let _ = fs::remove_file(&tmp);
        let mpx = (1_280.0 * 720.0 / 1.0e6) / (ms / 1_000.0).max(1.0e-6);
        emit(
            &mut rows,
            BhBenchRow {
                name: "postproc_bloom_ppm",
                backend: "cpu",
                width: 1_280,
                height: 720,
                spp: 1,
                max_steps: 0,
                wall_ms: ms,
                throughput: mpx,
                unit: "mpx/s",
            },
        );
    }

    #[cfg(feature = "cuda")]
    if let Some(ctx) = gpu_ctx.as_deref_mut() {
        let exec = atome_astro_rt::gpu::GpuExecOptions {
            steps_per_launch: opts.steps_per_launch,
            chunk_spp_override: opts.chunk_spp,
        };
        let schw_prod = RenderConfig {
            width: 1_920,
            height: 1_080,
            spp: 16,
            max_steps: 1_024,
            ..schw_small
        };
        for (name, cfg) in [
            ("schwarzschild_grrt", &schw_small),
            ("schwarzschild_grrt_1080p", &schw_prod),
        ] {
            let t0 = Instant::now();
            let _ = ctx
                .renderer
                .render_tile(cfg, medium, &ctx.rt, &exec, 0, cfg.height)
                .map_err(rt_err)?;
            let ms = t0.elapsed().as_secs_f64() * 1_000.0;
            let mr = rays_m(cfg.width, cfg.height, cfg.spp) / (ms / 1_000.0).max(1.0e-6);
            emit(
                &mut rows,
                BhBenchRow {
                    name,
                    backend: "gpu",
                    width: cfg.width,
                    height: cfg.height,
                    spp: cfg.spp,
                    max_steps: cfg.max_steps,
                    wall_ms: ms,
                    throughput: mr,
                    unit: "mrays/s",
                },
            );
        }

        let kerr_prod = KerrRenderConfig {
            width: 1_920,
            height: 1_080,
            spp: 16,
            max_steps: 1_536,
            ..kerr_small.clone()
        };
        for (name, cfg) in [("kerr_grrt", &kerr_small), ("kerr_grrt_1080p", &kerr_prod)] {
            let t0 = Instant::now();
            let _ = ctx
                .renderer
                .render_kerr_tile(cfg, &kerr_med, &ctx.rt, &exec, 0, cfg.height)
                .map_err(rt_err)?;
            let ms = t0.elapsed().as_secs_f64() * 1_000.0;
            let mr = rays_m(cfg.width, cfg.height, cfg.spp) / (ms / 1_000.0).max(1.0e-6);
            emit(
                &mut rows,
                BhBenchRow {
                    name,
                    backend: "gpu",
                    width: cfg.width,
                    height: cfg.height,
                    spp: cfg.spp,
                    max_steps: cfg.max_steps,
                    wall_ms: ms,
                    throughput: mr,
                    unit: "mrays/s",
                },
            );
        }

        // GPU 4-Stokes kernel throughput (65,536 rays x 64 steps).
        let cache = atome_mc_cuda::driver::PtxDiskCache::from_env_or_temp(
            "atome_astro_pol_bench",
        );
        let pol = atome_astro_rt::gpu::GpuKerrPolSolver::new(&ctx.rt, &cache)
            .map_err(rt_err)?;
        let s = ctx.rt.default_stream();
        let n_r = 65_536_usize;
        let mut d_i = ctx.rt.htod(&s, &vec![1.0_f64; n_r]).map_err(rt_err)?;
        let mut d_q = ctx.rt.htod(&s, &vec![0.2_f64; n_r]).map_err(rt_err)?;
        let mut d_u = ctx.rt.htod(&s, &vec![0.1_f64; n_r]).map_err(rt_err)?;
        let mut d_v = ctx.rt.alloc_zeros::<f64>(&s, n_r).map_err(rt_err)?;
        let d_em = ctx.rt.htod(&s, &vec![0.3_f64; n_r]).map_err(rt_err)?;
        let d_ab = ctx.rt.htod(&s, &vec![0.05_f64; n_r]).map_err(rt_err)?;
        let d_fa = ctx.rt.htod(&s, &vec![0.15_f64; n_r]).map_err(rt_err)?;
        let t0 = Instant::now();
        for _ in 0..64_u32 {
            pol.launch_pol_step(
                &mut d_i,
                &mut d_q,
                &mut d_u,
                &mut d_v,
                (&d_em, &d_em, &d_em, &d_ab),
                (&d_ab, &d_ab, &d_ab, &d_ab),
                (&d_fa, &d_fa, &d_fa),
                0.05,
                u32::try_from(n_r).unwrap_or(0),
            )
            .map_err(rt_err)?;
        }
        ctx.rt.dtoh_into(&s, &d_i, &mut vec![0.0_f64; n_r])?;
        let ms = t0.elapsed().as_secs_f64() * 1_000.0;
        let msteps = (65_536.0 * 64.0 / 1.0e6) / (ms / 1_000.0).max(1.0e-6);
        emit(
            &mut rows,
            BhBenchRow {
                name: "kerr_pol_step_kernel",
                backend: "gpu",
                width: 256,
                height: 256,
                spp: 64,
                max_steps: 64,
                wall_ms: ms,
                throughput: msteps,
                unit: "msteps/s",
            },
        );
        // End-to-end GPU benchmarks for slowlight, GRMHD, polarized, and postproc.
        let fl_gpu = KerrRenderConfig {
            width: 256,
            height: 144,
            spp: 4,
            max_steps: 512,
            slow_light: true,
            flare: true,
            flare_radius: 2.2,
            ..KerrRenderConfig::default()
        };
        let t_sl = Instant::now();
        let _ = ctx
            .renderer
            .render_kerr_slowlight_tile(&fl_gpu, &kerr_med, &ctx.rt, &exec, 0, 144)
            .map_err(rt_err)?;
        let ms_sl = t_sl.elapsed().as_secs_f64() * 1_000.0;
        emit(
            &mut rows,
            BhBenchRow {
                name: "kerr_slowlight_flare",
                backend: "gpu",
                width: 256,
                height: 144,
                spp: 4,
                max_steps: 512,
                wall_ms: ms_sl,
                throughput: (256.0 * 144.0 * 4.0 / 1.0e6) / (ms_sl / 1_000.0).max(1.0e-6),
                unit: "mrays/s",
            },
        );
        let grid_b = generate_synthetic_mad(&SyntheticMadConfig {
            dims: (32, 24, 32),
            spin: opts.spin,
            ..SyntheticMadConfig::default()
        })
        .map_err(rt_err)?;
        let g_gpu = KerrRenderConfig {
            width: 256,
            height: 144,
            spp: 2,
            max_steps: 512,
            ..KerrRenderConfig::default()
        };
        let t_gr = Instant::now();
        let _ = ctx
            .renderer
            .render_kerr_grmhd_frame(&g_gpu, &grid_b, &ctx.rt)
            .map_err(rt_err)?;
        let ms_gr = t_gr.elapsed().as_secs_f64() * 1_000.0;
        emit(
            &mut rows,
            BhBenchRow {
                name: "kerr_grmhd_mad",
                backend: "gpu",
                width: 256,
                height: 144,
                spp: 2,
                max_steps: 512,
                wall_ms: ms_gr,
                throughput: (256.0 * 144.0 * 2.0 / 1.0e6) / (ms_gr / 1_000.0).max(1.0e-6),
                unit: "mrays/s",
            },
        );
        let p_gpu = KerrRenderConfig {
            width: 128,
            height: 128,
            spp: 1,
            max_steps: 512,
            ..KerrRenderConfig::default()
        };
        let t_pl = Instant::now();
        let _ = pol
            .render_kerr_pol_frame(&ctx.rt, &p_gpu, opts.spin, FREQ_230_GHZ)
            .map_err(rt_err)?;
        let ms_pl = t_pl.elapsed().as_secs_f64() * 1_000.0;
        emit(
            &mut rows,
            BhBenchRow {
                name: "kerr_pol_230ghz",
                backend: "gpu",
                width: 128,
                height: 128,
                spp: 1,
                max_steps: 512,
                wall_ms: ms_pl,
                throughput: (128.0 * 128.0 / 1.0e6) / (ms_pl / 1_000.0).max(1.0e-6),
                unit: "mrays/s",
            },
        );
        let pp =
            atome_astro_rt::gpu::GpuPostProc::new(&ctx.rt, &cache).map_err(rt_err)?;
        let img_pp = HdrImage::zeros(1_280, 720);
        let t_pp = Instant::now();
        let _ = pp
            .encode_hdr_rgb_u8(
                &ctx.rt,
                &img_pp,
                DEFAULT_BLOOM_STRENGTH,
                ToneMapMode::GargantuaOrange,
            )
            .map_err(rt_err)?;
        let ms_pp = t_pp.elapsed().as_secs_f64() * 1_000.0;
        emit(
            &mut rows,
            BhBenchRow {
                name: "postproc_bloom_ppm",
                backend: "gpu",
                width: 1_280,
                height: 720,
                spp: 1,
                max_steps: 0,
                wall_ms: ms_pp,
                throughput: (1_280.0 * 720.0 / 1.0e6) / (ms_pp / 1_000.0).max(1.0e-6),
                unit: "mpx/s",
            },
        );
    }
    let _ = &mut gpu_ctx;

    if let Some(dir) = &opts.out_dir {
        use std::fmt::Write as _;
        fs::create_dir_all(dir).map_err(rt_err)?;
        let mut csv = String::from(
            "name,backend,width,height,spp,max_steps,wall_ms,throughput,unit\n",
        );
        let mut json = String::from("[\n");
        for (idx, r) in rows.iter().enumerate() {
            let _ = writeln!(
                csv,
                "{},{},{},{},{},{},{:.3},{:.4},{}",
                r.name,
                r.backend,
                r.width,
                r.height,
                r.spp,
                r.max_steps,
                r.wall_ms,
                r.throughput,
                r.unit
            );
            let comma = if idx + 1 < rows.len() { "," } else { "" };
            let _ = writeln!(
                json,
                "  {{\"name\":\"{}\",\"backend\":\"{}\",\"width\":{},\
                 \"height\":{},\"spp\":{},\"max_steps\":{},\"wall_ms\":{:.3},\
                 \"throughput\":{:.4},\"unit\":\"{}\"}}{comma}",
                r.name,
                r.backend,
                r.width,
                r.height,
                r.spp,
                r.max_steps,
                r.wall_ms,
                r.throughput,
                r.unit
            );
        }
        json.push_str("]\n");
        fs::write(dir.join("bench_blackhole.csv"), csv).map_err(rt_err)?;
        fs::write(dir.join("bench_blackhole.json"), json).map_err(rt_err)?;
    }
    Ok(())
}

fn main() -> ExitCode {
    let raw_args: Vec<String> = env::args().skip(1).collect();
    let (log_cfg, rest_args) = match parse_global_log_args(&raw_args) {
        Ok(pair) => pair,
        Err(err) => return report_and_exit(&err),
    };
    if let Err(err) = init_logging(&log_cfg) {
        return report_and_exit(&err);
    }
    let opts = match parse_cli(&rest_args) {
        Ok(Some(o)) => o,
        Ok(None) => {
            print_usage();
            return ExitCode::SUCCESS;
        }
        Err(err) => return report_and_exit(&err),
    };
    let mut gpu_ctx = match init_gpu_ctx(opts.gpu) {
        Ok(ctx) => ctx,
        Err(err) => return report_and_exit(&err),
    };
    let medium = SchwarzschildDiskCorona::default();
    let res = match opts.mode {
        Mode::Hero => run_hero(&opts, &medium, gpu_ctx.as_mut()),
        Mode::Imax => {
            run_tiled_still(&opts, &medium, gpu_ctx.as_mut(), "IMAX", "imax_18k.ppm")
        }
        Mode::Parity => run_parity(&opts, &medium, gpu_ctx.as_mut()),
        Mode::Orbit => run_orbit(&opts, &medium, gpu_ctx.as_mut()),
        Mode::Convergence => run_convergence(&opts, &medium, gpu_ctx.as_mut()),
        Mode::Kerr => run_kerr_still(&opts, gpu_ctx.as_mut(), "KERR", "kerr.ppm"),
        Mode::KerrImax => {
            run_kerr_still(&opts, gpu_ctx.as_mut(), "KERR_IMAX", "kerr_imax_18k.ppm")
        }
        Mode::KerrOrbit => run_kerr_orbit(&opts, gpu_ctx.as_mut()),
        Mode::KerrLive => run_kerr_live(&opts, gpu_ctx.as_mut()),
        Mode::KerrConvergence => run_kerr_convergence(&opts, gpu_ctx.as_mut()),
        Mode::KerrParity => run_kerr_parity(&opts, gpu_ctx.as_mut()),
        Mode::KerrGrmhd => run_kerr_grmhd(&opts, gpu_ctx.as_mut()),
        Mode::KerrPol => run_kerr_pol(&opts, gpu_ctx.as_mut()),
        Mode::KerrPolParity => {
            run_kerr_pol_parity();
            Ok(())
        }
        Mode::KerrPolEhtBench => run_kerr_pol_eht_bench(&opts, gpu_ctx.as_mut()),
        Mode::VerifyOracles => run_verify_oracles(&opts),
        Mode::Bench => run_bh_bench(&opts, &medium, gpu_ctx.as_mut()),
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => report_and_exit(&err),
    }
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_hero_parity_orbit_and_help_flags() -> Result<(), AstroCliError> {
        let help = parse_cli(&["--help".into()])?;
        assert!(help.is_none());

        let parsed = parse_cli(&[
            "--mode".into(),
            "orbit".into(),
            "--width".into(),
            "64".into(),
            "--height".into(),
            "48".into(),
            "--spp".into(),
            "4".into(),
            "--frames".into(),
            "12".into(),
            "--chunk-spp".into(),
            "2".into(),
            "--steps-per-launch".into(),
            "8".into(),
            "--cam-el".into(),
            "0.12".into(),
            "--cam-radius".into(),
            "30.0".into(),
            "--fov".into(),
            "0.7".into(),
            "--seed".into(),
            "0xDEAD_BEEF".replace('_', ""),
            "--gpu".into(),
            "--bloom".into(),
            "--resume".into(),
        ])?;
        let opts = parsed
            .ok_or_else(|| AstroCliError::Runtime("expected options".to_owned()))?;
        assert_eq!(opts.mode, Mode::Orbit);
        assert_eq!(opts.width, 64);
        assert_eq!(opts.height, 48);
        assert_eq!(opts.spp, 4);
        assert_eq!(opts.frames, 12);
        assert_eq!(opts.chunk_spp, Some(2));
        assert_eq!(opts.steps_per_launch, 8);
        assert!(opts.gpu);
        assert!(opts.bloom);
        assert!(opts.resume);
        assert_eq!(opts.seed, 0xDEAD_BEEF);

        let hero = parse_cli(&["--mode".into(), "hero".into()])?
            .ok_or_else(|| AstroCliError::Runtime("expected hero".to_owned()))?;
        assert_eq!(hero.mode, Mode::Hero);

        let imax = parse_cli(&["--mode".into(), "imax".into()])?
            .ok_or_else(|| AstroCliError::Runtime("expected imax".to_owned()))?;
        assert_eq!(imax.mode, Mode::Imax);
        assert_eq!(imax.width, IMAX_DEFAULT_WIDTH);
        assert_eq!(imax.height, IMAX_DEFAULT_HEIGHT);
        assert!(imax.bloom);

        let imax_sm = parse_cli(&[
            "--mode".into(),
            "imax".into(),
            "--width".into(),
            "640".into(),
            "--height".into(),
            "448".into(),
            "--tile-height".into(),
            "128".into(),
        ])?
        .ok_or_else(|| AstroCliError::Runtime("expected imax_sm".to_owned()))?;
        assert_eq!(imax_sm.width, 640);
        assert_eq!(imax_sm.height, 448);
        assert_eq!(imax_sm.tile_height, Some(128));

        let k_orb = parse_cli(&["--mode".into(), "kerr-orbit".into()])?
            .ok_or_else(|| AstroCliError::Runtime("expected kerr-orbit".to_owned()))?;
        assert_eq!(k_orb.mode, Mode::KerrOrbit);
        assert_eq!(active_tonemap(&k_orb), ToneMapMode::LuptonAsinh);

        let k_conv = parse_cli(&["--mode".into(), "kerr-convergence".into()])?
            .ok_or_else(|| {
                AstroCliError::Runtime("expected kerr-convergence".to_owned())
            })?;
        assert_eq!(k_conv.mode, Mode::KerrConvergence);
        Ok(())
    }

    #[test]
    fn parses_kerr_live_and_orange_tonemap_flags() -> Result<(), AstroCliError> {
        let k_live = parse_cli(&[
            "--mode".into(),
            "kerr-live".into(),
            "--duration".into(),
            "60".into(),
            "--disk-time".into(),
            "12.5".into(),
            "--tonemap".into(),
            "orange".into(),
        ])?
        .ok_or_else(|| AstroCliError::Runtime("expected kerr-live".to_owned()))?;
        assert_eq!(k_live.mode, Mode::KerrLive);
        assert_eq!(k_live.frames, 240);
        assert!((k_live.duration - 60.0).abs() < 1.0e-12);
        assert!((k_live.disk_time - 12.5).abs() < 1.0e-12);
        assert_eq!(active_tonemap(&k_live), ToneMapMode::GargantuaOrange);

        let multi = parse_cli(&[
            "--mode".into(),
            "kerr-live".into(),
            "--tonemap".into(),
            "orange,asinh,aces".into(),
        ])?
        .ok_or_else(|| {
            AstroCliError::Runtime("expected multi-tonemap kerr-live".to_owned())
        })?;
        assert_eq!(multi.tonemap, Some(ToneMapMode::GargantuaOrange));
        assert_eq!(
            multi.tonemap_list,
            vec![
                ToneMapMode::GargantuaOrange,
                ToneMapMode::LuptonAsinh,
                ToneMapMode::AcesFilmic,
            ]
        );
        Ok(())
    }

    #[test]
    fn parses_v030_kerr_grmhd_pol_and_flare_flags() -> Result<(), AstroCliError> {
        let g = parse_cli(&[
            "--mode".into(),
            "kerr-grmhd".into(),
            "--synthetic-mad".into(),
            "--dual-tonemap".into(),
        ])?
        .ok_or_else(|| AstroCliError::Runtime("expected kerr-grmhd".to_owned()))?;
        assert_eq!(g.mode, Mode::KerrGrmhd);
        assert!(g.synthetic_mad);
        assert!(g.dual_tonemap);

        let p = parse_cli(&[
            "--mode".into(),
            "kerr-pol".into(),
            "--freq".into(),
            "345.0".into(),
        ])?
        .ok_or_else(|| AstroCliError::Runtime("expected kerr-pol".to_owned()))?;
        assert_eq!(p.mode, Mode::KerrPol);
        assert!((p.freq_ghz - 345.0).abs() < 1.0e-12);

        let pp = parse_cli(&["--mode".into(), "kerr-pol-parity".into()])?.ok_or_else(
            || AstroCliError::Runtime("expected kerr-pol-parity".to_owned()),
        )?;
        assert_eq!(pp.mode, Mode::KerrPolParity);

        let fl = parse_cli(&[
            "--mode".into(),
            "kerr".into(),
            "--slow-light".into(),
            "--flare".into(),
            "--flare-radius".into(),
            "2.6".into(),
            "--flare-width".into(),
            "0.36".into(),
            "--flare-temp".into(),
            "14000".into(),
        ])?
        .ok_or_else(|| AstroCliError::Runtime("expected flare opts".to_owned()))?;
        assert!(fl.slow_light && fl.flare);
        assert!((fl.flare_radius - 2.6).abs() < 1.0e-12);
        assert!((fl.flare_width - 0.36).abs() < 1.0e-12);
        assert!((fl.flare_temp_k - 14_000.0).abs() < 1.0e-12);
        Ok(())
    }

    #[test]
    fn rejects_unknown_mode_and_invalid_flags() {
        assert!(parse_cli(&["--mode".into(), "bogus".into()]).is_err());
        assert!(parse_cli(&["--bogus".into(), "1".into()]).is_err());
        assert!(parse_cli(&["--chunk-spp".into(), "0".into()]).is_err());
        assert!(parse_cli(&["--steps-per-launch".into(), "0".into()]).is_err());
        assert!(parse_cli(&["--cam-radius".into(), "1.0".into()]).is_err());
        assert!(parse_cli(&["--fov".into(), "5.0".into()]).is_err());
        assert!(parse_cli(&["--freq".into(), "0.0".into()]).is_err());
        assert!(parse_cli(&["--flare-width".into(), "0.0".into()]).is_err());
        assert!(parse_cli(&["--flare-temp".into(), "50.0".into()]).is_err());
    }
}
