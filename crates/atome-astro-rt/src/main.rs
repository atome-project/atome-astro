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

use atome_astro_rt::gpu::DEFAULT_STEPS_PER_LAUNCH;
use atome_astro_rt::kerr::{
    KerrDiskCorona, KerrMetric, KerrRenderConfig, render_kerr_frame_cpu,
    render_kerr_frame_cuda_emulated, render_kerr_tile_cpu,
};
use atome_astro_rt::medium::SchwarzschildDiskCorona;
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
    out_dir: Option<PathBuf>,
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
            out_dir: None,
        }
    }
}

/// Parses hexadecimal (`0x...`) or decimal `u64` seeds.
fn parse_u64(raw: &str) -> Result<u64, String> {
    if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16)
            .map_err(|_| format!("invalid hex u64 argument: {raw}"))
    } else {
        raw.parse::<u64>()
            .map_err(|_| format!("invalid decimal u64 argument: {raw}"))
    }
}

/// Parses finite `f64` camera arguments.
fn parse_f64(flag: &str, raw: &str) -> Result<f64, String> {
    let v = raw
        .parse::<f64>()
        .map_err(|_| format!("invalid {flag} '{raw}'"))?;
    if !v.is_finite() {
        return Err(format!("{flag} must be finite, got '{raw}'"));
    }
    Ok(v)
}

/// Applies one `--flag value` pair to `opts`.
#[expect(clippy::too_many_lines, reason = "flat CLI flag dispatch table")]
fn apply_cli_value(opts: &mut CliOptions, flag: &str, val: &str) -> Result<(), String> {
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
                _ => return Err(format!("unknown mode '{val}'")),
            };
        }
        "--width" => {
            opts.width = val
                .parse::<usize>()
                .map_err(|_| format!("invalid --width '{val}'"))?;
            opts.width_set = true;
        }
        "--height" => {
            opts.height = val
                .parse::<usize>()
                .map_err(|_| format!("invalid --height '{val}'"))?;
            opts.height_set = true;
        }
        "--tile-height" => {
            let th = val
                .parse::<usize>()
                .map_err(|_| format!("invalid --tile-height '{val}'"))?;
            if th == 0 {
                opts.tile_height = None;
            } else {
                opts.tile_height = Some(th);
            }
        }
        "--spp" => {
            opts.spp = val
                .parse::<u32>()
                .map_err(|_| format!("invalid --spp '{val}'"))?;
        }
        "--frames" => {
            opts.frames = val
                .parse::<u32>()
                .map_err(|_| format!("invalid --frames '{val}'"))?;
            opts.frames_set = true;
        }
        "--max-steps" => {
            opts.max_steps = val
                .parse::<u32>()
                .map_err(|_| format!("invalid --max-steps '{val}'"))?;
        }
        "--chunk-spp" => {
            let c = val
                .parse::<u32>()
                .map_err(|_| format!("invalid --chunk-spp '{val}'"))?;
            if c == 0 {
                return Err("--chunk-spp must be >= 1".into());
            }
            opts.chunk_spp = Some(c);
        }
        "--steps-per-launch" => {
            let s = val
                .parse::<u32>()
                .map_err(|_| format!("invalid --steps-per-launch '{val}'"))?;
            if s == 0 {
                return Err("--steps-per-launch must be >= 1".into());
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
                return Err("--cam-radius must be > 2.5".into());
            }
            opts.cam_radius = r;
            opts.cam_radius_set = true;
        }
        "--fov" => {
            let f = parse_f64("--fov", val)?;
            if f <= 0.05 || f >= 2.8 {
                return Err("--fov must lie in (0.05, 2.8) radians".into());
            }
            opts.fov_y_rad = f;
            opts.fov_set = true;
        }
        "--spin" => {
            let s = parse_f64("--spin", val)?;
            if !(0.0..1.0).contains(&s) {
                return Err("--spin must lie in [0.0, 1.0)".into());
            }
            opts.spin = s;
        }
        "--duration" => {
            let d = parse_f64("--duration", val)?;
            if d < 0.0 {
                return Err("--duration must be >= 0".into());
            }
            opts.duration = d;
        }
        "--disk-time" => {
            opts.disk_time = parse_f64("--disk-time", val)?;
        }
        "--t-peak" => {
            let t = parse_f64("--t-peak", val)?;
            if t <= 100.0 {
                return Err("--t-peak must be > 100 K".into());
            }
            opts.t_peak_k = Some(t);
        }
        "--tonemap" => {
            opts.tonemap = Some(match val {
                "asinh" => ToneMapMode::LuptonAsinh,
                "aces" => ToneMapMode::AcesFilmic,
                "orange" => ToneMapMode::GargantuaOrange,
                _ => {
                    return Err(format!(
                        "unknown --tonemap '{val}' (expected asinh|aces|orange)"
                    ));
                }
            });
        }
        "--seed" => opts.seed = parse_u64(val)?,
        "--out-dir" => opts.out_dir = Some(PathBuf::from(val)),
        _ => return Err(format!("unknown flag '{flag}'")),
    }
    Ok(())
}

/// Parses CLI arguments; returns `Ok(None)` when `--help` is requested.
fn parse_cli(args: &[String]) -> Result<Option<CliOptions>, String> {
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
            _ => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| format!("missing value for {flag}"))?;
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
    } else if matches!(opts.mode, Mode::Kerr | Mode::KerrLive) {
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

// - cli execution section                                                            - //

#[allow(
    clippy::print_stdout,
    reason = "CLI binary prints help summary to stdout"
)]
fn print_usage() {
    println!("atome-astro — verified astrophysics & cosmology Monte Carlo renderer");
    println!(
        "usage: atome-astro [--mode hero|imax|orbit|convergence|parity|\
         kerr|kerr-imax|kerr-orbit|kerr-live|kerr-convergence|kerr-parity] \
         [--width N] [--height N]"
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
         [--t-peak K] [--tonemap asinh|aces|orange] [--out-dir DIR]"
    );
}

#[cfg(feature = "cuda")]
struct GpuCtx {
    rt: atome_mc_cuda::driver::CudaRuntime,
    renderer: atome_astro_rt::gpu::GpuRenderer,
}

#[cfg(feature = "cuda")]
#[allow(
    clippy::print_stdout,
    reason = "CLI binary reports active GPU device provenance"
)]
fn init_gpu_ctx(enabled: bool) -> Result<Option<GpuCtx>, String> {
    if !enabled {
        return Ok(None);
    }
    let rt = atome_mc_cuda::driver::CudaRuntime::try_init(0)
        .map_err(|e| format!("failed to initialize CUDA device 0: {e}"))?;
    let cache = atome_mc_cuda::driver::PtxDiskCache::from_env_or_temp("atome_astro_cli");
    let renderer = atome_astro_rt::gpu::GpuRenderer::new(&rt, &cache)
        .map_err(|e| format!("failed to build GPU renderer: {e}"))?;
    println!(
        "ASTRO_GPU_DEVICE={} ({})",
        rt.info.name,
        rt.info.arch.sm_tag()
    );
    Ok(Some(GpuCtx { rt, renderer }))
}

#[cfg(not(feature = "cuda"))]
struct GpuCtx;

#[cfg(not(feature = "cuda"))]
fn init_gpu_ctx(enabled: bool) -> Result<Option<GpuCtx>, String> {
    if enabled {
        return Err("--gpu requires building atome-astro with --features cuda".into());
    }
    Ok(None)
}

fn render_with_backend(
    cfg: &RenderConfig,
    medium: &SchwarzschildDiskCorona,
    opts: &CliOptions,
    gpu_ctx: Option<&mut GpuCtx>,
) -> Result<FrameBuffer, String> {
    #[cfg(feature = "cuda")]
    if let Some(ctx) = gpu_ctx {
        let exec = atome_astro_rt::gpu::GpuExecOptions {
            steps_per_launch: opts.steps_per_launch,
            chunk_spp_override: opts.chunk_spp,
        };
        return ctx
            .renderer
            .render_frame(cfg, medium, &ctx.rt, &exec)
            .map_err(|e| e.to_string());
    }
    let _ = (gpu_ctx, opts);
    render_frame_cpu(cfg, medium).map_err(|e| e.to_string())
}

fn render_tile_with_backend(
    cfg: &RenderConfig,
    medium: &SchwarzschildDiskCorona,
    opts: &CliOptions,
    gpu_ctx: Option<&mut GpuCtx>,
    row_start: usize,
    tile_height: usize,
) -> Result<FrameBuffer, String> {
    #[cfg(feature = "cuda")]
    if let Some(ctx) = gpu_ctx {
        let exec = atome_astro_rt::gpu::GpuExecOptions {
            steps_per_launch: opts.steps_per_launch,
            chunk_spp_override: opts.chunk_spp,
        };
        return ctx
            .renderer
            .render_tile(cfg, medium, &ctx.rt, &exec, row_start, tile_height)
            .map_err(|e| e.to_string());
    }
    let _ = (gpu_ctx, opts);
    render_tile_cpu(cfg, medium, row_start, tile_height).map_err(|e| e.to_string())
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
    fs::rename(&tmp, path).map_err(|e| e.to_string())?;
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
) -> Result<(), String> {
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
            .map_err(|e| e.to_string())?;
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
            .map_err(|e| e.to_string())?;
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
        write_results_manifest(&dir.join("manifest.txt"), &entries)
            .map_err(|e| e.to_string())?;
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
        | Mode::KerrLive => ToneMapMode::LuptonAsinh,
        Mode::Convergence | Mode::Parity | Mode::KerrConvergence | Mode::KerrParity => {
            ToneMapMode::AcesFilmic
        }
    })
}

fn encode_display_ppm(frame: &FrameBuffer, bloom: bool, mode: ToneMapMode) -> Vec<u8> {
    let strength = if bloom { DEFAULT_BLOOM_STRENGTH } else { 0.0 };
    encode_ppm_p6_with_mode(frame, strength, mode)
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
) -> Result<(), String> {
    let cfg = make_render_cfg(opts, opts.spp, 0);
    let t_cpu = Instant::now();
    let cpu = render_frame_cpu(&cfg, medium).map_err(|e| e.to_string())?;
    let cpu_s = t_cpu.elapsed().as_secs_f64();

    let has_gpu = gpu_ctx.is_some();
    let t_gpu = Instant::now();
    let gpu = match gpu_ctx {
        Some(ctx) => render_with_backend(&cfg, medium, opts, Some(ctx))?,
        None => render_frame_cuda_emulated(&cfg, medium).map_err(|e| e.to_string())?,
    };
    let gpu_s = t_gpu.elapsed().as_secs_f64();

    let report = compare_frames_ulp(&cpu, &gpu).map_err(|e| e.to_string())?;
    if has_gpu {
        if !report.max_abs_diff.is_finite() || report.max_abs_diff > 1.0e-9 {
            return Err(format!(
                "live GPU parity exceeded 1e-9: max_ulp={} max_abs_diff={:.3e}",
                report.max_ulp_diff, report.max_abs_diff
            ));
        }
    } else if report.max_ulp_diff != 0 || report.mismatched_channels != 0 {
        return Err(format!(
            "parity failed: max_ulp={} mismatched={}",
            report.max_ulp_diff, report.mismatched_channels
        ));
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
        write_ppm_file(&dir.join("parity_cpu.ppm"), &cpu_ppm)
            .map_err(|e| e.to_string())?;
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
            write_ppm_file(&dir.join("parity_gpu.ppm"), &gpu_ppm)
                .map_err(|e| e.to_string())?;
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
        write_ppm_file(&dir.join("parity_triptych.ppm"), &triptych)
            .map_err(|e| e.to_string())?;
        write_results_manifest(&dir.join("manifest.txt"), &entries)
            .map_err(|e| e.to_string())?;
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
) -> Result<(), String> {
    let n_pixels = opts.width.saturating_mul(opts.height);
    if opts.tile_height.is_some() || n_pixels > AUTO_TILE_PIXEL_THRESHOLD {
        return run_tiled_still(opts, medium, gpu_ctx, "HERO", "hero.ppm");
    }
    let cfg = make_render_cfg(opts, opts.spp, 0);
    let has_gpu = gpu_ctx.is_some();
    let t0 = Instant::now();
    let frame = render_with_backend(&cfg, medium, opts, gpu_ctx)?;
    let elapsed_s = t0.elapsed().as_secs_f64();
    let rays = f64::from(u32::try_from(cfg.width).unwrap_or(1))
        * f64::from(u32::try_from(cfg.height).unwrap_or(1))
        * f64::from(cfg.spp);
    let mrays_s = if elapsed_s > 0.0 {
        (rays / 1.0e6) / elapsed_s
    } else {
        0.0
    };
    let ppm = encode_display_ppm(&frame, opts.bloom, active_tonemap(opts));
    let sha = sha256_hex(&ppm);
    let red_bits = frame.red_channel_sum.to_bits();
    println!(
        "HERO dims={}x{} spp={} bloom={} elapsed_s={elapsed_s:.2} \
         mrays_s={mrays_s:.2} red_bits=0x{red_bits:016x} sha256={sha}",
        cfg.width, cfg.height, cfg.spp, opts.bloom
    );
    if let Some(dir) = &opts.out_dir {
        write_ppm_file(&dir.join("hero.ppm"), &ppm).map_err(|e| e.to_string())?;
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
        write_results_manifest(&dir.join("manifest.txt"), &entries)
            .map_err(|e| e.to_string())?;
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
) -> Result<(), String> {
    if opts.frames == 0 {
        return Err("--frames must be at least 1".into());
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
            write_ppm_file(&dir.join(&filename), &ppm).map_err(|e| e.to_string())?;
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
                .map_err(|e| e.to_string())?;
        }
    }
    if let Some(dir) = &opts.out_dir {
        write_results_manifest(&dir.join("manifest.txt"), &entries)
            .map_err(|e| e.to_string())?;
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
) -> Result<(), String> {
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
            write_ppm_file(&dir.join(&filename), &ppm).map_err(|e| e.to_string())?;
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
        write_results_manifest(&dir.join("manifest.txt"), &entries)
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn make_kerr_medium(opts: &CliOptions) -> Result<KerrDiskCorona, String> {
    let metric = KerrMetric::new(1.0, opts.spin).map_err(|e| e.to_string())?;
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
    }
}

fn render_kerr_tile_with_backend(
    cfg: &KerrRenderConfig,
    medium: &KerrDiskCorona,
    opts: &CliOptions,
    gpu_ctx: Option<&mut GpuCtx>,
    row_start: usize,
    tile_height: usize,
) -> Result<FrameBuffer, String> {
    #[cfg(feature = "cuda")]
    if let Some(ctx) = gpu_ctx {
        let exec = atome_astro_rt::gpu::GpuExecOptions {
            steps_per_launch: opts.steps_per_launch,
            chunk_spp_override: opts.chunk_spp,
        };
        return ctx
            .renderer
            .render_kerr_tile(cfg, medium, &ctx.rt, &exec, row_start, tile_height)
            .map_err(|e| e.to_string());
    }
    let _ = (gpu_ctx, opts);
    render_kerr_tile_cpu(cfg, medium, row_start, tile_height).map_err(|e| e.to_string())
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
) -> Result<(), String> {
    let medium = make_kerr_medium(opts)?;
    let max_steps = if opts.max_steps == 1024 {
        512
    } else {
        opts.max_steps
    };
    let cfg = make_kerr_cfg(opts, max_steps);
    let t_cpu = Instant::now();
    let cpu = render_kerr_frame_cpu(&cfg, &medium).map_err(|e| e.to_string())?;
    let cpu_s = t_cpu.elapsed().as_secs_f64();

    let has_gpu = gpu_ctx.is_some();
    let t_gpu = Instant::now();
    let gpu = match gpu_ctx {
        Some(ctx) => {
            render_kerr_tile_with_backend(&cfg, &medium, opts, Some(ctx), 0, cfg.height)?
        }
        None => {
            render_kerr_frame_cuda_emulated(&cfg, &medium).map_err(|e| e.to_string())?
        }
    };
    let gpu_s = t_gpu.elapsed().as_secs_f64();

    let report = compare_frames_ulp(&cpu, &gpu).map_err(|e| e.to_string())?;
    if has_gpu {
        if !report.max_abs_diff.is_finite() || report.max_abs_diff > 1.0e-9 {
            return Err(format!(
                "Kerr live GPU parity failed: max_ulp={} max_abs_diff={:.3e}",
                report.max_ulp_diff, report.max_abs_diff
            ));
        }
    } else if report.max_ulp_diff != 0 || report.mismatched_channels != 0 {
        return Err(format!(
            "Kerr parity failed: max_ulp={} mismatched={}",
            report.max_ulp_diff, report.mismatched_channels
        ));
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
        write_ppm_file(&dir.join("kerr_parity_cpu.ppm"), &cpu_ppm)
            .map_err(|e| e.to_string())?;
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
            write_ppm_file(&dir.join("kerr_parity_gpu.ppm"), &gpu_ppm)
                .map_err(|e| e.to_string())?;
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
            .map_err(|e| e.to_string())?;
        write_results_manifest(&dir.join("manifest.txt"), &entries)
            .map_err(|e| e.to_string())?;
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
) -> Result<(), String> {
    if opts.frames == 0 {
        return Err("--frames must be at least 1".into());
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
            write_ppm_file(&dir.join(&filename), &ppm).map_err(|e| e.to_string())?;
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
                .map_err(|e| e.to_string())?;
        }
    }
    if let Some(dir) = &opts.out_dir {
        write_results_manifest(&dir.join("manifest.txt"), &entries)
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[allow(
    clippy::print_stdout,
    reason = "CLI binary reports rendered Kerr live frames and ETA to stdout"
)]
fn run_kerr_live(
    opts: &CliOptions,
    mut gpu_ctx: Option<&mut GpuCtx>,
) -> Result<(), String> {
    if opts.frames == 0 {
        return Err("--frames must be at least 1".into());
    }
    let mut medium = make_kerr_medium(opts)?;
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
        let disk_t = opts.disk_time + opts.duration * (f64::from(f) / total_f);
        medium.disk_time = disk_t;
        let filename = format!("kerr_live_{f:04}.ppm");

        if opts.resume
            && let Some(dir) = &opts.out_dir
            && let Some(sha) =
                valid_existing_ppm(&dir.join(&filename), opts.width, opts.height)
        {
            println!(
                "KERR_LIVE frame={f:04}/{} t={disk_t:.3} SKIP(resume) sha256={sha}",
                opts.frames
            );
            entries.push(ManifestEntry {
                filename,
                mode: if has_gpu {
                    "kerr-live-gpu-resumed".into()
                } else {
                    "kerr-live-resumed".into()
                },
                dims: (opts.width, opts.height),
                spp: opts.spp,
                seed: opts.seed,
                ppm_sha256: sha,
                red_bits: 0,
            });
            continue;
        }

        // Fixed camera and frame_index=0 lock background stars and shadow RNG.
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

        let ppm = encode_display_ppm(&frame, opts.bloom, active_tonemap(opts));
        let sha = sha256_hex(&ppm);
        let red_bits = frame.red_channel_sum.to_bits();
        println!(
            "KERR_LIVE frame={f:04}/{} t={disk_t:.3} dt={dt:.2}s \
             mrays_s={mrays_s:.2} eta={eta_s:.0}s red_bits=0x{red_bits:016x} \
             sha256={sha}",
            opts.frames
        );
        if let Some(dir) = &opts.out_dir {
            write_ppm_file(&dir.join(&filename), &ppm).map_err(|e| e.to_string())?;
        }
        entries.push(ManifestEntry {
            filename,
            mode: if has_gpu {
                "kerr-live-gpu".into()
            } else {
                "kerr-live".into()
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
                .map_err(|e| e.to_string())?;
        }
    }
    if let Some(dir) = &opts.out_dir {
        write_results_manifest(&dir.join("manifest.txt"), &entries)
            .map_err(|e| e.to_string())?;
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
) -> Result<(), String> {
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
            write_ppm_file(&dir.join(&filename), &ppm).map_err(|e| e.to_string())?;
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
        write_results_manifest(&dir.join("manifest.txt"), &entries)
            .map_err(|e| e.to_string())?;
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
) -> Result<(), String> {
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
        .map_err(|e| e.to_string())?;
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
            .map_err(|e| e.to_string())?;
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
        write_results_manifest(&dir.join("manifest.txt"), &entries)
            .map_err(|e| e.to_string())?;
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
    clippy::print_stderr,
    reason = "CLI binary reports errors to stderr before returning FAILURE"
)]
fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let opts = match parse_cli(&args) {
        Ok(Some(o)) => o,
        Ok(None) => {
            print_usage();
            return ExitCode::SUCCESS;
        }
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::FAILURE;
        }
    };
    let mut gpu_ctx = match init_gpu_ctx(opts.gpu) {
        Ok(ctx) => ctx,
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::FAILURE;
        }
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
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_hero_parity_orbit_and_help_flags() -> Result<(), String> {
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
        let opts = parsed.ok_or_else(|| "expected options".to_string())?;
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
            .ok_or_else(|| "expected hero".to_string())?;
        assert_eq!(hero.mode, Mode::Hero);

        let imax = parse_cli(&["--mode".into(), "imax".into()])?
            .ok_or_else(|| "expected imax".to_string())?;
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
        .ok_or_else(|| "expected imax_sm".to_string())?;
        assert_eq!(imax_sm.width, 640);
        assert_eq!(imax_sm.height, 448);
        assert_eq!(imax_sm.tile_height, Some(128));

        let k_orb = parse_cli(&["--mode".into(), "kerr-orbit".into()])?
            .ok_or_else(|| "expected kerr-orbit".to_string())?;
        assert_eq!(k_orb.mode, Mode::KerrOrbit);
        assert_eq!(active_tonemap(&k_orb), ToneMapMode::LuptonAsinh);

        let k_conv = parse_cli(&["--mode".into(), "kerr-convergence".into()])?
            .ok_or_else(|| "expected kerr-convergence".to_string())?;
        assert_eq!(k_conv.mode, Mode::KerrConvergence);
        Ok(())
    }

    #[test]
    fn parses_kerr_live_and_orange_tonemap_flags() -> Result<(), String> {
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
        .ok_or_else(|| "expected kerr-live".to_string())?;
        assert_eq!(k_live.mode, Mode::KerrLive);
        assert_eq!(k_live.frames, 240);
        assert!((k_live.duration - 60.0).abs() < 1.0e-12);
        assert!((k_live.disk_time - 12.5).abs() < 1.0e-12);
        assert_eq!(active_tonemap(&k_live), ToneMapMode::GargantuaOrange);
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
    }
}
