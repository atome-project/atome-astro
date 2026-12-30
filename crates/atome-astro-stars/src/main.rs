// SPDX-License-Identifier: MIT

//! # `atome-stars` CLI — Track E (`E1`–`E4`) runner, parity, verify & bench
//!
//! Renders all 9 Track E showcases (`tde`, `pulsar`, 5 HR-diagram `star`
//! classes, `snia-w7`, and `kilonova`), prints bit-exact `stars-parity`
//! digests matching `opgraph/cpp/stars_emulation_test.cpp`, executes the
//! full `stars-verify` physics validation suite, and emits repeatable
//! `STARS_BENCH` rows.

use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use atome_astro_rt::cli::{
    AstroCliError, init_logging, parse_global_log_args, report_and_exit,
};
use atome_astro_rt::ppm::{
    HdrImage, TelescopeParams, ToneMapMode, apply_telescope_hdr_enhance_in_place,
    write_hdr_downsampled_preview_ppm_mode, write_hdr_ppm_p6_streaming_mode,
};
use atome_astro_stars::cram::{bateman_ni56_exact, solve_ni56_decay_cram16};
use atome_astro_stars::geometry::{
    default_cpu_threads, render_tile_parallel_rows, set_cpu_threads_override,
};
use atome_astro_stars::neutron_star::{
    NuclearEos, PulsarConfig, compute_mass_radius_curve, eval_pulsar_pixel,
    pack_pulsar_uniforms, render_pulsar_cpu, run_nicer_pulse_benchmark,
};
use atome_astro_stars::stellar::{
    StarPreset, eval_photosphere_pixel_with_shells, pack_star_uniforms,
    pack_stellar_shell_table, pack_wr_globules, render_star_cpu,
    run_neckel_labs_benchmark, solve_stellar_structure,
};
use atome_astro_stars::supernova::{
    SupernovaPreset, compute_supernova_lightcurve_mc, eval_supernova_pixel_with_shells,
    pack_supernova_knots, pack_supernova_shell_table, pack_supernova_uniforms,
    render_supernova_cpu, synthesize_pcygni_spectrum,
};
use atome_astro_stars::tde::{
    TdeConfig, build_tde_stream_nodes, compute_tde_fallback_diagnostics,
    deposit_tde_sph_voxel_grid, eval_tde_pixel_with_field, eval_tde_pixel_with_nodes,
    generate_tde_polytrope_ic, pack_tde_uniforms, pack_tde_uniforms_with_field,
    render_tde_cpu, step_tde_sph,
};

// - cli options section                                                              - //

const IMAX_DEFAULT_WIDTH: usize = 18_000;
const IMAX_DEFAULT_HEIGHT: usize = 12_588;
const DEFAULT_TILE_HEIGHT: usize = 512;
const TILE_MAGIC: &[u8; 8] = b"ATOMGF33";
const TILE_HEADER_BYTES: usize = 36;
const TILE_AUTO_PIXELS: usize = 8_388_608;

#[derive(Debug, Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent CLI toggles for bloom, GPU, IMAX preset, and resume"
)]
struct CliOpts {
    mode: String,
    star_type: StarPreset,
    sn_type: SupernovaPreset,
    eos: NuclearEos,
    mass_msun: f64,
    spin_hz: f64,
    polytrope_n: f64,
    beta: f64,
    day: f64,
    particles: usize,
    steps: usize,
    warmup: u32,
    iters: u32,
    width: usize,
    height: usize,
    width_set: bool,
    height_set: bool,
    imax: bool,
    tile_height: usize,
    resume: bool,
    threads: Option<usize>,
    tonemaps: Vec<ToneMapMode>,
    bloom: bool,
    telescope: bool,
    sharpen: f64,
    gpu: bool,
    seed: u64,
    out_dir: PathBuf,
}

impl Default for CliOpts {
    fn default() -> Self {
        Self {
            mode: "stars-verify".to_owned(),
            star_type: StarPreset::Solar,
            sn_type: SupernovaPreset::SnIaW7,
            eos: NuclearEos::Sly4,
            mass_msun: 1.4,
            spin_hz: 400.0,
            polytrope_n: 1.5,
            beta: 1.75,
            day: 18.0,
            particles: 512,
            steps: 12,
            warmup: 3,
            iters: 10,
            width: 640,
            height: 360,
            width_set: false,
            height_set: false,
            imax: false,
            tile_height: DEFAULT_TILE_HEIGHT,
            resume: false,
            threads: None,
            tonemaps: vec![ToneMapMode::LuptonAsinh],
            bloom: true,
            telescope: true,
            sharpen: 1.25,
            gpu: false,
            seed: 0x57A4_2026_u64,
            out_dir: PathBuf::from("."),
        }
    }
}

fn parse_u64_hex_or_dec(s: &str) -> Result<u64, AstroCliError> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16)
            .map_err(|e| AstroCliError::Usage(format!("invalid hex seed '{s}': {e}")))
    } else {
        s.parse::<u64>()
            .map_err(|e| AstroCliError::Usage(format!("invalid seed '{s}': {e}")))
    }
}

fn parse_tonemaps(s: &str) -> Result<Vec<ToneMapMode>, AstroCliError> {
    let mut out = Vec::new();
    for tok in s.split(',') {
        let t = tok.trim();
        match t {
            "asinh" => out.push(ToneMapMode::LuptonAsinh),
            "aces" => out.push(ToneMapMode::AcesFilmic),
            "orange" => out.push(ToneMapMode::GargantuaOrange),
            "jwst" => out.push(ToneMapMode::JwstInfrared),
            "bw" => out.push(ToneMapMode::MonochromeBw),
            "all" => {
                out.extend_from_slice(&[
                    ToneMapMode::LuptonAsinh,
                    ToneMapMode::AcesFilmic,
                    ToneMapMode::JwstInfrared,
                    ToneMapMode::MonochromeBw,
                ]);
            }
            _ => return Err(AstroCliError::Usage(format!("unknown tonemap '{t}'"))),
        }
    }
    if out.is_empty() {
        out.push(ToneMapMode::LuptonAsinh);
    }
    Ok(out)
}

fn tonemap_tag(m: ToneMapMode) -> &'static str {
    match m {
        ToneMapMode::LuptonAsinh => "asinh",
        ToneMapMode::AcesFilmic => "aces",
        ToneMapMode::GargantuaOrange => "orange",
        ToneMapMode::JwstInfrared => "jwst",
        ToneMapMode::MonochromeBw => "bw",
    }
}

#[allow(clippy::too_many_lines, reason = "CLI flag parser table")]
fn parse_args(args: &[String]) -> Result<Option<CliOpts>, AstroCliError> {
    let mut opts = CliOpts::default();
    let mut i = 0_usize;
    while i < args.len() {
        let flag = args.get(i).map_or("", String::as_str);
        let next = |idx: usize| -> Result<&str, AstroCliError> {
            args.get(idx + 1)
                .map(String::as_str)
                .ok_or_else(|| AstroCliError::Usage(format!("missing value for {flag}")))
        };
        match flag {
            "--help" | "-h" => return Ok(None),
            "--mode" => {
                next(i)?.clone_into(&mut opts.mode);
                i += 1;
            }
            "--star-type" => {
                opts.star_type = match next(i)? {
                    "solar" => StarPreset::Solar,
                    "red-dwarf" => StarPreset::RedDwarf,
                    "blue-supergiant" => StarPreset::BlueSupergiant,
                    "red-giant" => StarPreset::RedGiant,
                    "wolf-rayet" => StarPreset::WolfRayet,
                    v => {
                        return Err(AstroCliError::Usage(format!(
                            "unknown --star-type '{v}'"
                        )));
                    }
                };
                i += 1;
            }
            "--sn-type" => {
                opts.sn_type = match next(i)? {
                    "snia-w7" => SupernovaPreset::SnIaW7,
                    "type-ii" | "snia-remnant" => SupernovaPreset::TypeIiCoreCollapse,
                    "kilonova" => SupernovaPreset::KilonovaGw170817,
                    v => {
                        return Err(AstroCliError::Usage(format!(
                            "unknown --sn-type '{v}'"
                        )));
                    }
                };
                i += 1;
            }
            "--eos" => {
                opts.eos = match next(i)? {
                    "sly4" => NuclearEos::Sly4,
                    "ap4" => NuclearEos::Ap4,
                    "mpa1" => NuclearEos::Mpa1,
                    "h4" => NuclearEos::H4,
                    v => {
                        return Err(AstroCliError::Usage(format!("unknown --eos '{v}'")));
                    }
                };
                i += 1;
            }
            "--mass-msun" => {
                opts.mass_msun = next(i)?
                    .parse()
                    .map_err(|e| AstroCliError::Usage(format!("{e}")))?;
                i += 1;
            }
            "--spin-hz" => {
                opts.spin_hz = next(i)?
                    .parse()
                    .map_err(|e| AstroCliError::Usage(format!("{e}")))?;
                i += 1;
            }
            "--polytrope-n" => {
                opts.polytrope_n = next(i)?
                    .parse()
                    .map_err(|e| AstroCliError::Usage(format!("{e}")))?;
                i += 1;
            }
            "--beta" => {
                opts.beta = next(i)?
                    .parse()
                    .map_err(|e| AstroCliError::Usage(format!("{e}")))?;
                i += 1;
            }
            "--day" => {
                opts.day = next(i)?
                    .parse()
                    .map_err(|e| AstroCliError::Usage(format!("{e}")))?;
                i += 1;
            }
            "--particles" => {
                opts.particles = next(i)?
                    .parse()
                    .map_err(|e| AstroCliError::Usage(format!("{e}")))?;
                i += 1;
            }
            "--steps" => {
                opts.steps = next(i)?
                    .parse()
                    .map_err(|e| AstroCliError::Usage(format!("{e}")))?;
                i += 1;
            }
            "--warmup" => {
                opts.warmup = next(i)?
                    .parse()
                    .map_err(|e| AstroCliError::Usage(format!("{e}")))?;
                i += 1;
            }
            "--iters" => {
                opts.iters = next(i)?
                    .parse()
                    .map_err(|e| AstroCliError::Usage(format!("{e}")))?;
                i += 1;
            }
            "--width" => {
                opts.width = next(i)?
                    .parse()
                    .map_err(|e| AstroCliError::Usage(format!("{e}")))?;
                opts.width_set = true;
                i += 1;
            }
            "--height" => {
                opts.height = next(i)?
                    .parse()
                    .map_err(|e| AstroCliError::Usage(format!("{e}")))?;
                opts.height_set = true;
                i += 1;
            }
            "--imax" => opts.imax = true,
            "--tile-height" => {
                opts.tile_height = next(i)?
                    .parse()
                    .map_err(|e| AstroCliError::Usage(format!("{e}")))?;
                i += 1;
            }
            "--resume" => opts.resume = true,
            "--threads" => {
                let t = next(i)?
                    .parse::<usize>()
                    .map_err(|e| AstroCliError::Usage(format!("{e}")))?;
                if t == 0 {
                    return Err(AstroCliError::Usage(
                        "--threads must be positive".to_owned(),
                    ));
                }
                opts.threads = Some(t);
                i += 1;
            }
            "--tonemap" => {
                opts.tonemaps = parse_tonemaps(next(i)?)?;
                i += 1;
            }
            "--bloom" => opts.bloom = true,
            "--no-bloom" => opts.bloom = false,
            "--telescope" => opts.telescope = true,
            "--no-telescope" => opts.telescope = false,
            "--sharpen" => {
                opts.sharpen = next(i)?
                    .parse::<f64>()
                    .map_err(|e| AstroCliError::Usage(format!("{e}")))?
                    .clamp(0.0, 3.0);
                i += 1;
            }
            "--gpu" => opts.gpu = true,
            "--seed" => {
                opts.seed = parse_u64_hex_or_dec(next(i)?)?;
                i += 1;
            }
            "--out-dir" => {
                opts.out_dir = PathBuf::from(next(i)?);
                i += 1;
            }
            other => {
                return Err(AstroCliError::Usage(format!("unknown flag '{other}'")));
            }
        }
        i += 1;
    }
    if opts.imax {
        if !opts.width_set {
            opts.width = IMAX_DEFAULT_WIDTH;
        }
        if !opts.height_set {
            opts.height = IMAX_DEFAULT_HEIGHT;
        }
        opts.bloom = true;
    }
    if opts.tile_height == 0 {
        return Err(AstroCliError::Usage(
            "--tile-height must be positive".to_owned(),
        ));
    }
    Ok(Some(opts))
}

fn write_line(msg: &str) {
    let mut out = io::stdout().lock();
    // Best-effort stdout write for deterministic CLI machine-parsed lines.
    let _ = writeln!(out, "{msg}");
}

fn encode_tile_header(
    width: usize,
    height: usize,
    row_start: usize,
    tile_h: usize,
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
        0_u32.to_le_bytes(),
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
        fs::create_dir_all(parent)
            .map_err(|e| AstroCliError::io("create checkpoint dir", e))?;
    }
    let tmp = path.with_extension("hdrf32.tmp");
    let file =
        File::create(&tmp).map_err(|e| AstroCliError::io("create checkpoint file", e))?;
    let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, file);
    writer
        .write_all(hdr)
        .map_err(|e| AstroCliError::io("write checkpoint header", e))?;
    for px in src_slice {
        writer
            .write_all(&px[0].to_le_bytes())
            .map_err(|e| AstroCliError::io("write checkpoint pixel", e))?;
        writer
            .write_all(&px[1].to_le_bytes())
            .map_err(|e| AstroCliError::io("write checkpoint pixel", e))?;
        writer
            .write_all(&px[2].to_le_bytes())
            .map_err(|e| AstroCliError::io("write checkpoint pixel", e))?;
    }
    writer
        .flush()
        .map_err(|e| AstroCliError::io("flush checkpoint file", e))?;
    drop(writer);
    fs::rename(&tmp, path).map_err(|e| AstroCliError::io("rename checkpoint file", e))
}

fn save_hdr_tonemaps(
    mut img: HdrImage,
    out_dir: &Path,
    stem: &str,
    modes: &[ToneMapMode],
    bloom: bool,
    telescope: bool,
    sharpen: f64,
) -> Result<(), AstroCliError> {
    fs::create_dir_all(out_dir).map_err(|e| AstroCliError::io("mkdir failed", e))?;
    if telescope && sharpen > 0.0 {
        apply_telescope_hdr_enhance_in_place(
            &mut img,
            TelescopeParams::telescope(sharpen),
        );
    }
    let src = &img;
    let bloom_s = if bloom {
        if telescope { 0.06 } else { 0.16 }
    } else {
        0.0
    };
    for &m in modes {
        let tag = tonemap_tag(m);
        if src.width > 4_096 {
            let full_name = format!("{stem}_18k_{tag}.ppm");
            let full_path = out_dir.join(full_name);
            let _ = write_hdr_ppm_p6_streaming_mode(&full_path, src, bloom_s, m)
                .map_err(|e| AstroCliError::io("write ppm failed", e))?;
            write_line(&format!("SAVED {}", full_path.display()));
            let prev_name = format!("{stem}_preview_4k_{tag}.ppm");
            let prev_path = out_dir.join(prev_name);
            let _ = write_hdr_downsampled_preview_ppm_mode(
                &prev_path, src, bloom_s, 4_096, m,
            )
            .map_err(|e| AstroCliError::io("write preview ppm failed", e))?;
            write_line(&format!("SAVED {}", prev_path.display()));
        } else {
            let name = if modes.len() == 1 {
                format!("{stem}.ppm")
            } else {
                format!("{stem}_{tag}.ppm")
            };
            let path = out_dir.join(name);
            let _ = write_hdr_ppm_p6_streaming_mode(&path, src, bloom_s, m)
                .map_err(|e| AstroCliError::io("write ppm failed", e))?;
            write_line(&format!("SAVED {}", path.display()));
        }
    }
    Ok(())
}

// - parity verify and bench modes section                                            - //

type PixelEvalFn = fn(&[f64; 24], u32, u32, u32, u32, u64) -> [f64; 3];

fn run_parity_mode() {
    let w = 16_u32;
    let h = 12_u32;
    let seed = 0x57A4_0001_u64;
    let sum_fn = |u: &[f64; 24], f: PixelEvalFn| -> u64 {
        let mut s = 0.0_f64;
        for py in 0..h {
            for px in 0..w {
                let rgb = f(u, px, py, w, h, seed);
                s += rgb[0] + rgb[1] + rgb[2];
            }
        }
        s.to_bits()
    };
    let u_tde_f = atome_astro_stars::tde::build_parity_tde_voxel_field();
    let u_tde = pack_tde_uniforms_with_field(&TdeConfig::default(), 0.2, &u_tde_f);
    let u_pul = pack_pulsar_uniforms(&PulsarConfig::default(), 11.8);
    let u_pho = pack_star_uniforms(StarPreset::Solar, 0.35);
    let u_wr = pack_star_uniforms(StarPreset::WolfRayet, 0.35);
    let u_sn = pack_supernova_uniforms(SupernovaPreset::KilonovaGw170817, 1.5);
    let u_snw7 = pack_supernova_uniforms(SupernovaPreset::SnIaW7, 18.0);
    let u_snrem = pack_supernova_uniforms(SupernovaPreset::TypeIiCoreCollapse, 18.0);
    let (pho_tbl, pho_n) =
        atome_astro_stars::stellar::build_parity_stellar_shell_table(5_778.0, 0.25);
    let (wr_tbl, wr_n) =
        atome_astro_stars::stellar::build_parity_stellar_shell_table(45_000.0, 1.35);
    let (sn_tbl, sn_n) =
        atome_astro_stars::supernova::build_parity_supernova_shell_table(1.0);
    let (snw7_tbl, snw7_n) =
        atome_astro_stars::supernova::build_parity_supernova_shell_table(0.0);
    let (snrem_tbl, snrem_n) =
        atome_astro_stars::supernova::build_parity_supernova_shell_table(2.0);
    let tde_nodes = build_tde_stream_nodes(u_tde[13], u_tde[14]);
    let wr_globs = pack_wr_globules(seed);
    let sn_knots = pack_supernova_knots(u_sn[14], seed);
    let sum_px = |f: &dyn Fn(u32, u32) -> [f64; 3]| -> u64 {
        let mut s = 0.0_f64;
        for py in 0..h {
            for px in 0..w {
                let c = f(px, py);
                s += c[0] + c[1] + c[2];
            }
        }
        s.to_bits()
    };
    write_line(&format!(
        "STARS_CPU_TDE_BITS=0x{:016x}",
        sum_px(&|px, py| eval_tde_pixel_with_field(
            &u_tde,
            &u_tde_f.data,
            u_tde_f.grid_n,
            px,
            py,
            w,
            h,
            seed,
            &tde_nodes
        ))
    ));
    write_line(&format!(
        "STARS_CPU_PULSAR_BITS=0x{:016x}",
        sum_fn(&u_pul, eval_pulsar_pixel)
    ));
    write_line(&format!(
        "STARS_CPU_PHOTO_BITS=0x{:016x}",
        sum_px(&|px, py| eval_photosphere_pixel_with_shells(
            &u_pho, &pho_tbl, pho_n, px, py, w, h, seed, None
        ))
    ));
    write_line(&format!(
        "STARS_CPU_WR_BITS=0x{:016x}",
        sum_px(&|px, py| eval_photosphere_pixel_with_shells(
            &u_wr,
            &wr_tbl,
            wr_n,
            px,
            py,
            w,
            h,
            seed,
            Some(&wr_globs)
        ))
    ));
    write_line(&format!(
        "STARS_CPU_SN_BITS=0x{:016x}",
        sum_px(&|px, py| eval_supernova_pixel_with_shells(
            &u_sn, &sn_tbl, sn_n, px, py, w, h, seed, &sn_knots
        ))
    ));
    write_line(&format!(
        "STARS_CPU_SNW7_BITS=0x{:016x}",
        sum_px(&|px, py| eval_supernova_pixel_with_shells(
            &u_snw7, &snw7_tbl, snw7_n, px, py, w, h, seed, &sn_knots
        ))
    ));
    write_line(&format!(
        "STARS_CPU_SNREM_BITS=0x{:016x}",
        sum_px(&|px, py| eval_supernova_pixel_with_shells(
            &u_snrem, &snrem_tbl, snrem_n, px, py, w, h, seed, &sn_knots
        ))
    ));
}

fn run_verify_mode() -> Result<(), AstroCliError> {
    // E1: Lane-Emden + TDE SPH + t^-5/3 fallback slope.
    let tde_cfg = TdeConfig {
        n_particles: 128,
        ..TdeConfig::default()
    };
    let (mut state, mut gas) = generate_tde_polytrope_ic(&tde_cfg)?;
    step_tde_sph(&mut state, &mut gas, &tde_cfg, 4)?;
    let td = compute_tde_fallback_diagnostics(&state, &tde_cfg);
    write_line(&format!(
        "VERIFY_E1_TDE xi1={:.5} mass_param={:.5} bound={:.4} slope={:.4}",
        td.lane_emden_xi1, td.lane_emden_mass_param, td.bound_fraction, td.fallback_slope
    ));
    if (td.lane_emden_xi1 - 3.653_75).abs() > 0.03
        || !(0.35..=0.65).contains(&td.bound_fraction)
        || (td.fallback_slope - (-5.0 / 3.0)).abs() > 0.05
    {
        return Err(AstroCliError::GateFailed(
            "E1 TDE verification failed".into(),
        ));
    }

    // E2: TOV M(R) + NICER self-lensing.
    let sly = compute_mass_radius_curve(NuclearEos::Sly4);
    let ap4 = compute_mass_radius_curve(NuclearEos::Ap4);
    let nicer = run_nicer_pulse_benchmark(&PulsarConfig::default());
    write_line(&format!(
        "VERIFY_E2_TOV sly4_mmax={:.3} sly4_r14={:.2} ap4_mmax={:.3} \
         vis_frac={:.4} belo_err={:.4} skew={:.5}",
        sly.m_max_msun,
        sly.r_14_km,
        ap4.m_max_msun,
        nicer.visible_surface_fraction,
        nicer.beloborodov_max_rel_err,
        nicer.doppler_skew
    ));
    if !(1.95..=2.20).contains(&sly.m_max_msun)
        || nicer.visible_surface_fraction <= 0.55
        || nicer.beloborodov_max_rel_err >= 0.03
    {
        return Err(AstroCliError::GateFailed(
            "E2 TOV/NICER verification failed".into(),
        ));
    }

    // E3: Solar SSM + CRAM-16 fusion + Neckel & Labs (1994).
    let sol = solve_stellar_structure(StarPreset::Solar)?;
    let nl = run_neckel_labs_benchmark(&sol);
    write_line(&format!(
        "VERIFY_E3_STAR tc={:.3e} rhoc={:.1} eps={:.2} xh_100myr={:.5} \
         nl_rms=({:.4},{:.4},{:.4}) max={:.4}",
        sol.t_core_k,
        sol.rho_core_cgs,
        sol.eps_core_erg_g_s,
        sol.x_h_after_100myr,
        nl.rms_450nm,
        nl.rms_550nm,
        nl.rms_650nm,
        nl.max_rms
    ));
    if nl.max_rms >= 0.025 || sol.eps_core_erg_g_s <= 0.0 {
        return Err(AstroCliError::GateFailed(
            "E3 stellar verification failed".into(),
        ));
    }

    // E4: CRAM-16 Bateman + W7 Arnett light curve + Si II 6355 P-Cygni.
    let mut max_bat_err = 0.0_f64;
    for day in [1.0_f64, 8.764, 30.0, 120.0, 400.0] {
        let ts = day * 86_400.0;
        let num = solve_ni56_decay_cram16(ts, [1.0, 0.0, 0.0], 1)?;
        let ex = bateman_ni56_exact(ts);
        for k in 0..3 {
            let err = (num[k] - ex[k]).abs();
            if err > max_bat_err {
                max_bat_err = err;
            }
        }
    }
    let lc = compute_supernova_lightcurve_mc(SupernovaPreset::SnIaW7, 0x5E4A)?;
    let spec = synthesize_pcygni_spectrum(SupernovaPreset::SnIaW7, 18.0);
    write_line(&format!(
        "VERIFY_E4_SN cram_bateman_err={:.3e} w7_tpeak={:.2}d \
         w7_lpeak={:.3e} arnett={:.3} si_ii={:.1}A",
        max_bat_err,
        lc.t_peak_days,
        lc.l_peak_erg_s,
        lc.arnett_ratio,
        spec.si_ii_trough_ang
    ));
    if max_bat_err >= 1.0e-13
        || !(16.5..=21.0).contains(&lc.t_peak_days)
        || !(1.1e43..=1.7e43).contains(&lc.l_peak_erg_s)
        || !(0.85..=1.18).contains(&lc.arnett_ratio)
        || !(6_050.0..=6_220.0).contains(&spec.si_ii_trough_ang)
    {
        return Err(AstroCliError::GateFailed(
            "E4 supernova verification failed".into(),
        ));
    }
    write_line("STARS_VERIFY=PASS");
    Ok(())
}

#[allow(
    clippy::too_many_lines,
    reason = "CPU and CUDA benchmark table with fail-closed GPU guard"
)]
fn run_bench_mode(opts: &CliOpts) -> Result<(), AstroCliError> {
    #[cfg(not(feature = "cuda"))]
    if opts.gpu {
        return Err(AstroCliError::GpuUnavailable(
            "--gpu requires rebuilding atome-stars with --features cuda".into(),
        ));
    }
    let w = 256_usize;
    let h = 144_usize;
    let n_px = u32::try_from(w * h).unwrap_or(1);
    let cases = [
        ("tde_stream", "cpu"),
        ("pulsar_sly4", "cpu"),
        ("star_solar", "cpu"),
        ("kilonova_gw170817", "cpu"),
    ];
    for (name, backend) in cases {
        let t0 = Instant::now();
        match name {
            "tde_stream" => {
                let _ = render_tde_cpu(&TdeConfig::default(), 2, w, h)?;
            }
            "pulsar_sly4" => {
                let _ = render_pulsar_cpu(&PulsarConfig::default(), w, h);
            }
            "star_solar" => {
                let _ = render_star_cpu(StarPreset::Solar, w, h, opts.seed)?;
            }
            _ => {
                let _ = render_supernova_cpu(
                    SupernovaPreset::KilonovaGw170817,
                    1.5,
                    w,
                    h,
                    opts.seed,
                )?;
            }
        }
        let ms = t0.elapsed().as_secs_f64() * 1_000.0;
        let mrays = (f64::from(n_px) / 1.0e6) / (ms / 1_000.0).max(1.0e-9);
        write_line(&format!(
            "STARS_BENCH name={name} backend={backend} dims={w}x{h} \
             wall_ms={ms:.2} thr={mrays:.4} mrays/s"
        ));
    }
    #[cfg(feature = "cuda")]
    if opts.gpu {
        let renderer = atome_astro_stars::gpu::GpuStarsRenderer::new()?;
        let gw = opts.width;
        let gh = opts.height;
        let gn = u32::try_from(gw.saturating_mul(gh)).unwrap_or(1);
        let gcases = [
            (
                "tde_stream",
                &atome_astro_stars::gpu::STARS_TDE_TRACE_DESCRIPTOR,
                pack_tde_uniforms(&TdeConfig::default(), 0.2),
            ),
            (
                "pulsar_sly4",
                &atome_astro_stars::gpu::STARS_PULSAR_TRACE_DESCRIPTOR,
                pack_pulsar_uniforms(&PulsarConfig::default(), 11.8),
            ),
            (
                "star_solar",
                &atome_astro_stars::gpu::STARS_PHOTO_TRACE_DESCRIPTOR,
                pack_star_uniforms(StarPreset::Solar, 0.35),
            ),
            (
                "star_wolf_rayet",
                &atome_astro_stars::gpu::STARS_PHOTO_TRACE_DESCRIPTOR,
                pack_star_uniforms(StarPreset::WolfRayet, 0.35),
            ),
            (
                "type_ii_supernova",
                &atome_astro_stars::gpu::STARS_SN_TRACE_DESCRIPTOR,
                pack_supernova_uniforms(SupernovaPreset::TypeIiCoreCollapse, 18.0),
            ),
            (
                "snia_w7",
                &atome_astro_stars::gpu::STARS_SN_TRACE_DESCRIPTOR,
                pack_supernova_uniforms(SupernovaPreset::SnIaW7, 18.0),
            ),
            (
                "kilonova_gw170817",
                &atome_astro_stars::gpu::STARS_SN_TRACE_DESCRIPTOR,
                pack_supernova_uniforms(SupernovaPreset::KilonovaGw170817, 1.5),
            ),
        ];
        let dummy_field = [0.0_f64; 1];
        for (name, desc, u) in gcases {
            let t0 = Instant::now();
            let _ =
                renderer.render_kernel(desc, &u, &dummy_field, 0, gw, gh, opts.seed)?;
            let ms = t0.elapsed().as_secs_f64() * 1_000.0;
            let mrays = (f64::from(gn) / 1.0e6) / (ms / 1_000.0).max(1.0e-9);
            write_line(&format!(
                "STARS_BENCH name={name} backend=gpu dims={gw}x{gh} \
                 wall_ms={ms:.2} thr={mrays:.4} mrays/s"
            ));
        }
    }
    Ok(())
}

#[allow(
    clippy::too_many_lines,
    reason = "7-workload GPU/CPU microbench runner"
)]
fn run_microbench_mode(opts: &CliOpts) -> Result<(), AstroCliError> {
    #[cfg(not(feature = "cuda"))]
    if opts.gpu {
        return Err(AstroCliError::GpuUnavailable(
            "--gpu requires rebuilding atome-stars with --features cuda".into(),
        ));
    }
    fs::create_dir_all(&opts.out_dir)
        .map_err(|e| AstroCliError::io("mkdir failed", e))?;
    let imax_px = 226_584_000.0_f64;
    let iters = opts.iters.max(1);
    let workloads: [(&str, &atome_mc_cuda::launch::KernelDescriptor, [f64; 24]); 7] = [
        (
            "tde_stream",
            &atome_astro_stars::gpu::STARS_TDE_TRACE_DESCRIPTOR,
            pack_tde_uniforms(&TdeConfig::default(), 0.2),
        ),
        (
            "pulsar_sly4",
            &atome_astro_stars::gpu::STARS_PULSAR_TRACE_DESCRIPTOR,
            pack_pulsar_uniforms(&PulsarConfig::default(), 11.8),
        ),
        (
            "star_solar",
            &atome_astro_stars::gpu::STARS_PHOTO_TRACE_DESCRIPTOR,
            pack_star_uniforms(StarPreset::Solar, 0.35),
        ),
        (
            "star_wolf_rayet",
            &atome_astro_stars::gpu::STARS_PHOTO_TRACE_DESCRIPTOR,
            pack_star_uniforms(StarPreset::WolfRayet, 0.35),
        ),
        (
            "type_ii_supernova",
            &atome_astro_stars::gpu::STARS_SN_TRACE_DESCRIPTOR,
            pack_supernova_uniforms(SupernovaPreset::TypeIiCoreCollapse, 18.0),
        ),
        (
            "snia_w7",
            &atome_astro_stars::gpu::STARS_SN_TRACE_DESCRIPTOR,
            pack_supernova_uniforms(SupernovaPreset::SnIaW7, 18.0),
        ),
        (
            "kilonova_gw170817",
            &atome_astro_stars::gpu::STARS_SN_TRACE_DESCRIPTOR,
            pack_supernova_uniforms(SupernovaPreset::KilonovaGw170817, 1.5),
        ),
    ];

    #[cfg(feature = "cuda")]
    if opts.gpu {
        let gw = if opts.width_set { opts.width } else { 1_920 };
        let gh = if opts.height_set { opts.height } else { 1_080 };
        let gn_f = f64::from(u32::try_from(gw.saturating_mul(gh)).unwrap_or(1));
        let renderer = atome_astro_stars::gpu::GpuStarsRenderer::new()?;
        let csv_path = opts.out_dir.join("stars_gpu_microbench.csv");
        let mut csv = String::from(
            "name,kernel,width,height,warmup,iters,min_ms,median_ms,mean_ms,\
             p95_ms,thr_mrays_s,d2h_ms,d2h_gb_s,est_18k_s\n",
        );
        for (name, desc, u) in &workloads {
            let dummy = [0.0_f64; 1];
            let st = renderer.bench_kernel_only(
                desc,
                u,
                &dummy,
                0,
                gw,
                gh,
                opts.seed,
                opts.warmup,
                iters,
            )?;
            let thr = (gn_f / 1.0e6) / (st.median_ms / 1_000.0).max(1.0e-9);
            let est_18k_s = (st.median_ms / 1_000.0) * (imax_px / gn_f);
            write_line(&format!(
                "STARS_GPU_MICRO name={name} kernel={} dims={gw}x{gh} \
                 warmup={} iters={iters} min_ms={:.3} median_ms={:.3} \
                 mean_ms={:.3} p95_ms={:.3} thr={thr:.4} mrays/s \
                 d2h_ms={:.3} d2h_gb_s={:.2} est_18k_s={est_18k_s:.2}",
                desc.name,
                opts.warmup,
                st.min_ms,
                st.median_ms,
                st.mean_ms,
                st.p95_ms,
                st.d2h_ms,
                st.d2h_gb_s
            ));
            let row = format!(
                "{name},{},{gw},{gh},{},{iters},{:.3},{:.3},{:.3},{:.3},\
                 {thr:.4},{:.3},{:.2},{est_18k_s:.2}\n",
                desc.name,
                opts.warmup,
                st.min_ms,
                st.median_ms,
                st.mean_ms,
                st.p95_ms,
                st.d2h_ms,
                st.d2h_gb_s
            );
            csv.push_str(&row);
        }
        fs::write(&csv_path, csv)
            .map_err(|e| AstroCliError::io("write csv failed", e))?;
        return Ok(());
    }

    let cw = if opts.width_set { opts.width } else { 256 };
    let ch = if opts.height_set { opts.height } else { 144 };
    let cn_px = cw.saturating_mul(ch);
    let cn_f = f64::from(u32::try_from(cn_px).unwrap_or(1));
    let csv_path = opts.out_dir.join("stars_cpu_microbench.csv");
    let mut csv = String::from(
        "name,kernel,width,height,warmup,iters,min_ms,median_ms,mean_ms,\
         p95_ms,thr_mrays_s,est_18k_s\n",
    );
    let run_cpu_one = |name: &str, u: &[f64; 24]| -> Result<(), AstroCliError> {
        match name {
            "tde_stream" => {
                let nodes = build_tde_stream_nodes(u[13], u[14]);
                let _ = render_tile_parallel_rows(
                    cw,
                    ch,
                    0,
                    ch,
                    opts.threads.unwrap_or_else(default_cpu_threads),
                    |px, py, w32, h32| {
                        eval_tde_pixel_with_nodes(u, px, py, w32, h32, opts.seed, &nodes)
                    },
                );
            }
            "pulsar_sly4" => {
                let _ = render_pulsar_cpu(&PulsarConfig::default(), cw, ch);
            }
            "star_solar" => {
                let _ = render_star_cpu(StarPreset::Solar, cw, ch, opts.seed)?;
            }
            "star_wolf_rayet" => {
                let _ = render_star_cpu(StarPreset::WolfRayet, cw, ch, opts.seed)?;
            }
            "type_ii_supernova" => {
                let _ = render_supernova_cpu(
                    SupernovaPreset::TypeIiCoreCollapse,
                    18.0,
                    cw,
                    ch,
                    opts.seed,
                )?;
            }
            "snia_w7" => {
                let _ = render_supernova_cpu(
                    SupernovaPreset::SnIaW7,
                    18.0,
                    cw,
                    ch,
                    opts.seed,
                )?;
            }
            _ => {
                let _ = render_supernova_cpu(
                    SupernovaPreset::KilonovaGw170817,
                    1.5,
                    cw,
                    ch,
                    opts.seed,
                )?;
            }
        }
        Ok(())
    };
    for (name, desc, u) in &workloads {
        for _ in 0..opts.warmup {
            run_cpu_one(name, u)?;
        }
        let mut samples = Vec::with_capacity(usize::try_from(iters).unwrap_or(1));
        for _ in 0..iters {
            let t0 = Instant::now();
            run_cpu_one(name, u)?;
            samples.push(t0.elapsed().as_secs_f64() * 1_000.0);
        }
        let st = atome_astro_stars::gpu::summarize_micro_samples(&samples, 0.0, cn_px);
        let thr = (cn_f / 1.0e6) / (st.median_ms / 1_000.0).max(1.0e-9);
        let est_18k_s = (st.median_ms / 1_000.0) * (imax_px / cn_f);
        write_line(&format!(
            "STARS_CPU_MICRO name={name} kernel={} dims={cw}x{ch} \
             warmup={} iters={iters} min_ms={:.3} median_ms={:.3} \
             mean_ms={:.3} p95_ms={:.3} thr={thr:.4} mrays/s est_18k_s={est_18k_s:.2}",
            desc.name, opts.warmup, st.min_ms, st.median_ms, st.mean_ms, st.p95_ms
        ));
        let row = format!(
            "{name},{},{cw},{ch},{},{iters},{:.3},{:.3},{:.3},{:.3},\
             {thr:.4},{est_18k_s:.2}\n",
            desc.name, opts.warmup, st.min_ms, st.median_ms, st.mean_ms, st.p95_ms
        );
        csv.push_str(&row);
    }
    fs::write(&csv_path, csv).map_err(|e| AstroCliError::io("write csv failed", e))?;
    Ok(())
}

// - main dispatch section                                                            - //

#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "resumable row-strip tiled renderer dispatching GPU or CPU backend"
)]
fn render_hdr_tiled_or_full<F>(
    opts: &CliOpts,
    stem: &str,
    desc: &atome_mc_cuda::launch::KernelDescriptor,
    u: &[f64; 24],
    field_f64: &[f64],
    field_n: u32,
    cpu_eval: F,
    cpu_fallback_full: impl FnOnce() -> Result<HdrImage, AstroCliError>,
) -> Result<HdrImage, AstroCliError>
where
    F: Fn(u32, u32, u32, u32) -> [f64; 3] + Sync,
{
    #[cfg(not(feature = "cuda"))]
    if opts.gpu {
        return Err(AstroCliError::GpuUnavailable(
            "--gpu requires rebuilding atome-stars with --features cuda".into(),
        ));
    }
    let n_px = opts.width.saturating_mul(opts.height);
    let use_tiles = opts.imax || opts.resume || n_px > TILE_AUTO_PIXELS;
    if !use_tiles {
        #[cfg(feature = "cuda")]
        if opts.gpu {
            let r = atome_astro_stars::gpu::GpuStarsRenderer::new()?;
            return Ok(r.render_kernel(
                desc,
                u,
                field_f64,
                field_n,
                opts.width,
                opts.height,
                opts.seed,
            )?);
        }
        let _ = (desc, u, field_f64, field_n, &cpu_eval);
        return cpu_fallback_full();
    }

    let tile_h = opts.tile_height.min(opts.height).max(1);
    let n_tiles = opts.height.div_ceil(tile_h);
    let mut img = HdrImage::zeros(opts.width, opts.height);
    let tiles_dir = opts.out_dir.join("tiles");
    if opts.resume {
        fs::create_dir_all(&tiles_dir)
            .map_err(|e| AstroCliError::io("mkdir tiles failed", e))?;
    }

    #[cfg(feature = "cuda")]
    let gpu_renderer = if opts.gpu {
        Some(atome_astro_stars::gpu::GpuStarsRenderer::new()?)
    } else {
        None
    };

    for t_idx in 0..n_tiles {
        let row_start = t_idx * tile_h;
        let th = tile_h.min(opts.height - row_start);
        let row_end = row_start + th;
        let px_start = row_start * opts.width;
        let px_end = row_end * opts.width;
        let hdr = encode_tile_header(opts.width, opts.height, row_start, th, opts.seed);
        let ckpt =
            tiles_dir.join(format!("tile_{t_idx:04}_y{row_start:05}_h{th:04}.hdrf32"));

        if opts.resume
            && let Some(dst) = img.rgb_f32.get_mut(px_start..px_end)
            && load_tile_checkpoint(&ckpt, &hdr, dst)
        {
            write_line(&format!(
                "STARS_IMAX stem={stem} tile={:02}/{n_tiles:02} \
                 rows={row_start}..{row_end} SKIP(resume)",
                t_idx + 1
            ));
            continue;
        }

        let t0 = Instant::now();
        let tile = {
            #[cfg(feature = "cuda")]
            {
                if let Some(ref r) = gpu_renderer {
                    r.render_tile(
                        desc,
                        u,
                        field_f64,
                        field_n,
                        opts.width,
                        opts.height,
                        row_start,
                        th,
                        opts.seed,
                    )?
                } else {
                    render_cpu_tile(&cpu_eval, opts, row_start, th)
                }
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = desc;
                render_cpu_tile(&cpu_eval, opts, row_start, th)
            }
        };
        if let Some(dst) = img.rgb_f32.get_mut(px_start..px_end) {
            dst.copy_from_slice(&tile.rgb_f32);
            if opts.resume {
                save_tile_checkpoint(&ckpt, &hdr, dst)?;
            }
        }
        write_line(&format!(
            "STARS_IMAX stem={stem} tile={:02}/{n_tiles:02} \
             rows={row_start}..{row_end} dt={:.2}s",
            t_idx + 1,
            t0.elapsed().as_secs_f64()
        ));
    }
    Ok(img)
}

fn render_cpu_tile<F>(
    cpu_eval: &F,
    opts: &CliOpts,
    row_start: usize,
    tile_rows: usize,
) -> HdrImage
where
    F: Fn(u32, u32, u32, u32) -> [f64; 3] + Sync,
{
    let n_threads = opts.threads.unwrap_or_else(default_cpu_threads);
    render_tile_parallel_rows(
        opts.width,
        opts.height,
        row_start,
        tile_rows,
        n_threads,
        cpu_eval,
    )
}

#[allow(clippy::too_many_lines, reason = "top-level CLI mode dispatch")]
fn render_dispatch(opts: &CliOpts) -> Result<(), AstroCliError> {
    match opts.mode.as_str() {
        "tde" => {
            let cfg = TdeConfig {
                polytrope_n: opts.polytrope_n,
                beta: opts.beta,
                n_particles: opts.particles,
                seed: opts.seed,
                ..TdeConfig::default()
            };
            let (mut state, mut gas) = generate_tde_polytrope_ic(&cfg)?;
            if opts.steps > 0 {
                step_tde_sph(&mut state, &mut gas, &cfg, opts.steps)?;
            }
            let d = compute_tde_fallback_diagnostics(&state, &cfg);
            write_line(&format!(
                "TDE_DIAG xi1={:.4} bound={:.3} slope={:.4}",
                d.lane_emden_xi1, d.bound_fraction, d.fallback_slope
            ));
            let field = deposit_tde_sph_voxel_grid(&state, &gas, 32);
            let u = pack_tde_uniforms_with_field(&cfg, state.time * 0.08, &field);
            let stem = "tde_disruption";
            let stream_nodes = build_tde_stream_nodes(u[13], u[14]);
            let img = render_hdr_tiled_or_full(
                opts,
                stem,
                &atome_astro_stars::gpu::STARS_TDE_TRACE_DESCRIPTOR,
                &u,
                &field.data,
                field.grid_n,
                |px_u, py_u, w_u32, h_u32| {
                    eval_tde_pixel_with_field(
                        &u,
                        &field.data,
                        field.grid_n,
                        px_u,
                        py_u,
                        w_u32,
                        h_u32,
                        opts.seed,
                        &stream_nodes,
                    )
                },
                || {
                    Ok(render_tile_parallel_rows(
                        opts.width,
                        opts.height,
                        0,
                        opts.height,
                        opts.threads.unwrap_or_else(default_cpu_threads),
                        |px_u, py_u, w_u32, h_u32| {
                            eval_tde_pixel_with_field(
                                &u,
                                &field.data,
                                field.grid_n,
                                px_u,
                                py_u,
                                w_u32,
                                h_u32,
                                opts.seed,
                                &stream_nodes,
                            )
                        },
                    ))
                },
            )?;
            save_hdr_tonemaps(
                img,
                &opts.out_dir,
                stem,
                &opts.tonemaps,
                opts.bloom,
                opts.telescope,
                opts.sharpen,
            )
        }
        "pulsar" => {
            let cfg = PulsarConfig {
                eos: opts.eos,
                mass_msun: opts.mass_msun,
                spin_hz: opts.spin_hz,
                seed: opts.seed,
                ..PulsarConfig::default()
            };
            let mr = compute_mass_radius_curve(cfg.eos);
            let r_km = if mr.r_14_km > 0.0 { mr.r_14_km } else { 11.8 };
            let u = pack_pulsar_uniforms(&cfg, r_km);
            let stem = format!("pulsar_{}", cfg.eos.name());
            let dummy = [0.0_f64; 1];
            let img = render_hdr_tiled_or_full(
                opts,
                &stem,
                &atome_astro_stars::gpu::STARS_PULSAR_TRACE_DESCRIPTOR,
                &u,
                &dummy,
                0,
                |px_u, py_u, w_u32, h_u32| {
                    eval_pulsar_pixel(&u, px_u, py_u, w_u32, h_u32, opts.seed)
                },
                || {
                    let (cpu_img, sol) = render_pulsar_cpu(&cfg, opts.width, opts.height);
                    write_line(&format!(
                        "PULSAR_DIAG eos={} r_km={:.2} comp={:.4} z={:.4}",
                        cfg.eos.name(),
                        sol.radius_km,
                        sol.compactness,
                        sol.redshift_z
                    ));
                    Ok(cpu_img)
                },
            )?;
            save_hdr_tonemaps(
                img,
                &opts.out_dir,
                &stem,
                &opts.tonemaps,
                opts.bloom,
                opts.telescope,
                opts.sharpen,
            )
        }
        "star" => {
            let model = solve_stellar_structure(opts.star_type)?;
            let (shell_tbl, n_shells) = pack_stellar_shell_table(&model);
            write_line(&format!(
                "STAR_DIAG type={} teff={:.0}K tc={:.3e}K eps={:.2}",
                opts.star_type.name(),
                model.t_eff_k,
                model.t_core_k,
                model.eps_core_erg_g_s
            ));
            let u = pack_star_uniforms(opts.star_type, 0.35);
            let stem = format!("star_{}", opts.star_type.name().replace('-', "_"));
            let wr_globs = (u[20] > 1.10).then(|| pack_wr_globules(opts.seed));
            let img = render_hdr_tiled_or_full(
                opts,
                &stem,
                &atome_astro_stars::gpu::STARS_PHOTO_TRACE_DESCRIPTOR,
                &u,
                &shell_tbl,
                n_shells,
                |px_u, py_u, w_u32, h_u32| {
                    eval_photosphere_pixel_with_shells(
                        &u,
                        &shell_tbl,
                        n_shells,
                        px_u,
                        py_u,
                        w_u32,
                        h_u32,
                        opts.seed,
                        wr_globs.as_ref(),
                    )
                },
                || {
                    Ok(render_tile_parallel_rows(
                        opts.width,
                        opts.height,
                        0,
                        opts.height,
                        opts.threads.unwrap_or_else(default_cpu_threads),
                        |px_u, py_u, w_u32, h_u32| {
                            eval_photosphere_pixel_with_shells(
                                &u,
                                &shell_tbl,
                                n_shells,
                                px_u,
                                py_u,
                                w_u32,
                                h_u32,
                                opts.seed,
                                wr_globs.as_ref(),
                            )
                        },
                    ))
                },
            )?;
            save_hdr_tonemaps(
                img,
                &opts.out_dir,
                &stem,
                &opts.tonemaps,
                opts.bloom,
                opts.telescope,
                opts.sharpen,
            )
        }
        "supernova" => {
            let (shell_tbl, n_shells, q_norm) =
                pack_supernova_shell_table(opts.sn_type, opts.day)?;
            let lc = compute_supernova_lightcurve_mc(opts.sn_type, opts.seed)?;
            write_line(&format!(
                "SN_DIAG type={} tpeak={:.2}d lpeak={:.3e} arnett={:.3}",
                opts.sn_type.name(),
                lc.t_peak_days,
                lc.l_peak_erg_s,
                lc.arnett_ratio
            ));
            let mut u = pack_supernova_uniforms(opts.sn_type, opts.day);
            u[16] = q_norm;
            let stem = match opts.sn_type {
                SupernovaPreset::SnIaW7 => "snia_w7",
                SupernovaPreset::KilonovaGw170817 => "kilonova_gw170817",
                SupernovaPreset::TypeIiCoreCollapse => "type_ii_supernova",
            };
            let knots = pack_supernova_knots(u[14], opts.seed);
            let img = render_hdr_tiled_or_full(
                opts,
                stem,
                &atome_astro_stars::gpu::STARS_SN_TRACE_DESCRIPTOR,
                &u,
                &shell_tbl,
                n_shells,
                |px_u, py_u, w_u32, h_u32| {
                    eval_supernova_pixel_with_shells(
                        &u, &shell_tbl, n_shells, px_u, py_u, w_u32, h_u32, opts.seed,
                        &knots,
                    )
                },
                || {
                    Ok(render_tile_parallel_rows(
                        opts.width,
                        opts.height,
                        0,
                        opts.height,
                        opts.threads.unwrap_or_else(default_cpu_threads),
                        |px_u, py_u, w_u32, h_u32| {
                            eval_supernova_pixel_with_shells(
                                &u, &shell_tbl, n_shells, px_u, py_u, w_u32, h_u32,
                                opts.seed, &knots,
                            )
                        },
                    ))
                },
            )?;
            save_hdr_tonemaps(
                img,
                &opts.out_dir,
                stem,
                &opts.tonemaps,
                opts.bloom,
                opts.telescope,
                opts.sharpen,
            )
        }
        "stars-parity" => {
            run_parity_mode();
            Ok(())
        }
        "stars-verify" => run_verify_mode(),
        "verify-oracles" => run_verify_oracles_mode(opts),
        "bench" => run_bench_mode(opts),
        "microbench" => run_microbench_mode(opts),
        other => Err(AstroCliError::Usage(format!("unknown --mode '{other}'"))),
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "prints and writes CSV tables for all 5 Track E quantitative oracles"
)]
fn run_verify_oracles_mode(opts: &CliOpts) -> Result<(), AstroCliError> {
    use std::fmt::Write as _;
    let rep = atome_astro_stars::oracles::run_stars_oracles()?;
    for r in &rep.tov {
        write_line(&format!(
            "ORACLE_TOV eos={} m_max={:.4}(ref={:.3},err={:.2}%) \
             r_14={:.3}(ref={:.3},err={:.2}%) status={}",
            r.eos,
            r.m_max_msun,
            r.ref_m_max_msun,
            r.m_max_rel_err * 100.0,
            r.r_14_km,
            r.ref_r_14_km,
            r.r_14_rel_err * 100.0,
            if r.passed { "PASS" } else { "FAIL" }
        ));
    }
    write_line(&format!(
        "ORACLE_NICER comp={:.4} vis={:.4} wf_max={:.4}% wf_rms={:.4}% \
         binet_rad={:.3e} skew={:.4} status={}",
        rep.nicer.compactness,
        rep.nicer.visible_surface_fraction,
        rep.nicer.beloborodov_max_rel_err * 100.0,
        rep.nicer.waveform_rms_rel_err * 100.0,
        rep.nicer.binet_max_rad_err,
        rep.nicer.doppler_skew,
        if rep.nicer_ok { "PASS" } else { "FAIL" }
    ));
    write_line(&format!(
        "ORACLE_NECKEL_LABS rms374={:.5} rms450={:.5} rms550={:.5} \
         rms650={:.5} rms850={:.5} max_rms={:.5} status={}",
        rep.limb.rms_374nm,
        rep.limb.rms_450nm,
        rep.limb.rms_550nm,
        rep.limb.rms_650nm,
        rep.limb.rms_850nm,
        rep.limb.max_rms,
        if rep.limb_ok { "PASS" } else { "FAIL" }
    ));
    write_line(&format!(
        "ORACLE_SNIA_W7 t_peak={:.2}d l_peak={:.3e} arnett={:.4} \
         co_tail={:.4} v_siii={:.1}km/s status={}",
        rep.sn_lc.t_peak_days,
        rep.sn_lc.l_peak_erg_s,
        rep.sn_lc.arnett_ratio,
        rep.co56_tail_ratio,
        rep.si_ii_vel_km_s,
        if rep.sn_ok { "PASS" } else { "FAIL" }
    ));
    for c in &rep.cram_ni56 {
        write_line(&format!(
            "ORACLE_CRAM16 day={:.3} max_abs={:.2e} rel_inf={:.2e} \
             max_rel={:.2e} mass_cons={:.2e} status={}",
            c.day,
            c.max_abs_err,
            c.rel_inf_err,
            c.max_rel_err,
            c.mass_cons_err,
            if c.passed { "PASS" } else { "FAIL" }
        ));
    }
    write_line(&format!(
        "ORACLE_STARS_SUMMARY tov_ok={} nicer_ok={} limb_ok={} sn_ok={} \
         cram_ok={} rp_rel={:.2e} status={}",
        rep.tov_ok,
        rep.nicer_ok,
        rep.limb_ok,
        rep.sn_ok,
        rep.cram_ok,
        rep.cram_rprocess_max_rel,
        if rep.passed { "PASS" } else { "FAIL" }
    ));

    fs::create_dir_all(&opts.out_dir)
        .map_err(|e| AstroCliError::io("create oracle out_dir", e))?;
    let mut tov_csv = String::from(
        "eos,m_max_msun,ref_m_max_msun,m_max_rel_err,r_14_km,\
         ref_r_14_km,r_14_rel_err,passed\n",
    );
    for r in &rep.tov {
        let _ = writeln!(
            tov_csv,
            "{},{:.5},{:.3},{:.6},{:.4},{:.3},{:.6},{}",
            r.eos,
            r.m_max_msun,
            r.ref_m_max_msun,
            r.m_max_rel_err,
            r.r_14_km,
            r.ref_r_14_km,
            r.r_14_rel_err,
            r.passed
        );
    }
    fs::write(opts.out_dir.join("oracle_tov_eos.csv"), tov_csv)
        .map_err(|e| AstroCliError::io("write oracle_tov_eos.csv", e))?;

    let mut nic_csv = String::from("bin,phase,flux,rvm_evpa_rad\n");
    for (i, (&fl, &ev)) in rep
        .nicer
        .pulse_flux
        .iter()
        .zip(&rep.nicer.rvm_evpa_rad)
        .enumerate()
    {
        let ph = u32::try_from(i).map_or(0.0, f64::from) / 64.0;
        let _ = writeln!(nic_csv, "{i},{ph:.6},{fl:.6e},{ev:.6}");
    }
    fs::write(opts.out_dir.join("oracle_nicer_pulse.csv"), nic_csv)
        .map_err(|e| AstroCliError::io("write oracle_nicer_pulse.csv", e))?;

    let limb_csv = format!(
        "lambda_nm,rms\n373.7,{:.6}\n450.0,{:.6}\n550.0,{:.6}\n\
         650.0,{:.6}\n850.0,{:.6}\n",
        rep.limb.rms_374nm,
        rep.limb.rms_450nm,
        rep.limb.rms_550nm,
        rep.limb.rms_650nm,
        rep.limb.rms_850nm,
    );
    fs::write(opts.out_dir.join("oracle_neckel_labs.csv"), limb_csv)
        .map_err(|e| AstroCliError::io("write oracle_neckel_labs.csv", e))?;

    let mut sn_csv = String::from("day,l_bol_erg_s,b_flux,v_flux,r_flux\n");
    for p in &rep.sn_lc.points {
        let _ = writeln!(
            sn_csv,
            "{:.3},{:.6e},{:.6e},{:.6e},{:.6e}",
            p.day, p.l_bol_erg_s, p.b_flux, p.v_flux, p.r_flux
        );
    }
    fs::write(opts.out_dir.join("oracle_snia_w7.csv"), sn_csv)
        .map_err(|e| AstroCliError::io("write oracle_snia_w7.csv", e))?;

    let mut cr_csv =
        String::from("day,max_abs_err,rel_inf_err,max_rel_err,mass_cons_err,passed\n");
    for c in &rep.cram_ni56 {
        let _ = writeln!(
            cr_csv,
            "{:.3},{:.6e},{:.6e},{:.6e},{:.6e},{}",
            c.day, c.max_abs_err, c.rel_inf_err, c.max_rel_err, c.mass_cons_err, c.passed
        );
    }
    fs::write(opts.out_dir.join("oracle_cram16_bateman.csv"), cr_csv)
        .map_err(|e| AstroCliError::io("write oracle_cram16_bateman.csv", e))?;

    if !rep.passed {
        return Err(AstroCliError::GateFailed(
            "stars quantitative oracle suite failed".into(),
        ));
    }
    Ok(())
}

fn main() -> std::process::ExitCode {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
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
            write_line(
                "Usage: atome-stars --mode tde|pulsar|star|supernova|\
                 stars-parity|stars-verify|verify-oracles|bench|microbench [options]",
            );
            return std::process::ExitCode::SUCCESS;
        }
        Err(err) => return report_and_exit(&err),
    };
    if let Some(t) = opts.threads {
        set_cpu_threads_override(t);
    }
    match render_dispatch(&opts) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(err) => report_and_exit(&err),
    }
}
