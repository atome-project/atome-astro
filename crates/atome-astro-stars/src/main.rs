// SPDX-License-Identifier: MIT

//! # `atome-stars` CLI — Track E (`E1`–`E4`) runner, parity, verify & bench
//!
//! Renders all 9 Track E showcases (`tde`, `pulsar`, 5 HR-diagram `star`
//! classes, `snia-w7`, and `kilonova`), prints bit-exact `stars-parity`
//! digests matching `opgraph/cpp/stars_emulation_test.cpp`, executes the
//! full `stars-verify` physics validation suite, and emits repeatable
//! `STARS_BENCH` rows.

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use atome_astro_rt::ppm::{HdrImage, ToneMapMode, write_hdr_ppm_p6_streaming_mode};
use atome_astro_stars::cram::{bateman_ni56_exact, solve_ni56_decay_cram16};
use atome_astro_stars::neutron_star::{
    NuclearEos, PulsarConfig, compute_mass_radius_curve, eval_pulsar_pixel,
    pack_pulsar_uniforms, render_pulsar_cpu, run_nicer_pulse_benchmark,
};
use atome_astro_stars::stellar::{
    StarPreset, eval_photosphere_pixel, pack_star_uniforms, render_star_cpu,
    run_neckel_labs_benchmark, solve_stellar_structure,
};
use atome_astro_stars::supernova::{
    SupernovaPreset, compute_supernova_lightcurve_mc, eval_supernova_pixel,
    pack_supernova_uniforms, render_supernova_cpu, synthesize_pcygni_spectrum,
};
use atome_astro_stars::tde::{
    TdeConfig, compute_tde_fallback_diagnostics, eval_tde_pixel,
    generate_tde_polytrope_ic, pack_tde_uniforms, render_tde_cpu, step_tde_sph,
};
use atome_mc_kernel::error::McError;

// - cli options section                                                              - //

#[derive(Debug, Clone)]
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
    width: usize,
    height: usize,
    tonemaps: Vec<ToneMapMode>,
    bloom: bool,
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
            width: 640,
            height: 360,
            tonemaps: vec![ToneMapMode::LuptonAsinh],
            bloom: true,
            gpu: false,
            seed: 0x57A4_2026_u64,
            out_dir: PathBuf::from("."),
        }
    }
}

fn parse_u64_hex_or_dec(s: &str) -> Result<u64, String> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).map_err(|e| format!("invalid hex seed '{s}': {e}"))
    } else {
        s.parse::<u64>()
            .map_err(|e| format!("invalid seed '{s}': {e}"))
    }
}

fn parse_tonemaps(s: &str) -> Result<Vec<ToneMapMode>, String> {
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
            _ => return Err(format!("unknown tonemap '{t}'")),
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
fn parse_args() -> Result<CliOpts, String> {
    let mut opts = CliOpts::default();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0_usize;
    while i < args.len() {
        let flag = args.get(i).map_or("", String::as_str);
        let next = |idx: usize| -> Result<&str, String> {
            args.get(idx + 1)
                .map(String::as_str)
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match flag {
            "--help" | "-h" => return Err("HELP".to_owned()),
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
                    v => return Err(format!("unknown --star-type '{v}'")),
                };
                i += 1;
            }
            "--sn-type" => {
                opts.sn_type = match next(i)? {
                    "snia-w7" => SupernovaPreset::SnIaW7,
                    "kilonova" => SupernovaPreset::KilonovaGw170817,
                    v => return Err(format!("unknown --sn-type '{v}'")),
                };
                i += 1;
            }
            "--eos" => {
                opts.eos = match next(i)? {
                    "sly4" => NuclearEos::Sly4,
                    "ap4" => NuclearEos::Ap4,
                    "mpa1" => NuclearEos::Mpa1,
                    "h4" => NuclearEos::H4,
                    v => return Err(format!("unknown --eos '{v}'")),
                };
                i += 1;
            }
            "--mass-msun" => {
                opts.mass_msun = next(i)?.parse().map_err(|e| format!("{e}"))?;
                i += 1;
            }
            "--spin-hz" => {
                opts.spin_hz = next(i)?.parse().map_err(|e| format!("{e}"))?;
                i += 1;
            }
            "--polytrope-n" => {
                opts.polytrope_n = next(i)?.parse().map_err(|e| format!("{e}"))?;
                i += 1;
            }
            "--beta" => {
                opts.beta = next(i)?.parse().map_err(|e| format!("{e}"))?;
                i += 1;
            }
            "--day" => {
                opts.day = next(i)?.parse().map_err(|e| format!("{e}"))?;
                i += 1;
            }
            "--particles" => {
                opts.particles = next(i)?.parse().map_err(|e| format!("{e}"))?;
                i += 1;
            }
            "--steps" => {
                opts.steps = next(i)?.parse().map_err(|e| format!("{e}"))?;
                i += 1;
            }
            "--width" => {
                opts.width = next(i)?.parse().map_err(|e| format!("{e}"))?;
                i += 1;
            }
            "--height" => {
                opts.height = next(i)?.parse().map_err(|e| format!("{e}"))?;
                i += 1;
            }
            "--tonemap" => {
                opts.tonemaps = parse_tonemaps(next(i)?)?;
                i += 1;
            }
            "--bloom" => opts.bloom = true,
            "--no-bloom" => opts.bloom = false,
            "--gpu" => opts.gpu = true,
            "--seed" => {
                opts.seed = parse_u64_hex_or_dec(next(i)?)?;
                i += 1;
            }
            "--out-dir" => {
                opts.out_dir = PathBuf::from(next(i)?);
                i += 1;
            }
            other => return Err(format!("unknown flag '{other}'")),
        }
        i += 1;
    }
    Ok(opts)
}

fn write_line(msg: &str) {
    let mut out = io::stdout().lock();
    let _ = writeln!(out, "{msg}");
}

fn save_hdr_tonemaps(
    img: &HdrImage,
    out_dir: &Path,
    stem: &str,
    modes: &[ToneMapMode],
    bloom: bool,
) -> Result<(), String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir failed: {e}"))?;
    let bloom_s = if bloom { 0.16 } else { 0.0 };
    for &m in modes {
        let name = if modes.len() == 1 {
            format!("{stem}.ppm")
        } else {
            format!("{stem}_{}.ppm", tonemap_tag(m))
        };
        let path = out_dir.join(name);
        let _ = write_hdr_ppm_p6_streaming_mode(&path, img, bloom_s, m)
            .map_err(|e| format!("write ppm failed: {e}"))?;
        write_line(&format!("SAVED {}", path.display()));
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
    let u_tde = pack_tde_uniforms(&TdeConfig::default(), 0.2);
    let u_pul = pack_pulsar_uniforms(&PulsarConfig::default(), 11.8);
    let u_pho = pack_star_uniforms(StarPreset::Solar, 0.35);
    let u_sn = pack_supernova_uniforms(SupernovaPreset::KilonovaGw170817, 1.5);
    write_line(&format!(
        "STARS_CPU_TDE_BITS=0x{:016x}",
        sum_fn(&u_tde, eval_tde_pixel)
    ));
    write_line(&format!(
        "STARS_CPU_PULSAR_BITS=0x{:016x}",
        sum_fn(&u_pul, eval_pulsar_pixel)
    ));
    write_line(&format!(
        "STARS_CPU_PHOTO_BITS=0x{:016x}",
        sum_fn(&u_pho, eval_photosphere_pixel)
    ));
    write_line(&format!(
        "STARS_CPU_SN_BITS=0x{:016x}",
        sum_fn(&u_sn, eval_supernova_pixel)
    ));
}

fn run_verify_mode() -> Result<(), String> {
    // E1: Lane-Emden + TDE SPH + t^-5/3 fallback slope.
    let tde_cfg = TdeConfig {
        n_particles: 128,
        ..TdeConfig::default()
    };
    let (mut state, mut gas) =
        generate_tde_polytrope_ic(&tde_cfg).map_err(|e| format!("{e}"))?;
    step_tde_sph(&mut state, &mut gas, &tde_cfg, 4).map_err(|e| format!("{e}"))?;
    let td = compute_tde_fallback_diagnostics(&state, &tde_cfg);
    write_line(&format!(
        "VERIFY_E1_TDE xi1={:.5} mass_param={:.5} bound={:.4} slope={:.4}",
        td.lane_emden_xi1, td.lane_emden_mass_param, td.bound_fraction, td.fallback_slope
    ));
    if (td.lane_emden_xi1 - 3.653_75).abs() > 0.03
        || !(0.35..=0.65).contains(&td.bound_fraction)
        || (td.fallback_slope - (-5.0 / 3.0)).abs() > 0.05
    {
        return Err("E1 TDE verification failed".into());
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
        return Err("E2 TOV/NICER verification failed".into());
    }

    // E3: Solar SSM + CRAM-16 fusion + Neckel & Labs (1994).
    let sol = solve_stellar_structure(StarPreset::Solar).map_err(|e| format!("{e}"))?;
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
        return Err("E3 stellar verification failed".into());
    }

    // E4: CRAM-16 Bateman + W7 Arnett light curve + Si II 6355 P-Cygni.
    let mut max_bat_err = 0.0_f64;
    for day in [1.0_f64, 8.764, 30.0, 120.0, 400.0] {
        let ts = day * 86_400.0;
        let num = solve_ni56_decay_cram16(ts, [1.0, 0.0, 0.0], 1)
            .map_err(|e| format!("{e}"))?;
        let ex = bateman_ni56_exact(ts);
        for k in 0..3 {
            let err = (num[k] - ex[k]).abs();
            if err > max_bat_err {
                max_bat_err = err;
            }
        }
    }
    let lc = compute_supernova_lightcurve_mc(SupernovaPreset::SnIaW7, 0x5E4A)
        .map_err(|e| format!("{e}"))?;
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
        return Err("E4 supernova verification failed".into());
    }
    write_line("STARS_VERIFY=PASS");
    Ok(())
}

fn run_bench_mode(opts: &CliOpts) -> Result<(), String> {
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
                let _ = render_tde_cpu(&TdeConfig::default(), 2, w, h)
                    .map_err(|e| format!("{e}"))?;
            }
            "pulsar_sly4" => {
                let _ = render_pulsar_cpu(&PulsarConfig::default(), w, h);
            }
            "star_solar" => {
                let _ = render_star_cpu(StarPreset::Solar, w, h, opts.seed)
                    .map_err(|e| format!("{e}"))?;
            }
            _ => {
                let _ = render_supernova_cpu(
                    SupernovaPreset::KilonovaGw170817,
                    1.5,
                    w,
                    h,
                    opts.seed,
                )
                .map_err(|e| format!("{e}"))?;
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
        let renderer = atome_astro_stars::gpu::GpuStarsRenderer::new()
            .map_err(|e| format!("{e}"))?;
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
                "kilonova_gw170817",
                &atome_astro_stars::gpu::STARS_SN_TRACE_DESCRIPTOR,
                pack_supernova_uniforms(SupernovaPreset::KilonovaGw170817, 1.5),
            ),
        ];
        for (name, desc, u) in gcases {
            let t0 = Instant::now();
            let _ = renderer
                .render_kernel(desc, &u, gw, gh, opts.seed)
                .map_err(|e| format!("{e}"))?;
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

// - main dispatch section                                                            - //

#[allow(clippy::too_many_lines, reason = "top-level CLI mode dispatch")]
fn render_dispatch(opts: &CliOpts) -> Result<(), String> {
    let run_gpu = |desc: &atome_mc_cuda::launch::KernelDescriptor,
                   u: &[f64; 24]|
     -> Result<Option<HdrImage>, McError> {
        #[cfg(feature = "cuda")]
        if opts.gpu {
            let r = atome_astro_stars::gpu::GpuStarsRenderer::new()?;
            return Ok(Some(r.render_kernel(
                desc,
                u,
                opts.width,
                opts.height,
                opts.seed,
            )?));
        }
        let _ = (desc, u);
        Ok(None)
    };

    match opts.mode.as_str() {
        "tde" => {
            let cfg = TdeConfig {
                polytrope_n: opts.polytrope_n,
                beta: opts.beta,
                n_particles: opts.particles,
                seed: opts.seed,
                ..TdeConfig::default()
            };
            let u = pack_tde_uniforms(
                &cfg,
                f64::from(u32::try_from(opts.steps).unwrap_or(0)) * 0.004,
            );
            let img = if let Some(g) =
                run_gpu(&atome_astro_stars::gpu::STARS_TDE_TRACE_DESCRIPTOR, &u)
                    .map_err(|e| format!("{e}"))?
            {
                g
            } else {
                let (cpu_img, d) =
                    render_tde_cpu(&cfg, opts.steps, opts.width, opts.height)
                        .map_err(|e| format!("{e}"))?;
                write_line(&format!(
                    "TDE_DIAG xi1={:.4} bound={:.3} slope={:.4}",
                    d.lane_emden_xi1, d.bound_fraction, d.fallback_slope
                ));
                cpu_img
            };
            save_hdr_tonemaps(
                &img,
                &opts.out_dir,
                "tde_disruption",
                &opts.tonemaps,
                opts.bloom,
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
            let u = pack_pulsar_uniforms(&cfg, 11.8);
            let img = if let Some(g) =
                run_gpu(&atome_astro_stars::gpu::STARS_PULSAR_TRACE_DESCRIPTOR, &u)
                    .map_err(|e| format!("{e}"))?
            {
                g
            } else {
                let (cpu_img, sol) = render_pulsar_cpu(&cfg, opts.width, opts.height);
                write_line(&format!(
                    "PULSAR_DIAG eos={} r_km={:.2} comp={:.4} z={:.4}",
                    cfg.eos.name(),
                    sol.radius_km,
                    sol.compactness,
                    sol.redshift_z
                ));
                cpu_img
            };
            let stem = format!("pulsar_{}", cfg.eos.name());
            save_hdr_tonemaps(&img, &opts.out_dir, &stem, &opts.tonemaps, opts.bloom)
        }
        "star" => {
            let u = pack_star_uniforms(opts.star_type, 0.35);
            let img = if let Some(g) =
                run_gpu(&atome_astro_stars::gpu::STARS_PHOTO_TRACE_DESCRIPTOR, &u)
                    .map_err(|e| format!("{e}"))?
            {
                g
            } else {
                let (cpu_img, m) =
                    render_star_cpu(opts.star_type, opts.width, opts.height, opts.seed)
                        .map_err(|e| format!("{e}"))?;
                write_line(&format!(
                    "STAR_DIAG type={} teff={:.0}K tc={:.3e}K eps={:.2}",
                    opts.star_type.name(),
                    m.t_eff_k,
                    m.t_core_k,
                    m.eps_core_erg_g_s
                ));
                cpu_img
            };
            let stem = format!("star_{}", opts.star_type.name().replace('-', "_"));
            save_hdr_tonemaps(&img, &opts.out_dir, &stem, &opts.tonemaps, opts.bloom)
        }
        "supernova" => {
            let u = pack_supernova_uniforms(opts.sn_type, opts.day);
            let img = if let Some(g) =
                run_gpu(&atome_astro_stars::gpu::STARS_SN_TRACE_DESCRIPTOR, &u)
                    .map_err(|e| format!("{e}"))?
            {
                g
            } else {
                let (cpu_img, lc) = render_supernova_cpu(
                    opts.sn_type,
                    opts.day,
                    opts.width,
                    opts.height,
                    opts.seed,
                )
                .map_err(|e| format!("{e}"))?;
                write_line(&format!(
                    "SN_DIAG type={} tpeak={:.2}d lpeak={:.3e} arnett={:.3}",
                    opts.sn_type.name(),
                    lc.t_peak_days,
                    lc.l_peak_erg_s,
                    lc.arnett_ratio
                ));
                cpu_img
            };
            let stem = match opts.sn_type {
                SupernovaPreset::SnIaW7 => "snia_w7",
                SupernovaPreset::KilonovaGw170817 => "kilonova_gw170817",
            };
            save_hdr_tonemaps(&img, &opts.out_dir, stem, &opts.tonemaps, opts.bloom)
        }
        "stars-parity" => {
            run_parity_mode();
            Ok(())
        }
        "stars-verify" => run_verify_mode(),
        "bench" => run_bench_mode(opts),
        other => Err(format!("unknown --mode '{other}'")),
    }
}

fn main() -> std::process::ExitCode {
    let opts = match parse_args() {
        Ok(o) => o,
        Err(msg) if msg == "HELP" => {
            write_line(
                "Usage: atome-stars --mode tde|pulsar|star|supernova|\
                 stars-parity|stars-verify|bench [options]",
            );
            return std::process::ExitCode::SUCCESS;
        }
        Err(msg) => {
            let mut err = io::stderr().lock();
            let _ = writeln!(err, "error: {msg}");
            return std::process::ExitCode::FAILURE;
        }
    };
    match render_dispatch(&opts) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(msg) => {
            let mut err = io::stderr().lock();
            let _ = writeln!(err, "error: {msg}");
            std::process::ExitCode::FAILURE
        }
    }
}
