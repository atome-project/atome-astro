// SPDX-License-Identifier: MIT

//! # ACES tone mapping, PPM P6 frame encoding, and provenance manifests
//!
//! Deterministic image encoding with zero `as` casts and zero `powf` calls:
//! ACES filmic tone-mapping + square-root display gamma + exact 8-step
//! integer binary search (`0..=255`), matching `opgraph/cpp/grrt_emulation_test.cpp`
//! to the exact byte.

use crate::math_util::floor_idx as idx_floor_usize;
use crate::render::FrameBuffer;
use sha2::{Digest, Sha256};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;

// - tone mapping section                                                             - //

/// Display tone-mapping operator applied when encoding linear HDR radiance.
///
/// # Examples
///
/// ```
/// use atome_astro_rt::ppm::ToneMapMode;
/// use atome_astro_rt::tile_io::tonemap_tag;
///
/// assert_eq!(ToneMapMode::default(), ToneMapMode::AcesFilmic);
/// assert_eq!(tonemap_tag(ToneMapMode::LuptonAsinh), "asinh");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToneMapMode {
    /// Narkowicz ACES filmic tone-mapping curve (default for backward compat).
    #[default]
    AcesFilmic,
    /// Lupton et al. (2004) astronomical `asinh` stretch preserving Planckian
    /// blue and crimson chromaticity across `> 12` stops of dynamic range.
    LuptonAsinh,
    /// Warm clamped Gargantua orange-gold regrade (Planck temperature inversion
    /// into the pre-blue-tail ramp, soft highlight compression, and ACES).
    GargantuaOrange,
    /// JWST `NIRCam` + MIRI false-color infrared palette (fiery copper-amber PAH
    /// dust & H-alpha filaments, electric ice-cyan OB clusters, velvet black).
    JwstInfrared,
    /// High-contrast astronomical silver-gelatin monochrome plate (`R == G == B`).
    MonochromeBw,
}

/// Narrow isolated `f64 -> f32` cast for compact linear HDR storage.
#[inline]
#[must_use]
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "compact f32 linear HDR buffer cuts 18K IMAX RAM from 5.4 GB to 2.7 GB"
)]
pub fn f64_to_f32(x: f64) -> f32 {
    x as f32
}

/// Compact row-major linear HDR RGB frame (`12 B/px` -> `2.72 GB` at 18K IMAX).
#[derive(Debug, Clone)]
pub struct HdrImage {
    /// Image width in pixels.
    pub width: usize,
    /// Image height in pixels.
    pub height: usize,
    /// Row-major linear `[r, g, b]` radiance in `f32`.
    pub rgb_f32: Vec<[f32; 3]>,
}

impl HdrImage {
    /// Allocates a zero-initialized linear HDR frame of `width * height` pixels.
    #[must_use]
    pub fn zeros(width: usize, height: usize) -> Self {
        let n = width.saturating_mul(height);
        Self {
            width,
            height,
            rgb_f32: vec![[0.0_f32; 3]; n],
        }
    }

    /// Converts a [`FrameBuffer`] into a compact `f32` [`HdrImage`].
    #[must_use]
    pub fn from_frame_buffer(frame: &FrameBuffer) -> Self {
        let mut rgb_f32 = Vec::with_capacity(frame.rgb.len());
        for &px in &frame.rgb {
            rgb_f32.push([f64_to_f32(px[0]), f64_to_f32(px[1]), f64_to_f32(px[2])]);
        }
        Self {
            width: frame.width,
            height: frame.height,
            rgb_f32,
        }
    }
}

/// Half-resolution accumulated bloom level returned by [`compute_pyramid_bloom`].
struct BloomMap {
    width: usize,
    height: usize,
    rgb: Vec<[f32; 3]>,
}

/// Soft-knee bright-pass extraction above HDR `threshold` with smooth `knee`.
#[inline]
#[must_use]
fn soft_knee_bright(v: f32) -> f32 {
    if !v.is_finite() || v <= 0.0 {
        return 0.0;
    }
    let threshold = 0.78_f32;
    let knee = 0.35_f32;
    let soft = (v - threshold + knee).clamp(0.0, 2.0 * knee);
    let soft_term = (soft * soft) / (4.0 * knee + 1.0e-5_f32);
    let contrib = (v - threshold).max(soft_term);
    contrib.max(0.0)
}

/// Bilinear sample from an `f32` RGB buffer at normalized pixel center `(u, v)`.
#[inline]
#[must_use]
fn sample_bilinear(buf: &[[f32; 3]], w: usize, h: usize, u: f64, v: f64) -> [f32; 3] {
    if w == 0 || h == 0 || buf.is_empty() {
        return [0.0; 3];
    }
    let wf = f64::from(u32::try_from(w).unwrap_or(1));
    let hf = f64::from(u32::try_from(h).unwrap_or(1));
    let fx = (u * wf - 0.5).clamp(0.0, (wf - 1.0).max(0.0));
    let fy = (v * hf - 0.5).clamp(0.0, (hf - 1.0).max(0.0));
    let x0 = idx_floor_usize(fx, w.saturating_sub(1));
    let y0 = idx_floor_usize(fy, h.saturating_sub(1));
    let x1 = (x0 + 1).min(w.saturating_sub(1));
    let y1 = (y0 + 1).min(h.saturating_sub(1));
    let tx = f64_to_f32(fx - f64::from(u32::try_from(x0).unwrap_or(0)));
    let ty = f64_to_f32(fy - f64::from(u32::try_from(y0).unwrap_or(0)));
    let p00 = buf.get(y0 * w + x0).copied().unwrap_or([0.0; 3]);
    let p10 = buf.get(y0 * w + x1).copied().unwrap_or([0.0; 3]);
    let p01 = buf.get(y1 * w + x0).copied().unwrap_or([0.0; 3]);
    let p11 = buf.get(y1 * w + x1).copied().unwrap_or([0.0; 3]);
    let mut out = [0.0_f32; 3];
    for c in 0..3_usize {
        let a = p00.get(c).copied().unwrap_or(0.0);
        let b = p10.get(c).copied().unwrap_or(0.0);
        let cc = p01.get(c).copied().unwrap_or(0.0);
        let d = p11.get(c).copied().unwrap_or(0.0);
        let top = a + (b - a) * tx;
        let bot = cc + (d - cc) * tx;
        if let Some(dst) = out.get_mut(c) {
            *dst = top + (bot - top) * ty;
        }
    }
    out
}

/// Runs a deterministic 9-tap separable Gaussian blur (`sigma = 1.6`, `r = 4`)
/// using parallel row workers (`std::thread::scope`, zero `unsafe`).
#[allow(
    clippy::too_many_lines,
    reason = "parallel separable horizontal and vertical 9-tap Gaussian passes"
)]
fn blur_9tap_separable(buf: &mut [[f32; 3]], w: usize, h: usize) {
    if w == 0 || h == 0 || buf.len() != w.saturating_mul(h) {
        return;
    }
    // Normalized weights for sigma = 1.6, d in {-4..=4}.
    let weights = [
        0.011_66_f32,
        0.043_82_f32,
        0.114_96_f32,
        0.209_91_f32,
        0.239_30_f32,
        0.209_91_f32,
        0.114_96_f32,
        0.043_82_f32,
        0.011_66_f32,
    ];
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(16);
    let mut tmp = vec![[0.0_f32; 3]; w * h];
    let w_max = w.saturating_sub(1);
    let src_ref: &[[f32; 3]] = buf;
    if h >= 64 && threads > 1 {
        let rows_per = h.div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for (ci, chunk) in tmp.chunks_mut(rows_per * w).enumerate() {
                let y_start = ci * rows_per;
                s.spawn(move || {
                    for (ry, dst_row) in chunk.chunks_mut(w).enumerate() {
                        let y = y_start + ry;
                        if y >= h {
                            break;
                        }
                        let row = y * w;
                        for (x, dst) in dst_row.iter_mut().enumerate() {
                            let mut acc = [0.0_f32; 3];
                            for (k, &wt) in weights.iter().enumerate() {
                                let sx = (x + k).saturating_sub(4).min(w_max);
                                let px =
                                    src_ref.get(row + sx).copied().unwrap_or([0.0; 3]);
                                acc[0] += px[0] * wt;
                                acc[1] += px[1] * wt;
                                acc[2] += px[2] * wt;
                            }
                            *dst = acc;
                        }
                    }
                });
            }
        });
    } else {
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let mut acc = [0.0_f32; 3];
                for (k, &wt) in weights.iter().enumerate() {
                    let sx = (x + k).saturating_sub(4).min(w_max);
                    let px = src_ref.get(row + sx).copied().unwrap_or([0.0; 3]);
                    acc[0] += px[0] * wt;
                    acc[1] += px[1] * wt;
                    acc[2] += px[2] * wt;
                }
                if let Some(dst) = tmp.get_mut(row + x) {
                    *dst = acc;
                }
            }
        }
    }
    let h_max = h.saturating_sub(1);
    let tmp_ref: &[[f32; 3]] = &tmp;
    if h >= 64 && threads > 1 {
        let rows_per = h.div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for (ci, chunk) in buf.chunks_mut(rows_per * w).enumerate() {
                let y_start = ci * rows_per;
                s.spawn(move || {
                    for (ry, dst_row) in chunk.chunks_mut(w).enumerate() {
                        let y = y_start + ry;
                        if y >= h {
                            break;
                        }
                        for (x, dst) in dst_row.iter_mut().enumerate() {
                            let mut acc = [0.0_f32; 3];
                            for (k, &wt) in weights.iter().enumerate() {
                                let sy = (y + k).saturating_sub(4).min(h_max);
                                let px =
                                    tmp_ref.get(sy * w + x).copied().unwrap_or([0.0; 3]);
                                acc[0] += px[0] * wt;
                                acc[1] += px[1] * wt;
                                acc[2] += px[2] * wt;
                            }
                            *dst = acc;
                        }
                    }
                });
            }
        });
    } else {
        for y in 0..h {
            for x in 0..w {
                let mut acc = [0.0_f32; 3];
                for (k, &wt) in weights.iter().enumerate() {
                    let sy = (y + k).saturating_sub(4).min(h_max);
                    let px = tmp_ref.get(sy * w + x).copied().unwrap_or([0.0; 3]);
                    acc[0] += px[0] * wt;
                    acc[1] += px[1] * wt;
                    acc[2] += px[2] * wt;
                }
                if let Some(dst) = buf.get_mut(y * w + x) {
                    *dst = acc;
                }
            }
        }
    }
}

/// Computes a deterministic 5-octave pyramid HDR bloom whose angular halo
/// scales proportionally from 640p up to 18K IMAX (`18000 x 12588`).
#[expect(
    clippy::too_many_lines,
    reason = "sequential bright-pass, downsample, blur, and upsample pyramid passes"
)]
fn compute_pyramid_bloom(img: &HdrImage, bloom_strength: f64) -> Option<BloomMap> {
    if !bloom_strength.is_finite()
        || bloom_strength <= 0.0
        || img.width == 0
        || img.height == 0
        || img.rgb_f32.len() != img.width.saturating_mul(img.height)
    {
        return None;
    }

    // Level 0 at half resolution with soft-knee bright-pass extraction.
    let l0_w = img.width.div_ceil(2).max(1);
    let l0_h = img.height.div_ceil(2).max(1);
    let mut l0 = vec![[0.0_f32; 3]; l0_w * l0_h];
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(16);
    let fill_l0_row = |y: usize, dst_row: &mut [[f32; 3]]| {
        let sy0 = (y * 2).min(img.height - 1);
        let sy1 = (sy0 + 1).min(img.height - 1);
        for (x, dst) in dst_row.iter_mut().enumerate() {
            let sx0 = (x * 2).min(img.width - 1);
            let sx1 = (sx0 + 1).min(img.width - 1);
            let p00 = img
                .rgb_f32
                .get(sy0 * img.width + sx0)
                .copied()
                .unwrap_or([0.0; 3]);
            let p10 = img
                .rgb_f32
                .get(sy0 * img.width + sx1)
                .copied()
                .unwrap_or([0.0; 3]);
            let p01 = img
                .rgb_f32
                .get(sy1 * img.width + sx0)
                .copied()
                .unwrap_or([0.0; 3]);
            let p11 = img
                .rgb_f32
                .get(sy1 * img.width + sx1)
                .copied()
                .unwrap_or([0.0; 3]);
            let mut acc = [0.0_f32; 3];
            for c in 0..3_usize {
                let s = soft_knee_bright(p00.get(c).copied().unwrap_or(0.0))
                    + soft_knee_bright(p10.get(c).copied().unwrap_or(0.0))
                    + soft_knee_bright(p01.get(c).copied().unwrap_or(0.0))
                    + soft_knee_bright(p11.get(c).copied().unwrap_or(0.0));
                if let Some(d) = acc.get_mut(c) {
                    *d = 0.25 * s;
                }
            }
            *dst = acc;
        }
    };
    if l0_h >= 64 && threads > 1 {
        let rows_per = l0_h.div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for (ci, chunk) in l0.chunks_mut(rows_per * l0_w).enumerate() {
                let y_start = ci * rows_per;
                s.spawn(move || {
                    for (ry, dst_row) in chunk.chunks_mut(l0_w).enumerate() {
                        let y = y_start + ry;
                        if y < l0_h {
                            fill_l0_row(y, dst_row);
                        }
                    }
                });
            }
        });
    } else {
        for (y, dst_row) in l0.chunks_mut(l0_w).enumerate() {
            fill_l0_row(y, dst_row);
        }
    }

    let mut levels: Vec<(usize, usize, Vec<[f32; 3]>)> = Vec::with_capacity(5);
    levels.push((l0_w, l0_h, l0));
    while levels.len() < 5 {
        let Some((pw, ph, prev)) = levels.last() else {
            break;
        };
        if *pw <= 1 && *ph <= 1 {
            break;
        }
        let nw = pw.div_ceil(2).max(1);
        let nh = ph.div_ceil(2).max(1);
        let mut next = vec![[0.0_f32; 3]; nw * nh];
        for y in 0..nh {
            let sy0 = (y * 2).min(*ph - 1);
            let sy1 = (sy0 + 1).min(*ph - 1);
            for x in 0..nw {
                let sx0 = (x * 2).min(*pw - 1);
                let sx1 = (sx0 + 1).min(*pw - 1);
                let p00 = prev.get(sy0 * pw + sx0).copied().unwrap_or([0.0; 3]);
                let p10 = prev.get(sy0 * pw + sx1).copied().unwrap_or([0.0; 3]);
                let p01 = prev.get(sy1 * pw + sx0).copied().unwrap_or([0.0; 3]);
                let p11 = prev.get(sy1 * pw + sx1).copied().unwrap_or([0.0; 3]);
                if let Some(dst) = next.get_mut(y * nw + x) {
                    *dst = [
                        0.25 * (p00[0] + p10[0] + p01[0] + p11[0]),
                        0.25 * (p00[1] + p10[1] + p01[1] + p11[1]),
                        0.25 * (p00[2] + p10[2] + p01[2] + p11[2]),
                    ];
                }
            }
        }
        levels.push((nw, nh, next));
    }

    for (lw, lh, buf) in &mut levels {
        blur_9tap_separable(buf, *lw, *lh);
    }

    let weights = [0.34_f32, 0.28_f32, 0.20_f32, 0.12_f32, 0.06_f32];
    let mut weight_sum = 0.0_f32;
    for idx in 0..levels.len() {
        weight_sum += weights.get(idx).copied().unwrap_or(0.06);
    }
    let inv_wsum = if weight_sum > 0.0 {
        1.0 / weight_sum
    } else {
        1.0
    };

    let (base_w, base_h, mut accum) = levels.first().cloned()?;
    let w0 = weights.first().copied().unwrap_or(0.34) * inv_wsum;
    for px in &mut accum {
        px[0] *= w0;
        px[1] *= w0;
        px[2] *= w0;
    }
    let bw_f = f64::from(u32::try_from(base_w).unwrap_or(1));
    let bh_f = f64::from(u32::try_from(base_h).unwrap_or(1));
    for (idx, (lw, lh, buf)) in levels.iter().enumerate().skip(1) {
        let wt = weights.get(idx).copied().unwrap_or(0.06) * inv_wsum;
        if base_h >= 64 && threads > 1 {
            let rows_per = base_h.div_ceil(threads).max(1);
            std::thread::scope(|s| {
                for (ci, chunk) in accum.chunks_mut(rows_per * base_w).enumerate() {
                    let y_start = ci * rows_per;
                    s.spawn(move || {
                        for (ry, dst_row) in chunk.chunks_mut(base_w).enumerate() {
                            let y = y_start + ry;
                            if y >= base_h {
                                break;
                            }
                            let v =
                                (f64::from(u32::try_from(y).unwrap_or(0)) + 0.5) / bh_f;
                            for (x, dst) in dst_row.iter_mut().enumerate() {
                                let u = (f64::from(u32::try_from(x).unwrap_or(0)) + 0.5)
                                    / bw_f;
                                let sp = sample_bilinear(buf, *lw, *lh, u, v);
                                dst[0] += wt * sp[0];
                                dst[1] += wt * sp[1];
                                dst[2] += wt * sp[2];
                            }
                        }
                    });
                }
            });
        } else {
            for y in 0..base_h {
                let v = (f64::from(u32::try_from(y).unwrap_or(0)) + 0.5) / bh_f;
                for x in 0..base_w {
                    let u = (f64::from(u32::try_from(x).unwrap_or(0)) + 0.5) / bw_f;
                    let sp = sample_bilinear(buf, *lw, *lh, u, v);
                    if let Some(dst) = accum.get_mut(y * base_w + x) {
                        dst[0] += wt * sp[0];
                        dst[1] += wt * sp[1];
                        dst[2] += wt * sp[2];
                    }
                }
            }
        }
    }

    Some(BloomMap {
        width: base_w,
        height: base_h,
        rgb: accum,
    })
}

/// Narkowicz ACES filmic tone-mapping curve on non-negative linear radiance.
#[inline]
#[must_use]
pub fn aces_filmic(x: f64) -> f64 {
    let v = if x > 0.0 && x.is_finite() { x } else { 0.0 };
    if v >= 1.0e100 {
        return 1.0;
    }
    let num = v * (2.51 * v + 0.03);
    let den = v * (2.43 * v + 0.59) + 0.14;
    (num / den).clamp(0.0, 1.0)
}

/// Converts a unit-interval `f64` in `[0, 1]` to `u8` (`floor(255 * x + 0.5)`)
/// using an exact 8-step binary search without any `as` cast.
#[inline]
#[must_use]
pub fn unit_f64_to_u8(x: f64) -> u8 {
    let clamped = if x.is_finite() {
        x.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let scaled = clamped * 255.0 + 0.5;
    let mut lo = 0_u16;
    let mut hi = 255_u16;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if scaled >= f64::from(mid) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    u8::try_from(lo).unwrap_or(255)
}

/// Tone-maps one linear RGB pixel to display-encoded 8-bit RGB using ACES
/// filmic compression and IEEE-754 exact `sqrt` display gamma.
#[inline]
#[must_use]
pub fn tonemap_rgb_u8(rgb: [f64; 3]) -> [u8; 3] {
    [
        unit_f64_to_u8(aces_filmic(rgb[0]).sqrt()),
        unit_f64_to_u8(aces_filmic(rgb[1]).sqrt()),
        unit_f64_to_u8(aces_filmic(rgb[2]).sqrt()),
    ]
}

// - ppm and manifest section                                                         - //

/// Tone-maps one linear RGB pixel to display-encoded 8-bit RGB using the
/// requested [`ToneMapMode`] and IEEE-754 exact `sqrt` display gamma.
#[inline]
#[must_use]
pub fn tonemap_rgb_u8_mode(rgb: [f64; 3], mode: ToneMapMode) -> [u8; 3] {
    match mode {
        ToneMapMode::AcesFilmic => tonemap_rgb_u8(rgb),
        ToneMapMode::LuptonAsinh => tonemap_lupton_asinh_u8(rgb),
        ToneMapMode::GargantuaOrange => tonemap_rgb_u8(regrade_gargantua_orange_rgb(rgb)),
        ToneMapMode::JwstInfrared => {
            tonemap_lupton_asinh_u8(regrade_jwst_infrared_rgb(rgb))
        }
        ToneMapMode::MonochromeBw => tonemap_monochrome_bw_u8(rgb),
    }
}

/// Planck spectral constants matching `medium.rs` (`650 nm` red, `450 nm` blue).
const ORANGE_PLANCK_C_R: f64 = 22_135.028_876_923_076;
const ORANGE_PLANCK_C_B: f64 = 31_972.819_488_888_887;
const ORANGE_PLANCK_REF_R: f64 = 39.011_682_720_672;
const ORANGE_PLANCK_REF_B: f64 = 205.191_066_901_27;

/// Smooth cubic Hermite ramp on `[edge0, edge1]`.
#[inline]
#[must_use]
fn smoothstep_f64(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Evaluates `ln(B/R)` for a Planckian blackbody at temperature `temp_k` (K).
#[inline]
#[must_use]
fn planck_log_br(temp_k: f64) -> f64 {
    let r = ORANGE_PLANCK_REF_R / (ORANGE_PLANCK_C_R / temp_k).exp_m1();
    let b = ORANGE_PLANCK_REF_B / (ORANGE_PLANCK_C_B / temp_k).exp_m1();
    (b / r).ln()
}

/// Reference monotonic 24-step bisection inverting `ln(B/R)` to Planck `T`
/// inside `[400, 120_000] K` (zero `as`, zero `powf`).
#[cfg(test)]
#[inline]
#[must_use]
fn invert_planck_temp_k_bisect(log_br: f64) -> f64 {
    let mut lo = 400.0_f64.ln();
    let mut hi = 120_000.0_f64.ln();
    if log_br <= planck_log_br(400.0) {
        return 400.0;
    }
    if log_br >= planck_log_br(120_000.0) {
        return 120_000.0;
    }
    for _ in 0..24_u32 {
        let mid = f64::midpoint(lo, hi);
        if planck_log_br(mid.exp()) < log_br {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    f64::midpoint(lo, hi).exp()
}

/// Number of sub-intervals in the Planck inversion lookup table.
const PLANCK_LUT_N: usize = 128;

/// Returns cached monotonic `ln(B/R)` table on uniform `ln(T)` nodes.
fn planck_log_br_lut() -> &'static [f64; PLANCK_LUT_N + 1] {
    static LUT: std::sync::OnceLock<[f64; PLANCK_LUT_N + 1]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let lo = 400.0_f64.ln();
        let hi = 120_000.0_f64.ln();
        let step = (hi - lo) / f64::from(u32::try_from(PLANCK_LUT_N).unwrap_or(1));
        let mut arr = [0.0_f64; PLANCK_LUT_N + 1];
        for (i, dst) in arr.iter_mut().enumerate() {
            let ln_t = lo + f64::from(u32::try_from(i).unwrap_or(0)) * step;
            *dst = planck_log_br(ln_t.exp());
        }
        arr
    })
}

/// Fast 128-entry LUT + linear interpolation + 2 secant/Newton refinement
/// steps inverting `ln(B/R)` to Planck temperature `T` in `[400, 120_000] K`.
#[inline]
#[must_use]
pub fn invert_planck_temp_k(log_br: f64) -> f64 {
    let lut = planck_log_br_lut();
    let y_min = lut[0];
    let y_max = lut[PLANCK_LUT_N];
    if log_br <= y_min {
        return 400.0;
    }
    if log_br >= y_max {
        return 120_000.0;
    }
    let lo_ln = 400.0_f64.ln();
    let hi_ln = 120_000.0_f64.ln();
    let step = (hi_ln - lo_ln) / f64::from(u32::try_from(PLANCK_LUT_N).unwrap_or(1));

    // Exact 7-step binary search on monotonic 129-entry table.
    let mut lo = 0_usize;
    let mut hi = PLANCK_LUT_N;
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if lut.get(mid).copied().unwrap_or(y_max) < log_br {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let y0 = lut.get(lo).copied().unwrap_or(y_min);
    let y1 = lut.get(hi).copied().unwrap_or(y_max);
    let x0 = lo_ln + f64::from(u32::try_from(lo).unwrap_or(0)) * step;
    let x1 = x0 + step;
    let frac = if (y1 - y0).abs() > 1.0e-18 {
        (log_br - y0) / (y1 - y0)
    } else {
        0.5
    };
    let mut x = x0 + frac * step;
    let mut fx = planck_log_br(x.exp()) - log_br;
    let mut xp = x0;
    let mut fxp = y0 - log_br;
    if fx.abs() > (y1 - log_br).abs() {
        xp = x1;
        fxp = y1 - log_br;
    }
    // 2 secant/Newton refinement steps (guarded within bracket [x0, x1]).
    for _ in 0..2_u32 {
        let denom = fx - fxp;
        if denom.abs() <= 1.0e-18 {
            break;
        }
        let next = (x - fx * (x - xp) / denom).clamp(x0, x1);
        xp = x;
        fxp = fx;
        x = next;
        fx = planck_log_br(x.exp()) - log_br;
    }
    x.exp().clamp(400.0, 120_000.0)
}

/// Regrades a linear HDR RGB pixel from unclamped blue-Doppler Planck radiance
/// into the warm clamped Gargantua orange-gold palette (`t_scale=9200 K`,
/// `t_clamp=1.28`, `exposure=1.12`, `compress_k=0.05`, sky blend `[0.002, 0.015]`).
#[inline]
#[must_use]
pub fn regrade_gargantua_orange_rgb(rgb: [f64; 3]) -> [f64; 3] {
    let r = if rgb[0] > 0.0 && rgb[0].is_finite() {
        rgb[0]
    } else {
        0.0
    };
    let g = if rgb[1] > 0.0 && rgb[1].is_finite() {
        rgb[1]
    } else {
        0.0
    };
    let b = if rgb[2] > 0.0 && rgb[2].is_finite() {
        rgb[2]
    } else {
        0.0
    };
    let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let exposure = 1.12_f64;
    if lum <= 0.002 {
        return [r * exposure, g * exposure, b * exposure];
    }
    let log_br = ((b + 1.0e-9) / (r + 1.0e-9)).ln();
    let t_obs = invert_planck_temp_k(log_br);
    let x = (t_obs / 9_200.0).clamp(0.0, 1.28);
    let (rr, rg, rb) = if x < 0.15 {
        let u = x / 0.15;
        (0.65 * u, 0.08 * u, 0.01 * u)
    } else if x < 0.55 {
        let u = (x - 0.15) / 0.40;
        (0.65 + 0.35 * u, 0.08 + 0.26 * u, 0.01 + 0.03 * u)
    } else if x < 0.95 {
        let u = (x - 0.55) / 0.40;
        (1.00, 0.34 + 0.38 * u, 0.04 + 0.26 * u)
    } else {
        let u = (x - 0.95) / 0.40;
        (1.00, 0.72 + 0.22 * u, 0.30 + 0.52 * u)
    };
    let y_ramp = 0.2126 * rr + 0.7152 * rg + 0.0722 * rb;
    let lum_eff = lum / (1.0 + 0.05 * lum);
    let scale = lum_eff / (y_ramp + 1.0e-12);
    let w_disk = smoothstep_f64(0.002, 0.015, lum);
    let inv_w = 1.0 - w_disk;
    [
        (rr * scale * w_disk + r * inv_w) * exposure,
        (rg * scale * w_disk + g * inv_w) * exposure,
        (rb * scale * w_disk + b * inv_w) * exposure,
    ]
}

/// Applies a linear-HDR pixel regrade across `img` in parallel (`std::thread::scope`).
#[must_use]
fn regrade_hdr_parallel<F>(img: &HdrImage, f: F) -> HdrImage
where
    F: Fn([f64; 3]) -> [f64; 3] + Sync,
{
    let mut rgb_f32 = vec![[0.0_f32; 3]; img.rgb_f32.len()];
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(16);
    if img.rgb_f32.len() >= 16_384 && threads > 1 {
        let chunk = img.rgb_f32.len().div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for (ci, dst_slice) in rgb_f32.chunks_mut(chunk).enumerate() {
                let start = ci * chunk;
                let src_slice = img
                    .rgb_f32
                    .get(start..start + dst_slice.len())
                    .unwrap_or(&[]);
                let f_ref = &f;
                s.spawn(move || {
                    for (dst, &px) in dst_slice.iter_mut().zip(src_slice) {
                        let rg =
                            f_ref([f64::from(px[0]), f64::from(px[1]), f64::from(px[2])]);
                        *dst = [f64_to_f32(rg[0]), f64_to_f32(rg[1]), f64_to_f32(rg[2])];
                    }
                });
            }
        });
    } else {
        for (dst, &px) in rgb_f32.iter_mut().zip(&img.rgb_f32) {
            let rg = f([f64::from(px[0]), f64::from(px[1]), f64::from(px[2])]);
            *dst = [f64_to_f32(rg[0]), f64_to_f32(rg[1]), f64_to_f32(rg[2])];
        }
    }
    HdrImage {
        width: img.width,
        height: img.height,
        rgb_f32,
    }
}

/// Regrades a linear HDR RGB pixel into the JWST `NIRCam` + MIRI false-color
/// infrared palette: fiery copper-amber/crimson-gold dust & H-alpha filaments,
/// piercing ice-cyan OB clusters, champagne core, and deep velvet-black sky.
#[inline]
#[must_use]
pub fn regrade_jwst_infrared_rgb(rgb: [f64; 3]) -> [f64; 3] {
    let r = if rgb[0] > 0.0 && rgb[0].is_finite() {
        rgb[0]
    } else {
        0.0
    };
    let g = if rgb[1] > 0.0 && rgb[1].is_finite() {
        rgb[1]
    } else {
        0.0
    };
    let b = if rgb[2] > 0.0 && rgb[2].is_finite() {
        rgb[2]
    } else {
        0.0
    };
    let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    if lum <= 1.0e-12 {
        return [0.0, 0.0, 0.0];
    }
    let w_sig = smoothstep_f64(0.0018, 0.022, lum);
    let inv_w = 1.0 - w_sig;
    let warmth = ((r - 0.85 * b) / (r + b + 1.0e-9)).clamp(-1.0, 1.0);
    let t_warm = smoothstep_f64(-0.06, 0.42, warmth);
    let t_cool = smoothstep_f64(0.06, -0.38, warmth);
    let t_mid = (1.0 - t_warm - t_cool).max(0.0);
    let h_alpha = smoothstep_f64(1.38, 1.95, r / (g + 1.0e-9));
    let ih = 1.0 - h_alpha;
    let wr = 1.32 * ih + 1.78 * h_alpha;
    let wg = 0.98 * ih + 0.68 * h_alpha;
    let wb = 0.64 * ih + 0.18 * h_alpha;
    let mut pr = t_warm * wr + t_mid * 1.10 + t_cool * 0.42;
    let mut pg = t_warm * wg + t_mid * 1.02 + t_cool * 0.92;
    let mut pb = t_warm * wb + t_mid * 0.94 + t_cool * 1.54;
    let core_w = smoothstep_f64(0.9, 4.5, lum) * 0.52;
    let icw = 1.0 - core_w;
    pr = pr * icw + 1.06 * core_w;
    pg = pg * icw + 1.01 * core_w;
    pb = pb * icw + 0.94 * core_w;
    let y_pal = 0.2126 * pr + 0.7152 * pg + 0.0722 * pb;
    let scale = (lum * (1.18 + 0.24 * t_warm)) / (y_pal + 1.0e-12);
    [
        pr * scale * w_sig + r * 0.38 * inv_w,
        pg * scale * w_sig + g * 0.48 * inv_w,
        pb * scale * w_sig + b * 0.72 * inv_w,
    ]
}

/// Converts a linear HDR RGB pixel into neutral astronomical monochrome
/// luminance with a darkroom shadow toe (pre-bloom pass for `MonochromeBw`).
#[inline]
#[must_use]
pub fn regrade_monochrome_bw_rgb(rgb: [f64; 3]) -> [f64; 3] {
    let r = if rgb[0] > 0.0 && rgb[0].is_finite() {
        rgb[0]
    } else {
        0.0
    };
    let g = if rgb[1] > 0.0 && rgb[1].is_finite() {
        rgb[1]
    } else {
        0.0
    };
    let b = if rgb[2] > 0.0 && rgb[2].is_finite() {
        rgb[2]
    } else {
        0.0
    };
    let y = 0.28 * r + 0.50 * g + 0.22 * b;
    let y_clean = y * (0.20 + 0.80 * smoothstep_f64(0.0012, 0.015, y));
    [y_clean, y_clean, y_clean]
}

/// Tone-maps a linear HDR pixel into high-contrast astronomical silver-gelatin
/// monochrome `[u, u, u]` with an `asinh` + subtle S-curve stretch.
#[inline]
#[must_use]
pub fn tonemap_monochrome_bw_u8(rgb: [f64; 3]) -> [u8; 3] {
    let r = if rgb[0] > 0.0 && rgb[0].is_finite() {
        rgb[0]
    } else {
        0.0
    };
    let g = if rgb[1] > 0.0 && rgb[1].is_finite() {
        rgb[1]
    } else {
        0.0
    };
    let b = if rgb[2] > 0.0 && rgb[2].is_finite() {
        rgb[2]
    } else {
        0.0
    };
    let y = (0.28 * r + 0.50 * g + 0.22 * b).max(0.0);
    if y <= 1.0e-12 {
        return [0, 0, 0];
    }
    let z = 5.4 * y;
    let m = (0.168 * (z + (z * z + 1.0).sqrt()).ln()).clamp(0.0, 1.0);
    let sc = m * m * (3.0 - 2.0 * m);
    let v = (0.72 * m + 0.28 * sc).sqrt();
    let u = unit_f64_to_u8(v);
    [u, u, u]
}

/// Regrades a full [`HdrImage`] into the warm clamped Gargantua orange-gold
/// linear HDR space so downstream pyramid bloom glows molten gold-orange.
#[must_use]
fn regrade_hdr_gargantua_orange(img: &HdrImage) -> HdrImage {
    regrade_hdr_parallel(img, regrade_gargantua_orange_rgb)
}

/// Lupton et al. (2004) astronomical HDR `asinh` stretch preserving true
/// Planckian chromaticity from deep ember-red through electric blue-white.
///
/// Uses only `ln`, `sqrt`, and basic arithmetic (zero `powf`) for exact
/// `0`-ULP CPU <-> CUDA/C++ reproducibility.
#[inline]
#[must_use]
pub fn tonemap_lupton_asinh_u8(rgb: [f64; 3]) -> [u8; 3] {
    let r = if rgb[0] > 0.0 && rgb[0].is_finite() {
        rgb[0]
    } else {
        0.0
    };
    let g = if rgb[1] > 0.0 && rgb[1].is_finite() {
        rgb[1]
    } else {
        0.0
    };
    let b = if rgb[2] > 0.0 && rgb[2].is_finite() {
        rgb[2]
    } else {
        0.0
    };
    let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    if lum <= 1.0e-12 {
        return [0, 0, 0];
    }
    let y = 4.0 * lum;
    let mapped = 0.17 * (y + (y * y + 1.0).sqrt()).ln();
    let s = mapped / lum;
    let mut cr = r * s;
    let mut cg = g * s;
    let mut cb = b * s;
    let m = cr.max(cg).max(cb);
    if m > 1.0 {
        cr /= m;
        cg /= m;
        cb /= m;
        let w = (m - 1.0) / (m + 3.0);
        cr += w * (1.0 - cr);
        cg += w * (1.0 - cg);
        cb += w * (1.0 - cb);
    }
    [
        unit_f64_to_u8(cr.clamp(0.0, 1.0).sqrt()),
        unit_f64_to_u8(cg.clamp(0.0, 1.0).sqrt()),
        unit_f64_to_u8(cb.clamp(0.0, 1.0).sqrt()),
    ]
}

/// Encodes a [`FrameBuffer`] as a binary PPM P6 byte buffer.
///
/// # Examples
///
/// ```
/// use atome_astro_rt::ppm::encode_ppm_p6;
/// use atome_astro_rt::render::FrameBuffer;
///
/// let frame = FrameBuffer {
///     width: 2,
///     height: 1,
///     rgb: vec![[0.0, 0.0, 0.0], [1.0, 0.5, 0.25]],
///     real_collisions: 0,
///     virtual_collisions: 0,
///     boundary_events: 0,
///     horizon_absorptions: 0,
///     red_channel_sum: 1.0,
///     global_red_tally: 1.0,
/// };
/// let ppm = encode_ppm_p6(&frame);
/// assert!(ppm.starts_with(b"P6\n2 1\n255\n"));
/// assert_eq!(ppm.len(), b"P6\n2 1\n255\n".len() + 6);
/// ```
#[must_use]
pub fn encode_ppm_p6(frame: &FrameBuffer) -> Vec<u8> {
    encode_ppm_p6_with_mode(frame, 0.0, ToneMapMode::AcesFilmic)
}

/// Encodes a [`FrameBuffer`] with optional 5-octave pyramid bloom and an
/// explicit [`ToneMapMode`].
#[must_use]
#[allow(
    clippy::too_many_lines,
    reason = "multi-threaded strip tone-mapping across all 5 display modes"
)]
pub fn encode_ppm_p6_with_mode(
    frame: &FrameBuffer,
    bloom_strength: f64,
    mode: ToneMapMode,
) -> Vec<u8> {
    let (hdr_opt, out_mode) = match mode {
        ToneMapMode::GargantuaOrange => {
            let raw = HdrImage::from_frame_buffer(frame);
            (
                Some(regrade_hdr_gargantua_orange(&raw)),
                ToneMapMode::AcesFilmic,
            )
        }
        ToneMapMode::JwstInfrared => {
            let raw = HdrImage::from_frame_buffer(frame);
            (
                Some(regrade_hdr_parallel(&raw, regrade_jwst_infrared_rgb)),
                ToneMapMode::LuptonAsinh,
            )
        }
        ToneMapMode::MonochromeBw => {
            let raw = HdrImage::from_frame_buffer(frame);
            (
                Some(regrade_hdr_parallel(&raw, regrade_monochrome_bw_rgb)),
                ToneMapMode::MonochromeBw,
            )
        }
        ToneMapMode::AcesFilmic | ToneMapMode::LuptonAsinh => (None, mode),
    };
    let use_bloom = bloom_strength.is_finite()
        && bloom_strength > 0.0
        && frame.width > 0
        && frame.height > 0
        && frame.rgb.len() == frame.width.saturating_mul(frame.height);
    let bloom = if use_bloom {
        hdr_opt.as_ref().map_or_else(
            || {
                let img = HdrImage::from_frame_buffer(frame);
                compute_pyramid_bloom(&img, bloom_strength)
            },
            |warm| compute_pyramid_bloom(warm, bloom_strength),
        )
    } else {
        None
    };
    let w = frame.width;
    let h = frame.height;
    let header = format!("P6\n{w} {h}\n255\n");
    let mut out = vec![0_u8; header.len() + w * h * 3];
    if let Some(hdr_dst) = out.get_mut(..header.len()) {
        hdr_dst.copy_from_slice(header.as_bytes());
    }
    let wf = f64::from(u32::try_from(w).unwrap_or(1));
    let hf = f64::from(u32::try_from(h).unwrap_or(1));
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(16);
    let encode_row = |y: usize, dst_row: &mut [u8]| {
        let v = (f64::from(u32::try_from(y).unwrap_or(0)) + 0.5) / hf;
        let row_off = y * w;
        for x in 0..w {
            let base = hdr_opt.as_ref().map_or_else(
                || frame.rgb.get(row_off + x).copied().unwrap_or([0.0; 3]),
                |warm| {
                    let p = warm.rgb_f32.get(row_off + x).copied().unwrap_or([0.0; 3]);
                    [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]
                },
            );
            let combined = if let Some(b) = &bloom {
                let u = (f64::from(u32::try_from(x).unwrap_or(0)) + 0.5) / wf;
                let glow = sample_bilinear(&b.rgb, b.width, b.height, u, v);
                [
                    base[0] + bloom_strength * f64::from(glow[0]),
                    base[1] + bloom_strength * f64::from(glow[1]),
                    base[2] + bloom_strength * f64::from(glow[2]),
                ]
            } else {
                base
            };
            let o = x * 3;
            if let Some(px_dst) = dst_row.get_mut(o..o + 3) {
                px_dst.copy_from_slice(&tonemap_rgb_u8_mode(combined, out_mode));
            }
        }
    };
    let row_bytes = w.saturating_mul(3);
    if let Some(body) = out.get_mut(header.len()..) {
        if h >= 64 && threads > 1 && row_bytes > 0 {
            let rows_per = h.div_ceil(threads).max(1);
            std::thread::scope(|s| {
                for (ci, chunk) in body.chunks_mut(rows_per * row_bytes).enumerate() {
                    let y_start = ci * rows_per;
                    s.spawn(move || {
                        for (ry, dst_row) in chunk.chunks_mut(row_bytes).enumerate() {
                            let y = y_start + ry;
                            if y < h {
                                encode_row(y, dst_row);
                            }
                        }
                    });
                }
            });
        } else if row_bytes > 0 {
            for (y, dst_row) in body.chunks_mut(row_bytes).enumerate() {
                encode_row(y, dst_row);
            }
        }
    }
    out
}

/// Encodes a [`FrameBuffer`] with a deterministic 5-octave pyramid HDR
/// optical bloom before ACES filmic tone mapping (zero `unsafe`).
///
/// When `bloom_strength <= 0.0` or non-finite, falls back identically to
/// [`encode_ppm_p6`].
#[must_use]
pub fn encode_ppm_p6_with_bloom(frame: &FrameBuffer, bloom_strength: f64) -> Vec<u8> {
    encode_ppm_p6_with_mode(frame, bloom_strength, ToneMapMode::AcesFilmic)
}

// - telescope hdr enhancement section                                                - //

/// Parameters for telescope-grade multi-scale HDR local contrast (`HDRMT`),
/// wavelet unsharp sharpening (`MLT`), haze toe cleanup, and midtone vibrance.
///
/// Mirrors standard astronomical press-release post-processing in log-luminance
/// space so bright nuclei reveal coiled inner dust lanes, faint dust veins carve
/// crisply, and pinpoint stars tighten without dark ringing or sky noise.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TelescopeParams {
    /// Master strength (`0.0` disables enhancement identically).
    pub strength: f64,
    /// Log-luminance compression scale `k` in `L = ln(1 + k * Y)`.
    pub log_scale: f64,
    /// Fine micro-detail band weight (`D0 = L - B0`, `sigma ~ 1 px`).
    pub detail_fine: f64,
    /// Fine filament / H-II knot band weight (`D1 = B0 - B1`, `sigma ~ 3 px`).
    pub detail_mid: f64,
    /// Arm / dust-lane `HDRMT` contrast weight (`D2 = B1 - B2`, `sigma ~ 6 px`).
    pub detail_coarse: f64,
    /// Broad disk / core relief weight (`D3 = B2 - B3`, `sigma ~ 13 px`).
    pub detail_broad: f64,
    /// Macro dynamic-range envelope compression on `B4` (`HDRMT` core recovery).
    pub hdr_compress: f64,
    /// Smooth low-luminance haze cut suppressing milky outer veil.
    pub haze_cut: f64,
    /// Subtle midtone chromaticity vibrance (`0.0` = neutral, `0.30` = +30%).
    pub vibrance: f64,
    /// Lower edge of sky-floor noise gate (linear luminance).
    pub sky_lo: f64,
    /// Upper edge of sky-floor noise gate (linear luminance).
    pub sky_hi: f64,
}

impl Default for TelescopeParams {
    fn default() -> Self {
        Self::disabled()
    }
}

impl TelescopeParams {
    /// Disabled identity configuration (`strength = 0.0`).
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            strength: 0.0,
            log_scale: 18.0,
            detail_fine: 0.0,
            detail_mid: 0.0,
            detail_coarse: 0.0,
            detail_broad: 0.0,
            hdr_compress: 0.0,
            haze_cut: 0.0,
            vibrance: 0.0,
            sky_lo: 0.0020,
            sky_hi: 0.0120,
        }
    }

    /// Calibrated Hubble/JWST telescope-grade default scaled by `strength`.
    #[inline]
    #[must_use]
    pub fn telescope(strength: f64) -> Self {
        let s = if strength.is_finite() && strength > 0.0 {
            strength.min(3.0)
        } else {
            0.0
        };
        Self {
            strength: s,
            log_scale: 18.0,
            detail_fine: 0.72 * s,
            detail_mid: 0.92 * s,
            detail_coarse: 0.80 * s,
            detail_broad: 0.34 * s,
            hdr_compress: (0.18 * s).min(0.45),
            haze_cut: (0.48 * s).min(0.88),
            vibrance: (0.40 * s).min(0.85),
            sky_lo: 0.0020,
            sky_hi: 0.0110,
        }
    }
}

/// Rational soft saturation (zero `powf`/`tanh`), bounding extreme edge spikes.
#[inline]
#[must_use]
fn soft_sat_f64(x: f64, cap: f64) -> f64 {
    if cap <= 0.0 {
        return 0.0;
    }
    x / (1.0 + x.abs() / cap)
}

/// Bilinear sample from a scalar `f32` buffer at normalized pixel center `(u, v)`.
#[inline]
#[must_use]
fn sample_bilinear_scalar(buf: &[f32], w: usize, h: usize, u: f64, v: f64) -> f32 {
    if w == 0 || h == 0 || buf.is_empty() {
        return 0.0;
    }
    let wf = f64::from(u32::try_from(w).unwrap_or(1));
    let hf = f64::from(u32::try_from(h).unwrap_or(1));
    let fx = (u * wf - 0.5).clamp(0.0, (wf - 1.0).max(0.0));
    let fy = (v * hf - 0.5).clamp(0.0, (hf - 1.0).max(0.0));
    let x0 = idx_floor_usize(fx, w.saturating_sub(1));
    let y0 = idx_floor_usize(fy, h.saturating_sub(1));
    let x1 = (x0 + 1).min(w.saturating_sub(1));
    let y1 = (y0 + 1).min(h.saturating_sub(1));
    let tx = f64_to_f32(fx - f64::from(u32::try_from(x0).unwrap_or(0)));
    let ty = f64_to_f32(fy - f64::from(u32::try_from(y0).unwrap_or(0)));
    let p00 = buf.get(y0 * w + x0).copied().unwrap_or(0.0);
    let p10 = buf.get(y0 * w + x1).copied().unwrap_or(0.0);
    let p01 = buf.get(y1 * w + x0).copied().unwrap_or(0.0);
    let p11 = buf.get(y1 * w + x1).copied().unwrap_or(0.0);
    let top = p00 + (p10 - p00) * tx;
    let bot = p01 + (p11 - p01) * tx;
    top + (bot - top) * ty
}

/// Separable 5-tap Gaussian blur (`sigma ~ 1.0 px`) on scalar `f32` buffer.
#[allow(
    clippy::too_many_lines,
    reason = "parallel separable horizontal and vertical 5-tap scalar Gaussian passes"
)]
fn blur_scalar_5tap(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    if w == 0 || h == 0 || src.len() != w.saturating_mul(h) {
        return Vec::new();
    }
    let weights = [
        0.061_36_f32,
        0.244_77_f32,
        0.387_74_f32,
        0.244_77_f32,
        0.061_36_f32,
    ];
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(16);
    let mut tmp = vec![0.0_f32; w * h];
    let w_max = w.saturating_sub(1);
    if h >= 64 && threads > 1 {
        let rows_per = h.div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for (ci, chunk) in tmp.chunks_mut(rows_per * w).enumerate() {
                let y_start = ci * rows_per;
                s.spawn(move || {
                    for (ry, dst_row) in chunk.chunks_mut(w).enumerate() {
                        let y = y_start + ry;
                        if y >= h {
                            break;
                        }
                        let row = y * w;
                        for (x, dst) in dst_row.iter_mut().enumerate() {
                            let mut acc = 0.0_f32;
                            for (k, &wt) in weights.iter().enumerate() {
                                let sx = (x + k).saturating_sub(2).min(w_max);
                                acc += src.get(row + sx).copied().unwrap_or(0.0) * wt;
                            }
                            *dst = acc;
                        }
                    }
                });
            }
        });
    } else {
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let mut acc = 0.0_f32;
                for (k, &wt) in weights.iter().enumerate() {
                    let sx = (x + k).saturating_sub(2).min(w_max);
                    acc += src.get(row + sx).copied().unwrap_or(0.0) * wt;
                }
                if let Some(dst) = tmp.get_mut(row + x) {
                    *dst = acc;
                }
            }
        }
    }
    let mut out = vec![0.0_f32; w * h];
    let h_max = h.saturating_sub(1);
    let tmp_ref: &[f32] = &tmp;
    if h >= 64 && threads > 1 {
        let rows_per = h.div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for (ci, chunk) in out.chunks_mut(rows_per * w).enumerate() {
                let y_start = ci * rows_per;
                s.spawn(move || {
                    for (ry, dst_row) in chunk.chunks_mut(w).enumerate() {
                        let y = y_start + ry;
                        if y >= h {
                            break;
                        }
                        for (x, dst) in dst_row.iter_mut().enumerate() {
                            let mut acc = 0.0_f32;
                            for (k, &wt) in weights.iter().enumerate() {
                                let sy = (y + k).saturating_sub(2).min(h_max);
                                acc +=
                                    tmp_ref.get(sy * w + x).copied().unwrap_or(0.0) * wt;
                            }
                            *dst = acc;
                        }
                    }
                });
            }
        });
    } else {
        for y in 0..h {
            for x in 0..w {
                let mut acc = 0.0_f32;
                for (k, &wt) in weights.iter().enumerate() {
                    let sy = (y + k).saturating_sub(2).min(h_max);
                    acc += tmp_ref.get(sy * w + x).copied().unwrap_or(0.0) * wt;
                }
                if let Some(dst) = out.get_mut(y * w + x) {
                    *dst = acc;
                }
            }
        }
    }
    out
}

/// Separable 9-tap Gaussian blur (`sigma = 1.6`, `r = 4`) on scalar `f32` buffer.
#[allow(
    clippy::too_many_lines,
    reason = "parallel separable horizontal and vertical 9-tap scalar Gaussian passes"
)]
fn blur_scalar_9tap(buf: &mut [f32], w: usize, h: usize) {
    if w == 0 || h == 0 || buf.len() != w.saturating_mul(h) {
        return;
    }
    let weights = [
        0.011_66_f32,
        0.043_82_f32,
        0.114_96_f32,
        0.209_91_f32,
        0.239_30_f32,
        0.209_91_f32,
        0.114_96_f32,
        0.043_82_f32,
        0.011_66_f32,
    ];
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(16);
    let mut tmp = vec![0.0_f32; w * h];
    let w_max = w.saturating_sub(1);
    let src_ref: &[f32] = buf;
    if h >= 64 && threads > 1 {
        let rows_per = h.div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for (ci, chunk) in tmp.chunks_mut(rows_per * w).enumerate() {
                let y_start = ci * rows_per;
                s.spawn(move || {
                    for (ry, dst_row) in chunk.chunks_mut(w).enumerate() {
                        let y = y_start + ry;
                        if y >= h {
                            break;
                        }
                        let row = y * w;
                        for (x, dst) in dst_row.iter_mut().enumerate() {
                            let mut acc = 0.0_f32;
                            for (k, &wt) in weights.iter().enumerate() {
                                let sx = (x + k).saturating_sub(4).min(w_max);
                                acc += src_ref.get(row + sx).copied().unwrap_or(0.0) * wt;
                            }
                            *dst = acc;
                        }
                    }
                });
            }
        });
    } else {
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let mut acc = 0.0_f32;
                for (k, &wt) in weights.iter().enumerate() {
                    let sx = (x + k).saturating_sub(4).min(w_max);
                    acc += src_ref.get(row + sx).copied().unwrap_or(0.0) * wt;
                }
                if let Some(dst) = tmp.get_mut(row + x) {
                    *dst = acc;
                }
            }
        }
    }
    let h_max = h.saturating_sub(1);
    let tmp_ref: &[f32] = &tmp;
    if h >= 64 && threads > 1 {
        let rows_per = h.div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for (ci, chunk) in buf.chunks_mut(rows_per * w).enumerate() {
                let y_start = ci * rows_per;
                s.spawn(move || {
                    for (ry, dst_row) in chunk.chunks_mut(w).enumerate() {
                        let y = y_start + ry;
                        if y >= h {
                            break;
                        }
                        for (x, dst) in dst_row.iter_mut().enumerate() {
                            let mut acc = 0.0_f32;
                            for (k, &wt) in weights.iter().enumerate() {
                                let sy = (y + k).saturating_sub(4).min(h_max);
                                acc +=
                                    tmp_ref.get(sy * w + x).copied().unwrap_or(0.0) * wt;
                            }
                            *dst = acc;
                        }
                    }
                });
            }
        });
    } else {
        for y in 0..h {
            for x in 0..w {
                let mut acc = 0.0_f32;
                for (k, &wt) in weights.iter().enumerate() {
                    let sy = (y + k).saturating_sub(4).min(h_max);
                    acc += tmp_ref.get(sy * w + x).copied().unwrap_or(0.0) * wt;
                }
                if let Some(dst) = buf.get_mut(y * w + x) {
                    *dst = acc;
                }
            }
        }
    }
}

/// 2x2 box downsample on a scalar `f32` buffer.
fn downsample_scalar_2x(src: &[f32], sw: usize, sh: usize) -> (usize, usize, Vec<f32>) {
    let dw = sw.div_ceil(2).max(1);
    let dh = sh.div_ceil(2).max(1);
    let mut dst = vec![0.0_f32; dw * dh];
    let sw_max = sw.saturating_sub(1);
    let sh_max = sh.saturating_sub(1);
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(16);
    let fill_row = |y: usize, row_out: &mut [f32]| {
        let sy0 = (y * 2).min(sh_max);
        let sy1 = (sy0 + 1).min(sh_max);
        for (x, out) in row_out.iter_mut().enumerate() {
            let sx0 = (x * 2).min(sw_max);
            let sx1 = (sx0 + 1).min(sw_max);
            let p00 = src.get(sy0 * sw + sx0).copied().unwrap_or(0.0);
            let p10 = src.get(sy0 * sw + sx1).copied().unwrap_or(0.0);
            let p01 = src.get(sy1 * sw + sx0).copied().unwrap_or(0.0);
            let p11 = src.get(sy1 * sw + sx1).copied().unwrap_or(0.0);
            *out = 0.25_f32 * (p00 + p10 + p01 + p11);
        }
    };
    if dh >= 64 && threads > 1 {
        let rows_per = dh.div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for (ci, chunk) in dst.chunks_mut(rows_per * dw).enumerate() {
                let y_start = ci * rows_per;
                s.spawn(move || {
                    for (ry, row_out) in chunk.chunks_mut(dw).enumerate() {
                        let y = y_start + ry;
                        if y < dh {
                            fill_row(y, row_out);
                        }
                    }
                });
            }
        });
    } else {
        for (y, row_out) in dst.chunks_mut(dw).enumerate() {
            fill_row(y, row_out);
        }
    }
    (dw, dh, dst)
}

/// Dynamically dispatches disjoint mutable chunks across up to `threads`
/// scoped worker threads (zero `unsafe`, poisoned-mutex safe).
pub fn parallel_chunks_worksteal<T: Send, F>(
    buf: &mut [T],
    chunk_len: usize,
    threads: usize,
    work: F,
) where
    F: Fn(usize, &mut [T]) + Sync,
{
    let step = chunk_len.max(1);
    if buf.is_empty() {
        return;
    }
    let n_threads = threads.max(1);
    if n_threads == 1 || buf.len() <= step {
        for (ci, slice) in buf.chunks_mut(step).enumerate() {
            work(ci, slice);
        }
        return;
    }
    let queue = std::sync::Mutex::new(buf.chunks_mut(step).enumerate());
    let work_ref = &work;
    std::thread::scope(|scope| {
        for _ in 0..n_threads {
            let queue_ref = &queue;
            scope.spawn(move || {
                loop {
                    let next_item = match queue_ref.lock() {
                        Ok(mut guard) => guard.next(),
                        Err(poisoned) => poisoned.into_inner().next(),
                    };
                    let Some((ci, slice)) = next_item else {
                        break;
                    };
                    work_ref(ci, slice);
                }
            });
        }
    });
}

/// Applies telescope-grade multi-scale HDR local contrast (`HDRMT`), wavelet
/// unsharp sharpening (`MLT`), low-haze clarity toe, and midtone vibrance
/// **in-place** in `img.rgb_f32` (saves one full `width * height * 12 B`
/// buffer — `~2.72 GiB` at 18K IMAX).
#[allow(
    clippy::too_many_lines,
    reason = "scalar log-luminance pyramid build and in-place parallel update"
)]
pub fn apply_telescope_hdr_enhance_in_place(img: &mut HdrImage, params: TelescopeParams) {
    let w = img.width;
    let h = img.height;
    let n = w.saturating_mul(h);
    if !params.strength.is_finite()
        || params.strength <= 0.0
        || w == 0
        || h == 0
        || img.rgb_f32.len() != n
    {
        return;
    }
    let k_log = if params.log_scale.is_finite() && params.log_scale > 0.1 {
        params.log_scale
    } else {
        18.0
    };
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(16);

    // Build scalar log-luminance field L = ln(1 + k * Y).
    let mut l_full = vec![0.0_f32; n];
    if n >= 16_384 && threads > 1 {
        let chunk = n.div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for (ci, dst) in l_full.chunks_mut(chunk).enumerate() {
                let start = ci * chunk;
                let src = img.rgb_f32.get(start..start + dst.len()).unwrap_or(&[]);
                s.spawn(move || {
                    for (out, &px) in dst.iter_mut().zip(src) {
                        let r = if px[0] > 0.0 && px[0].is_finite() {
                            f64::from(px[0])
                        } else {
                            0.0
                        };
                        let g = if px[1] > 0.0 && px[1].is_finite() {
                            f64::from(px[1])
                        } else {
                            0.0
                        };
                        let b = if px[2] > 0.0 && px[2].is_finite() {
                            f64::from(px[2])
                        } else {
                            0.0
                        };
                        let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                        *out = f64_to_f32((k_log * lum).ln_1p());
                    }
                });
            }
        });
    } else {
        for (out, &px) in l_full.iter_mut().zip(&img.rgb_f32) {
            let r = if px[0] > 0.0 && px[0].is_finite() {
                f64::from(px[0])
            } else {
                0.0
            };
            let g = if px[1] > 0.0 && px[1].is_finite() {
                f64::from(px[1])
            } else {
                0.0
            };
            let b = if px[2] > 0.0 && px[2].is_finite() {
                f64::from(px[2])
            } else {
                0.0
            };
            let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            *out = f64_to_f32((k_log * lum).ln_1p());
        }
    }

    // Build 5-scale (or 6-scale at 18K IMAX) Gaussian pyramid on scalar log-lum.
    let b0 = blur_scalar_5tap(&l_full, w, h);
    let (w1, h1, mut b1) = downsample_scalar_2x(&b0, w, h);
    blur_scalar_9tap(&mut b1, w1, h1);
    let (w2, h2, mut b2) = downsample_scalar_2x(&b1, w1, h1);
    blur_scalar_9tap(&mut b2, w2, h2);
    let (w3, h3, mut b3) = downsample_scalar_2x(&b2, w2, h2);
    blur_scalar_9tap(&mut b3, w3, h3);
    let (w4, h4, mut b4) = downsample_scalar_2x(&b3, w3, h3);
    blur_scalar_9tap(&mut b4, w4, h4);
    let (w5, h5, b5) = if w > 6_000 {
        let (ww, hh, mut bb) = downsample_scalar_2x(&b4, w4, h4);
        blur_scalar_9tap(&mut bb, ww, hh);
        (ww, hh, bb)
    } else {
        (w4, h4, b4.clone())
    };

    // Reconstruct enhanced linear HDR RGB in-place in parallel.
    let wf = f64::from(u32::try_from(w).unwrap_or(1));
    let hf = f64::from(u32::try_from(h).unwrap_or(1));
    let l_ref: &[f32] = &l_full;
    let b0_ref: &[f32] = &b0;
    let b1_ref: &[f32] = &b1;
    let b2_ref: &[f32] = &b2;
    let b3_ref: &[f32] = &b3;
    let b4_ref: &[f32] = &b4;
    let b5_ref: &[f32] = &b5;
    let sky_lo = params.sky_lo;
    let sky_hi = params.sky_hi.max(sky_lo + 1.0e-5);
    let env_pivot = (k_log * 0.28).ln_1p();

    let process_row = |y: usize, dst_row: &mut [[f32; 3]]| {
        let v = (f64::from(u32::try_from(y).unwrap_or(0)) + 0.5) / hf;
        let row_off = y * w;
        for (x, dst) in dst_row.iter_mut().enumerate() {
            let idx = row_off + x;
            let px = *dst;
            let r = if px[0] > 0.0 && px[0].is_finite() {
                f64::from(px[0])
            } else {
                0.0
            };
            let g = if px[1] > 0.0 && px[1].is_finite() {
                f64::from(px[1])
            } else {
                0.0
            };
            let b = if px[2] > 0.0 && px[2].is_finite() {
                f64::from(px[2])
            } else {
                0.0
            };
            let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            if lum <= 1.0e-12 {
                *dst = [0.0; 3];
                continue;
            }
            let u = (f64::from(u32::try_from(x).unwrap_or(0)) + 0.5) / wf;
            let l0 = f64::from(l_ref.get(idx).copied().unwrap_or(0.0));
            let v0 = f64::from(b0_ref.get(idx).copied().unwrap_or(0.0));
            let v1 = f64::from(sample_bilinear_scalar(b1_ref, w1, h1, u, v));
            let v2 = f64::from(sample_bilinear_scalar(b2_ref, w2, h2, u, v));
            let v3 = f64::from(sample_bilinear_scalar(b3_ref, w3, h3, u, v));
            let v4 = f64::from(sample_bilinear_scalar(b4_ref, w4, h4, u, v));
            let v5 = f64::from(sample_bilinear_scalar(b5_ref, w5, h5, u, v));

            let d0 = l0 - v0;
            let d1 = v0 - v1;
            let d2 = v1 - v2;
            let d3 = v2 - v3;
            let d4 = v3 - v4;
            let env = v5;

            let g0 = if d0 >= 0.0 {
                params.detail_fine
            } else {
                0.42 * params.detail_fine
            };
            let mut delta = g0 * soft_sat_f64(d0, 0.60)
                + params.detail_mid * soft_sat_f64(d1, 0.72)
                + params.detail_coarse * soft_sat_f64(d2, 0.80)
                + params.detail_broad * soft_sat_f64(d3 + 0.5 * d4, 0.90);

            if env > env_pivot && params.hdr_compress > 0.0 {
                delta -= params.hdr_compress * (env - env_pivot);
            }

            let w_sky = smoothstep_f64(sky_lo, sky_hi, lum);
            let l_new = (l0 + w_sky * delta).max(0.0);
            let mut lum_new = l_new.exp_m1() / k_log;

            if params.haze_cut > 0.0 {
                let star_keep = smoothstep_f64(0.08, 0.30, d0);
                let haze_w =
                    (1.0 - smoothstep_f64(0.0007, 0.055, lum)) * (1.0 - star_keep);
                let cut = 1.0 - params.haze_cut * haze_w;
                lum_new *= cut.clamp(0.08, 1.0);
            }

            let scale = lum_new / lum;
            let sr = r * scale;
            let sg = g * scale;
            let sb = b * scale;

            let sat_w = smoothstep_f64(0.004, 0.035, lum_new)
                * (1.0 - 0.55 * smoothstep_f64(2.0, 10.0, lum_new));
            let sat = 1.0 + params.vibrance * sat_w;
            let fr = (lum_new + sat * (sr - lum_new)).max(0.0);
            let fg = (lum_new + sat * (sg - lum_new)).max(0.0);
            let fb = (lum_new + sat * (sb - lum_new)).max(0.0);
            *dst = [f64_to_f32(fr), f64_to_f32(fg), f64_to_f32(fb)];
        }
    };

    let strip_rows = if h >= 64 { 16_usize } else { h.max(1) };
    parallel_chunks_worksteal(
        &mut img.rgb_f32,
        strip_rows.saturating_mul(w),
        if h >= 64 { threads } else { 1 },
        |ci, chunk| {
            let y_start = ci.saturating_mul(strip_rows);
            for (ry, dst_row) in chunk.chunks_mut(w).enumerate() {
                let y = y_start + ry;
                if y < h {
                    process_row(y, dst_row);
                }
            }
        },
    );
}

/// Applies telescope-grade multi-scale HDR local contrast (`HDRMT`), wavelet
/// unsharp sharpening (`MLT`), low-haze clarity toe, and midtone vibrance in
/// log-luminance space while preserving chromaticity and star pinpoints.
#[must_use]
pub fn apply_telescope_hdr_enhance(img: &HdrImage, params: TelescopeParams) -> HdrImage {
    let mut out = img.clone();
    apply_telescope_hdr_enhance_in_place(&mut out, params);
    out
}

/// Streams a tone-mapped [`HdrImage`] with optional telescope HDR sharpening,
/// explicit [`ToneMapMode`], and optional 5-octave pyramid bloom.
///
/// # Errors
///
/// Returns any filesystem I/O error.
pub fn write_hdr_ppm_p6_streaming_graded(
    path: &Path,
    img: &HdrImage,
    bloom_strength: f64,
    mode: ToneMapMode,
    telescope: Option<TelescopeParams>,
) -> io::Result<String> {
    if let Some(tp) = telescope
        && tp.strength > 0.0
    {
        let sharp = apply_telescope_hdr_enhance(img, tp);
        write_hdr_ppm_p6_streaming_mode(path, &sharp, bloom_strength, mode)
    } else {
        write_hdr_ppm_p6_streaming_mode(path, img, bloom_strength, mode)
    }
}

/// Writes an integer-box-downsampled preview PPM with optional telescope HDR
/// sharpening and returns `(preview_w, preview_h, sha256_hex)`.
///
/// # Errors
///
/// Returns any filesystem I/O error.
pub fn write_hdr_downsampled_preview_ppm_graded(
    path: &Path,
    img: &HdrImage,
    bloom_strength: f64,
    max_width: usize,
    mode: ToneMapMode,
    telescope: Option<TelescopeParams>,
) -> io::Result<(usize, usize, String)> {
    let target = max_width.max(1);
    let factor = img.width.div_ceil(target).max(1);
    if factor <= 1 {
        let sha = write_hdr_ppm_p6_streaming_graded(
            path,
            img,
            bloom_strength,
            mode,
            telescope,
        )?;
        return Ok((img.width, img.height, sha));
    }
    let pw = img.width.div_ceil(factor);
    let ph = img.height.div_ceil(factor);
    let mut small = HdrImage::zeros(pw, ph);
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(16);
    let downsample_row = |py: usize, dst_row: &mut [[f32; 3]]| {
        let y0 = py * factor;
        let y1 = (y0 + factor).min(img.height);
        for (px, dst) in dst_row.iter_mut().enumerate() {
            let x0 = px * factor;
            let x1 = (x0 + factor).min(img.width);
            let mut acc = [0.0_f64; 3];
            let mut cnt = 0_u32;
            for y in y0..y1 {
                let row = y * img.width;
                for x in x0..x1 {
                    let s = img.rgb_f32.get(row + x).copied().unwrap_or([0.0; 3]);
                    acc[0] += f64::from(s[0]);
                    acc[1] += f64::from(s[1]);
                    acc[2] += f64::from(s[2]);
                    cnt = cnt.saturating_add(1);
                }
            }
            let inv = if cnt > 0 { 1.0 / f64::from(cnt) } else { 1.0 };
            *dst = [
                f64_to_f32(acc[0] * inv),
                f64_to_f32(acc[1] * inv),
                f64_to_f32(acc[2] * inv),
            ];
        }
    };
    if ph >= 32 && threads > 1 && pw > 0 {
        let rows_per = ph.div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for (ci, chunk) in small.rgb_f32.chunks_mut(rows_per * pw).enumerate() {
                let py_start = ci * rows_per;
                s.spawn(move || {
                    for (ry, dst_row) in chunk.chunks_mut(pw).enumerate() {
                        let py = py_start + ry;
                        if py < ph {
                            downsample_row(py, dst_row);
                        }
                    }
                });
            }
        });
    } else if pw > 0 {
        for (py, dst_row) in small.rgb_f32.chunks_mut(pw).enumerate() {
            downsample_row(py, dst_row);
        }
    }
    let sha =
        write_hdr_ppm_p6_streaming_graded(path, &small, bloom_strength, mode, telescope)?;
    Ok((pw, ph, sha))
}

/// Streams a tone-mapped (and optionally pyramid-bloomed) [`HdrImage`] to a
/// PPM P6 file via `BufWriter` while incrementally computing SHA-256.
///
/// # Errors
///
/// Returns any filesystem I/O error.
pub fn write_hdr_ppm_p6_streaming(
    path: &Path,
    img: &HdrImage,
    bloom_strength: f64,
) -> io::Result<String> {
    write_hdr_ppm_p6_streaming_mode(path, img, bloom_strength, ToneMapMode::AcesFilmic)
}

/// Streams a tone-mapped [`HdrImage`] using an explicit [`ToneMapMode`] and
/// optional 5-octave pyramid bloom while incrementally computing SHA-256.
///
/// # Errors
///
/// Returns any filesystem I/O error.
pub fn write_hdr_ppm_p6_streaming_mode(
    path: &Path,
    img: &HdrImage,
    bloom_strength: f64,
    mode: ToneMapMode,
) -> io::Result<String> {
    match mode {
        ToneMapMode::GargantuaOrange => {
            let warm = regrade_hdr_gargantua_orange(img);
            write_hdr_ppm_p6_streaming_inner(
                path,
                &warm,
                bloom_strength,
                ToneMapMode::AcesFilmic,
            )
        }
        ToneMapMode::JwstInfrared => {
            let jwst = regrade_hdr_parallel(img, regrade_jwst_infrared_rgb);
            write_hdr_ppm_p6_streaming_inner(
                path,
                &jwst,
                bloom_strength,
                ToneMapMode::LuptonAsinh,
            )
        }
        ToneMapMode::MonochromeBw => {
            let mono = regrade_hdr_parallel(img, regrade_monochrome_bw_rgb);
            write_hdr_ppm_p6_streaming_inner(
                path,
                &mono,
                bloom_strength,
                ToneMapMode::MonochromeBw,
            )
        }
        ToneMapMode::AcesFilmic | ToneMapMode::LuptonAsinh => {
            write_hdr_ppm_p6_streaming_inner(path, img, bloom_strength, mode)
        }
    }
}

/// Non-recursive streaming PPM writer after any pre-bloom linear regrade.
fn write_hdr_ppm_p6_streaming_inner(
    path: &Path,
    img: &HdrImage,
    bloom_strength: f64,
    mode: ToneMapMode,
) -> io::Result<String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let bloom = compute_pyramid_bloom(img, bloom_strength);
    let file = File::create(path)?;
    let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, file);
    let mut hasher = Sha256::new();

    let header = format!("P6\n{} {}\n255\n", img.width, img.height);
    writer.write_all(header.as_bytes())?;
    hasher.update(header.as_bytes());

    let w = img.width;
    let h = img.height;
    let wf = f64::from(u32::try_from(w).unwrap_or(1));
    let hf = f64::from(u32::try_from(h).unwrap_or(1));
    let row_bytes = w.saturating_mul(3);
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(16);
    let strip_rows = 128_usize.min(h.max(1));
    let mut strip_buf = vec![0_u8; strip_rows.saturating_mul(row_bytes)];
    let encode_row = |y: usize, dst_row: &mut [u8]| {
        let v = (f64::from(u32::try_from(y).unwrap_or(0)) + 0.5) / hf;
        let row_off = y * w;
        for x in 0..w {
            let p = img.rgb_f32.get(row_off + x).copied().unwrap_or([0.0; 3]);
            let combined = if let Some(b) = &bloom {
                let u = (f64::from(u32::try_from(x).unwrap_or(0)) + 0.5) / wf;
                let glow = sample_bilinear(&b.rgb, b.width, b.height, u, v);
                [
                    f64::from(p[0]) + bloom_strength * f64::from(glow[0]),
                    f64::from(p[1]) + bloom_strength * f64::from(glow[1]),
                    f64::from(p[2]) + bloom_strength * f64::from(glow[2]),
                ]
            } else {
                [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]
            };
            let rgb = tonemap_rgb_u8_mode(combined, mode);
            let o = x * 3;
            if let Some(dst) = dst_row.get_mut(o..o + 3) {
                dst.copy_from_slice(&rgb);
            }
        }
    };
    let mut y0 = 0_usize;
    while y0 < h && row_bytes > 0 {
        let rows = strip_rows.min(h - y0);
        let used = rows.saturating_mul(row_bytes);
        if let Some(active) = strip_buf.get_mut(..used) {
            if rows >= 16 && threads > 1 {
                let rows_per = rows.div_ceil(threads).max(1);
                std::thread::scope(|s| {
                    for (ci, chunk) in active.chunks_mut(rows_per * row_bytes).enumerate()
                    {
                        let ys = y0 + ci * rows_per;
                        s.spawn(move || {
                            for (ry, dst_row) in chunk.chunks_mut(row_bytes).enumerate() {
                                let y = ys + ry;
                                if y < y0 + rows {
                                    encode_row(y, dst_row);
                                }
                            }
                        });
                    }
                });
            } else {
                for (ry, dst_row) in active.chunks_mut(row_bytes).enumerate() {
                    encode_row(y0 + ry, dst_row);
                }
            }
            writer.write_all(active)?;
            hasher.update(active);
        }
        y0 += rows;
    }
    writer.flush()?;

    let mut hex = String::with_capacity(64);
    for byte in hasher.finalize() {
        let _ = write!(hex, "{byte:02x}");
    }
    Ok(hex)
}

/// Writes an integer-box-downsampled bloomed preview PPM (targeting width
/// `<= max_width`) and returns `(preview_w, preview_h, sha256_hex)`.
///
/// # Errors
///
/// Returns any filesystem I/O error.
pub fn write_hdr_downsampled_preview_ppm(
    path: &Path,
    img: &HdrImage,
    bloom_strength: f64,
    max_width: usize,
) -> io::Result<(usize, usize, String)> {
    write_hdr_downsampled_preview_ppm_mode(
        path,
        img,
        bloom_strength,
        max_width,
        ToneMapMode::AcesFilmic,
    )
}

/// Writes an integer-box-downsampled bloomed preview PPM using an explicit
/// [`ToneMapMode`] and returns `(preview_w, preview_h, sha256_hex)`.
///
/// # Errors
///
/// Returns any filesystem I/O error.
pub fn write_hdr_downsampled_preview_ppm_mode(
    path: &Path,
    img: &HdrImage,
    bloom_strength: f64,
    max_width: usize,
    mode: ToneMapMode,
) -> io::Result<(usize, usize, String)> {
    let target = max_width.max(1);
    let factor = img.width.div_ceil(target).max(1);
    if factor <= 1 {
        let sha = write_hdr_ppm_p6_streaming_mode(path, img, bloom_strength, mode)?;
        return Ok((img.width, img.height, sha));
    }
    let pw = img.width.div_ceil(factor);
    let ph = img.height.div_ceil(factor);
    let mut small = HdrImage::zeros(pw, ph);
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(16);
    let downsample_row = |py: usize, dst_row: &mut [[f32; 3]]| {
        let y0 = py * factor;
        let y1 = (y0 + factor).min(img.height);
        for (px, dst) in dst_row.iter_mut().enumerate() {
            let x0 = px * factor;
            let x1 = (x0 + factor).min(img.width);
            let mut acc = [0.0_f64; 3];
            let mut cnt = 0_u32;
            for y in y0..y1 {
                let row = y * img.width;
                for x in x0..x1 {
                    let s = img.rgb_f32.get(row + x).copied().unwrap_or([0.0; 3]);
                    acc[0] += f64::from(s[0]);
                    acc[1] += f64::from(s[1]);
                    acc[2] += f64::from(s[2]);
                    cnt = cnt.saturating_add(1);
                }
            }
            let inv = if cnt > 0 { 1.0 / f64::from(cnt) } else { 1.0 };
            *dst = [
                f64_to_f32(acc[0] * inv),
                f64_to_f32(acc[1] * inv),
                f64_to_f32(acc[2] * inv),
            ];
        }
    };
    if ph >= 32 && threads > 1 && pw > 0 {
        let rows_per = ph.div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for (ci, chunk) in small.rgb_f32.chunks_mut(rows_per * pw).enumerate() {
                let py_start = ci * rows_per;
                s.spawn(move || {
                    for (ry, dst_row) in chunk.chunks_mut(pw).enumerate() {
                        let py = py_start + ry;
                        if py < ph {
                            downsample_row(py, dst_row);
                        }
                    }
                });
            }
        });
    } else if pw > 0 {
        for (py, dst_row) in small.rgb_f32.chunks_mut(pw).enumerate() {
            downsample_row(py, dst_row);
        }
    }
    let sha = write_hdr_ppm_p6_streaming_mode(path, &small, bloom_strength, mode)?;
    Ok((pw, ph, sha))
}

/// Encodes a 3-panel parity triptych (`CPU | GPU Emulated | 100x Residual`).
///
/// When `cpu` and `gpu` agree to `0` ULP, the right residual panel is pure
/// black (`#000000`) on every pixel.
#[must_use]
pub fn encode_parity_triptych_ppm(cpu: &FrameBuffer, gpu: &FrameBuffer) -> Vec<u8> {
    let w = cpu.width;
    let h = cpu.height;
    let total_w = w.saturating_mul(3);
    let header = format!("P6\n{total_w} {h}\n255\n");
    let mut out = Vec::with_capacity(header.len() + total_w * h * 3);
    out.extend_from_slice(header.as_bytes());

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let rgb = cpu.rgb.get(row + x).copied().unwrap_or([0.0; 3]);
            out.extend_from_slice(&tonemap_rgb_u8(rgb));
        }
        for x in 0..w {
            let rgb = gpu.rgb.get(row + x).copied().unwrap_or([0.0; 3]);
            out.extend_from_slice(&tonemap_rgb_u8(rgb));
        }
        for x in 0..w {
            let a = cpu.rgb.get(row + x).copied().unwrap_or([0.0; 3]);
            let b = gpu.rgb.get(row + x).copied().unwrap_or([0.0; 3]);
            let diff = [
                (a[0] - b[0]).abs() * 100.0,
                (a[1] - b[1]).abs() * 100.0,
                (a[2] - b[2]).abs() * 100.0,
            ];
            let px = [
                unit_f64_to_u8(diff[0]),
                unit_f64_to_u8(diff[1]),
                unit_f64_to_u8(diff[2]),
            ];
            out.extend_from_slice(&px);
        }
    }
    out
}

/// Computes lowercase hexadecimal SHA-256 over `bytes`.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(64);
    for byte in digest {
        let _ = write!(hex, "{byte:02x}");
    }
    hex
}

/// Writes encoded PPM bytes to `path`, creating parent directories as needed.
///
/// # Errors
///
/// Returns any filesystem I/O error encountered while creating directories or
/// writing the file.
pub fn write_ppm_file(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, bytes)
}

/// One reproducible frame entry recorded in an `atome-results` manifest.
#[derive(Debug, Clone)]
pub struct ManifestEntry {
    /// Relative filename inside the export directory.
    pub filename: String,
    /// Render mode label (`orbit`, `convergence`, or `parity`).
    pub mode: String,
    /// Image dimensions `(width, height)`.
    pub dims: (usize, usize),
    /// Samples per pixel.
    pub spp: u32,
    /// Master PRNG seed.
    pub seed: u64,
    /// SHA-256 hex digest of the encoded PPM bytes.
    pub ppm_sha256: String,
    /// Exact IEEE-754 bit pattern of the canonical red-channel sum.
    pub red_bits: u64,
}

/// Writes a deterministic plain-text SHA-256 provenance manifest suitable for
/// archiving directly into `atome-results`.
///
/// # Errors
///
/// Returns any filesystem I/O error.
pub fn write_results_manifest(path: &Path, entries: &[ManifestEntry]) -> io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let mut text = String::from(
        "# atome-astro reproducible frame manifest (atome-results provenance)\n",
    );
    for e in entries {
        let _ = writeln!(
            text,
            "file={} mode={} dims={}x{} spp={} seed=0x{:016x} \
             red_bits=0x{:016x} sha256={}",
            e.filename,
            e.mode,
            e.dims.0,
            e.dims.1,
            e.spp,
            e.seed,
            e.red_bits,
            e.ppm_sha256
        );
    }
    fs::write(path, text)
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_f64_to_u8_matches_exact_endpoints_and_midpoints() {
        assert_eq!(unit_f64_to_u8(-1.0), 0);
        assert_eq!(unit_f64_to_u8(0.0), 0);
        assert_eq!(unit_f64_to_u8(1.0), 255);
        assert_eq!(unit_f64_to_u8(2.0), 255);
        assert_eq!(unit_f64_to_u8(f64::NAN), 0);
        for k in 0_u8..=255 {
            let x = f64::from(k) / 255.0;
            assert_eq!(unit_f64_to_u8(x), k);
        }
    }

    #[test]
    fn bloom_zero_matches_base_and_positive_glows_deterministically() {
        let mut rgb = vec![[0.0; 3]; 16 * 12];
        if let Some(center) = rgb.get_mut(6 * 16 + 8) {
            *center = [4.0, 2.5, 1.2];
        }
        let frame = FrameBuffer {
            width: 16,
            height: 12,
            rgb,
            real_collisions: 0,
            virtual_collisions: 0,
            boundary_events: 0,
            horizon_absorptions: 0,
            red_channel_sum: 4.0,
            global_red_tally: 4.0,
        };
        let base = encode_ppm_p6(&frame);
        assert_eq!(encode_ppm_p6_with_bloom(&frame, 0.0), base);
        let b1 = encode_ppm_p6_with_bloom(&frame, 0.55);
        let b2 = encode_ppm_p6_with_bloom(&frame, 0.55);
        assert_eq!(b1, b2);
        assert_ne!(b1, base);
        let header_len = b"P6\n16 12\n255\n".len();
        let neighbor_r = b1.get(header_len + (6 * 16 + 7) * 3).copied().unwrap_or(0);
        assert!(neighbor_r > 0);
    }

    #[test]
    fn streaming_hdr_matches_in_memory_bloom_sha256() -> io::Result<()> {
        let mut rgb = vec![[0.02, 0.01, 0.03]; 32 * 24];
        if let Some(p) = rgb.get_mut(12 * 32 + 16) {
            *p = [5.0, 3.2, 1.4];
        }
        let frame = FrameBuffer {
            width: 32,
            height: 24,
            rgb,
            real_collisions: 0,
            virtual_collisions: 0,
            boundary_events: 0,
            horizon_absorptions: 0,
            red_channel_sum: 0.0,
            global_red_tally: 0.0,
        };
        let hdr = HdrImage::from_frame_buffer(&frame);
        let path = std::env::temp_dir().join("atome_astro_streaming_bloom_test.ppm");
        let stream_sha = write_hdr_ppm_p6_streaming(&path, &hdr, 0.55)?;
        let streamed_bytes = fs::read(&path)?;
        let _ = fs::remove_file(&path);
        assert_eq!(stream_sha, sha256_hex(&streamed_bytes));
        assert_eq!(
            streamed_bytes.len(),
            b"P6\n32 24\n255\n".len() + 32 * 24 * 3
        );
        let base_bytes = encode_ppm_p6(&frame);
        assert_ne!(streamed_bytes, base_bytes);
        Ok(())
    }

    #[test]
    fn parity_triptych_residual_is_pure_black_for_identical_frames() {
        let frame = FrameBuffer {
            width: 2,
            height: 2,
            rgb: vec![[0.1, 0.2, 0.3], [0.8, 0.4, 0.1], [0.0; 3], [1.2, 0.9, 0.7]],
            real_collisions: 0,
            virtual_collisions: 0,
            boundary_events: 0,
            horizon_absorptions: 0,
            red_channel_sum: 2.1,
            global_red_tally: 2.1,
        };
        let bytes = encode_parity_triptych_ppm(&frame, &frame);
        let header = b"P6\n6 2\n255\n";
        let pixels = bytes.strip_prefix(header).unwrap_or(&[]);
        assert_eq!(pixels.len(), 6 * 2 * 3);
        for row in 0..2_usize {
            let resid_start = (row * 6 + 4) * 3;
            let resid_end = resid_start + 6;
            assert_eq!(pixels.get(resid_start..resid_end), Some(&[0_u8; 6][..]));
        }
    }

    #[test]
    fn lupton_asinh_preserves_planck_chromaticity_and_dark_sky() {
        let hot = crate::medium::planck_blackbody_rgb(18_000.0);
        let hot_u8 = tonemap_lupton_asinh_u8(hot);
        assert!(
            hot_u8[2] > hot_u8[1] && hot_u8[1] > hot_u8[0],
            "expected blue-dominant 18000K, got {hot_u8:?}"
        );
        let cool = crate::medium::planck_blackbody_rgb(2_500.0);
        let cool_u8 = tonemap_lupton_asinh_u8(cool);
        assert!(
            cool_u8[0] > cool_u8[1] && cool_u8[1] > cool_u8[2] && cool_u8[0] > 0,
            "expected ember-red 2500K, got {cool_u8:?}"
        );
        let sky_u8 = tonemap_lupton_asinh_u8([0.00018, 0.00024, 0.00055]);
        assert!(
            sky_u8[0] < 8 && sky_u8[1] < 8 && sky_u8[2] < 8,
            "expected dark deep sky, got {sky_u8:?}"
        );
    }

    #[test]
    fn gargantua_orange_clamps_hot_blue_to_warm_ivory() {
        let hot = crate::medium::planck_blackbody_rgb(18_000.0);
        let warm = regrade_gargantua_orange_rgb(hot);
        let warm_u8 = tonemap_rgb_u8(warm);
        assert!(
            warm_u8[0] >= warm_u8[1] && warm_u8[1] >= warm_u8[2],
            "expected warm ivory for 18000K, got {warm_u8:?}"
        );
        let sky = tonemap_rgb_u8_mode(
            [0.00018, 0.00024, 0.00055],
            ToneMapMode::GargantuaOrange,
        );
        assert!(
            sky[0] < 16 && sky[1] < 16 && sky[2] < 16,
            "expected dark deep sky under orange grade, got {sky:?}"
        );
    }

    #[test]
    fn invert_planck_lut_matches_bisection_tightly() {
        let lo = 400.0_f64.ln();
        let hi = 120_000.0_f64.ln();
        let mut max_err_k = 0.0_f64;
        for i in 0..1000_u32 {
            let t = (lo + (hi - lo) * (f64::from(i) / 999.0)).exp();
            let lbr = planck_log_br(t);
            let fast = invert_planck_temp_k(lbr);
            let ref_t = invert_planck_temp_k_bisect(lbr);
            // Relative tolerance well within 1e-4 K at 1000K, scaled cleanly at 120kK.
            let rel = (fast - ref_t).abs() / ref_t.max(1.0);
            assert!(rel < 1.0e-5, "LUT drift at T={t}: fast={fast} ref={ref_t}");
            max_err_k = max_err_k.max((fast - ref_t).abs());
        }
        assert!(max_err_k < 2.0, "max_err_k={max_err_k}");
    }

    #[test]
    fn jwst_infrared_separates_warm_copper_and_cool_ice_cyan() {
        let warm = regrade_jwst_infrared_rgb([1.4, 0.35, 0.20]);
        assert!(
            warm[0] > warm[1] && warm[1] > warm[2],
            "expected fiery copper-amber for warm/H-alpha input, got {warm:?}"
        );
        let cool = regrade_jwst_infrared_rgb([0.22, 0.45, 1.35]);
        assert!(
            cool[2] > cool[1] && cool[1] > cool[0],
            "expected ice-cyan for OB-blue input, got {cool:?}"
        );
        let bad = regrade_jwst_infrared_rgb([f64::NAN, -1.0, 0.0]);
        assert!(bad.iter().all(|v| v.is_finite() && *v >= 0.0));
    }

    #[test]
    fn monochrome_bw_is_strictly_neutral_and_monotonic() {
        let mut prev = 0_u8;
        for &l in &[0.0_f64, 0.01, 0.1, 0.5, 2.0, 10.0] {
            let px =
                tonemap_rgb_u8_mode([l * 1.2, l, l * 0.7], ToneMapMode::MonochromeBw);
            assert_eq!(px[0], px[1]);
            assert_eq!(px[1], px[2]);
            assert!(
                px[0] >= prev,
                "non-monotonic B&W at l={l}: {prev} -> {}",
                px[0]
            );
            prev = px[0];
        }
        let bad = tonemap_monochrome_bw_u8([f64::NAN, f64::INFINITY, -0.5]);
        assert_eq!(bad, [0, 0, 0]);
    }

    #[test]
    fn telescope_enhance_zero_is_identity() {
        let img = HdrImage {
            width: 8,
            height: 6,
            rgb_f32: vec![[0.25, 0.18, 0.31]; 48],
        };
        let out = apply_telescope_hdr_enhance(&img, TelescopeParams::disabled());
        assert_eq!(out.width, img.width);
        assert_eq!(out.height, img.height);
        assert_eq!(out.rgb_f32, img.rgb_f32);
    }

    #[test]
    fn telescope_enhance_deterministic_and_finite() {
        let mut rgb = vec![[0.001_f32, 0.0012, 0.0018]; 32 * 24];
        for y in 4..20_usize {
            for x in 6..26_usize {
                if let Some(p) = rgb.get_mut(y * 32 + x) {
                    *p = if x == 16 {
                        [0.04, 0.03, 0.025]
                    } else {
                        [0.45, 0.38, 0.30]
                    };
                }
            }
        }
        if let Some(p) = rgb.get_mut(2 * 32 + 3) {
            *p = [f32::NAN, -1.0, f32::INFINITY];
        }
        let img = HdrImage {
            width: 32,
            height: 24,
            rgb_f32: rgb,
        };
        let tp = TelescopeParams::telescope(1.0);
        let a = apply_telescope_hdr_enhance(&img, tp);
        let b = apply_telescope_hdr_enhance(&img, tp);
        assert_eq!(a.rgb_f32, b.rgb_f32);
        for px in &a.rgb_f32 {
            assert!(px.iter().all(|v| v.is_finite() && *v >= 0.0));
        }
    }

    #[test]
    fn telescope_enhance_sharpens_dust_lane_without_star_ringing_or_sky_noise() {
        let w = 48_usize;
        let h = 48_usize;
        let mut rgb = vec![[0.0005_f32, 0.0006, 0.0009]; w * h];
        // Bright disk with a narrow dark dust lane down the center (x = 24).
        for y in 12..36_usize {
            for x in 12..36_usize {
                if let Some(p) = rgb.get_mut(y * w + x) {
                    *p = if x == 24 {
                        [0.08, 0.06, 0.05]
                    } else {
                        [0.55, 0.48, 0.42]
                    };
                }
            }
        }
        // Isolated bright star on dark sky at (6, 6).
        if let Some(star) = rgb.get_mut(6 * w + 6) {
            *star = [12.0, 12.0, 12.0];
        }
        let img = HdrImage {
            width: w,
            height: h,
            rgb_f32: rgb,
        };
        let out = apply_telescope_hdr_enhance(&img, TelescopeParams::telescope(1.0));
        let lum = |buf: &[[f32; 3]], x: usize, y: usize| -> f32 {
            let p = buf.get(y * w + x).copied().unwrap_or([0.0; 3]);
            0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
        };
        // Dust lane contrast (shoulder / lane) increases after enhancement.
        let ratio_in = lum(&img.rgb_f32, 23, 24) / lum(&img.rgb_f32, 24, 24);
        let ratio_out = lum(&out.rgb_f32, 23, 24) / lum(&out.rgb_f32, 24, 24);
        assert!(
            ratio_out > ratio_in,
            "expected deeper dust-lane contrast: {ratio_in} -> {ratio_out}"
        );
        // Deep sky away from disk stays dark (haze cut never boosts sky floor).
        assert!(lum(&out.rgb_f32, 42, 42) <= lum(&img.rgb_f32, 42, 42) + 1.0e-6);
        // Neighbor of isolated star has no negative/NaN ringing artifact.
        assert!(lum(&out.rgb_f32, 5, 6) >= 0.0);
        assert!(lum(&out.rgb_f32, 6, 6) >= lum(&img.rgb_f32, 6, 6));
    }

    #[test]
    fn parallel_chunks_worksteal_matches_serial() {
        let mut a: Vec<u64> = (0..1_000_u64).collect();
        let mut b = a.clone();
        parallel_chunks_worksteal(&mut a, 17, 1, |ci, sl| {
            for (j, x) in sl.iter_mut().enumerate() {
                *x = (*x).wrapping_add(u64::try_from(ci * 31 + j).unwrap_or(0));
            }
        });
        parallel_chunks_worksteal(&mut b, 17, 6, |ci, sl| {
            for (j, x) in sl.iter_mut().enumerate() {
                *x = (*x).wrapping_add(u64::try_from(ci * 31 + j).unwrap_or(0));
            }
        });
        assert_eq!(a, b);
    }

    #[test]
    fn telescope_in_place_matches_allocating_bit_exact() {
        let w = 72_usize;
        let h = 72_usize;
        let mut rgb = vec![[0.001_f32, 0.0015, 0.002]; w * h];
        for y in 20..52_usize {
            for x in 20..52_usize {
                if let Some(p) = rgb.get_mut(y * w + x) {
                    *p = if x == 36 {
                        [0.05, 0.04, 0.03]
                    } else {
                        [0.65, 0.52, 0.39]
                    };
                }
            }
        }
        let img = HdrImage {
            width: w,
            height: h,
            rgb_f32: rgb,
        };
        let params = TelescopeParams::telescope(1.25);
        let a = apply_telescope_hdr_enhance(&img, params);
        let mut b = img;
        apply_telescope_hdr_enhance_in_place(&mut b, params);
        for (pa, pb) in a.rgb_f32.iter().zip(b.rgb_f32.iter()) {
            assert_eq!(pa[0].to_bits(), pb[0].to_bits());
            assert_eq!(pa[1].to_bits(), pb[1].to_bits());
            assert_eq!(pa[2].to_bits(), pb[2].to_bits());
        }
    }
}
