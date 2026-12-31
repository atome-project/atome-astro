// SPDX-License-Identifier: MIT

//! # Shared Resumable `.hdrf32` Tile Checkpoints
//!
//! Common binary header encoding, atomic checkpoint save/load, and tone-map
//! filename tags reused by `atome-astro`, `atome-galaxy`, and `atome-stars`.

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::cli::AstroCliError;
use crate::ppm::ToneMapMode;

// - constants section                                                                - //

/// Header byte size: `magic(8) + w,h,y0,th,param(5*4) + seed(8) = 36` bytes.
pub const TILE_HEADER_BYTES: usize = 36;

// - functions section                                                                - //

/// Returns the short canonical filename tag for a [`ToneMapMode`].
///
/// # Examples
///
/// ```
/// use atome_astro_rt::ppm::ToneMapMode;
/// use atome_astro_rt::tile_io::tonemap_tag;
///
/// assert_eq!(tonemap_tag(ToneMapMode::LuptonAsinh), "asinh");
/// assert_eq!(tonemap_tag(ToneMapMode::AcesFilmic), "aces");
/// assert_eq!(tonemap_tag(ToneMapMode::JwstInfrared), "jwst");
/// ```
#[inline]
#[must_use]
pub const fn tonemap_tag(mode: ToneMapMode) -> &'static str {
    match mode {
        ToneMapMode::LuptonAsinh => "asinh",
        ToneMapMode::AcesFilmic => "aces",
        ToneMapMode::GargantuaOrange => "orange",
        ToneMapMode::JwstInfrared => "jwst",
        ToneMapMode::MonochromeBw => "bw",
    }
}

/// Encodes a 36-byte little-endian checkpoint header for a horizontal RGB tile.
///
/// # Examples
///
/// ```
/// use atome_astro_rt::tile_io::{TILE_HEADER_BYTES, encode_tile_header};
///
/// let hdr = encode_tile_header(b"ATOMEF32", 64, 32, 0, 16, 4, 42);
/// assert_eq!(hdr.len(), TILE_HEADER_BYTES);
/// assert_eq!(&hdr[0..8], b"ATOMEF32");
/// ```
#[must_use]
pub fn encode_tile_header(
    magic: &[u8; 8],
    width: usize,
    height: usize,
    row_start: usize,
    tile_h: usize,
    param: u32,
    seed: u64,
) -> [u8; TILE_HEADER_BYTES] {
    let mut hdr = [0_u8; TILE_HEADER_BYTES];
    if let Some(dst) = hdr.get_mut(0..8) {
        dst.copy_from_slice(magic);
    }
    let fields = [
        u32::try_from(width).unwrap_or(0).to_le_bytes(),
        u32::try_from(height).unwrap_or(0).to_le_bytes(),
        u32::try_from(row_start).unwrap_or(0).to_le_bytes(),
        u32::try_from(tile_h).unwrap_or(0).to_le_bytes(),
        param.to_le_bytes(),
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

/// Loads a tile checkpoint into `dst_slice` when its size and header match.
///
/// Returns `false` if the file is missing, truncated, or has a mismatched header.
#[must_use]
pub fn load_tile_checkpoint(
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

/// Atomically writes a tile checkpoint (`tmp` write + flush + rename).
///
/// # Errors
///
/// Returns [`AstroCliError::Io`] if directory creation, writing, flushing, or
/// renaming fails.
pub fn save_tile_checkpoint(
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
