// SPDX-License-Identifier: MIT

//! # Overflow-free VRAM chunking and binary header integer validation
//!
//! Pure integer sizing helpers shared by `atome-astro-rt`'s GPU chunk planner
//! and `.atgrmhd` binary snapshot loader.

use creusot_std::prelude::*;

use crate::grid_index::checked_grmhd_payload_bytes;

// - chunk and header bounds section                                                  - //

/// Pure Creusot-friendly `u32 -> usize` conversion on 32/64-bit targets.
#[inline]
#[must_use]
#[allow(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Creusot-native exact widening/checked cast with zero extern specs"
)]
fn u32_to_usize(v: u32) -> usize {
    v as usize
}

/// Pure Creusot-friendly checked `usize -> u32` conversion.
#[inline]
#[must_use]
#[ensures(match result {
    Some(u) => u@ == v@ && v@ <= u32::MAX@,
    None => v@ > u32::MAX@,
})]
#[allow(
    clippy::as_conversions,
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::checked_conversions,
    reason = "guarded against u32::MAX before narrowing cast; Creusot-native"
)]
fn usize_to_u32_checked(v: usize) -> Option<u32> {
    if v <= u32::MAX as usize {
        Some(v as u32)
    } else {
        None
    }
}

/// Computes a safe `chunk_spp` in `[1, spp]` so that
/// `pixels * chunk_spp * bytes_per_ray` fits within `vram_budget_bytes`
/// without integer overflow. Returns `1` when even a single spp exceeds the
/// budget (caller handles tiling).
///
/// # Examples
///
/// ```
/// use atome_astro_kernel::bounds::auto_chunk_spp_checked;
///
/// assert_eq!(auto_chunk_spp_checked(100, 16, 1024, 1), 10);
/// assert_eq!(auto_chunk_spp_checked(10_000, 16, 1024, 1), 1);
/// ```
#[must_use]
#[requires(spp@ >= 1)]
#[ensures(result@ >= 1 && result@ <= spp@)]
pub fn auto_chunk_spp_checked(
    pixels: usize,
    spp: u32,
    vram_budget_bytes: usize,
    bytes_per_ray: usize,
) -> u32 {
    if pixels == 0 || bytes_per_ray == 0 {
        return spp;
    }
    let Some(bytes_per_spp) = pixels.checked_mul(bytes_per_ray) else {
        return 1;
    };
    if bytes_per_spp == 0 {
        return spp;
    }
    let fit = vram_budget_bytes / bytes_per_spp;
    if fit == 0 {
        return 1;
    }
    let Some(fit_u32) = usize_to_u32_checked(fit) else {
        return spp;
    };
    if fit_u32 < spp { fit_u32 } else { spp }
}

/// Validates `.atgrmhd` integer header dimensions `(nr, ntheta, nphi)` and
/// returns the exact expected payload byte count (10 `f64` fields per cell)
/// when `payload_bytes` matches exactly.
///
/// # Examples
///
/// ```
/// use atome_astro_kernel::bounds::validate_grmhd_header_ints;
///
/// assert_eq!(validate_grmhd_header_ints(2, 3, 4, 1920), Some(1920));
/// assert_eq!(validate_grmhd_header_ints(2, 3, 4, 1919), None);
/// ```
#[must_use]
pub fn validate_grmhd_header_ints(
    nr: u32,
    ntheta: u32,
    nphi: u32,
    payload_bytes: usize,
) -> Option<usize> {
    let nr_us = u32_to_usize(nr);
    let nt_us = u32_to_usize(ntheta);
    let np_us = u32_to_usize(nphi);
    let expected = checked_grmhd_payload_bytes(nr_us, nt_us, np_us, 10)?;
    if payload_bytes == expected {
        Some(expected)
    } else {
        None
    }
}

/// Pure Creusot-friendly `u32 -> u64` widening conversion.
#[inline]
#[must_use]
#[ensures(result@ == v@)]
#[allow(
    clippy::as_conversions,
    clippy::cast_lossless,
    reason = "exact widening u32 -> u64 cast for Creusot without extern spec"
)]
fn u32_to_u64(v: u32) -> u64 {
    v as u64
}

/// Pure Creusot-friendly checked `u64 -> u32` narrowing conversion.
#[inline]
#[must_use]
#[ensures(match result {
    Some(u) => u@ == v@ && v@ <= u32::MAX@,
    None => v@ > u32::MAX@,
})]
#[allow(
    clippy::as_conversions,
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::checked_conversions,
    reason = "guarded against u32::MAX before narrowing cast; Creusot-native"
)]
fn u64_to_u32_checked(v: u64) -> Option<u32> {
    if v <= u32::MAX as u64 {
        Some(v as u32)
    } else {
        None
    }
}

/// Maps a pulsar phase step in `[0, n_steps)` into a phase bin in `[0, n_bins)`
/// without intermediate overflow.
///
/// # Examples
///
/// ```
/// use atome_astro_kernel::bounds::stars_phase_bin_index;
///
/// assert_eq!(stars_phase_bin_index(0, 64, 16), 0);
/// assert_eq!(stars_phase_bin_index(32, 64, 16), 8);
/// assert_eq!(stars_phase_bin_index(63, 64, 16), 15);
/// ```
#[must_use]
#[requires(n_steps@ >= 1 && n_bins@ >= 1 && phase_step@ < n_steps@)]
#[ensures(result@ < n_bins@)]
pub fn stars_phase_bin_index(phase_step: u32, n_steps: u32, n_bins: u32) -> u32 {
    let prod = u32_to_u64(phase_step) * u32_to_u64(n_bins);
    let idx = prod / u32_to_u64(n_steps);
    match u64_to_u32_checked(idx) {
        Some(v) => {
            if v < n_bins {
                v
            } else {
                n_bins - 1
            }
        }
        None => n_bins - 1,
    }
}

/// Checked spherical-shell table index lookup.
///
/// # Examples
///
/// ```
/// use atome_astro_kernel::bounds::checked_shell_index;
///
/// assert_eq!(checked_shell_index(5, 32), Some(5));
/// assert_eq!(checked_shell_index(32, 32), None);
/// ```
#[inline]
#[must_use]
#[ensures(match result {
    Some(i) => i@ == idx@ && idx@ < n_shells@,
    None => idx@ >= n_shells@,
})]
pub fn checked_shell_index(idx: usize, n_shells: usize) -> Option<usize> {
    if idx < n_shells { Some(idx) } else { None }
}

/// Maps any raw cube-map face selector to a valid face index in `0..6`.
///
/// # Examples
///
/// ```
/// use atome_astro_kernel::bounds::cubemap_face_index_checked;
///
/// assert_eq!(cubemap_face_index_checked(2), 2);
/// assert_eq!(cubemap_face_index_checked(99), 5);
/// ```
#[inline]
#[must_use]
#[ensures(result@ < 6)]
pub fn cubemap_face_index_checked(face: u64) -> usize {
    if face == 0 {
        0
    } else if face == 1 {
        1
    } else if face == 2 {
        2
    } else if face == 3 {
        3
    } else if face == 4 {
        4
    } else {
        5
    }
}

/// Computes the exact number of disjoint work-stealing chunks of length
/// `chunk_len` covering `len` elements without overflow.
///
/// # Examples
///
/// ```
/// use atome_astro_kernel::bounds::worksteal_chunk_count;
///
/// assert_eq!(worksteal_chunk_count(0, 64), 0);
/// assert_eq!(worksteal_chunk_count(65, 64), 2);
/// ```
#[inline]
#[must_use]
#[requires(chunk_len@ >= 1)]
#[ensures(len@ == 0 ==> result@ == 0)]
#[ensures(len@ > 0 ==> result@ >= 1)]
pub fn worksteal_chunk_count(len: usize, chunk_len: usize) -> usize {
    if len == 0 {
        0
    } else {
        let q = len / chunk_len;
        let r = len % chunk_len;
        if r == 0 { q } else { q + 1 }
    }
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_chunk_spp_and_header_validation() {
        assert_eq!(auto_chunk_spp_checked(100, 16, 1024, 1), 10);
        assert_eq!(auto_chunk_spp_checked(100, 4, 1024, 1), 4);
        assert_eq!(auto_chunk_spp_checked(10_000, 16, 1024, 1), 1);
        assert_eq!(auto_chunk_spp_checked(0, 16, 1024, 1), 16);
        assert_eq!(validate_grmhd_header_ints(2, 3, 4, 1920), Some(1920));
        assert_eq!(validate_grmhd_header_ints(2, 3, 4, 1919), None);
        assert_eq!(validate_grmhd_header_ints(0, 3, 4, 0), None);
        assert_eq!(stars_phase_bin_index(0, 64, 16), 0);
        assert_eq!(stars_phase_bin_index(32, 64, 16), 8);
        assert_eq!(stars_phase_bin_index(63, 64, 16), 15);
        assert_eq!(stars_phase_bin_index(u32::MAX - 1, u32::MAX, 64), 63);
        assert_eq!(checked_shell_index(0, 32), Some(0));
        assert_eq!(checked_shell_index(31, 32), Some(31));
        assert_eq!(checked_shell_index(32, 32), None);
        for f in 0..8_u64 {
            assert!(cubemap_face_index_checked(f) < 6);
        }
        assert_eq!(cubemap_face_index_checked(0), 0);
        assert_eq!(cubemap_face_index_checked(5), 5);
        assert_eq!(cubemap_face_index_checked(99), 5);
        assert_eq!(worksteal_chunk_count(0, 64), 0);
        assert_eq!(worksteal_chunk_count(1, 64), 1);
        assert_eq!(worksteal_chunk_count(64, 64), 1);
        assert_eq!(worksteal_chunk_count(65, 64), 2);
        assert_eq!(
            worksteal_chunk_count(usize::MAX, 64),
            usize::MAX.div_ceil(64)
        );
    }
}
