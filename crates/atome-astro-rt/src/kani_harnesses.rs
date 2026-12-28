// SPDX-License-Identifier: MIT

//! # Kani 0.68 bounded model checking harnesses for `atome-astro-rt`

use crate::gpu::auto_chunk_spp;
use crate::ppm::{aces_filmic, unit_f64_to_u8};

// - tone mapping harnesses section                                                   - //

#[kani::proof]
#[kani::unwind(10)]
fn kani_unit_f64_to_u8_panic_free() {
    let bits: u64 = kani::any();
    let x = f64::from_bits(bits);
    let out = unit_f64_to_u8(x);
    let _ = out;
}

#[kani::proof]
fn kani_aces_filmic_unit_bounded() {
    let bits: u64 = kani::any();
    let x = f64::from_bits(bits);
    let y = aces_filmic(x);
    assert!(y.is_finite() && (0.0..=1.0).contains(&y));
}

// - grmhd and gpu chunk harnesses section                                            - //

#[kani::proof]
fn kani_grmhd_header_parse_panic_free() {
    let buf: [u8; 56] = kani::any();
    // A 56-byte buffer has 0 payload bytes, so valid non-zero dimensions
    // must always fail payload-length validation without panicking.
    assert!(crate::grmhd::parse_grmhd_header(&buf).is_none());

    let short: [u8; 24] = kani::any();
    assert!(crate::grmhd::parse_grmhd_header(&short).is_none());
}

#[kani::proof]
fn kani_auto_chunk_spp_nonzero() {
    let n_px: usize = kani::any();
    let total_spp: u32 = kani::any();
    let vram: usize = kani::any();
    let chunk = auto_chunk_spp(n_px, total_spp, vram);
    assert!(chunk >= 1);
    if total_spp >= 1 {
        assert!(chunk <= total_spp);
    }
}
