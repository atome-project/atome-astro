// SPDX-License-Identifier: MIT

//! # 63-bit Morton code expansion and 3D interleaving
//!
//! Pure bit-manipulation kernels (`21` bits per axis, output strictly `< 2^63`)
//! shared by `atome-astro-galaxy`'s stackless LBVH and verified with Creusot
//! and Kani.

use creusot_std::prelude::*;

// - morton constants section                                                         - //

/// Number of quantized bits per spatial axis.
pub const MORTON_BITS_PER_AXIS: u32 = 21;

/// Maximum valid quantized integer coordinate (`2^21 - 1 = 2_097_151`).
pub const MORTON_MAX_COORD: u32 = 0x1F_FFFF;

// - morton interleave section                                                        - //

/// Expands a 21-bit integer into a 63-bit Morton axis code by inserting two
/// zero bits between adjacent value bits.
///
/// # Examples
///
/// ```
/// use atome_astro_kernel::morton::{MORTON_MAX_COORD, morton_expand21};
///
/// assert_eq!(morton_expand21(0b101), 0b1_000_001);
/// assert_eq!(morton_expand21(MORTON_MAX_COORD), 0x1249_2492_4924_9249);
/// ```
#[must_use]
#[bitwise_proof]
#[requires(v@ <= 0x1F_FFFF)]
#[ensures(result <= 0x1249_2492_4924_9249u64)]
pub fn morton_expand21(v: u32) -> u64 {
    let mut r = u64::from(v) & 0x1F_FFFF_u64;
    r = (r | (r << 32)) & 0x001F_0000_0000_FFFF_u64;
    r = (r | (r << 16)) & 0x001F_0000_FF00_00FF_u64;
    r = (r | (r << 8)) & 0x100F_00F0_0F00_F00F_u64;
    r = (r | (r << 4)) & 0x10C3_0C30_C30C_30C3_u64;
    r = (r | (r << 2)) & 0x1249_2492_4924_9249_u64;
    r
}

/// Computes the 63-bit Z-order Morton code `(ex << 2) | (ey << 1) | ez` for
/// three 21-bit coordinates `(ix, iy, iz)`.
///
/// # Examples
///
/// ```
/// use atome_astro_kernel::morton::morton_code_3d;
///
/// assert_eq!(morton_code_3d(1, 0, 0), 0b100);
/// assert_eq!(morton_code_3d(0, 1, 0), 0b010);
/// assert_eq!(morton_code_3d(0, 0, 1), 0b001);
/// ```
#[must_use]
#[bitwise_proof]
#[requires(ix@ <= 0x1F_FFFF && iy@ <= 0x1F_FFFF && iz@ <= 0x1F_FFFF)]
#[ensures(result < 0x8000_0000_0000_0000u64)]
pub fn morton_code_3d(ix: u32, iy: u32, iz: u32) -> u64 {
    let ex = morton_expand21(ix);
    let ey = morton_expand21(iy);
    let ez = morton_expand21(iz);
    (ex << 2) | (ey << 1) | ez
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn morton_expand21_and_code_3d_exact_bits() {
        assert_eq!(morton_expand21(0), 0);
        assert_eq!(morton_expand21(1), 1);
        assert_eq!(morton_expand21(2), 0b1000);
        assert_eq!(morton_expand21(MORTON_MAX_COORD), 0x1249_2492_4924_9249);
        assert_eq!(morton_code_3d(1, 0, 0), 0b100);
        assert_eq!(morton_code_3d(0, 1, 0), 0b010);
        assert_eq!(morton_code_3d(0, 0, 1), 0b001);
        assert_eq!(
            morton_code_3d(MORTON_MAX_COORD, MORTON_MAX_COORD, MORTON_MAX_COORD),
            0x7FFF_FFFF_FFFF_FFFF
        );
    }
}
