// SPDX-License-Identifier: MIT

//! # Small Cast-Free Math & Vector Helpers
//!
//! Pure, `unsafe`-free helpers shared across `atome-astro-rt`,
//! `atome-astro-galaxy`, and `atome-astro-stars` without altering verified
//! `atome-astro-kernel` proof artifacts.

// - functions section                                                                - //

/// Converts `usize` to `f64` without `as` casts.
///
/// # Examples
///
/// ```
/// use atome_astro_rt::math_util::usize_to_f64;
///
/// assert_eq!(usize_to_f64(0), 0.0);
/// assert_eq!(usize_to_f64(42), 42.0);
/// ```
#[inline]
#[must_use]
pub fn usize_to_f64(v: usize) -> f64 {
    u32::try_from(v).map_or_else(
        |_| {
            let hi = u32::try_from(v >> 32).unwrap_or(0);
            let lo = u32::try_from(v & 0xFFFF_FFFF).unwrap_or(0);
            f64::from(hi) * 4_294_967_296.0 + f64::from(lo)
        },
        f64::from,
    )
}

/// Floors a non-negative `f64` into `0..=max_idx` with zero `as` casts.
///
/// Non-finite or non-positive inputs clamp to `0`.
///
/// # Examples
///
/// ```
/// use atome_astro_rt::math_util::floor_idx;
///
/// assert_eq!(floor_idx(2.9, 10), 2);
/// assert_eq!(floor_idx(-1.0, 10), 0);
/// assert_eq!(floor_idx(99.0, 10), 10);
/// assert_eq!(floor_idx(f64::NAN, 10), 0);
/// ```
#[inline]
#[must_use]
pub fn floor_idx(val: f64, max_idx: usize) -> usize {
    if !val.is_finite() || val <= 0.0 || max_idx == 0 {
        return 0;
    }
    let max_f = usize_to_f64(max_idx);
    if val >= max_f {
        return max_idx;
    }
    let mut lo = 0_usize;
    let mut hi = max_idx;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if val >= usize_to_f64(mid) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// Computes the 3D Euclidean dot product `a · b`.
///
/// # Examples
///
/// ```
/// use atome_astro_rt::math_util::dot3;
///
/// assert_eq!(dot3([1.0, 2.0, 3.0], [4.0, -5.0, 6.0]), 12.0);
/// ```
#[inline]
#[must_use]
pub fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Computes the 3D right-handed cross product `a × b`.
///
/// # Examples
///
/// ```
/// use atome_astro_rt::math_util::cross3;
///
/// assert_eq!(cross3([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]), [0.0, 0.0, 1.0]);
/// ```
#[inline]
#[must_use]
pub fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
