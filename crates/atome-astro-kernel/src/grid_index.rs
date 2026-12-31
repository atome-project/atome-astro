// SPDX-License-Identifier: MIT

//! # Overflow-free 3D grid indexing and majorant array validation
//!
//! Verified Fortran-order `(ir + nr * (it + ntheta * ip))` bijections for
//! `GrmhdGrid` (`.atgrmhd`) and `VoxelGrid` (`volrt`), plus overflow-checked
//! binary payload sizing and slice-safe majorant verification.

use creusot_std::prelude::*;

// - grmhd grid indexing section                                                      - //

/// Computes the checked Fortran-order flat index `ir + nr * (it + ntheta * ip)`
/// for a 3D `(nr, ntheta, nphi)` GRMHD grid.
///
/// # Examples
///
/// ```
/// use atome_astro_kernel::grid_index::grmhd_cell_to_flat;
///
/// assert_eq!(grmhd_cell_to_flat(1, 2, 3, 4, 5, 6), Some(69));
/// assert_eq!(grmhd_cell_to_flat(4, 0, 0, 4, 5, 6), None);
/// ```
#[must_use]
#[ensures(match result {
    Some(idx) => ir@ < nr@ && it@ < ntheta@ && ip@ < nphi@
        && idx@ == ir@ + nr@ * (it@ + ntheta@ * ip@),
    None => ir@ >= nr@ || it@ >= ntheta@ || ip@ >= nphi@
        || nr@ * ntheta@ * nphi@ > usize::MAX@,
})]
pub fn grmhd_cell_to_flat(
    ir: usize,
    it: usize,
    ip: usize,
    nr: usize,
    ntheta: usize,
    nphi: usize,
) -> Option<usize> {
    if ir >= nr || it >= ntheta || ip >= nphi {
        return None;
    }
    let _total = nr.checked_mul(ntheta)?.checked_mul(nphi)?;
    let outer = it.checked_add(ntheta.checked_mul(ip)?)?;
    ir.checked_add(nr.checked_mul(outer)?)
}

/// Inverts a Fortran-order flat index back into `(ir, it, ip)` coordinates.
///
/// # Examples
///
/// ```
/// use atome_astro_kernel::grid_index::grmhd_flat_to_cell;
///
/// assert_eq!(grmhd_flat_to_cell(69, 4, 5, 6), Some((1, 2, 3)));
/// assert_eq!(grmhd_flat_to_cell(120, 4, 5, 6), None);
/// ```
#[must_use]
#[ensures(match result {
    Some((ir, it, ip)) => nr@ > 0 && ntheta@ > 0 && nphi@ > 0
        && ir@ < nr@ && it@ < ntheta@ && ip@ < nphi@
        && flat@ == ir@ + nr@ * (it@ + ntheta@ * ip@),
    None => nr@ == 0 || ntheta@ == 0 || nphi@ == 0
        || nr@ * ntheta@ * nphi@ > usize::MAX@
        || flat@ >= nr@ * ntheta@ * nphi@,
})]
pub fn grmhd_flat_to_cell(
    flat: usize,
    nr: usize,
    ntheta: usize,
    nphi: usize,
) -> Option<(usize, usize, usize)> {
    if nr == 0 || ntheta == 0 || nphi == 0 {
        return None;
    }
    let total = nr.checked_mul(ntheta)?.checked_mul(nphi)?;
    if flat >= total {
        return None;
    }
    let ir = flat % nr;
    let rem = flat / nr;
    let it = rem % ntheta;
    let ip = rem / ntheta;
    Some((ir, it, ip))
}

/// Computes the exact checked payload byte count for a 3D GRMHD snapshot of
/// `nr * ntheta * nphi` cells with `fields_per_cell` `f64` values each.
///
/// # Examples
///
/// ```
/// use atome_astro_kernel::grid_index::checked_grmhd_payload_bytes;
///
/// assert_eq!(checked_grmhd_payload_bytes(2, 3, 4, 10), Some(1920));
/// assert_eq!(checked_grmhd_payload_bytes(0, 3, 4, 10), None);
/// ```
#[must_use]
#[ensures(match result {
    Some(bytes) => nr@ > 0 && ntheta@ > 0 && nphi@ > 0 && fields_per_cell@ > 0
        && bytes@ == nr@ * ntheta@ * nphi@ * fields_per_cell@ * 8,
    None => nr@ == 0 || ntheta@ == 0 || nphi@ == 0 || fields_per_cell@ == 0
        || nr@ * ntheta@ * nphi@ * fields_per_cell@ * 8 > usize::MAX@,
})]
pub fn checked_grmhd_payload_bytes(
    nr: usize,
    ntheta: usize,
    nphi: usize,
    fields_per_cell: usize,
) -> Option<usize> {
    if nr == 0 || ntheta == 0 || nphi == 0 || fields_per_cell == 0 {
        return None;
    }
    nr.checked_mul(ntheta)?
        .checked_mul(nphi)?
        .checked_mul(fields_per_cell)?
        .checked_mul(8)
}

// - voxel grid indexing section                                                      - //

/// Computes the checked Fortran-order flat index `vx + nx * (vy + ny * vz)`
/// for a 3D voxel grid.
///
/// # Examples
///
/// ```
/// use atome_astro_kernel::grid_index::voxel_to_flat;
///
/// assert_eq!(voxel_to_flat(2, 1, 0, 4, 4, 4), Some(6));
/// assert_eq!(voxel_to_flat(0, 4, 0, 4, 4, 4), None);
/// ```
#[must_use]
#[ensures(match result {
    Some(idx) => vx@ < nx@ && vy@ < ny@ && vz@ < nz@
        && idx@ == vx@ + nx@ * (vy@ + ny@ * vz@),
    None => vx@ >= nx@ || vy@ >= ny@ || vz@ >= nz@
        || nx@ * ny@ * nz@ > usize::MAX@,
})]
pub fn voxel_to_flat(
    vx: usize,
    vy: usize,
    vz: usize,
    nx: usize,
    ny: usize,
    nz: usize,
) -> Option<usize> {
    grmhd_cell_to_flat(vx, vy, vz, nx, ny, nz)
}

/// Inverts a voxel flat index back into `(vx, vy, vz)` coordinates.
///
/// # Examples
///
/// ```
/// use atome_astro_kernel::grid_index::flat_to_voxel;
///
/// assert_eq!(flat_to_voxel(6, 4, 4, 4), Some((2, 1, 0)));
/// assert_eq!(flat_to_voxel(64, 4, 4, 4), None);
/// ```
#[must_use]
#[ensures(match result {
    Some((vx, vy, vz)) => nx@ > 0 && ny@ > 0 && nz@ > 0
        && vx@ < nx@ && vy@ < ny@ && vz@ < nz@
        && flat@ == vx@ + nx@ * (vy@ + ny@ * vz@),
    None => nx@ == 0 || ny@ == 0 || nz@ == 0
        || nx@ * ny@ * nz@ > usize::MAX@
        || flat@ >= nx@ * ny@ * nz@,
})]
pub fn flat_to_voxel(
    flat: usize,
    nx: usize,
    ny: usize,
    nz: usize,
) -> Option<(usize, usize, usize)> {
    grmhd_flat_to_cell(flat, nx, ny, nz)
}

// - majorant check section                                                           - //

/// Pure IEEE-754 finiteness check (zero contractless extern calls).
#[inline]
#[must_use]
#[allow(
    clippy::eq_op,
    clippy::float_cmp,
    reason = "pure IEEE-754 finiteness check; avoids contractless extern is_finite"
)]
fn is_finite_f64(x: f64) -> bool {
    x == x && x > f64::NEG_INFINITY && x < f64::INFINITY
}

/// Checks that `tot` and `maj` share equal length and that every element is
/// finite, non-negative, and satisfies `maj[i] >= tot[i]`.
///
/// # Examples
///
/// ```
/// use atome_astro_kernel::grid_index::check_majorant_array;
///
/// assert!(check_majorant_array(&[0.5, 1.0], &[0.5, 1.2]));
/// assert!(!check_majorant_array(&[1.0], &[0.9]));
/// ```
#[must_use]
pub fn check_majorant_array(tot: &[f64], maj: &[f64]) -> bool {
    if tot.len() != maj.len() {
        return false;
    }
    let mut i = 0_usize;
    while i < tot.len() {
        let (Some(&t), Some(&m)) = (tot.get(i), maj.get(i)) else {
            return false;
        };
        if !is_finite_f64(t) || !is_finite_f64(m) || t < 0.0 || m < t {
            return false;
        }
        i += 1;
    }
    true
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_indexing_roundtrips_and_rejects_overflow() {
        for ir in 0..3 {
            for it in 0..4 {
                for ip in 0..5 {
                    let flat = grmhd_cell_to_flat(ir, it, ip, 3, 4, 5);
                    assert!(flat.is_some());
                    if let Some(f) = flat {
                        assert_eq!(grmhd_flat_to_cell(f, 3, 4, 5), Some((ir, it, ip)));
                        assert_eq!(flat_to_voxel(f, 3, 4, 5), Some((ir, it, ip)));
                    }
                }
            }
        }
        assert_eq!(grmhd_cell_to_flat(3, 0, 0, 3, 4, 5), None);
        assert_eq!(grmhd_flat_to_cell(0, 0, 4, 5), None);
        assert_eq!(checked_grmhd_payload_bytes(usize::MAX, 2, 1, 10), None);
        assert_eq!(checked_grmhd_payload_bytes(0, 2, 1, 10), None);
        assert_eq!(checked_grmhd_payload_bytes(2, 3, 4, 10), Some(1920));
    }

    #[test]
    fn check_majorant_array_enforces_bounds_and_finiteness() {
        assert!(check_majorant_array(&[0.0, 1.0, 2.5], &[0.0, 1.0, 2.6]));
        assert!(!check_majorant_array(&[1.0, 2.0], &[1.0]));
        assert!(!check_majorant_array(&[1.0], &[0.99]));
        assert!(!check_majorant_array(&[-0.1], &[1.0]));
        assert!(!check_majorant_array(&[f64::NAN], &[1.0]));
        assert!(!check_majorant_array(&[1.0], &[f64::INFINITY]));
    }
}
