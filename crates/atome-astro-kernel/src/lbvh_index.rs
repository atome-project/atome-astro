// SPDX-License-Identifier: MIT

//! # Stackless flat LBVH node count and topology validation
//!
//! Verified bounds checks ensuring `2N - 1` node sizing fits in `u32` and that
//! every preorder `skip_index` strictly advances (`skip[u] > u` or `EMPTY`),
//! proving termination of stackless DFS traversal in at most `2N - 1` steps.

use creusot_std::prelude::*;

// - lbvh index constants section                                                     - //

/// Sentinel marking an absent child or end-of-traversal `skip_index`.
pub const LBVH_EMPTY: u32 = u32::MAX;

// - lbvh topology section                                                            - //

/// Pure Creusot-friendly checked `usize -> u32` conversion.
#[inline]
#[must_use]
#[allow(
    clippy::as_conversions,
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

/// Returns the checked node count `2 * n_particles - 1` for a non-empty flat
/// binary radix tree whose node indices fit inside `u32` (`< u32::MAX`).
///
/// # Examples
///
/// ```
/// use atome_astro_kernel::lbvh_index::lbvh_node_count;
///
/// assert_eq!(lbvh_node_count(0), None);
/// assert_eq!(lbvh_node_count(4), Some(7));
/// ```
#[must_use]
#[ensures(match result {
    Some(count) => n_particles@ >= 1
        && count@ == 2 * n_particles@ - 1
        && count@ < u32::MAX@,
    None => n_particles@ == 0 || 2 * n_particles@ - 1 >= u32::MAX@,
})]
#[allow(
    clippy::as_conversions,
    reason = "exact widening constant u32::MAX as usize is Creusot-native"
)]
pub fn lbvh_node_count(n_particles: usize) -> Option<usize> {
    if n_particles == 0 {
        return None;
    }
    let doubled = n_particles.checked_mul(2)?;
    let count = doubled.checked_sub(1)?;
    if count >= u32::MAX as usize {
        return None;
    }
    Some(count)
}

/// Validates that flat LBVH topology arrays satisfy:
/// - equal length `n_nodes == 2 * n_particles - 1`,
/// - every internal child index is `< n_nodes` and strictly `> u`,
/// - every `skip_index[u]` is either `LBVH_EMPTY` or in `(u, n_nodes)`,
/// - every leaf range `leaf_start[u] + leaf_count[u]` is `<= n_particles`.
///
/// # Examples
///
/// ```
/// use atome_astro_kernel::lbvh_index::{LBVH_EMPTY, validate_lbvh_topology};
///
/// let valid = validate_lbvh_topology(
///     2,
///     &[1, LBVH_EMPTY, LBVH_EMPTY],
///     &[2, LBVH_EMPTY, LBVH_EMPTY],
///     &[LBVH_EMPTY, 2, LBVH_EMPTY],
///     &[0, 0, 1],
///     &[2, 1, 1],
/// );
/// assert!(valid);
/// ```
#[must_use]
pub fn validate_lbvh_topology(
    n_particles: usize,
    left: &[u32],
    right: &[u32],
    skip: &[u32],
    leaf_start: &[u32],
    leaf_count: &[u32],
) -> bool {
    let Some(n_nodes) = lbvh_node_count(n_particles) else {
        return false;
    };
    if left.len() != n_nodes
        || right.len() != n_nodes
        || skip.len() != n_nodes
        || leaf_start.len() != n_nodes
        || leaf_count.len() != n_nodes
    {
        return false;
    }
    let Some(n_nodes_u32) = usize_to_u32_checked(n_nodes) else {
        return false;
    };
    let Some(n_part_u32) = usize_to_u32_checked(n_particles) else {
        return false;
    };

    let mut u = 0_usize;
    while u < n_nodes {
        let (Some(&l), Some(&r), Some(&sk), Some(&ls), Some(&lc)) = (
            left.get(u),
            right.get(u),
            skip.get(u),
            leaf_start.get(u),
            leaf_count.get(u),
        ) else {
            return false;
        };
        let Some(u_u32) = usize_to_u32_checked(u) else {
            return false;
        };
        if sk != LBVH_EMPTY && (sk <= u_u32 || sk >= n_nodes_u32) {
            return false;
        }
        let is_leaf = l == LBVH_EMPTY && r == LBVH_EMPTY;
        if is_leaf {
            if lc == 0 {
                return false;
            }
            let Some(end) = ls.checked_add(lc) else {
                return false;
            };
            if end > n_part_u32 {
                return false;
            }
        } else {
            if l == LBVH_EMPTY || r == LBVH_EMPTY {
                return false;
            }
            if l <= u_u32 || l >= n_nodes_u32 || r <= u_u32 || r >= n_nodes_u32 {
                return false;
            }
        }
        u += 1;
    }
    true
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lbvh_node_count_and_topology_validation() {
        assert_eq!(lbvh_node_count(0), None);
        assert_eq!(lbvh_node_count(1), Some(1));
        assert_eq!(lbvh_node_count(4), Some(7));

        let ok = validate_lbvh_topology(
            2,
            &[1, LBVH_EMPTY, LBVH_EMPTY],
            &[2, LBVH_EMPTY, LBVH_EMPTY],
            &[LBVH_EMPTY, 2, LBVH_EMPTY],
            &[0, 0, 1],
            &[2, 1, 1],
        );
        assert!(ok);

        // Non-increasing skip index must be rejected.
        let bad_skip = validate_lbvh_topology(
            2,
            &[1, LBVH_EMPTY, LBVH_EMPTY],
            &[2, LBVH_EMPTY, LBVH_EMPTY],
            &[LBVH_EMPTY, 1, LBVH_EMPTY],
            &[0, 0, 1],
            &[2, 1, 1],
        );
        assert!(!bad_skip);
    }
}
