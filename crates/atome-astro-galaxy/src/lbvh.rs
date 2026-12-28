// SPDX-License-Identifier: MIT

//! # Stackless Morton-sorted flat LBVH for gravity, SPH, and `VolRT` queries
//!
//! Zero-`unsafe`, deterministic linear BVH built over 63-bit Morton codes
//! (`21` bits per axis) via [`atome_astro_kernel::morton`]. Nodes are laid out
//! in strict DFS preorder so every subtree spans `[u, skip_index[u])`:
//!
//! - Zero fixed traversal stack (no `stack[64]` overflow on deep coincident
//!   trees, zero CUDA local-memory stack frames).
//! - Strictly increasing cursor `cur` proves termination in `<= 2N - 1` steps.
//! - Identical deterministic left-then-right order on CPU and CUDA (`0`-ULP).

use atome_astro_kernel::lbvh_index::{
    LBVH_EMPTY, lbvh_node_count, validate_lbvh_topology,
};
use atome_astro_kernel::morton::{MORTON_MAX_COORD, morton_code_3d};
use atome_mc_kernel::error::McError;

use crate::types::GalaxyState;

// - constants section                                                                - //

/// Sentinel index for absent child nodes or end-of-traversal `skip_index`.
pub const EMPTY: u32 = LBVH_EMPTY;

/// Threshold above which CPU traversal splits across worker threads.
const PARALLEL_THRESHOLD: usize = 512;

// - morton workspace section                                                         - //

/// Reusable scratch buffers avoiding per-step allocations during LBVH rebuilds.
#[derive(Debug, Default)]
pub struct LbvhWorkspace {
    paired: Vec<(u64, u32)>,
}

impl LbvhWorkspace {
    /// Creates an empty reusable workspace.
    #[must_use]
    pub const fn new() -> Self {
        Self { paired: Vec::new() }
    }
}

/// Converts a clamped floating-point value in `[0, MORTON_MAX_COORD]` to `u32`
/// without using `as` casts.
#[inline]
fn floor_clamped_to_u32(val: f64) -> u32 {
    if !val.is_finite() || val <= 0.0 {
        return 0;
    }
    let max_f = f64::from(MORTON_MAX_COORD);
    if val >= max_f {
        return MORTON_MAX_COORD;
    }
    // Exact binary-search quantization over [0, 2^21 - 1] (21 iterations, no `as`).
    let mut lo = 0_u32;
    let mut hi = MORTON_MAX_COORD;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if f64::from(mid) <= val {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// Quantizes a world-space coordinate into `[0, 2^21 - 1]`.
#[inline]
fn quantize_coord(val: f64, min: f64, scale: f64) -> u32 {
    if !val.is_finite() || scale <= 0.0 {
        return 0;
    }
    floor_clamped_to_u32((val - min) * scale)
}

/// Computes deterministic Morton-sorted `(codes, indices)` reusing `ws`.
fn compute_morton_sorted_into(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    ws: &mut LbvhWorkspace,
    out_codes: &mut Vec<u64>,
    out_indices: &mut Vec<u32>,
) -> Result<(), McError> {
    let n = x.len();
    out_codes.clear();
    out_indices.clear();
    if n == 0 {
        return Ok(());
    }

    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut min_z = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut max_z = f64::NEG_INFINITY;
    for ((&px, &py), &pz) in x.iter().zip(y).zip(z) {
        min_x = min_x.min(px);
        min_y = min_y.min(py);
        min_z = min_z.min(pz);
        max_x = max_x.max(px);
        max_y = max_y.max(py);
        max_z = max_z.max(pz);
    }

    let span = (max_x - min_x)
        .max(max_y - min_y)
        .max(max_z - min_z)
        .max(1.0e-12);
    let scale = f64::from(MORTON_MAX_COORD) / span;

    ws.paired.clear();
    ws.paired.reserve(n);
    for (i, ((&px, &py), &pz)) in x.iter().zip(y).zip(z).enumerate() {
        let idx = u32::try_from(i)
            .map_err(|_| McError::Geometry("particle index overflows u32".into()))?;
        let ix = quantize_coord(px, min_x, scale);
        let iy = quantize_coord(py, min_y, scale);
        let iz = quantize_coord(pz, min_z, scale);
        ws.paired.push((morton_code_3d(ix, iy, iz), idx));
    }

    ws.paired
        .sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    out_codes.reserve(n);
    out_indices.reserve(n);
    for &(code, idx) in &ws.paired {
        out_codes.push(code);
        out_indices.push(idx);
    }
    Ok(())
}

/// Pure iterative/recursive DFS preorder builder guaranteeing every subtree
/// spans `[node_idx, skip_index[node_idx])` with `skip_index[u] > u`.
fn build_preorder_range(
    tree: &mut FlatLbvH,
    start: usize,
    end: usize,
    next_node: &mut usize,
) -> Result<u32, McError> {
    let node_idx = *next_node;
    *next_node = next_node
        .checked_add(1)
        .ok_or_else(|| McError::Geometry("LBVH node index overflow".into()))?;
    let node_u32 = u32::try_from(node_idx)
        .map_err(|_| McError::Geometry("LBVH node index overflows u32".into()))?;

    let count = end.saturating_sub(start);
    if count <= 1 {
        let start_u32 = u32::try_from(start)
            .map_err(|_| McError::Geometry("leaf start overflows u32".into()))?;
        if let Some(ls) = tree.leaf_start.get_mut(node_idx) {
            *ls = start_u32;
        }
        if let Some(lc) = tree.leaf_count.get_mut(node_idx) {
            *lc = 1;
        }
        if let Some(sk) = tree.skip_index.get_mut(node_idx) {
            *sk = u32::try_from(*next_node).unwrap_or(EMPTY);
        }
        return Ok(node_u32);
    }

    let first_code = tree.sorted_codes.get(start).copied().unwrap_or(0);
    let last_code = tree
        .sorted_codes
        .get(end.saturating_sub(1))
        .copied()
        .unwrap_or(0);
    let xor = first_code ^ last_code;

    let split = if xor == 0 {
        start + count / 2
    } else {
        let highest_bit = xor.ilog2();
        let mask = 1_u64 << highest_bit;
        let mut lo = start;
        let mut hi = end.saturating_sub(1);
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            let code = tree.sorted_codes.get(mid).copied().unwrap_or(0);
            if code & mask == 0 {
                lo = mid;
            } else {
                hi = mid.saturating_sub(1);
            }
        }
        lo.saturating_add(1)
    };

    let left_child = build_preorder_range(tree, start, split, next_node)?;
    let right_child = build_preorder_range(tree, split, end, next_node)?;

    if let Some(l) = tree.left.get_mut(node_idx) {
        *l = left_child;
    }
    if let Some(r) = tree.right.get_mut(node_idx) {
        *r = right_child;
    }
    if let (Ok(li), Ok(ri)) = (usize::try_from(left_child), usize::try_from(right_child))
    {
        if let Some(p) = tree.parent.get_mut(li) {
            *p = node_u32;
        }
        if let Some(p) = tree.parent.get_mut(ri) {
            *p = node_u32;
        }
    }
    let skip_u32 = u32::try_from(*next_node).unwrap_or(EMPTY);
    if let Some(sk) = tree.skip_index.get_mut(node_idx) {
        *sk = skip_u32;
    }
    Ok(node_u32)
}

// - flat lbvh node section                                                           - //

/// Flat `SoA` arrays for a `2N - 1` node stackless DFS-preorder binary LBVH.
#[derive(Debug, Clone, Default)]
pub struct FlatLbvH {
    /// Left child index per internal node (`EMPTY` for leaves).
    pub left: Vec<u32>,
    /// Right child index per internal node (`EMPTY` for leaves).
    pub right: Vec<u32>,
    /// Preorder skip index: subtree occupies `[u, skip_index[u])`.
    /// Equals `EMPTY` when exiting the subtree ends traversal.
    pub skip_index: Vec<u32>,
    /// Parent index per node (`EMPTY` for root).
    pub parent: Vec<u32>,
    /// AABB minimum `x` per node.
    pub aabb_min_x: Vec<f64>,
    /// AABB minimum `y` per node.
    pub aabb_min_y: Vec<f64>,
    /// AABB minimum `z` per node.
    pub aabb_min_z: Vec<f64>,
    /// AABB maximum `x` per node.
    pub aabb_max_x: Vec<f64>,
    /// AABB maximum `y` per node.
    pub aabb_max_y: Vec<f64>,
    /// AABB maximum `z` per node.
    pub aabb_max_z: Vec<f64>,
    /// Total mass per node.
    pub mass: Vec<f64>,
    /// Center-of-mass `x` per node.
    pub com_x: Vec<f64>,
    /// Center-of-mass `y` per node.
    pub com_y: Vec<f64>,
    /// Center-of-mass `z` per node.
    pub com_z: Vec<f64>,
    /// Maximum SPH smoothing length in subtree (populated bottom-up).
    pub max_h_smooth: Vec<f64>,
    /// `1` if subtree contains at least one `GasNebula` particle, else `0`.
    pub has_gas: Vec<u32>,
    /// Leaf start index into `sorted_indices` (`EMPTY` for internal).
    pub leaf_start: Vec<u32>,
    /// Leaf particle count (`0` for internal nodes).
    pub leaf_count: Vec<u32>,
    /// Sorted particle indices (Morton order).
    pub sorted_indices: Vec<u32>,
    /// Sorted Morton codes.
    pub sorted_codes: Vec<u64>,
    /// Number of particles.
    pub n_particles: u32,
    /// Number of nodes (`2N - 1`).
    pub n_nodes: u32,
}

impl FlatLbvH {
    /// Builds a fresh flat stackless LBVH from `state`.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Geometry`] when `state` fails validation or `N == 0`.
    pub fn build(state: &GalaxyState) -> Result<Self, McError> {
        let mut ws = LbvhWorkspace::new();
        let mut tree = Self::default();
        tree.rebuild_into(state, &mut ws)?;
        Ok(tree)
    }

    /// Rebuilds the tree in-place, reusing all node buffers and `ws`.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Geometry`] when `state` fails validation, is empty,
    /// or `2N - 1` overflows `u32`.
    pub fn rebuild_into(
        &mut self,
        state: &GalaxyState,
        ws: &mut LbvhWorkspace,
    ) -> Result<(), McError> {
        state.validate()?;
        let n = state.len();
        let n_nodes = lbvh_node_count(n).ok_or_else(|| {
            McError::Geometry("particle count invalid or overflows LBVH u32".into())
        })?;
        let n_u32 = u32::try_from(n)
            .map_err(|_| McError::Geometry("particle count overflows u32".into()))?;
        let n_nodes_u32 = u32::try_from(n_nodes)
            .map_err(|_| McError::Geometry("LBVH node count overflows u32".into()))?;

        compute_morton_sorted_into(
            &state.x,
            &state.y,
            &state.z,
            ws,
            &mut self.sorted_codes,
            &mut self.sorted_indices,
        )?;

        self.left.clear();
        self.left.resize(n_nodes, EMPTY);
        self.right.clear();
        self.right.resize(n_nodes, EMPTY);
        self.skip_index.clear();
        self.skip_index.resize(n_nodes, EMPTY);
        self.parent.clear();
        self.parent.resize(n_nodes, EMPTY);
        self.aabb_min_x.clear();
        self.aabb_min_x.resize(n_nodes, 0.0);
        self.aabb_min_y.clear();
        self.aabb_min_y.resize(n_nodes, 0.0);
        self.aabb_min_z.clear();
        self.aabb_min_z.resize(n_nodes, 0.0);
        self.aabb_max_x.clear();
        self.aabb_max_x.resize(n_nodes, 0.0);
        self.aabb_max_y.clear();
        self.aabb_max_y.resize(n_nodes, 0.0);
        self.aabb_max_z.clear();
        self.aabb_max_z.resize(n_nodes, 0.0);
        self.mass.clear();
        self.mass.resize(n_nodes, 0.0);
        self.com_x.clear();
        self.com_x.resize(n_nodes, 0.0);
        self.com_y.clear();
        self.com_y.resize(n_nodes, 0.0);
        self.com_z.clear();
        self.com_z.resize(n_nodes, 0.0);
        self.max_h_smooth.clear();
        self.max_h_smooth.resize(n_nodes, 0.0);
        self.has_gas.clear();
        self.has_gas.resize(n_nodes, 0);
        self.leaf_start.clear();
        self.leaf_start.resize(n_nodes, EMPTY);
        self.leaf_count.clear();
        self.leaf_count.resize(n_nodes, 0);
        self.n_particles = n_u32;
        self.n_nodes = n_nodes_u32;

        let mut next_node = 0_usize;
        let _root = build_preorder_range(self, 0, n, &mut next_node)?;
        // Normalize any skip_index equal to n_nodes to EMPTY sentinel.
        for sk in &mut self.skip_index {
            if *sk >= n_nodes_u32 {
                *sk = EMPTY;
            }
        }
        debug_assert!(validate_lbvh_topology(
            n,
            &self.left,
            &self.right,
            &self.skip_index,
            &self.leaf_start,
            &self.leaf_count,
        ));

        self.accumulate_bottom_up(state);
        self.propagate_has_gas(&state.kind);
        Ok(())
    }

    /// Accumulates mass, center-of-mass, and AABB bottom-up over all nodes.
    ///
    /// Because nodes are numbered in strict DFS preorder, reverse index order
    /// guarantees both children are finalized before every internal parent.
    fn accumulate_bottom_up(&mut self, state: &GalaxyState) {
        let Ok(n_nodes) = usize::try_from(self.n_nodes) else {
            return;
        };
        for u in (0..n_nodes).rev() {
            let lc = self.leaf_count.get(u).copied().unwrap_or(0);
            if lc > 0 {
                let start = self
                    .leaf_start
                    .get(u)
                    .copied()
                    .and_then(|s| usize::try_from(s).ok())
                    .unwrap_or(0);
                let orig = self
                    .sorted_indices
                    .get(start)
                    .copied()
                    .and_then(|s| usize::try_from(s).ok())
                    .unwrap_or(0);
                let (Some(&px), Some(&py), Some(&pz), Some(&m)) = (
                    state.x.get(orig),
                    state.y.get(orig),
                    state.z.get(orig),
                    state.mass.get(orig),
                ) else {
                    continue;
                };
                if let Some(v) = self.aabb_min_x.get_mut(u) {
                    *v = px;
                }
                if let Some(v) = self.aabb_min_y.get_mut(u) {
                    *v = py;
                }
                if let Some(v) = self.aabb_min_z.get_mut(u) {
                    *v = pz;
                }
                if let Some(v) = self.aabb_max_x.get_mut(u) {
                    *v = px;
                }
                if let Some(v) = self.aabb_max_y.get_mut(u) {
                    *v = py;
                }
                if let Some(v) = self.aabb_max_z.get_mut(u) {
                    *v = pz;
                }
                if let Some(v) = self.mass.get_mut(u) {
                    *v = m;
                }
                if let Some(v) = self.com_x.get_mut(u) {
                    *v = px;
                }
                if let Some(v) = self.com_y.get_mut(u) {
                    *v = py;
                }
                if let Some(v) = self.com_z.get_mut(u) {
                    *v = pz;
                }
                continue;
            }

            let (Some(&l), Some(&r)) = (self.left.get(u), self.right.get(u)) else {
                continue;
            };
            let (Ok(li), Ok(ri)) = (usize::try_from(l), usize::try_from(r)) else {
                continue;
            };
            let (Some(&lm), Some(&rm)) = (self.mass.get(li), self.mass.get(ri)) else {
                continue;
            };
            let total_m = lm + rm;
            if let Some(v) = self.mass.get_mut(u) {
                *v = total_m;
            }
            if total_m > 0.0 {
                let inv_m = 1.0 / total_m;
                let (Some(&lcx), Some(&rcx)) = (self.com_x.get(li), self.com_x.get(ri))
                else {
                    continue;
                };
                let (Some(&lcy), Some(&rcy)) = (self.com_y.get(li), self.com_y.get(ri))
                else {
                    continue;
                };
                let (Some(&lcz), Some(&rcz)) = (self.com_z.get(li), self.com_z.get(ri))
                else {
                    continue;
                };
                if let Some(v) = self.com_x.get_mut(u) {
                    *v = (lm * lcx + rm * rcx) * inv_m;
                }
                if let Some(v) = self.com_y.get_mut(u) {
                    *v = (lm * lcy + rm * rcy) * inv_m;
                }
                if let Some(v) = self.com_z.get_mut(u) {
                    *v = (lm * lcz + rm * rcz) * inv_m;
                }
            }
            self.union_child_aabbs(u, li, ri);
        }
    }

    /// Computes AABB union of children `(li, ri)` into node `u`.
    fn union_child_aabbs(&mut self, u: usize, li: usize, ri: usize) {
        let (Some(&lminx), Some(&rminx)) =
            (self.aabb_min_x.get(li), self.aabb_min_x.get(ri))
        else {
            return;
        };
        let (Some(&lminy), Some(&rminy)) =
            (self.aabb_min_y.get(li), self.aabb_min_y.get(ri))
        else {
            return;
        };
        let (Some(&lminz), Some(&rminz)) =
            (self.aabb_min_z.get(li), self.aabb_min_z.get(ri))
        else {
            return;
        };
        let (Some(&lmaxx), Some(&rmaxx)) =
            (self.aabb_max_x.get(li), self.aabb_max_x.get(ri))
        else {
            return;
        };
        let (Some(&lmaxy), Some(&rmaxy)) =
            (self.aabb_max_y.get(li), self.aabb_max_y.get(ri))
        else {
            return;
        };
        let (Some(&lmaxz), Some(&rmaxz)) =
            (self.aabb_max_z.get(li), self.aabb_max_z.get(ri))
        else {
            return;
        };
        if let Some(v) = self.aabb_min_x.get_mut(u) {
            *v = lminx.min(rminx);
        }
        if let Some(v) = self.aabb_min_y.get_mut(u) {
            *v = lminy.min(rminy);
        }
        if let Some(v) = self.aabb_min_z.get_mut(u) {
            *v = lminz.min(rminz);
        }
        if let Some(v) = self.aabb_max_x.get_mut(u) {
            *v = lmaxx.max(rmaxx);
        }
        if let Some(v) = self.aabb_max_y.get_mut(u) {
            *v = lmaxy.max(rmaxy);
        }
        if let Some(v) = self.aabb_max_z.get_mut(u) {
            *v = lmaxz.max(rmaxz);
        }
    }

    /// Populates `max_h_smooth` bottom-up from per-particle smoothing lengths
    /// (`0.0` for non-gas particles). Enables symmetric SPH neighbor pruning.
    pub fn propagate_max_h_smooth(&mut self, h_by_particle: &[f64]) {
        let Ok(n_nodes) = usize::try_from(self.n_nodes) else {
            return;
        };
        for u in (0..n_nodes).rev() {
            let lc = self.leaf_count.get(u).copied().unwrap_or(0);
            if lc > 0 {
                let start = self
                    .leaf_start
                    .get(u)
                    .copied()
                    .and_then(|s| usize::try_from(s).ok())
                    .unwrap_or(0);
                let mut h_max = 0.0_f64;
                let count = usize::try_from(lc).unwrap_or(0);
                for k in 0..count {
                    if let Some(p_idx) = self
                        .sorted_indices
                        .get(start.saturating_add(k))
                        .copied()
                        .and_then(|v| usize::try_from(v).ok())
                        && let Some(&hp) = h_by_particle.get(p_idx)
                    {
                        h_max = h_max.max(hp);
                    }
                }
                if let Some(dst) = self.max_h_smooth.get_mut(u) {
                    *dst = h_max;
                }
                continue;
            }
            let (Some(&l), Some(&r)) = (self.left.get(u), self.right.get(u)) else {
                continue;
            };
            let (Ok(li), Ok(ri)) = (usize::try_from(l), usize::try_from(r)) else {
                continue;
            };
            let lh = self.max_h_smooth.get(li).copied().unwrap_or(0.0);
            let rh = self.max_h_smooth.get(ri).copied().unwrap_or(0.0);
            if let Some(dst) = self.max_h_smooth.get_mut(u) {
                *dst = lh.max(rh);
            }
        }
    }

    /// Propagates bottom-up `has_gas` bit (`1` if subtree contains any
    /// `GasNebula` particle, else `0`) matching `galaxy_lbvh_merge_depth`.
    pub fn propagate_has_gas(&mut self, kinds: &[crate::types::ParticleKind]) {
        let Ok(n_nodes) = usize::try_from(self.n_nodes) else {
            return;
        };
        if self.has_gas.len() != n_nodes {
            self.has_gas.resize(n_nodes, 0);
        }
        for u in (0..n_nodes).rev() {
            let lc = self.leaf_count.get(u).copied().unwrap_or(0);
            if lc > 0 {
                let start = self
                    .leaf_start
                    .get(u)
                    .copied()
                    .and_then(|s| usize::try_from(s).ok())
                    .unwrap_or(0);
                let mut flag = 0_u32;
                let count = usize::try_from(lc).unwrap_or(0);
                for k in 0..count {
                    if let Some(p_idx) = self
                        .sorted_indices
                        .get(start.saturating_add(k))
                        .copied()
                        .and_then(|v| usize::try_from(v).ok())
                        && kinds.get(p_idx).copied()
                            == Some(crate::types::ParticleKind::GasNebula)
                    {
                        flag = 1;
                        break;
                    }
                }
                if let Some(dst) = self.has_gas.get_mut(u) {
                    *dst = flag;
                }
                continue;
            }
            let (Some(&l), Some(&r)) = (self.left.get(u), self.right.get(u)) else {
                continue;
            };
            let (Ok(li), Ok(ri)) = (usize::try_from(l), usize::try_from(r)) else {
                continue;
            };
            let lf = self.has_gas.get(li).copied().unwrap_or(0);
            let rf = self.has_gas.get(ri).copied().unwrap_or(0);
            if let Some(dst) = self.has_gas.get_mut(u) {
                *dst = lf | rf;
            }
        }
    }

    /// Evaluates gravitational acceleration via stackless DFS preorder
    /// traversal, matching `galaxy_tree_accel` in `galaxy_tree.cu` at `0`-ULP.
    pub fn compute_accel(
        &self,
        state: &mut GalaxyState,
        g_const: f64,
        eps2: f64,
        theta: f64,
    ) {
        let n = state.len();
        let Ok(n_u32) = u32::try_from(n) else {
            return;
        };
        if n_u32 != self.n_particles || n == 0 {
            return;
        }
        let theta2 = theta * theta;
        let force_exact = theta <= 0.0;

        let x = &state.x;
        let y = &state.y;
        let z = &state.z;
        let mass = &state.mass;
        let eval_one = |i: usize| -> (f64, f64, f64, f64) {
            self.eval_particle_accel(i, x, y, z, mass, g_const, eps2, theta2, force_exact)
        };

        if n < PARALLEL_THRESHOLD {
            for i in 0..n {
                let (axi, ayi, azi, poti) = eval_one(i);
                if let Some(dst) = state.ax.get_mut(i) {
                    *dst = axi;
                }
                if let Some(dst) = state.ay.get_mut(i) {
                    *dst = ayi;
                }
                if let Some(dst) = state.az.get_mut(i) {
                    *dst = azi;
                }
                if let Some(dst) = state.pot.get_mut(i) {
                    *dst = poti;
                }
            }
            return;
        }

        let threads = std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .min(16);
        let chunk = n.div_ceil(threads);
        let mut ax_out = vec![0.0_f64; n];
        let mut ay_out = vec![0.0_f64; n];
        let mut az_out = vec![0.0_f64; n];
        let mut pot_out = vec![0.0_f64; n];

        std::thread::scope(|s| {
            for (ci, (((axc, ayc), azc), potc)) in ax_out
                .chunks_mut(chunk)
                .zip(ay_out.chunks_mut(chunk))
                .zip(az_out.chunks_mut(chunk))
                .zip(pot_out.chunks_mut(chunk))
                .enumerate()
            {
                let base = ci.saturating_mul(chunk);
                s.spawn(move || {
                    for (local, (((axd, ayd), azd), potd)) in axc
                        .iter_mut()
                        .zip(ayc.iter_mut())
                        .zip(azc.iter_mut())
                        .zip(potc.iter_mut())
                        .enumerate()
                    {
                        let (axi, ayi, azi, poti) = eval_one(base + local);
                        *axd = axi;
                        *ayd = ayi;
                        *azd = azi;
                        *potd = poti;
                    }
                });
            }
        });
        state.ax = ax_out;
        state.ay = ay_out;
        state.az = az_out;
        state.pot = pot_out;
    }

    /// Evaluates one particle's acceleration using stackless preorder traversal.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors flat SoA arguments of galaxy_tree_accel CUDA kernel"
    )]
    fn eval_particle_accel(
        &self,
        i: usize,
        x: &[f64],
        y: &[f64],
        z: &[f64],
        mass: &[f64],
        g_const: f64,
        eps2: f64,
        theta2: f64,
        force_exact: bool,
    ) -> (f64, f64, f64, f64) {
        let (Some(&xi), Some(&yi), Some(&zi)) = (x.get(i), y.get(i), z.get(i)) else {
            return (0.0, 0.0, 0.0, 0.0);
        };
        let mut ax_i = 0.0_f64;
        let mut ay_i = 0.0_f64;
        let mut az_i = 0.0_f64;
        let mut pot_i = 0.0_f64;
        let mut cur = 0_u32;

        while cur != EMPTY {
            let Ok(ni) = usize::try_from(cur) else {
                break;
            };
            let (Some(&lc), Some(&skip)) =
                (self.leaf_count.get(ni), self.skip_index.get(ni))
            else {
                break;
            };
            if lc > 0 {
                let start = self
                    .leaf_start
                    .get(ni)
                    .copied()
                    .and_then(|s| usize::try_from(s).ok())
                    .unwrap_or(0);
                let count = usize::try_from(lc).unwrap_or(0);
                for k in 0..count {
                    let Some(j) = self
                        .sorted_indices
                        .get(start.saturating_add(k))
                        .copied()
                        .and_then(|v| usize::try_from(v).ok())
                    else {
                        break;
                    };
                    if j == i {
                        continue;
                    }
                    let (Some(&xj), Some(&yj), Some(&zj), Some(&mj)) =
                        (x.get(j), y.get(j), z.get(j), mass.get(j))
                    else {
                        continue;
                    };
                    let dx = xj - xi;
                    let dy = yj - yi;
                    let dz = zj - zi;
                    let r2 = dx * dx + dy * dy + dz * dz + eps2;
                    let inv_r = 1.0 / r2.sqrt();
                    let inv_r3 = inv_r * inv_r * inv_r;
                    let gm = g_const * mj;
                    let s = gm * inv_r3;
                    ax_i += s * dx;
                    ay_i += s * dy;
                    az_i += s * dz;
                    pot_i -= gm * inv_r;
                }
                cur = skip;
                continue;
            }

            let (Some(&mx), Some(&my), Some(&mz), Some(&m)) = (
                self.com_x.get(ni),
                self.com_y.get(ni),
                self.com_z.get(ni),
                self.mass.get(ni),
            ) else {
                cur = skip;
                continue;
            };
            let dx = mx - xi;
            let dy = my - yi;
            let dz = mz - zi;
            let dist2 = dx * dx + dy * dy + dz * dz;

            let minx = self.aabb_min_x.get(ni).copied().unwrap_or(0.0);
            let miny = self.aabb_min_y.get(ni).copied().unwrap_or(0.0);
            let minz = self.aabb_min_z.get(ni).copied().unwrap_or(0.0);
            let maxx = self.aabb_max_x.get(ni).copied().unwrap_or(0.0);
            let maxy = self.aabb_max_y.get(ni).copied().unwrap_or(0.0);
            let maxz = self.aabb_max_z.get(ni).copied().unwrap_or(0.0);
            let size = (maxx - minx).max(maxy - miny).max(maxz - minz);
            let size_sq = size * size;

            let accept = !force_exact && dist2 > 0.0 && size_sq <= theta2 * dist2;
            if accept {
                let r2 = dist2 + eps2;
                let inv_r = 1.0 / r2.sqrt();
                let inv_r3 = inv_r * inv_r * inv_r;
                let gm = g_const * m;
                let s = gm * inv_r3;
                ax_i += s * dx;
                ay_i += s * dy;
                az_i += s * dz;
                pot_i -= gm * inv_r;
                cur = skip;
            } else {
                cur = self.left.get(ni).copied().unwrap_or(skip);
            }
        }
        (ax_i, ay_i, az_i, pot_i)
    }

    /// Computes squared minimum distance from point `(px, py, pz)` to AABB of
    /// node `ni`.
    #[inline]
    #[must_use]
    pub fn aabb_dist2(&self, ni: usize, px: f64, py: f64, pz: f64) -> f64 {
        let minx = self.aabb_min_x.get(ni).copied().unwrap_or(0.0);
        let miny = self.aabb_min_y.get(ni).copied().unwrap_or(0.0);
        let minz = self.aabb_min_z.get(ni).copied().unwrap_or(0.0);
        let maxx = self.aabb_max_x.get(ni).copied().unwrap_or(0.0);
        let maxy = self.aabb_max_y.get(ni).copied().unwrap_or(0.0);
        let maxz = self.aabb_max_z.get(ni).copied().unwrap_or(0.0);
        let cx = px.clamp(minx, maxx) - px;
        let cy = py.clamp(miny, maxy) - py;
        let cz = pz.clamp(minz, maxz) - pz;
        cx * cx + cy * cy + cz * cz
    }
}

// - karras cpu mirror section                                                        - //

/// Quantized 63-bit Morton codes mirroring `galaxy_lbvh_morton_codes`.
#[must_use]
pub fn morton_codes_cpu(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    min: [f64; 3],
    scale: f64,
) -> Vec<u64> {
    let mut out = Vec::with_capacity(x.len());
    for ((&px, &py), &pz) in x.iter().zip(y).zip(z) {
        let ix = quantize_coord(px, min[0], scale);
        let iy = quantize_coord(py, min[1], scale);
        let iz = quantize_coord(pz, min[2], scale);
        out.push(morton_code_3d(ix, iy, iz));
    }
    out
}

/// Computes longest common prefix length with `(code, index)` tie-breaking,
/// mirroring `lbvh_delta` in `galaxy_lbvh_build.cu`.
#[inline]
fn karras_delta(codes: &[u64], i: isize, j: isize) -> i32 {
    let Ok(n_isize) = isize::try_from(codes.len()) else {
        return -1;
    };
    if j < 0 || j >= n_isize {
        return -1;
    }
    let (Ok(iu), Ok(ju)) = (usize::try_from(i), usize::try_from(j)) else {
        return -1;
    };
    let (Some(&ci), Some(&cj)) = (codes.get(iu), codes.get(ju)) else {
        return -1;
    };
    if ci == cj {
        let i32_i = u32::try_from(iu).unwrap_or(0);
        let i32_j = u32::try_from(ju).unwrap_or(0);
        let lz = i32::try_from((i32_i ^ i32_j).leading_zeros()).unwrap_or(32);
        64_i32.saturating_add(lz)
    } else {
        i32::try_from((ci ^ cj).leading_zeros()).unwrap_or(64)
    }
}

/// Exact Karras (2012) binary radix tree topology mirror of
/// `galaxy_lbvh_karras_ranges`.
///
/// Internal nodes live at `[0, n - 1)` and leaf nodes at `[n - 1, 2n - 1)`.
///
/// # Errors
///
/// Returns [`McError::Geometry`] if `n` overflows `u32`/`isize`.
pub fn build_karras_topology_cpu(
    sorted_codes: &[u64],
) -> Result<(Vec<u32>, Vec<u32>), McError> {
    let n = sorted_codes.len();
    if n <= 1 {
        return Ok((Vec::new(), Vec::new()));
    }
    let n_u32 = u32::try_from(n)
        .map_err(|_| McError::Geometry("Karras particle count overflows u32".into()))?;
    let n_int = n - 1;
    let mut left = vec![0_u32; n_int];
    let mut right = vec![0_u32; n_int];
    for i in 0..n_int {
        let ii = isize::try_from(i)
            .map_err(|_| McError::Geometry("Karras node index overflows isize".into()))?;
        let d_pos = karras_delta(sorted_codes, ii, ii + 1);
        let d_neg = karras_delta(sorted_codes, ii, ii - 1);
        let dir = if d_pos > d_neg { 1_isize } else { -1_isize };
        let d_min = if dir > 0 { d_neg } else { d_pos };

        let mut l_max = 2_isize;
        while karras_delta(sorted_codes, ii, ii + l_max * dir) > d_min {
            l_max = l_max.saturating_mul(2);
        }
        let mut l = 0_isize;
        let mut t = l_max / 2;
        while t >= 1 {
            if karras_delta(sorted_codes, ii, ii + (l + t) * dir) > d_min {
                l += t;
            }
            t /= 2;
        }
        let j = ii + l * dir;
        let first = ii.min(j);
        let last = ii.max(j);
        let d_node = karras_delta(sorted_codes, first, last);
        let mut s = 0_isize;
        let mut step = last - first;
        loop {
            step = (step + 1) / 2;
            if first + s + step < last
                && karras_delta(sorted_codes, first, first + s + step) > d_node
            {
                s += step;
            }
            if step <= 1 {
                break;
            }
        }
        let split = u32::try_from(first + s)
            .map_err(|_| McError::Geometry("Karras split overflows u32".into()))?;
        let u_first = u32::try_from(first)
            .map_err(|_| McError::Geometry("Karras first overflows u32".into()))?;
        let u_last = u32::try_from(last)
            .map_err(|_| McError::Geometry("Karras last overflows u32".into()))?;
        let lc = if split == u_first {
            (n_u32 - 1) + split
        } else {
            split
        };
        let rc = if split + 1 == u_last {
            (n_u32 - 1) + split + 1
        } else {
            split + 1
        };
        if let Some(slot) = left.get_mut(i) {
            *slot = lc;
        }
        if let Some(slot) = right.get_mut(i) {
            *slot = rc;
        }
    }
    Ok((left, right))
}

/// Computes bottom-up depth buckets of internal nodes (`[0]` root is last).
///
/// # Errors
///
/// Returns [`McError::Geometry`] on invalid topology or node count mismatch.
pub fn compute_karras_levels_cpu(
    n: usize,
    left: &[u32],
    right: &[u32],
) -> Result<Vec<Vec<u32>>, McError> {
    if n <= 1 {
        return Ok(Vec::new());
    }
    let n_int = n - 1;
    if left.len() != n_int || right.len() != n_int {
        return Err(McError::Geometry("Karras topology length mismatch".into()));
    }
    let n_int_u32 = u32::try_from(n_int)
        .map_err(|_| McError::Geometry("Karras internal count overflows u32".into()))?;
    let mut depth_buckets: Vec<Vec<u32>> = Vec::new();
    let mut frontier: Vec<u32> = vec![0];
    let mut visited = 0_usize;
    while !frontier.is_empty() {
        let mut next: Vec<u32> = Vec::new();
        for &node in &frontier {
            visited = visited.saturating_add(1);
            if visited > n_int {
                return Err(McError::Geometry("cycle in Karras topology".into()));
            }
            let ni = usize::try_from(node)
                .map_err(|_| McError::Geometry("Karras node overflows usize".into()))?;
            let lc = left.get(ni).copied().unwrap_or(EMPTY);
            let rc = right.get(ni).copied().unwrap_or(EMPTY);
            if lc < n_int_u32 {
                next.push(lc);
            }
            if rc < n_int_u32 {
                next.push(rc);
            }
        }
        depth_buckets.push(frontier);
        frontier = next;
    }
    if visited != n_int {
        return Err(McError::Geometry(format!(
            "disconnected Karras tree: visited {visited} != {n_int}"
        )));
    }
    depth_buckets.reverse();
    Ok(depth_buckets)
}

/// Flat `2N - 1` node AABB/COM/mass arrays for Karras (2012) LBVH builds.
#[derive(Debug, Clone, Default)]
pub struct KarrasNodeData {
    /// Minimum `x` per node.
    pub aabb_min_x: Vec<f64>,
    /// Minimum `y` per node.
    pub aabb_min_y: Vec<f64>,
    /// Minimum `z` per node.
    pub aabb_min_z: Vec<f64>,
    /// Maximum `x` per node.
    pub aabb_max_x: Vec<f64>,
    /// Maximum `y` per node.
    pub aabb_max_y: Vec<f64>,
    /// Maximum `z` per node.
    pub aabb_max_z: Vec<f64>,
    /// Center-of-mass `x` per node.
    pub com_x: Vec<f64>,
    /// Center-of-mass `y` per node.
    pub com_y: Vec<f64>,
    /// Center-of-mass `z` per node.
    pub com_z: Vec<f64>,
    /// Total mass per node.
    pub node_mass: Vec<f64>,
}

/// Bottom-up CPU mirror of `galaxy_lbvh_aabb_leaf` + `galaxy_lbvh_aabb_merge`.
///
/// # Errors
///
/// Returns [`McError::Geometry`] on invalid topology or index mismatch.
#[expect(
    clippy::too_many_lines,
    reason = "mirrors SoA leaf init and level-synchronous AABB merge kernels"
)]
pub fn build_karras_aabbs_cpu(
    state: &GalaxyState,
    sorted_indices: &[u32],
    left: &[u32],
    right: &[u32],
) -> Result<KarrasNodeData, McError> {
    let n = sorted_indices.len();
    let Some(n_nodes) = lbvh_node_count(n) else {
        return Ok(KarrasNodeData::default());
    };
    let mut data = KarrasNodeData {
        aabb_min_x: vec![0.0; n_nodes],
        aabb_min_y: vec![0.0; n_nodes],
        aabb_min_z: vec![0.0; n_nodes],
        aabb_max_x: vec![0.0; n_nodes],
        aabb_max_y: vec![0.0; n_nodes],
        aabb_max_z: vec![0.0; n_nodes],
        com_x: vec![0.0; n_nodes],
        com_y: vec![0.0; n_nodes],
        com_z: vec![0.0; n_nodes],
        node_mass: vec![0.0; n_nodes],
    };
    let leaf_base = n - 1;
    for (i, &p_u32) in sorted_indices.iter().enumerate() {
        let p = usize::try_from(p_u32)
            .map_err(|_| McError::Geometry("particle index overflows usize".into()))?;
        let node = leaf_base + i;
        let x = state.x.get(p).copied().unwrap_or(0.0);
        let y = state.y.get(p).copied().unwrap_or(0.0);
        let z = state.z.get(p).copied().unwrap_or(0.0);
        let m = state.mass.get(p).copied().unwrap_or(0.0);
        for (dst, val) in [
            (&mut data.aabb_min_x, x),
            (&mut data.aabb_min_y, y),
            (&mut data.aabb_min_z, z),
            (&mut data.aabb_max_x, x),
            (&mut data.aabb_max_y, y),
            (&mut data.aabb_max_z, z),
            (&mut data.com_x, x),
            (&mut data.com_y, y),
            (&mut data.com_z, z),
            (&mut data.node_mass, m),
        ] {
            if let Some(s) = dst.get_mut(node) {
                *s = val;
            }
        }
    }

    let levels = compute_karras_levels_cpu(n, left, right)?;
    for level in &levels {
        for &node_u32 in level {
            let i = usize::try_from(node_u32)
                .map_err(|_| McError::Geometry("Karras node overflows usize".into()))?;
            let l = usize::try_from(left.get(i).copied().unwrap_or(0))
                .map_err(|_| McError::Geometry("left child overflows usize".into()))?;
            let r = usize::try_from(right.get(i).copied().unwrap_or(0))
                .map_err(|_| McError::Geometry("right child overflows usize".into()))?;
            let lmin_x = data.aabb_min_x.get(l).copied().unwrap_or(0.0);
            let rmin_x = data.aabb_min_x.get(r).copied().unwrap_or(0.0);
            let lmax_x = data.aabb_max_x.get(l).copied().unwrap_or(0.0);
            let rmax_x = data.aabb_max_x.get(r).copied().unwrap_or(0.0);
            let lmin_y = data.aabb_min_y.get(l).copied().unwrap_or(0.0);
            let rmin_y = data.aabb_min_y.get(r).copied().unwrap_or(0.0);
            let lmax_y = data.aabb_max_y.get(l).copied().unwrap_or(0.0);
            let rmax_y = data.aabb_max_y.get(r).copied().unwrap_or(0.0);
            let lmin_z = data.aabb_min_z.get(l).copied().unwrap_or(0.0);
            let rmin_z = data.aabb_min_z.get(r).copied().unwrap_or(0.0);
            let lmax_z = data.aabb_max_z.get(l).copied().unwrap_or(0.0);
            let rmax_z = data.aabb_max_z.get(r).copied().unwrap_or(0.0);
            let lm = data.node_mass.get(l).copied().unwrap_or(0.0);
            let rm = data.node_mass.get(r).copied().unwrap_or(0.0);
            let lcx = data.com_x.get(l).copied().unwrap_or(0.0);
            let rcx = data.com_x.get(r).copied().unwrap_or(0.0);
            let lcy = data.com_y.get(l).copied().unwrap_or(0.0);
            let rcy = data.com_y.get(r).copied().unwrap_or(0.0);
            let lcz = data.com_z.get(l).copied().unwrap_or(0.0);
            let rcz = data.com_z.get(r).copied().unwrap_or(0.0);

            let m = lm + rm;
            let inv_m = if m > 0.0 { 1.0 / m } else { 0.0 };
            for (dst, val) in [
                (
                    &mut data.aabb_min_x,
                    if lmin_x < rmin_x { lmin_x } else { rmin_x },
                ),
                (
                    &mut data.aabb_min_y,
                    if lmin_y < rmin_y { lmin_y } else { rmin_y },
                ),
                (
                    &mut data.aabb_min_z,
                    if lmin_z < rmin_z { lmin_z } else { rmin_z },
                ),
                (
                    &mut data.aabb_max_x,
                    if lmax_x > rmax_x { lmax_x } else { rmax_x },
                ),
                (
                    &mut data.aabb_max_y,
                    if lmax_y > rmax_y { lmax_y } else { rmax_y },
                ),
                (
                    &mut data.aabb_max_z,
                    if lmax_z > rmax_z { lmax_z } else { rmax_z },
                ),
                (&mut data.node_mass, m),
                (&mut data.com_x, (lm * lcx + rm * rcx) * inv_m),
                (&mut data.com_y, (lm * lcy + rm * rcy) * inv_m),
                (&mut data.com_z, (lm * lcz + rm * rcz) * inv_m),
            ] {
                if let Some(s) = dst.get_mut(i) {
                    *s = val;
                }
            }
        }
    }
    Ok(data)
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gravity::{compute_conservation, compute_direct_accel};
    use crate::ic::{GalaxyIcConfig, GalaxyPreset, generate_galaxy};
    use crate::types::SimParams;

    #[test]
    fn lbvh_theta_zero_matches_direct() -> Result<(), McError> {
        let cfg = GalaxyIcConfig {
            preset: GalaxyPreset::PlummerSphere,
            n_particles: 64,
            seed: 17,
        };
        let mut direct = generate_galaxy(&cfg)?;
        let mut tree_state = direct.clone();
        let params = SimParams {
            theta: 0.0,
            ..SimParams::default()
        };
        compute_direct_accel(&mut direct, &params)?;

        let tree = FlatLbvH::build(&tree_state)?;
        let eps2 = params.softening * params.softening;
        tree.compute_accel(&mut tree_state, params.g_const, eps2, 0.0);

        let mut max_rel = 0.0_f64;
        for i in 0..direct.len() {
            let (Some(&ax1), Some(&ay1), Some(&az1)) =
                (direct.ax.get(i), direct.ay.get(i), direct.az.get(i))
            else {
                continue;
            };
            let (Some(&ax2), Some(&ay2), Some(&az2)) = (
                tree_state.ax.get(i),
                tree_state.ay.get(i),
                tree_state.az.get(i),
            ) else {
                continue;
            };
            let mag = (ax1 * ax1 + ay1 * ay1 + az1 * az1).sqrt().max(1.0e-12);
            let err =
                ((ax1 - ax2).powi(2) + (ay1 - ay2).powi(2) + (az1 - az2).powi(2)).sqrt();
            max_rel = max_rel.max(err / mag);
        }
        assert!(max_rel < 1.0e-13, "max relative error too large: {max_rel}");
        Ok(())
    }

    #[test]
    fn lbvh_handles_coincident_particles_deep_tree() -> Result<(), McError> {
        // 100 identical-position particles exceed depth 64 in a naive stack.
        let n = 100_usize;
        let mut state = GalaxyState {
            x: vec![1.0; n],
            y: vec![-2.0; n],
            z: vec![0.5; n],
            vx: vec![0.0; n],
            vy: vec![0.0; n],
            vz: vec![0.0; n],
            ax: vec![0.0; n],
            ay: vec![0.0; n],
            az: vec![0.0; n],
            pot: vec![0.0; n],
            mass: vec![0.01; n],
            lum: vec![1.0; n],
            temp_k: vec![5000.0; n],
            kind: vec![crate::types::ParticleKind::DiskStar; n],
            time: 0.0,
        };
        if let Some(x0) = state.x.get_mut(0) {
            *x0 = 3.0;
        }
        let mut direct = state.clone();
        let params = SimParams {
            theta: 0.0,
            softening: 0.1,
            ..SimParams::default()
        };
        compute_direct_accel(&mut direct, &params)?;

        let tree = FlatLbvH::build(&state)?;
        tree.compute_accel(&mut state, params.g_const, 0.01, 0.0);

        let d0 = direct.ax.first().copied().unwrap_or(0.0);
        let t0 = state.ax.first().copied().unwrap_or(0.0);
        let rel = (d0 - t0).abs() / d0.abs().max(1.0e-12);
        assert!(rel < 1.0e-13, "dropped coincident particles: rel={rel}");
        Ok(())
    }

    #[test]
    fn lbvh_theta_zero_conserves_energy_over_200_steps() -> Result<(), McError> {
        let cfg = GalaxyIcConfig {
            preset: GalaxyPreset::PlummerSphere,
            n_particles: 64,
            seed: 99,
        };
        let mut state = generate_galaxy(&cfg)?;
        let params = SimParams {
            dt: 0.002,
            softening: 0.25,
            theta: 0.0,
            ..SimParams::default()
        };
        let mut ws = LbvhWorkspace::new();
        let mut tree = FlatLbvH::default();
        let eps2 = params.softening * params.softening;
        tree.rebuild_into(&state, &mut ws)?;
        tree.compute_accel(&mut state, params.g_const, eps2, params.theta);
        let e0 = compute_conservation(&state)?.total_energy;

        let half_dt = 0.5 * params.dt;
        for _ in 0..200_u32 {
            for i in 0..state.len() {
                if let (Some(vx), Some(&ax)) = (state.vx.get_mut(i), state.ax.get(i)) {
                    *vx += half_dt * ax;
                }
                if let (Some(vy), Some(&ay)) = (state.vy.get_mut(i), state.ay.get(i)) {
                    *vy += half_dt * ay;
                }
                if let (Some(vz), Some(&az)) = (state.vz.get_mut(i), state.az.get(i)) {
                    *vz += half_dt * az;
                }
                if let (Some(x), Some(&vx)) = (state.x.get_mut(i), state.vx.get(i)) {
                    *x += params.dt * vx;
                }
                if let (Some(y), Some(&vy)) = (state.y.get_mut(i), state.vy.get(i)) {
                    *y += params.dt * vy;
                }
                if let (Some(z), Some(&vz)) = (state.z.get_mut(i), state.vz.get(i)) {
                    *z += params.dt * vz;
                }
            }
            tree.rebuild_into(&state, &mut ws)?;
            tree.compute_accel(&mut state, params.g_const, eps2, params.theta);
            for i in 0..state.len() {
                if let (Some(vx), Some(&ax)) = (state.vx.get_mut(i), state.ax.get(i)) {
                    *vx += half_dt * ax;
                }
                if let (Some(vy), Some(&ay)) = (state.vy.get_mut(i), state.ay.get(i)) {
                    *vy += half_dt * ay;
                }
                if let (Some(vz), Some(&az)) = (state.vz.get_mut(i), state.az.get(i)) {
                    *vz += half_dt * az;
                }
            }
        }
        let e1 = compute_conservation(&state)?.total_energy;
        let rel_de = (e1 - e0).abs() / e0.abs().max(1.0e-12);
        assert!(rel_de < 1.0e-4, "energy drift too high: {rel_de}");
        Ok(())
    }

    #[test]
    fn lbvh_theta_half_energy_drift_over_200_steps() -> Result<(), McError> {
        let cfg = GalaxyIcConfig {
            preset: GalaxyPreset::PlummerSphere,
            n_particles: 128,
            seed: 99,
        };
        let mut state = generate_galaxy(&cfg)?;
        let params = SimParams {
            dt: 0.002,
            softening: 0.25,
            theta: 0.5,
            ..SimParams::default()
        };
        let mut ws = LbvhWorkspace::new();
        let mut tree = FlatLbvH::default();
        let eps2 = params.softening * params.softening;
        tree.rebuild_into(&state, &mut ws)?;
        tree.compute_accel(&mut state, params.g_const, eps2, params.theta);
        let e0 = compute_conservation(&state)?.total_energy;
        let half_dt = 0.5 * params.dt;
        for _ in 0..200_u32 {
            for i in 0..state.len() {
                if let (Some(vx), Some(&ax)) = (state.vx.get_mut(i), state.ax.get(i)) {
                    *vx += half_dt * ax;
                }
                if let (Some(vy), Some(&ay)) = (state.vy.get_mut(i), state.ay.get(i)) {
                    *vy += half_dt * ay;
                }
                if let (Some(vz), Some(&az)) = (state.vz.get_mut(i), state.az.get(i)) {
                    *vz += half_dt * az;
                }
                if let (Some(x), Some(&vx)) = (state.x.get_mut(i), state.vx.get(i)) {
                    *x += params.dt * vx;
                }
                if let (Some(y), Some(&vy)) = (state.y.get_mut(i), state.vy.get(i)) {
                    *y += params.dt * vy;
                }
                if let (Some(z), Some(&vz)) = (state.z.get_mut(i), state.vz.get(i)) {
                    *z += params.dt * vz;
                }
            }
            tree.rebuild_into(&state, &mut ws)?;
            tree.compute_accel(&mut state, params.g_const, eps2, params.theta);
            for i in 0..state.len() {
                if let (Some(vx), Some(&ax)) = (state.vx.get_mut(i), state.ax.get(i)) {
                    *vx += half_dt * ax;
                }
                if let (Some(vy), Some(&ay)) = (state.vy.get_mut(i), state.ay.get(i)) {
                    *vy += half_dt * ay;
                }
                if let (Some(vz), Some(&az)) = (state.vz.get_mut(i), state.az.get(i)) {
                    *vz += half_dt * az;
                }
            }
        }
        let e1 = compute_conservation(&state)?.total_energy;
        let rel_de = (e1 - e0).abs() / e0.abs().max(1.0e-12);
        assert!(rel_de < 5.0e-3, "theta=0.5 energy drift too high: {rel_de}");
        Ok(())
    }

    #[test]
    fn morton_codes_are_deterministic() -> Result<(), McError> {
        let cfg = GalaxyIcConfig {
            preset: GalaxyPreset::IsolatedSpiral,
            n_particles: 128,
            seed: 42,
        };
        let state = generate_galaxy(&cfg)?;
        let tree1 = FlatLbvH::build(&state)?;
        let tree2 = FlatLbvH::build(&state)?;
        assert_eq!(tree1.sorted_codes, tree2.sorted_codes);
        assert_eq!(tree1.sorted_indices, tree2.sorted_indices);
        assert_eq!(tree1.skip_index, tree2.skip_index);
        Ok(())
    }

    #[test]
    fn karras_2012_matches_lbvh_root_and_handles_duplicates() -> Result<(), McError> {
        let state = crate::ic::generate_parity_cluster(64, 0x6A1A_4701)?;
        let ref_tree = FlatLbvH::build(&state)?;
        let (left, right) = build_karras_topology_cpu(&ref_tree.sorted_codes)?;
        let levels = compute_karras_levels_cpu(state.len(), &left, &right)?;
        assert_eq!(levels.last().map(Vec::as_slice), Some(&[0_u32][..]));

        let data =
            build_karras_aabbs_cpu(&state, &ref_tree.sorted_indices, &left, &right)?;
        let rm = ref_tree.mass.first().copied().unwrap_or(0.0);
        let km = data.node_mass.first().copied().unwrap_or(0.0);
        assert!((rm - km).abs() < 1.0e-12, "rm={rm} km={km}");
        let rcx = ref_tree.com_x.first().copied().unwrap_or(0.0);
        let kcx = data.com_x.first().copied().unwrap_or(0.0);
        assert!((rcx - kcx).abs() < 1.0e-12, "rcx={rcx} kcx={kcx}");
        let rminx = ref_tree.aabb_min_x.first().copied().unwrap_or(0.0);
        let kminx = data.aabb_min_x.first().copied().unwrap_or(0.0);
        assert!((rminx - kminx).abs() < 1.0e-12);
        let rmaxx = ref_tree.aabb_max_x.first().copied().unwrap_or(0.0);
        let kmaxx = data.aabb_max_x.first().copied().unwrap_or(0.0);
        assert!((rmaxx - kmaxx).abs() < 1.0e-12);

        // Verify duplicate Morton codes produce a connected cycle-free tree.
        let dup_codes = vec![0x1234_u64; 16];
        let (dl, dr) = build_karras_topology_cpu(&dup_codes)?;
        let dlevels = compute_karras_levels_cpu(dup_codes.len(), &dl, &dr)?;
        assert_eq!(dlevels.last().map(Vec::as_slice), Some(&[0_u32][..]));
        Ok(())
    }
}
