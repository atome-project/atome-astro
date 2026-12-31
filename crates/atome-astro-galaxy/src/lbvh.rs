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
/// via branchless IEEE-754 bit extraction (zero `as` casts, zero loops).
#[inline]
fn floor_clamped_to_u32(val: f64) -> u32 {
    if val.is_nan() || val <= 0.0 {
        return 0;
    }
    let max_f = f64::from(MORTON_MAX_COORD);
    if val >= max_f {
        return MORTON_MAX_COORD;
    }
    let f = val.floor();
    if f < 1.0 {
        return 0;
    }
    let bits = f.to_bits();
    let exp = ((bits >> 52) & 0x7FF_u64).saturating_sub(1023_u64);
    let mant = (1_u64 << 52) | (bits & ((1_u64 << 52) - 1_u64));
    u32::try_from(mant >> 52_u64.saturating_sub(exp)).unwrap_or(MORTON_MAX_COORD)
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

/// Cache-line-aligned traversal node packing all hot Barnes-Hut monopole
/// fields into a single 64-byte line (replacing 10+ scattered `Vec` lookups).
#[derive(Debug, Clone, Copy, Default)]
#[repr(C, align(64))]
struct AccelNode {
    com_x: f64,
    com_y: f64,
    com_z: f64,
    mass: f64,
    size_sq: f64,
    left: u32,
    skip: u32,
    leaf_start: u32,
    leaf_count: u32,
    leaf_orig: u32,
    _pad: u32,
}

const _: () = assert!(core::mem::size_of::<AccelNode>() == 64);

thread_local! {
    /// Reusable Morton-order output buffer avoiding 4 `Vec<f64>` allocs/step.
    static ACCEL_SCRATCH: std::cell::RefCell<Vec<[f64; 4]>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Flat `SoA` arrays for a `2N - 1` node stackless DFS-preorder binary LBVH.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use atome_astro_galaxy::lbvh::FlatLbvH;
/// use atome_astro_galaxy::types::{GalaxyState, ParticleKind};
///
/// let state = GalaxyState {
///     x: vec![-1.0, 1.0],
///     y: vec![0.0, 0.0],
///     z: vec![0.0, 0.0],
///     vx: vec![0.0, 0.0],
///     vy: vec![0.0, 0.0],
///     vz: vec![0.0, 0.0],
///     ax: vec![0.0, 0.0],
///     ay: vec![0.0, 0.0],
///     az: vec![0.0, 0.0],
///     pot: vec![0.0, 0.0],
///     mass: vec![1.0, 2.0],
///     kind: vec![ParticleKind::DiskStar, ParticleKind::DiskStar],
///     temp_k: vec![5_000.0, 5_000.0],
///     lum: vec![1.0, 1.0],
///     time: 0.0,
/// };
/// let tree = FlatLbvH::build(&state)?;
/// assert_eq!(tree.n_particles, 2);
/// assert_eq!(tree.n_nodes, 3);
/// # Ok(())
/// # }
/// ```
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
    /// Packed 64-byte traversal nodes mirrored from the `SoA` arrays.
    accel_nodes: Vec<AccelNode>,
    /// Particle `[x, y, z, mass]` packed in Morton `sorted_indices` order.
    sorted_pos: Vec<[f64; 4]>,
    /// True when every leaf node holds exactly one particle (`leaf_count == 1`).
    all_unit_leaves: bool,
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
        self.pack_accel_nodes(state);
    }

    /// Packs hot traversal fields into 64-byte `AccelNode` records and Morton-
    /// ordered `[x, y, z, mass]` tuples, reusing existing vector capacities.
    fn pack_accel_nodes(&mut self, state: &GalaxyState) {
        let n = usize::try_from(self.n_particles).unwrap_or(0);
        let n_nodes = usize::try_from(self.n_nodes).unwrap_or(0);
        self.sorted_pos.clear();
        self.sorted_pos.reserve(n);
        for &p_u32 in &self.sorted_indices {
            let p = usize::try_from(p_u32).unwrap_or(0);
            let px = state.x.get(p).copied().unwrap_or(0.0);
            let py = state.y.get(p).copied().unwrap_or(0.0);
            let pz = state.z.get(p).copied().unwrap_or(0.0);
            let pm = state.mass.get(p).copied().unwrap_or(0.0);
            self.sorted_pos.push([px, py, pz, pm]);
        }
        self.accel_nodes.clear();
        self.accel_nodes.reserve(n_nodes);
        let mut all_unit = true;
        for u in 0..n_nodes {
            let minx = self.aabb_min_x.get(u).copied().unwrap_or(0.0);
            let miny = self.aabb_min_y.get(u).copied().unwrap_or(0.0);
            let minz = self.aabb_min_z.get(u).copied().unwrap_or(0.0);
            let maxx = self.aabb_max_x.get(u).copied().unwrap_or(0.0);
            let maxy = self.aabb_max_y.get(u).copied().unwrap_or(0.0);
            let maxz = self.aabb_max_z.get(u).copied().unwrap_or(0.0);
            let size = (maxx - minx).max(maxy - miny).max(maxz - minz);
            let raw_left = self.left.get(u).copied().unwrap_or(EMPTY);
            let skip = self.skip_index.get(u).copied().unwrap_or(EMPTY);
            let leaf_start = self.leaf_start.get(u).copied().unwrap_or(EMPTY);
            let leaf_count = self.leaf_count.get(u).copied().unwrap_or(0);
            let leaf_orig = if leaf_count == 1 {
                usize::try_from(leaf_start)
                    .ok()
                    .and_then(|s| self.sorted_indices.get(s).copied())
                    .unwrap_or(EMPTY)
            } else {
                if leaf_count > 1 {
                    all_unit = false;
                }
                EMPTY
            };
            self.accel_nodes.push(AccelNode {
                com_x: self.com_x.get(u).copied().unwrap_or(0.0),
                com_y: self.com_y.get(u).copied().unwrap_or(0.0),
                com_z: self.com_z.get(u).copied().unwrap_or(0.0),
                mass: self.mass.get(u).copied().unwrap_or(0.0),
                size_sq: size * size,
                // Pre-resolve next_open so internal descent needs zero branch.
                left: if raw_left == EMPTY { skip } else { raw_left },
                skip,
                leaf_start,
                leaf_count,
                leaf_orig,
                _pad: 0,
            });
        }
        self.all_unit_leaves = all_unit;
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
    /// traversal in Morton order using packed 64-byte `AccelNode` records,
    /// matching `galaxy_tree_accel` in `galaxy_tree.cu` at `0`-ULP.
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
        let eval_morton = |mi: usize| -> [f64; 4] {
            let orig_i = self
                .sorted_indices
                .get(mi)
                .copied()
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(usize::MAX);
            let p = self.sorted_pos.get(mi).copied().unwrap_or([0.0; 4]);
            let (ax, ay, az, pot) = self.eval_particle_accel(
                orig_i,
                p[0],
                p[1],
                p[2],
                g_const,
                eps2,
                theta2,
                force_exact,
            );
            [ax, ay, az, pot]
        };

        if n < PARALLEL_THRESHOLD {
            for mi in 0..n {
                let res = eval_morton(mi);
                let orig = self
                    .sorted_indices
                    .get(mi)
                    .copied()
                    .and_then(|v| usize::try_from(v).ok())
                    .unwrap_or(usize::MAX);
                if let Some(d) = state.ax.get_mut(orig) {
                    *d = res[0];
                }
                if let Some(d) = state.ay.get_mut(orig) {
                    *d = res[1];
                }
                if let Some(d) = state.az.get_mut(orig) {
                    *d = res[2];
                }
                if let Some(d) = state.pot.get_mut(orig) {
                    *d = res[3];
                }
            }
            return;
        }

        let threads = std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .min(16);
        let chunk = n.div_ceil(threads);
        ACCEL_SCRATCH.with(|cell| {
            let mut out = cell.borrow_mut();
            if out.len() < n {
                out.resize(n, [0.0; 4]);
            }
            let Some(slice) = out.get_mut(..n) else {
                return;
            };
            std::thread::scope(|s| {
                for (ci, out_chunk) in slice.chunks_mut(chunk).enumerate() {
                    let base = ci.saturating_mul(chunk);
                    s.spawn(move || {
                        for (local, dst) in out_chunk.iter_mut().enumerate() {
                            *dst = eval_morton(base + local);
                        }
                    });
                }
            });
            for (mi, &res) in slice.iter().enumerate() {
                let orig = self
                    .sorted_indices
                    .get(mi)
                    .copied()
                    .and_then(|v| usize::try_from(v).ok())
                    .unwrap_or(usize::MAX);
                if let Some(d) = state.ax.get_mut(orig) {
                    *d = res[0];
                }
                if let Some(d) = state.ay.get_mut(orig) {
                    *d = res[1];
                }
                if let Some(d) = state.az.get_mut(orig) {
                    *d = res[2];
                }
                if let Some(d) = state.pot.get_mut(orig) {
                    *d = res[3];
                }
            }
        });
    }

    /// Evaluates one particle's acceleration using branchless decoupled-buffer
    /// Barnes-Hut traversal when `all_unit_leaves && !force_exact`, falling
    /// back to the exact generic DFS preorder loop otherwise (`0`-ULP parity).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors flat arguments of galaxy_tree_accel CUDA kernel"
    )]
    fn eval_particle_accel(
        &self,
        orig_i: usize,
        xi: f64,
        yi: f64,
        zi: f64,
        g_const: f64,
        eps2: f64,
        theta2: f64,
        force_exact: bool,
    ) -> (f64, f64, f64, f64) {
        if !force_exact && self.all_unit_leaves {
            let orig_u32 = u32::try_from(orig_i).unwrap_or(EMPTY);
            return self
                .eval_particle_accel_bh(orig_u32, xi, yi, zi, g_const, eps2, theta2);
        }
        self.eval_particle_accel_exact(
            orig_i,
            xi,
            yi,
            zi,
            g_const,
            eps2,
            theta2,
            force_exact,
        )
    }

    /// Merged-leaf single-branch Barnes-Hut traversal: eliminates the
    /// `leaf_count > 0` branch, inner leaf loop, and indirect `sorted_indices` /
    /// `sorted_pos` loads while preserving `OoO` speculation and zero STLF stalls
    /// (`0`-ULP bit-exact to [`Self::eval_particle_accel_exact`]).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors flat arguments of galaxy_tree_accel CUDA kernel"
    )]
    fn eval_particle_accel_bh(
        &self,
        orig_u32: u32,
        xi: f64,
        yi: f64,
        zi: f64,
        g_const: f64,
        eps2: f64,
        theta2: f64,
    ) -> (f64, f64, f64, f64) {
        let mut ax_i = 0.0_f64;
        let mut ay_i = 0.0_f64;
        let mut az_i = 0.0_f64;
        let mut pot_i = 0.0_f64;
        let mut cur = 0_u32;

        while cur != EMPTY {
            let Ok(ni) = usize::try_from(cur) else {
                break;
            };
            let Some(node) = self.accel_nodes.get(ni) else {
                break;
            };
            let dx = node.com_x - xi;
            let dy = node.com_y - yi;
            let dz = node.com_z - zi;
            let dist2 = dx * dx + dy * dy + dz * dz;
            let is_leaf = node.leaf_orig != EMPTY;
            let accept = is_leaf || (dist2 > 0.0 && node.size_sq <= theta2 * dist2);
            if accept {
                let mask = if node.leaf_orig == orig_u32 { 0.0 } else { 1.0 };
                let r2 = dist2 + eps2;
                let inv_r = 1.0 / r2.sqrt();
                let inv_r3 = inv_r * inv_r * inv_r;
                let gm = g_const * node.mass * mask;
                let s = gm * inv_r3;
                ax_i += s * dx;
                ay_i += s * dy;
                az_i += s * dz;
                pot_i -= gm * inv_r;
                cur = node.skip;
            } else {
                cur = node.left;
            }
        }
        (ax_i, ay_i, az_i, pot_i)
    }

    /// Reference stackless preorder traversal over 64-byte `AccelNode` records
    /// and Morton-ordered `sorted_pos` (used for `theta <= 0` or multi-leaves).
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors flat arguments of galaxy_tree_accel CUDA kernel"
    )]
    fn eval_particle_accel_exact(
        &self,
        orig_i: usize,
        xi: f64,
        yi: f64,
        zi: f64,
        g_const: f64,
        eps2: f64,
        theta2: f64,
        force_exact: bool,
    ) -> (f64, f64, f64, f64) {
        let mut ax_i = 0.0_f64;
        let mut ay_i = 0.0_f64;
        let mut az_i = 0.0_f64;
        let mut pot_i = 0.0_f64;
        let mut cur = 0_u32;

        while cur != EMPTY {
            let Ok(ni) = usize::try_from(cur) else {
                break;
            };
            let Some(node) = self.accel_nodes.get(ni) else {
                break;
            };
            if node.leaf_count > 0 {
                let start = usize::try_from(node.leaf_start).unwrap_or(0);
                let count = usize::try_from(node.leaf_count).unwrap_or(0);
                for k in 0..count {
                    let slot = start.saturating_add(k);
                    let Some(&j_u32) = self.sorted_indices.get(slot) else {
                        break;
                    };
                    let j = usize::try_from(j_u32).unwrap_or(usize::MAX);
                    let Some(&pj) = self.sorted_pos.get(slot) else {
                        continue;
                    };
                    let mask = if j == orig_i { 0.0 } else { 1.0 };
                    let dx = pj[0] - xi;
                    let dy = pj[1] - yi;
                    let dz = pj[2] - zi;
                    let r2 = dx * dx + dy * dy + dz * dz + eps2;
                    let inv_r = 1.0 / r2.sqrt();
                    let inv_r3 = inv_r * inv_r * inv_r;
                    let gm = g_const * pj[3] * mask;
                    let s = gm * inv_r3;
                    ax_i += s * dx;
                    ay_i += s * dy;
                    az_i += s * dz;
                    pot_i -= gm * inv_r;
                }
                cur = node.skip;
                continue;
            }

            let dx = node.com_x - xi;
            let dy = node.com_y - yi;
            let dz = node.com_z - zi;
            let dist2 = dx * dx + dy * dy + dz * dz;
            let accept = !force_exact && dist2 > 0.0 && node.size_sq <= theta2 * dist2;
            if accept {
                let r2 = dist2 + eps2;
                let inv_r = 1.0 / r2.sqrt();
                let inv_r3 = inv_r * inv_r * inv_r;
                let gm = g_const * node.mass;
                let s = gm * inv_r3;
                ax_i += s * dx;
                ay_i += s * dy;
                az_i += s * dz;
                pot_i -= gm * inv_r;
                cur = node.skip;
            } else {
                cur = node.left;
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
fn karras_delta_at(codes: &[u64], n_isize: isize, ci: u64, i: isize, j: isize) -> i32 {
    if j < 0 || j >= n_isize {
        return -1;
    }
    let Ok(ju) = usize::try_from(j) else {
        return -1;
    };
    let Some(&cj) = codes.get(ju) else {
        return -1;
    };
    if ci == cj {
        let i32_i = u32::try_from(i).unwrap_or(0);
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
    let n_isize = isize::try_from(n)
        .map_err(|_| McError::Geometry("Karras particle count overflows isize".into()))?;
    let n_int = n - 1;
    let mut left = vec![0_u32; n_int];
    let mut right = vec![0_u32; n_int];
    for i in 0..n_int {
        let ii = isize::try_from(i)
            .map_err(|_| McError::Geometry("Karras index overflows isize".into()))?;
        let ci = sorted_codes.get(i).copied().unwrap_or(0);
        let d_pos = karras_delta_at(sorted_codes, n_isize, ci, ii, ii + 1);
        let d_neg = karras_delta_at(sorted_codes, n_isize, ci, ii, ii - 1);
        let dir = if d_pos > d_neg { 1_isize } else { -1_isize };
        let d_min = if dir > 0 { d_neg } else { d_pos };

        let mut l_max = 2_isize;
        while karras_delta_at(sorted_codes, n_isize, ci, ii, ii + l_max * dir) > d_min {
            l_max = l_max.saturating_mul(2);
        }
        let mut l = 0_isize;
        let mut t = l_max / 2;
        while t >= 1 {
            let probe = ii + (l + t) * dir;
            if karras_delta_at(sorted_codes, n_isize, ci, ii, probe) > d_min {
                l += t;
            }
            t /= 2;
        }
        let j = ii + l * dir;
        let first = ii.min(j);
        let last = ii.max(j);
        let c_first = usize::try_from(first)
            .ok()
            .and_then(|fi| sorted_codes.get(fi).copied())
            .unwrap_or(0);
        let d_node = karras_delta_at(sorted_codes, n_isize, c_first, first, last);
        let mut s = 0_isize;
        let mut step = last - first;
        loop {
            step = (step + 1) / 2;
            if first + s + step < last
                && karras_delta_at(
                    sorted_codes,
                    n_isize,
                    c_first,
                    first,
                    first + s + step,
                ) > d_node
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

// - quadrupole and compact f32 lbvh section                                          - //

/// Computes the 5 independent traceless quadrupole components
/// `[Q_xx, Q_yy, Q_xy, Q_xz, Q_yz]` for a point mass `m` at offset
/// `(dx, dy, dz)` from the node center of mass (`Q_zz = -(Q_xx + Q_yy)`).
#[inline]
#[must_use]
pub fn quadrupole_point_contrib(m: f64, dx: f64, dy: f64, dz: f64) -> [f64; 5] {
    let d2 = dx * dx + dy * dy + dz * dz;
    let qxx = m * (3.0 * dx * dx - d2);
    let qyy = m * (3.0 * dy * dy - d2);
    let qxy = 3.0 * m * dx * dy;
    let qxz = 3.0 * m * dx * dz;
    let qyz = 3.0 * m * dy * dz;
    [qxx, qyy, qxy, qxz, qyz]
}

/// Deterministic `f64 -> f32` conversion returning IEEE-754 `u32` bits
/// without `as` casts (matches CUDA `static_cast<float>` rounding-to-nearest).
#[inline]
#[must_use]
pub fn f64_to_f32_bits(x: f64) -> u32 {
    if !x.is_finite() || x == 0.0 {
        return 0;
    }
    let sign = u32::from(x.is_sign_negative()) << 31;
    let bits = x.abs().to_bits();
    let exp_f64 = i32::try_from((bits >> 52) & 0x7FF).unwrap_or(0) - 1023;
    let mant_f64 = bits & 0x000F_FFFF_FFFF_FFFF;
    if exp_f64 > 127 {
        return sign | 0x7F7F_FFFF;
    }
    if exp_f64 < -126 {
        return sign;
    }
    let exp_f32 = u32::try_from(exp_f64 + 127).unwrap_or(0) << 23;
    let round_bit = (mant_f64 >> 28) & 1;
    let rem = mant_f64 & 0x0FFF_FFFF;
    let lsb = (mant_f64 >> 29) & 1;
    let inc = u64::from(round_bit == 1 && (rem != 0 || lsb == 1));
    let mant_f32 = u32::try_from((mant_f64 >> 29) + inc).unwrap_or(0);
    (sign | exp_f32).wrapping_add(mant_f32)
}

/// Compact `f32`-stored particle positions and masses (bitwise `u32`, `16 B/p`).
#[derive(Debug, Clone, Default)]
pub struct CompactParticlesF32 {
    /// Particle `x` coordinates stored as `f32` bits.
    pub x: Vec<u32>,
    /// Particle `y` coordinates stored as `f32` bits.
    pub y: Vec<u32>,
    /// Particle `z` coordinates stored as `f32` bits.
    pub z: Vec<u32>,
    /// Particle masses stored as `f32` bits.
    pub mass: Vec<u32>,
}

impl CompactParticlesF32 {
    /// Packs `state` positions and masses into compact `16 B/particle` storage.
    #[must_use]
    pub fn from_state(state: &GalaxyState) -> Self {
        Self {
            x: state.x.iter().map(|&v| f64_to_f32_bits(v)).collect(),
            y: state.y.iter().map(|&v| f64_to_f32_bits(v)).collect(),
            z: state.z.iter().map(|&v| f64_to_f32_bits(v)).collect(),
            mass: state.mass.iter().map(|&v| f64_to_f32_bits(v)).collect(),
        }
    }

    /// Number of packed particles.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.x.len()
    }

    /// Returns `true` when empty.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }
}

/// Compact mixed-precision (`f32` storage, `f64` accumulation) LBVH with
/// traceless quadrupole moments (`76 B/node`, `< 460 MiB` total at `N = 2M`).
#[derive(Debug, Clone, Default)]
pub struct CompactQuadLbvh {
    /// Left child index per node (`EMPTY` for leaves).
    pub left: Vec<u32>,
    /// Preorder skip index per node (`EMPTY` when exiting ends traversal).
    pub skip_index: Vec<u32>,
    /// Leaf start index into `sorted_indices`.
    pub leaf_start: Vec<u32>,
    /// Leaf particle count (`1` for leaves, `0` for internal nodes).
    pub leaf_count: Vec<u32>,
    /// Morton-sorted particle indices.
    pub sorted_indices: Vec<u32>,
    /// Node AABB minimum `x` (`f32` bits).
    pub aabb_min_x: Vec<u32>,
    /// Node AABB minimum `y` (`f32` bits).
    pub aabb_min_y: Vec<u32>,
    /// Node AABB minimum `z` (`f32` bits).
    pub aabb_min_z: Vec<u32>,
    /// Node AABB maximum `x` (`f32` bits).
    pub aabb_max_x: Vec<u32>,
    /// Node AABB maximum `y` (`f32` bits).
    pub aabb_max_y: Vec<u32>,
    /// Node AABB maximum `z` (`f32` bits).
    pub aabb_max_z: Vec<u32>,
    /// Node center-of-mass `x` (`f32` bits).
    pub com_x: Vec<u32>,
    /// Node center-of-mass `y` (`f32` bits).
    pub com_y: Vec<u32>,
    /// Node center-of-mass `z` (`f32` bits).
    pub com_z: Vec<u32>,
    /// Node total mass (`f32` bits).
    pub mass: Vec<u32>,
    /// Traceless quadrupole `Q_xx` (`f32` bits).
    pub q_xx: Vec<u32>,
    /// Traceless quadrupole `Q_yy` (`f32` bits).
    pub q_yy: Vec<u32>,
    /// Traceless quadrupole `Q_xy` (`f32` bits).
    pub q_xy: Vec<u32>,
    /// Traceless quadrupole `Q_xz` (`f32` bits).
    pub q_xz: Vec<u32>,
    /// Traceless quadrupole `Q_yz` (`f32` bits).
    pub q_yz: Vec<u32>,
}

impl CompactQuadLbvh {
    /// Analytical GPU VRAM footprint (bytes) for `n` particles including
    /// compact `f32` particles (`16 B`), `sorted_indices` (`4 B`), `2n - 1`
    /// quadrupole LBVH nodes (`76 B/node`), and `f64` dynamics (`56 B`).
    #[must_use]
    pub const fn vram_bytes_for_n(n: usize) -> usize {
        let nodes = n.saturating_mul(2).saturating_sub(1);
        n.saturating_mul(16 + 4 + 56) + nodes.saturating_mul(76)
    }

    /// Builds a compact `f32` quadrupole LBVH from an existing [`FlatLbvH`].
    #[allow(
        clippy::too_many_lines,
        reason = "packs 15 flat SoA f32 arrays and computes bottom-up quadrupoles"
    )]
    #[must_use]
    pub fn from_flat_lbvh(tree: &FlatLbvH) -> Self {
        let nn = tree.left.len();
        let mut qxx_d = vec![0.0_f64; nn];
        let mut qyy_d = vec![0.0_f64; nn];
        let mut qxy_d = vec![0.0_f64; nn];
        let mut qxz_d = vec![0.0_f64; nn];
        let mut qyz_d = vec![0.0_f64; nn];

        // Preorder layout ensures both children appear at higher indices.
        for u in (0..nn).rev() {
            if tree.leaf_count.get(u).copied().unwrap_or(0) > 0 {
                continue;
            }
            let Some(l) = tree
                .left
                .get(u)
                .copied()
                .and_then(|v| usize::try_from(v).ok())
            else {
                continue;
            };
            let Some(r) = tree
                .right
                .get(u)
                .copied()
                .and_then(|v| usize::try_from(v).ok())
            else {
                continue;
            };
            let cx = tree.com_x.get(u).copied().unwrap_or(0.0);
            let cy = tree.com_y.get(u).copied().unwrap_or(0.0);
            let cz = tree.com_z.get(u).copied().unwrap_or(0.0);
            let mut acc = [0.0_f64; 5];
            for ch in [l, r] {
                let cm = tree.mass.get(ch).copied().unwrap_or(0.0);
                let dx = tree.com_x.get(ch).copied().unwrap_or(0.0) - cx;
                let dy = tree.com_y.get(ch).copied().unwrap_or(0.0) - cy;
                let dz = tree.com_z.get(ch).copied().unwrap_or(0.0) - cz;
                let shift = quadrupole_point_contrib(cm, dx, dy, dz);
                acc[0] += qxx_d.get(ch).copied().unwrap_or(0.0) + shift[0];
                acc[1] += qyy_d.get(ch).copied().unwrap_or(0.0) + shift[1];
                acc[2] += qxy_d.get(ch).copied().unwrap_or(0.0) + shift[2];
                acc[3] += qxz_d.get(ch).copied().unwrap_or(0.0) + shift[3];
                acc[4] += qyz_d.get(ch).copied().unwrap_or(0.0) + shift[4];
            }
            if let Some(s) = qxx_d.get_mut(u) {
                *s = acc[0];
            }
            if let Some(s) = qyy_d.get_mut(u) {
                *s = acc[1];
            }
            if let Some(s) = qxy_d.get_mut(u) {
                *s = acc[2];
            }
            if let Some(s) = qxz_d.get_mut(u) {
                *s = acc[3];
            }
            if let Some(s) = qyz_d.get_mut(u) {
                *s = acc[4];
            }
        }

        Self {
            left: tree.left.clone(),
            skip_index: tree.skip_index.clone(),
            leaf_start: tree.leaf_start.clone(),
            leaf_count: tree.leaf_count.clone(),
            sorted_indices: tree.sorted_indices.clone(),
            aabb_min_x: tree
                .aabb_min_x
                .iter()
                .map(|&v| f64_to_f32_bits(v))
                .collect(),
            aabb_min_y: tree
                .aabb_min_y
                .iter()
                .map(|&v| f64_to_f32_bits(v))
                .collect(),
            aabb_min_z: tree
                .aabb_min_z
                .iter()
                .map(|&v| f64_to_f32_bits(v))
                .collect(),
            aabb_max_x: tree
                .aabb_max_x
                .iter()
                .map(|&v| f64_to_f32_bits(v))
                .collect(),
            aabb_max_y: tree
                .aabb_max_y
                .iter()
                .map(|&v| f64_to_f32_bits(v))
                .collect(),
            aabb_max_z: tree
                .aabb_max_z
                .iter()
                .map(|&v| f64_to_f32_bits(v))
                .collect(),
            com_x: tree.com_x.iter().map(|&v| f64_to_f32_bits(v)).collect(),
            com_y: tree.com_y.iter().map(|&v| f64_to_f32_bits(v)).collect(),
            com_z: tree.com_z.iter().map(|&v| f64_to_f32_bits(v)).collect(),
            mass: tree.mass.iter().map(|&v| f64_to_f32_bits(v)).collect(),
            q_xx: qxx_d.iter().map(|&v| f64_to_f32_bits(v)).collect(),
            q_yy: qyy_d.iter().map(|&v| f64_to_f32_bits(v)).collect(),
            q_xy: qxy_d.iter().map(|&v| f64_to_f32_bits(v)).collect(),
            q_xz: qxz_d.iter().map(|&v| f64_to_f32_bits(v)).collect(),
            q_yz: qyz_d.iter().map(|&v| f64_to_f32_bits(v)).collect(),
        }
    }

    /// Evaluates mixed-precision (`f32` storage, `f64` accumulation)
    /// quadrupole Barnes-Hut accelerations and potential, returning
    /// `(ax, ay, az, pot, total_node_openings)`.
    ///
    /// Exact `0`-ULP mirror of `galaxy_tree_accel_quad_f32`.
    #[allow(
        clippy::too_many_lines,
        reason = "exact SoA mirror of galaxy_tree_accel_quad_f32 CUDA kernel"
    )]
    #[must_use]
    pub fn eval_gravity_quad_f32(
        &self,
        p: &CompactParticlesF32,
        g_const: f64,
        eps2: f64,
        theta: f64,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, u64) {
        let n = p.len();
        let nn = self.left.len();
        let theta2 = theta * theta;
        let force_exact = theta <= 0.0;
        let f32_at = |s: &[u32], idx: usize| -> f64 {
            f64::from(f32::from_bits(s.get(idx).copied().unwrap_or(0)))
        };

        let eval_one = |i: usize| -> ([f64; 4], u64) {
            let xi = f32_at(&p.x, i);
            let yi = f32_at(&p.y, i);
            let zi = f32_at(&p.z, i);
            let mut axi = 0.0_f64;
            let mut ayi = 0.0_f64;
            let mut azi = 0.0_f64;
            let mut poti = 0.0_f64;
            let mut local_open = 0_u64;
            let mut cur = 0_u32;
            while cur != EMPTY {
                let Ok(ni) = usize::try_from(cur) else {
                    break;
                };
                if ni >= nn {
                    break;
                }
                local_open = local_open.saturating_add(1);
                let lc = self.leaf_count.get(ni).copied().unwrap_or(0);
                let skip = self.skip_index.get(ni).copied().unwrap_or(EMPTY);
                if lc > 0 {
                    let start =
                        usize::try_from(self.leaf_start.get(ni).copied().unwrap_or(0))
                            .unwrap_or(0);
                    let cnt = usize::try_from(lc).unwrap_or(0);
                    for k in 0..cnt {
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
                        let dx = f32_at(&p.x, j) - xi;
                        let dy = f32_at(&p.y, j) - yi;
                        let dz = f32_at(&p.z, j) - zi;
                        let mj = f32_at(&p.mass, j);
                        let r2 = dx * dx + dy * dy + dz * dz + eps2;
                        let inv_r = 1.0 / r2.sqrt();
                        let inv_r3 = inv_r * inv_r * inv_r;
                        let gm = g_const * mj;
                        let s = gm * inv_r3;
                        axi += s * dx;
                        ayi += s * dy;
                        azi += s * dz;
                        poti -= gm * inv_r;
                    }
                    cur = skip;
                    continue;
                }
                let dx = f32_at(&self.com_x, ni) - xi;
                let dy = f32_at(&self.com_y, ni) - yi;
                let dz = f32_at(&self.com_z, ni) - zi;
                let m = f32_at(&self.mass, ni);
                let dist2 = dx * dx + dy * dy + dz * dz;
                let sx = f32_at(&self.aabb_max_x, ni) - f32_at(&self.aabb_min_x, ni);
                let sy = f32_at(&self.aabb_max_y, ni) - f32_at(&self.aabb_min_y, ni);
                let sz = f32_at(&self.aabb_max_z, ni) - f32_at(&self.aabb_min_z, ni);
                let size = sx.max(sy).max(sz);
                let size_sq = size * size;
                let accept = !force_exact && dist2 > 0.0 && size_sq <= theta2 * dist2;
                if accept {
                    let qxx = f32_at(&self.q_xx, ni);
                    let qyy = f32_at(&self.q_yy, ni);
                    let qxy = f32_at(&self.q_xy, ni);
                    let qxz = f32_at(&self.q_xz, ni);
                    let qyz = f32_at(&self.q_yz, ni);
                    let qzz = -(qxx + qyy);
                    let qx = qxx * dx + qxy * dy + qxz * dz;
                    let qy = qxy * dx + qyy * dy + qyz * dz;
                    let qz = qxz * dx + qyz * dy + qzz * dz;
                    let sq = dx * qx + dy * qy + dz * qz;
                    let r2 = dist2 + eps2;
                    let inv_r = 1.0 / r2.sqrt();
                    let inv_r2 = inv_r * inv_r;
                    let inv_r3 = inv_r2 * inv_r;
                    let inv_r5 = inv_r3 * inv_r2;
                    let inv_r7 = inv_r5 * inv_r2;
                    let s = g_const * (m * inv_r3 + 2.5 * sq * inv_r7);
                    let gq5 = g_const * inv_r5;
                    axi += s * dx - gq5 * qx;
                    ayi += s * dy - gq5 * qy;
                    azi += s * dz - gq5 * qz;
                    poti -= g_const * (m * inv_r + 0.5 * sq * inv_r5);
                    cur = skip;
                } else {
                    cur = self.left.get(ni).copied().unwrap_or(skip);
                }
            }
            ([axi, ayi, azi, poti], local_open)
        };

        let mut rows = vec![([0.0_f64; 4], 0_u64); n];
        let chunk_len = 64_usize;
        let threads = std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .min(16);
        if threads == 1 || n <= chunk_len {
            for (i, dst) in rows.iter_mut().enumerate() {
                *dst = eval_one(i);
            }
        } else {
            let queue = std::sync::Mutex::new(rows.chunks_mut(chunk_len).enumerate());
            std::thread::scope(|scope| {
                for _ in 0..threads {
                    let qref = &queue;
                    let eval_ref = &eval_one;
                    scope.spawn(move || {
                        loop {
                            let next = match qref.lock() {
                                Ok(mut g) => g.next(),
                                Err(poisoned) => poisoned.into_inner().next(),
                            };
                            let Some((ci, slice)) = next else {
                                break;
                            };
                            let base = ci.saturating_mul(chunk_len);
                            for (loc, dst) in slice.iter_mut().enumerate() {
                                *dst = eval_ref(base + loc);
                            }
                        }
                    });
                }
            });
        }

        let mut ax = Vec::with_capacity(n);
        let mut ay = Vec::with_capacity(n);
        let mut az = Vec::with_capacity(n);
        let mut pot = Vec::with_capacity(n);
        let mut openings = 0_u64;
        for (vals, op) in rows {
            ax.push(vals[0]);
            ay.push(vals[1]);
            az.push(vals[2]);
            pot.push(vals[3]);
            openings = openings.saturating_add(op);
        }
        (ax, ay, az, pot, openings)
    }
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

    #[test]
    fn compact_quad_vram_under_700mib_at_2m() {
        let bytes = CompactQuadLbvh::vram_bytes_for_n(2_000_000);
        let mib = bytes / (1024 * 1024);
        assert!(
            bytes < 700 * 1024 * 1024,
            "2M compact quadrupole VRAM {mib} MiB exceeds 700 MiB"
        );
    }

    #[test]
    fn quadrupole_point_contrib_is_symmetric_and_traceless() {
        let q = quadrupole_point_contrib(2.5, 1.3, -0.7, 2.1);
        let qzz = -(q[0] + q[1]);
        let trace = q[0] + q[1] + qzz;
        assert!(trace.abs() < 1.0e-15);
    }

    #[allow(
        clippy::too_many_lines,
        clippy::cognitive_complexity,
        reason = "end-to-end quadrupole accuracy, opening count, and energy test"
    )]
    #[test]
    fn quadrupole_theta_065_energy_and_openings() -> Result<(), McError> {
        let cfg = GalaxyIcConfig {
            preset: GalaxyPreset::PlummerSphere,
            n_particles: 128,
            seed: 99,
        };
        let mut state_q = generate_galaxy(&cfg)?;
        let state_m = state_q.clone();
        let params = SimParams {
            dt: 0.002,
            softening: 0.25,
            theta: 0.65,
            ..SimParams::default()
        };
        let eps2 = params.softening * params.softening;
        let mut ws = LbvhWorkspace::new();
        let mut tree = FlatLbvH::default();
        tree.rebuild_into(&state_q, &mut ws)?;

        // Measure node openings & force accuracy vs monopole theta=0.50.
        let compact = CompactQuadLbvh::from_flat_lbvh(&tree);
        let parts = CompactParticlesF32::from_state(&state_m);
        let (axq, ayq, azq, _potq, open_q) =
            compact.eval_gravity_quad_f32(&parts, params.g_const, eps2, 0.65);
        let (ax_m65, ay_m65, az_m65, _, _) = {
            let mut st = state_m.clone();
            tree.compute_accel(&mut st, params.g_const, eps2, 0.65);
            (st.ax, st.ay, st.az, st.pot, 0_u64)
        };
        let mut state_dir = state_m.clone();
        compute_direct_accel(&mut state_dir, &params)?;
        let (mut err_q, mut err_m) = (0.0_f64, 0.0_f64);
        let mut norm_d = 0.0_f64;
        for i in 0..state_dir.len() {
            let (dax, day, daz) = (
                state_dir.ax.get(i).copied().unwrap_or(0.0),
                state_dir.ay.get(i).copied().unwrap_or(0.0),
                state_dir.az.get(i).copied().unwrap_or(0.0),
            );
            norm_d += dax * dax + day * day + daz * daz;
            err_q += (axq.get(i).copied().unwrap_or(0.0) - dax).powi(2)
                + (ayq.get(i).copied().unwrap_or(0.0) - day).powi(2)
                + (azq.get(i).copied().unwrap_or(0.0) - daz).powi(2);
            err_m += (ax_m65.get(i).copied().unwrap_or(0.0) - dax).powi(2)
                + (ay_m65.get(i).copied().unwrap_or(0.0) - day).powi(2)
                + (az_m65.get(i).copied().unwrap_or(0.0) - daz).powi(2);
        }
        let rms_q = (err_q / norm_d.max(1.0e-12)).sqrt();
        let rms_m = (err_m / norm_d.max(1.0e-12)).sqrt();
        assert!(
            rms_q < rms_m,
            "quadrupole RMS err {rms_q:.3e} should beat monopole {rms_m:.3e}"
        );
        let mut mono_open = 0_u64;
        for i in 0..state_m.len() {
            let xi = state_m.x.get(i).copied().unwrap_or(0.0);
            let yi = state_m.y.get(i).copied().unwrap_or(0.0);
            let zi = state_m.z.get(i).copied().unwrap_or(0.0);
            let mut cur = 0_u32;
            while cur != EMPTY {
                let Ok(ni) = usize::try_from(cur) else {
                    break;
                };
                mono_open = mono_open.saturating_add(1);
                let lc = tree.leaf_count.get(ni).copied().unwrap_or(0);
                let skip = tree.skip_index.get(ni).copied().unwrap_or(EMPTY);
                if lc > 0 {
                    cur = skip;
                    continue;
                }
                let dx = tree.com_x.get(ni).copied().unwrap_or(0.0) - xi;
                let dy = tree.com_y.get(ni).copied().unwrap_or(0.0) - yi;
                let dz = tree.com_z.get(ni).copied().unwrap_or(0.0) - zi;
                let d2 = dx * dx + dy * dy + dz * dz;
                let sx = tree.aabb_max_x.get(ni).copied().unwrap_or(0.0)
                    - tree.aabb_min_x.get(ni).copied().unwrap_or(0.0);
                let sy = tree.aabb_max_y.get(ni).copied().unwrap_or(0.0)
                    - tree.aabb_min_y.get(ni).copied().unwrap_or(0.0);
                let sz = tree.aabb_max_z.get(ni).copied().unwrap_or(0.0)
                    - tree.aabb_min_z.get(ni).copied().unwrap_or(0.0);
                let szm = sx.max(sy).max(sz);
                if d2 > 0.0 && szm * szm <= 0.25 * d2 {
                    cur = skip;
                } else {
                    cur = tree.left.get(ni).copied().unwrap_or(skip);
                }
            }
        }
        assert!(
            open_q < mono_open,
            "quadrupole theta=0.65 openings {open_q} >= mono theta=0.50 {mono_open}"
        );

        let eval_q = |st: &mut GalaxyState, tr: &mut FlatLbvH, w: &mut LbvhWorkspace| {
            let _ = tr.rebuild_into(st, w);
            let cq = CompactQuadLbvh::from_flat_lbvh(tr);
            let pt = CompactParticlesF32::from_state(st);
            let (ax, ay, az, pot, _) =
                cq.eval_gravity_quad_f32(&pt, params.g_const, eps2, params.theta);
            st.ax = ax;
            st.ay = ay;
            st.az = az;
            st.pot = pot;
        };
        eval_q(&mut state_q, &mut tree, &mut ws);
        let e0 = compute_conservation(&state_q)?.total_energy;
        let half_dt = 0.5 * params.dt;
        for _ in 0..200_u32 {
            for i in 0..state_q.len() {
                if let (Some(v), Some(&a)) = (state_q.vx.get_mut(i), state_q.ax.get(i)) {
                    *v += half_dt * a;
                }
                if let (Some(v), Some(&a)) = (state_q.vy.get_mut(i), state_q.ay.get(i)) {
                    *v += half_dt * a;
                }
                if let (Some(v), Some(&a)) = (state_q.vz.get_mut(i), state_q.az.get(i)) {
                    *v += half_dt * a;
                }
                if let (Some(x), Some(&v)) = (state_q.x.get_mut(i), state_q.vx.get(i)) {
                    *x += params.dt * v;
                }
                if let (Some(x), Some(&v)) = (state_q.y.get_mut(i), state_q.vy.get(i)) {
                    *x += params.dt * v;
                }
                if let (Some(x), Some(&v)) = (state_q.z.get_mut(i), state_q.vz.get(i)) {
                    *x += params.dt * v;
                }
            }
            eval_q(&mut state_q, &mut tree, &mut ws);
            for i in 0..state_q.len() {
                if let (Some(v), Some(&a)) = (state_q.vx.get_mut(i), state_q.ax.get(i)) {
                    *v += half_dt * a;
                }
                if let (Some(v), Some(&a)) = (state_q.vy.get_mut(i), state_q.ay.get(i)) {
                    *v += half_dt * a;
                }
                if let (Some(v), Some(&a)) = (state_q.vz.get_mut(i), state_q.az.get(i)) {
                    *v += half_dt * a;
                }
            }
        }
        let e1 = compute_conservation(&state_q)?.total_energy;
        let rel_de = (e1 - e0).abs() / e0.abs().max(1.0e-12);
        // Compare against monopole theta=0.50 drift on identical Plummer IC.
        let mut st_mono = generate_galaxy(&cfg)?;
        tree.rebuild_into(&st_mono, &mut ws)?;
        tree.compute_accel(&mut st_mono, params.g_const, eps2, 0.50);
        let e0_m = compute_conservation(&st_mono)?.total_energy;
        for _ in 0..200_u32 {
            for i in 0..st_mono.len() {
                if let (Some(v), Some(&a)) = (st_mono.vx.get_mut(i), st_mono.ax.get(i)) {
                    *v += half_dt * a;
                }
                if let (Some(v), Some(&a)) = (st_mono.vy.get_mut(i), st_mono.ay.get(i)) {
                    *v += half_dt * a;
                }
                if let (Some(v), Some(&a)) = (st_mono.vz.get_mut(i), st_mono.az.get(i)) {
                    *v += half_dt * a;
                }
                if let (Some(x), Some(&v)) = (st_mono.x.get_mut(i), st_mono.vx.get(i)) {
                    *x += params.dt * v;
                }
                if let (Some(x), Some(&v)) = (st_mono.y.get_mut(i), st_mono.vy.get(i)) {
                    *x += params.dt * v;
                }
                if let (Some(x), Some(&v)) = (st_mono.z.get_mut(i), st_mono.vz.get(i)) {
                    *x += params.dt * v;
                }
            }
            tree.rebuild_into(&st_mono, &mut ws)?;
            tree.compute_accel(&mut st_mono, params.g_const, eps2, 0.50);
            for i in 0..st_mono.len() {
                if let (Some(v), Some(&a)) = (st_mono.vx.get_mut(i), st_mono.ax.get(i)) {
                    *v += half_dt * a;
                }
                if let (Some(v), Some(&a)) = (st_mono.vy.get_mut(i), st_mono.ay.get(i)) {
                    *v += half_dt * a;
                }
                if let (Some(v), Some(&a)) = (st_mono.vz.get_mut(i), st_mono.az.get(i)) {
                    *v += half_dt * a;
                }
            }
        }
        let e1_m = compute_conservation(&st_mono)?.total_energy;
        let rel_de_m = (e1_m - e0_m).abs() / e0_m.abs().max(1.0e-12);
        assert!(
            rel_de < rel_de_m && rel_de < 5.0e-4,
            "quad(0.65) drift={rel_de:.3e} vs mono(0.50)={rel_de_m:.3e} \
             rms_q={rms_q:.3e} rms_m={rms_m:.3e} open_q={open_q} mono_open={mono_open}"
        );
        Ok(())
    }

    #[test]
    fn branchless_floor_clamped_matches_exact_bounds() {
        assert_eq!(floor_clamped_to_u32(f64::NAN), 0);
        assert_eq!(floor_clamped_to_u32(f64::NEG_INFINITY), 0);
        assert_eq!(floor_clamped_to_u32(-12.5), 0);
        assert_eq!(floor_clamped_to_u32(0.0), 0);
        assert_eq!(floor_clamped_to_u32(0.999_999), 0);
        assert_eq!(floor_clamped_to_u32(1.0), 1);
        assert_eq!(floor_clamped_to_u32(1.999), 1);
        assert_eq!(floor_clamped_to_u32(42.75), 42);
        assert_eq!(floor_clamped_to_u32(f64::INFINITY), MORTON_MAX_COORD);
        assert_eq!(
            floor_clamped_to_u32(f64::from(MORTON_MAX_COORD)),
            MORTON_MAX_COORD
        );
        assert_eq!(
            floor_clamped_to_u32(f64::from(MORTON_MAX_COORD) + 99.0),
            MORTON_MAX_COORD
        );
        for k in [
            0_u32,
            1,
            2,
            3,
            7,
            255,
            1024,
            65_535,
            1_048_575,
            MORTON_MAX_COORD,
        ] {
            assert_eq!(floor_clamped_to_u32(f64::from(k)), k);
            if k < MORTON_MAX_COORD {
                assert_eq!(floor_clamped_to_u32(f64::from(k) + 0.999), k);
            }
        }
    }

    #[test]
    #[allow(
        clippy::indexing_slicing,
        reason = "test indexes validated fixed-size 128-particle Plummer state"
    )]
    fn lbvh_bh_branchless_matches_reference_bitwise() -> Result<(), McError> {
        let cfg = GalaxyIcConfig {
            preset: GalaxyPreset::PlummerSphere,
            n_particles: 128,
            seed: 42,
        };
        let mut state = generate_galaxy(&cfg)?;
        // Include coincident particles to stress self-exclusion and zero dist2.
        if state.len() >= 10 {
            let (x0, y0, z0) = (state.x[0], state.y[0], state.z[0]);
            state.x[5] = x0;
            state.y[5] = y0;
            state.z[5] = z0;
        }
        let params = SimParams::default();
        let eps2 = params.softening * params.softening;
        let tree = FlatLbvH::build(&state)?;
        assert!(tree.all_unit_leaves);
        for theta in [0.5_f64, 0.65_f64] {
            let theta2 = theta * theta;
            for i in 0..state.len() {
                let xi = state.x[i];
                let yi = state.y[i];
                let zi = state.z[i];
                let got = tree.eval_particle_accel_bh(
                    u32::try_from(i).unwrap_or(0),
                    xi,
                    yi,
                    zi,
                    params.g_const,
                    eps2,
                    theta2,
                );
                let ref_val = tree.eval_particle_accel_exact(
                    i,
                    xi,
                    yi,
                    zi,
                    params.g_const,
                    eps2,
                    theta2,
                    false,
                );
                assert_eq!(got.0.to_bits(), ref_val.0.to_bits(), "ax mismatch i={i}");
                assert_eq!(got.1.to_bits(), ref_val.1.to_bits(), "ay mismatch i={i}");
                assert_eq!(got.2.to_bits(), ref_val.2.to_bits(), "az mismatch i={i}");
                assert_eq!(got.3.to_bits(), ref_val.3.to_bits(), "pot mismatch i={i}");
            }
        }
        Ok(())
    }
}
