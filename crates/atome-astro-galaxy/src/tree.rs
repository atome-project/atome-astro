// SPDX-License-Identifier: MIT

//! # Flat-array arena Barnes-Hut octree gravity solver
//!
//! Zero-`unsafe`, panic-free octree storing all nodes in a contiguous `Vec`
//! arena and leaf indices in a packed `order` vector. Construction uses an
//! in-place 8-way counting partition over a single reusable `scratch` buffer
//! with bottom-up monopole accumulation (`O(N)` per build level, zero
//! per-node heap allocations). Coincident particles beyond `MAX_DEPTH` safely
//! remain in a multi-particle leaf evaluated directly.

use atome_mc_kernel::error::McError;

use crate::types::{GalaxyState, SimParams};

// - constants and node layout section                                                - //

/// Sentinel index for absent child nodes in the flat arena.
const EMPTY: usize = usize::MAX;

/// Maximum octree subdivision depth before falling back to a multi-particle leaf.
const MAX_DEPTH: usize = 24;

/// Contiguous octree node storing aggregate monopole data and child indices.
#[derive(Debug, Clone)]
struct OctNode {
    /// Center of the cubic node along `x`.
    cx: f64,
    /// Center of the cubic node along `y`.
    cy: f64,
    /// Center of the cubic node along `z`.
    cz: f64,
    /// Half side length of the cubic node.
    half_size: f64,
    /// Total mass contained within this node.
    mass: f64,
    /// Center-of-mass `x` coordinate.
    com_x: f64,
    /// Center-of-mass `y` coordinate.
    com_y: f64,
    /// Center-of-mass `z` coordinate.
    com_z: f64,
    /// Arena indices of the eight octant children (`EMPTY` when absent).
    children: [usize; 8],
    /// Offset into `order` for leaf particles.
    start: usize,
    /// Number of particles stored in this leaf.
    count: usize,
    /// `true` when this node terminates traversal.
    is_leaf: bool,
}

/// Borrowed immutable view of particle positions and masses during build/query.
struct ParticleView<'a> {
    x: &'a [f64],
    y: &'a [f64],
    z: &'a [f64],
    mass: &'a [f64],
}

// - arena builder and traversal helpers section                                      - //

/// Mutable arena builder grouping buffers for recursive octree construction.
struct ArenaBuilder<'a> {
    nodes: &'a mut Vec<OctNode>,
    order: &'a mut [usize],
    scratch: &'a mut [usize],
    view: &'a ParticleView<'a>,
}

/// Builds octree nodes in-place into `nodes`/`order` using `scratch`.
fn build_tree_arena(
    nodes: &mut Vec<OctNode>,
    order: &mut Vec<usize>,
    scratch: &mut Vec<usize>,
    view: &ParticleView<'_>,
) {
    let n = view.x.len();
    nodes.clear();
    order.clear();
    scratch.clear();
    if n == 0 {
        return;
    }
    if nodes.capacity() < n.saturating_mul(2) {
        nodes.reserve(n.saturating_mul(2) - nodes.capacity());
    }
    order.extend(0..n);
    scratch.resize(n, 0);
    let (center, half_size) = bounding_cube(view.x, view.y, view.z);
    let mut builder = ArenaBuilder {
        nodes,
        order,
        scratch,
        view,
    };
    let _ = builder.build_node(center, half_size, 0, n, 0);
}

impl ArenaBuilder<'_> {
    /// Recursively partitions `order[start..end]` and builds monopoles bottom-up.
    fn build_node(
        &mut self,
        center: [f64; 3],
        half_size: f64,
        start: usize,
        end: usize,
        depth: usize,
    ) -> usize {
        let count = end.saturating_sub(start);
        let is_leaf = count <= 1 || depth >= MAX_DEPTH;
        let node_idx = self.nodes.len();

        if is_leaf {
            let (mass, com) = compute_leaf_monopole(self.view, self.order, start, end);
            self.nodes.push(OctNode {
                cx: center[0],
                cy: center[1],
                cz: center[2],
                half_size,
                mass,
                com_x: com[0],
                com_y: com[1],
                com_z: com[2],
                children: [EMPTY; 8],
                start,
                count,
                is_leaf: true,
            });
            return node_idx;
        }

        self.nodes.push(OctNode {
            cx: center[0],
            cy: center[1],
            cz: center[2],
            half_size,
            mass: 0.0,
            com_x: 0.0,
            com_y: 0.0,
            com_z: 0.0,
            children: [EMPTY; 8],
            start: 0,
            count: 0,
            is_leaf: false,
        });

        let offsets =
            partition_octants(self.order, self.scratch, start, end, self.view, center);
        let child_half = 0.5 * half_size;
        let mut child_ids = [EMPTY; 8];
        let mut total_m = 0.0_f64;
        let mut mx = 0.0_f64;
        let mut my = 0.0_f64;
        let mut mz = 0.0_f64;

        for oct in 0..8 {
            let c_start = offsets.get(oct).copied().unwrap_or(end);
            let c_end = offsets.get(oct + 1).copied().unwrap_or(end);
            if c_start >= c_end {
                continue;
            }
            let c_center = octant_center(center, child_half, oct);
            let child_idx =
                self.build_node(c_center, child_half, c_start, c_end, depth + 1);
            if let Some(slot) = child_ids.get_mut(oct) {
                *slot = child_idx;
            }
            if let Some(child) = self.nodes.get(child_idx) {
                total_m += child.mass;
                mx += child.mass * child.com_x;
                my += child.mass * child.com_y;
                mz += child.mass * child.com_z;
            }
        }

        if let Some(node) = self.nodes.get_mut(node_idx) {
            node.children = child_ids;
            node.mass = total_m;
            if total_m > 0.0 {
                let inv = 1.0 / total_m;
                node.com_x = mx * inv;
                node.com_y = my * inv;
                node.com_z = mz * inv;
            }
        }
        node_idx
    }
}

/// Counts and scatters `order[start..end]` into eight contiguous octant ranges.
fn partition_octants(
    order: &mut [usize],
    scratch: &mut [usize],
    start: usize,
    end: usize,
    view: &ParticleView<'_>,
    center: [f64; 3],
) -> [usize; 9] {
    let mut counts = [0_usize; 8];
    if let Some(src) = order.get(start..end) {
        for &p in src {
            let px = view.x.get(p).copied().unwrap_or(center[0]);
            let py = view.y.get(p).copied().unwrap_or(center[1]);
            let pz = view.z.get(p).copied().unwrap_or(center[2]);
            let oct = octant_index(px, py, pz, center);
            if let Some(c) = counts.get_mut(oct) {
                *c += 1;
            }
        }
    }
    let mut offsets = [start; 9];
    let mut running = start;
    for oct in 0..8 {
        if let Some(o) = offsets.get_mut(oct) {
            *o = running;
        }
        running += counts.get(oct).copied().unwrap_or(0);
    }
    if let Some(last) = offsets.get_mut(8) {
        *last = running;
    }

    let mut cursors = offsets;
    if let Some(src) = order.get(start..end) {
        for &p in src {
            let px = view.x.get(p).copied().unwrap_or(center[0]);
            let py = view.y.get(p).copied().unwrap_or(center[1]);
            let pz = view.z.get(p).copied().unwrap_or(center[2]);
            let oct = octant_index(px, py, pz, center);
            if let Some(cur) = cursors.get_mut(oct) {
                let pos = *cur;
                *cur += 1;
                if let Some(dst) = scratch.get_mut(pos) {
                    *dst = p;
                }
            }
        }
    }
    if let (Some(dst), Some(src)) = (order.get_mut(start..end), scratch.get(start..end)) {
        dst.copy_from_slice(src);
    }
    offsets
}

/// Accumulates direct softened monopole interactions from one leaf node.
fn eval_leaf_accel(
    view: &ParticleView<'_>,
    order: &[usize],
    target: usize,
    pos: [f64; 3],
    node: &OctNode,
    force: (f64, f64),
    acc: &mut [f64; 4],
) {
    let (g, eps2) = force;
    let end = node.start.saturating_add(node.count);
    let Some(leaf_slice) = order.get(node.start..end) else {
        return;
    };
    for &j in leaf_slice {
        if j == target {
            continue;
        }
        let (Some(&xj), Some(&yj), Some(&zj), Some(&mj)) = (
            view.x.get(j),
            view.y.get(j),
            view.z.get(j),
            view.mass.get(j),
        ) else {
            continue;
        };
        let dx = xj - pos[0];
        let dy = yj - pos[1];
        let dz = zj - pos[2];
        let r2 = dx * dx + dy * dy + dz * dz + eps2;
        let inv_r = 1.0 / r2.sqrt();
        let inv_r3 = inv_r * inv_r * inv_r;
        let gm = g * mj;
        let s = gm * inv_r3;
        acc[0] += s * dx;
        acc[1] += s * dy;
        acc[2] += s * dz;
        acc[3] -= gm * inv_r;
    }
}

/// Evaluates accelerations/potentials for all particles against a built arena.
fn eval_arena_accel(
    nodes: &[OctNode],
    order: &[usize],
    stack: &mut Vec<usize>,
    state: &mut GalaxyState,
    params: &SimParams,
) {
    if nodes.is_empty() {
        return;
    }
    let eps2 = params.softening * params.softening;
    let g = params.g_const;
    let theta2 = params.theta * params.theta;
    let force_exact = params.theta <= 0.0;
    let n = state.x.len();

    let view = ParticleView {
        x: &state.x,
        y: &state.y,
        z: &state.z,
        mass: &state.mass,
    };
    let ax_out = &mut state.ax;
    let ay_out = &mut state.ay;
    let az_out = &mut state.az;
    let pot_out = &mut state.pot;

    for i in 0..n {
        let (Some(&xi), Some(&yi), Some(&zi)) =
            (view.x.get(i), view.y.get(i), view.z.get(i))
        else {
            break;
        };
        let pos = [xi, yi, zi];
        let mut acc = [0.0_f64; 4];
        stack.clear();
        stack.push(0);

        while let Some(node_idx) = stack.pop() {
            let Some(node) = nodes.get(node_idx) else {
                continue;
            };
            if node.is_leaf {
                eval_leaf_accel(&view, order, i, pos, node, (g, eps2), &mut acc);
                continue;
            }
            let dx = node.com_x - xi;
            let dy = node.com_y - yi;
            let dz = node.com_z - zi;
            let dist2 = dx * dx + dy * dy + dz * dz;
            let size = 2.0 * node.half_size;
            let size_sq = size * size;
            let accept = !force_exact
                && dist2 > 0.0
                && size_sq <= theta2 * dist2
                && !point_in_cube(xi, yi, zi, node);

            if accept {
                let r2 = dist2 + eps2;
                let inv_r = 1.0 / r2.sqrt();
                let inv_r3 = inv_r * inv_r * inv_r;
                let gm = g * node.mass;
                let s = gm * inv_r3;
                acc[0] += s * dx;
                acc[1] += s * dy;
                acc[2] += s * dz;
                acc[3] -= gm * inv_r;
            } else {
                for &child in &node.children {
                    if child != EMPTY {
                        stack.push(child);
                    }
                }
            }
        }
        if let Some(dst) = ax_out.get_mut(i) {
            *dst = acc[0];
        }
        if let Some(dst) = ay_out.get_mut(i) {
            *dst = acc[1];
        }
        if let Some(dst) = az_out.get_mut(i) {
            *dst = acc[2];
        }
        if let Some(dst) = pot_out.get_mut(i) {
            *dst = acc[3];
        }
    }
}

// - reusable workspace section                                                       - //

/// Reusable Barnes-Hut octree buffers eliminating per-step heap allocations.
#[derive(Debug, Clone, Default)]
pub struct BarnesHutWorkspace {
    /// Arena of octree nodes reused across rebuilds.
    nodes: Vec<OctNode>,
    /// Packed particle indices referenced by leaf nodes.
    order: Vec<usize>,
    /// Reusable counting-partition scratch buffer of length `N`.
    scratch: Vec<usize>,
    /// Reusable iterative traversal stack.
    stack: Vec<usize>,
    /// Particle count captured by the most recent [`Self::build_from_state`].
    particle_count: usize,
}

impl BarnesHutWorkspace {
    /// Creates an empty reusable Barnes-Hut workspace.
    #[must_use]
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            order: Vec::new(),
            scratch: Vec::new(),
            stack: Vec::with_capacity(128),
            particle_count: 0,
        }
    }

    /// Rebuilds the octree in-place from validated `state` without cloning.
    pub(crate) fn build_validated(&mut self, state: &GalaxyState) {
        let view = ParticleView {
            x: &state.x,
            y: &state.y,
            z: &state.z,
            mass: &state.mass,
        };
        build_tree_arena(&mut self.nodes, &mut self.order, &mut self.scratch, &view);
        self.particle_count = state.len();
    }

    /// Evaluates accelerations against the current arena without re-validating.
    pub(crate) fn compute_accel_validated(
        &mut self,
        state: &mut GalaxyState,
        params: &SimParams,
    ) {
        eval_arena_accel(&self.nodes, &self.order, &mut self.stack, state, params);
    }

    /// Rebuilds the octree in-place from `state` without cloning particle arrays.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Geometry`] when `state` fails validation.
    pub fn build_from_state(&mut self, state: &GalaxyState) -> Result<(), McError> {
        state.validate()?;
        self.build_validated(state);
        Ok(())
    }

    /// Evaluates accelerations and potentials using this workspace's built tree.
    ///
    /// Assumes `state` positions and masses have not been modified since the
    /// preceding [`Self::build_from_state`] call.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Geometry`] when `state` or `params` fail validation
    /// or when `state.len()` differs from the built tree.
    pub fn compute_accel(
        &mut self,
        state: &mut GalaxyState,
        params: &SimParams,
    ) -> Result<(), McError> {
        state.validate()?;
        params.validate()?;
        if state.len() != self.particle_count {
            return Err(McError::Geometry(
                "Barnes-Hut workspace particle count mismatch".into(),
            ));
        }
        self.compute_accel_validated(state, params);
        Ok(())
    }
}

// - owned octree wrapper section                                                     - //

/// Self-contained flat-array arena Barnes-Hut octree with snapshotted sources.
#[derive(Debug, Clone)]
pub struct BarnesHutTree {
    /// Arena of all octree nodes; index `0` is the root when non-empty.
    nodes: Vec<OctNode>,
    /// Packed particle indices referenced by leaf nodes.
    order: Vec<usize>,
    /// Snapshot of particle `x` coordinates used during evaluation.
    px: Vec<f64>,
    /// Snapshot of particle `y` coordinates used during evaluation.
    py: Vec<f64>,
    /// Snapshot of particle `z` coordinates used during evaluation.
    pz: Vec<f64>,
    /// Snapshot of particle masses used during evaluation.
    pm: Vec<f64>,
}

impl BarnesHutTree {
    /// Builds a Barnes-Hut octree from the current positions and masses.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Geometry`] when `state` fails validation.
    pub fn build(state: &GalaxyState) -> Result<Self, McError> {
        state.validate()?;
        let mut nodes = Vec::new();
        let mut order = Vec::new();
        let mut scratch = Vec::new();
        let view = ParticleView {
            x: &state.x,
            y: &state.y,
            z: &state.z,
            mass: &state.mass,
        };
        build_tree_arena(&mut nodes, &mut order, &mut scratch, &view);
        Ok(Self {
            nodes,
            order,
            px: state.x.clone(),
            py: state.y.clone(),
            pz: state.z.clone(),
            pm: state.mass.clone(),
        })
    }

    /// Evaluates accelerations and potentials for `state` using this tree.
    ///
    /// When `params.theta <= 0.0`, every internal node is opened so leaf
    /// interactions reproduce exact softened gravity (up to summation order).
    ///
    /// # Errors
    ///
    /// Returns [`McError::Geometry`] when `state` or `params` fail validation
    /// or when `state.len()` differs from the built tree.
    pub fn compute_accel(
        &self,
        state: &mut GalaxyState,
        params: &SimParams,
    ) -> Result<(), McError> {
        state.validate()?;
        params.validate()?;
        let n = state.len();
        if n != self.px.len() {
            return Err(McError::Geometry(
                "Barnes-Hut tree particle count mismatch".into(),
            ));
        }
        if self.nodes.is_empty() {
            return Ok(());
        }
        let view = ParticleView {
            x: &self.px,
            y: &self.py,
            z: &self.pz,
            mass: &self.pm,
        };
        let eps2 = params.softening * params.softening;
        let g = params.g_const;
        let theta2 = params.theta * params.theta;
        let force_exact = params.theta <= 0.0;
        let mut stack = Vec::with_capacity(128);

        for i in 0..n {
            let (Some(&xi), Some(&yi), Some(&zi)) =
                (state.x.get(i), state.y.get(i), state.z.get(i))
            else {
                break;
            };
            let pos = [xi, yi, zi];
            let mut acc = [0.0_f64; 4];
            stack.clear();
            stack.push(0);

            while let Some(node_idx) = stack.pop() {
                let Some(node) = self.nodes.get(node_idx) else {
                    continue;
                };
                if node.is_leaf {
                    eval_leaf_accel(
                        &view,
                        &self.order,
                        i,
                        pos,
                        node,
                        (g, eps2),
                        &mut acc,
                    );
                    continue;
                }
                let dx = node.com_x - xi;
                let dy = node.com_y - yi;
                let dz = node.com_z - zi;
                let dist2 = dx * dx + dy * dy + dz * dz;
                let size = 2.0 * node.half_size;
                let size_sq = size * size;
                let accept = !force_exact
                    && dist2 > 0.0
                    && size_sq <= theta2 * dist2
                    && !point_in_cube(xi, yi, zi, node);

                if accept {
                    let r2 = dist2 + eps2;
                    let inv_r = 1.0 / r2.sqrt();
                    let inv_r3 = inv_r * inv_r * inv_r;
                    let gm = g * node.mass;
                    let s = gm * inv_r3;
                    acc[0] += s * dx;
                    acc[1] += s * dy;
                    acc[2] += s * dz;
                    acc[3] -= gm * inv_r;
                } else {
                    for &child in &node.children {
                        if child != EMPTY {
                            stack.push(child);
                        }
                    }
                }
            }
            if let Some(dst) = state.ax.get_mut(i) {
                *dst = acc[0];
            }
            if let Some(dst) = state.ay.get_mut(i) {
                *dst = acc[1];
            }
            if let Some(dst) = state.az.get_mut(i) {
                *dst = acc[2];
            }
            if let Some(dst) = state.pot.get_mut(i) {
                *dst = acc[3];
            }
        }
        Ok(())
    }
}

// - geometry helpers section                                                         - //

/// Computes a cubic bounding box containing all particles with slight padding.
fn bounding_cube(x: &[f64], y: &[f64], z: &[f64]) -> ([f64; 3], f64) {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut min_z = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut max_z = f64::NEG_INFINITY;
    for ((&vx, &vy), &vz) in x.iter().zip(y.iter()).zip(z.iter()) {
        min_x = min_x.min(vx);
        min_y = min_y.min(vy);
        min_z = min_z.min(vz);
        max_x = max_x.max(vx);
        max_y = max_y.max(vy);
        max_z = max_z.max(vz);
    }
    let cx = f64::midpoint(min_x, max_x);
    let cy = f64::midpoint(min_y, max_y);
    let cz = f64::midpoint(min_z, max_z);
    let span = (max_x - min_x).max(max_y - min_y).max(max_z - min_z);
    let half = (0.5 * span * 1.01).max(1.0e-3);
    ([cx, cy, cz], half)
}

/// Computes total mass and center of mass for a leaf's particle index range.
fn compute_leaf_monopole(
    view: &ParticleView<'_>,
    order: &[usize],
    start: usize,
    end: usize,
) -> (f64, [f64; 3]) {
    let mut mass = 0.0_f64;
    let mut mx = 0.0_f64;
    let mut my = 0.0_f64;
    let mut mz = 0.0_f64;
    if let Some(indices) = order.get(start..end) {
        for &p in indices {
            let (Some(&x), Some(&y), Some(&z), Some(&m)) = (
                view.x.get(p),
                view.y.get(p),
                view.z.get(p),
                view.mass.get(p),
            ) else {
                continue;
            };
            mass += m;
            mx += m * x;
            my += m * y;
            mz += m * z;
        }
    }
    if mass > 0.0 {
        let inv = 1.0 / mass;
        (mass, [mx * inv, my * inv, mz * inv])
    } else {
        (0.0, [0.0, 0.0, 0.0])
    }
}

/// Returns the child octant bitmask (`0..8`) for position `(x, y, z)`.
fn octant_index(x: f64, y: f64, z: f64, center: [f64; 3]) -> usize {
    let bx = usize::from(x >= center[0]);
    let by = usize::from(y >= center[1]);
    let bz = usize::from(z >= center[2]);
    bx | (by << 1) | (bz << 2)
}

/// Computes the center of child octant `oct` with half side `child_half`.
fn octant_center(center: [f64; 3], child_half: f64, oct: usize) -> [f64; 3] {
    let dx = if (oct & 1) == 0 {
        -child_half
    } else {
        child_half
    };
    let dy = if (oct & 2) == 0 {
        -child_half
    } else {
        child_half
    };
    let dz = if (oct & 4) == 0 {
        -child_half
    } else {
        child_half
    };
    [center[0] + dx, center[1] + dy, center[2] + dz]
}

/// Returns `true` when `(x, y, z)` lies inside `node`'s cubic bounds.
fn point_in_cube(x: f64, y: f64, z: f64, node: &OctNode) -> bool {
    (x - node.cx).abs() <= node.half_size
        && (y - node.cy).abs() <= node.half_size
        && (z - node.cz).abs() <= node.half_size
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gravity::compute_direct_accel;
    use crate::ic::{GalaxyIcConfig, GalaxyPreset, generate_galaxy};
    use crate::integrator::{advance_steps, initialize_accel};
    use crate::types::SolverKind;

    #[test]
    fn tree_theta_zero_matches_direct_accel() -> Result<(), McError> {
        let cfg = GalaxyIcConfig {
            preset: GalaxyPreset::PlummerSphere,
            n_particles: 96,
            seed: 17,
        };
        let mut direct = generate_galaxy(&cfg)?;
        let mut tree_state = direct.clone();
        let params = SimParams {
            theta: 0.0,
            ..SimParams::default()
        };
        compute_direct_accel(&mut direct, &params)?;
        let tree = BarnesHutTree::build(&tree_state)?;
        tree.compute_accel(&mut tree_state, &params)?;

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
        assert!(max_rel < 1.0e-12, "max relative error too large: {max_rel}");
        Ok(())
    }

    #[test]
    fn tree_theta_half_agrees_within_two_percent() -> Result<(), McError> {
        let cfg = GalaxyIcConfig {
            preset: GalaxyPreset::PlummerSphere,
            n_particles: 256,
            seed: 29,
        };
        let mut direct = generate_galaxy(&cfg)?;
        let mut tree_state = direct.clone();
        let params = SimParams {
            theta: 0.5,
            ..SimParams::default()
        };
        compute_direct_accel(&mut direct, &params)?;
        let tree = BarnesHutTree::build(&tree_state)?;
        tree.compute_accel(&mut tree_state, &params)?;

        let mut sum_sq = 0.0_f64;
        let mut count = 0_u32;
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
            let rel = err / mag;
            sum_sq += rel * rel;
            count = count.saturating_add(1);
        }
        let rms = (sum_sq / f64::from(count.max(1))).sqrt();
        assert!(rms < 0.02, "RMS relative error exceeded 2%: {rms}");
        Ok(())
    }

    #[test]
    fn workspace_reuse_matches_fresh_tree_at_zero_ulp() -> Result<(), McError> {
        let cfg = GalaxyIcConfig {
            preset: GalaxyPreset::IsolatedSpiral,
            n_particles: 128,
            seed: 88,
        };
        let params = SimParams::default();
        let mut ws_state = generate_galaxy(&cfg)?;
        let mut fresh_state = ws_state.clone();

        initialize_accel(&mut ws_state, &params, SolverKind::Tree)?;
        initialize_accel(&mut fresh_state, &params, SolverKind::Tree)?;

        // Evolve both by 6 steps: advance_steps reuses one workspace; loop builds fresh.
        let _ = advance_steps(&mut ws_state, &params, SolverKind::Tree, 6)?;
        for _ in 0..6 {
            let dt = params.dt;
            let half = 0.5 * dt;
            for i in 0..fresh_state.len() {
                if let (Some(vx), Some(&ax)) =
                    (fresh_state.vx.get_mut(i), fresh_state.ax.get(i))
                {
                    *vx += half * ax;
                }
                if let (Some(vy), Some(&ay)) =
                    (fresh_state.vy.get_mut(i), fresh_state.ay.get(i))
                {
                    *vy += half * ay;
                }
                if let (Some(vz), Some(&az)) =
                    (fresh_state.vz.get_mut(i), fresh_state.az.get(i))
                {
                    *vz += half * az;
                }
                if let (Some(x), Some(&vx)) =
                    (fresh_state.x.get_mut(i), fresh_state.vx.get(i))
                {
                    *x += dt * vx;
                }
                if let (Some(y), Some(&vy)) =
                    (fresh_state.y.get_mut(i), fresh_state.vy.get(i))
                {
                    *y += dt * vy;
                }
                if let (Some(z), Some(&vz)) =
                    (fresh_state.z.get_mut(i), fresh_state.vz.get(i))
                {
                    *z += dt * vz;
                }
            }
            let tree = BarnesHutTree::build(&fresh_state)?;
            tree.compute_accel(&mut fresh_state, &params)?;
            for i in 0..fresh_state.len() {
                if let (Some(vx), Some(&ax)) =
                    (fresh_state.vx.get_mut(i), fresh_state.ax.get(i))
                {
                    *vx += half * ax;
                }
                if let (Some(vy), Some(&ay)) =
                    (fresh_state.vy.get_mut(i), fresh_state.ay.get(i))
                {
                    *vy += half * ay;
                }
                if let (Some(vz), Some(&az)) =
                    (fresh_state.vz.get_mut(i), fresh_state.az.get(i))
                {
                    *vz += half * az;
                }
            }
            fresh_state.time += dt;
        }

        for i in 0..ws_state.len() {
            assert_eq!(
                ws_state.x.get(i).copied().map(f64::to_bits),
                fresh_state.x.get(i).copied().map(f64::to_bits)
            );
            assert_eq!(
                ws_state.ax.get(i).copied().map(f64::to_bits),
                fresh_state.ax.get(i).copied().map(f64::to_bits)
            );
            assert_eq!(
                ws_state.pot.get(i).copied().map(f64::to_bits),
                fresh_state.pot.get(i).copied().map(f64::to_bits)
            );
        }
        Ok(())
    }

    #[test]
    fn tree_handles_coincident_particles_without_panic() -> Result<(), McError> {
        let mut state = GalaxyState {
            x: vec![0.0, 0.0, 0.0, 1.0],
            y: vec![0.0, 0.0, 0.0, 0.0],
            z: vec![0.0, 0.0, 0.0, 0.0],
            vx: vec![0.0; 4],
            vy: vec![0.0; 4],
            vz: vec![0.0; 4],
            ax: vec![0.0; 4],
            ay: vec![0.0; 4],
            az: vec![0.0; 4],
            pot: vec![0.0; 4],
            mass: vec![1.0; 4],
            kind: vec![crate::types::ParticleKind::DiskStar; 4],
            temp_k: vec![6_000.0; 4],
            lum: vec![1.0; 4],
            time: 0.0,
        };
        let params = SimParams::default();
        let tree = BarnesHutTree::build(&state)?;
        tree.compute_accel(&mut state, &params)?;
        state.validate()?;
        assert!(state.ax.first().copied().unwrap_or(0.0) > 0.0);
        Ok(())
    }
}
