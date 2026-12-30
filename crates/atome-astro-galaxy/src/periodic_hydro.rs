// SPDX-License-Identifier: MIT

//! # Periodic-box SPH hydrodynamics validation suite (`v0.3.1+` gates)
//!
//! Zero-`unsafe`, deterministic periodic-boundary infrastructure for the
//! quantitative verification gates tracked in `doc/ASTRO_V030_PLAN.md`:
//!
//! - **3D Sod shock tube**: `L1` density & pressure error `< 2.5%` vs. the
//!   exact Riemann solution on a periodic box.
//! - **3D Sedov-Taylor point blast**: shock radius `R(t) ~ t^(2/5)` within
//!   `3%` on a periodic high-`N` grid.
//!
//! Provides loop-free minimum-image primitives, exact periodic interval AABB
//! distances, the exact Sod Riemann solver, the Sedov-Taylor self-similar
//! radius, a direct `O(N^2)` reference density gather, and a stackless LBVH
//! periodic density gather matching the direct reference.

use crate::lbvh::{EMPTY, FlatLbvH};
use crate::sph::{balsara_factor, deterministic_cbrt_pos, wendland_c2, wendland_c2_grad};
use crate::types::{GalaxyState, GasState, ParticleKind, SphParams};

// - periodic distance section                                                        - //

/// Applies the minimum-image convention to a single displacement in `O(1)`.
///
/// Returns `0.0` for non-finite inputs or non-positive `box_size`.
#[inline]
#[must_use]
pub fn minimum_image(d: f64, box_size: f64) -> f64 {
    if !d.is_finite() || !box_size.is_finite() || box_size <= 0.0 {
        return 0.0;
    }
    let q = (d / box_size).round();
    if !q.is_finite() {
        return 0.0;
    }
    d - box_size * q
}

/// Wraps a coordinate into the periodic box `[-box_size/2, box_size/2)`.
///
/// Returns `0.0` for non-finite inputs or non-positive `box_size`.
#[inline]
#[must_use]
pub fn wrap_coord(x: f64, box_size: f64) -> f64 {
    if !x.is_finite() || !box_size.is_finite() || box_size <= 0.0 {
        return 0.0;
    }
    let r = minimum_image(x, box_size);
    let half = 0.5 * box_size;
    if r >= half {
        r - box_size
    } else if r < -half {
        r + box_size
    } else {
        r
    }
}

/// Minimum-image displacement `(rx, ry, rz)` from `j` to `i` on a periodic box.
#[inline]
#[must_use]
pub fn periodic_displacement(
    xi: f64,
    yi: f64,
    zi: f64,
    xj: f64,
    yj: f64,
    zj: f64,
    box_size: f64,
) -> (f64, f64, f64) {
    (
        minimum_image(xi - xj, box_size),
        minimum_image(yi - yj, box_size),
        minimum_image(zi - zj, box_size),
    )
}

/// Exact 1D shortest periodic distance from point `p` to interval `[lo, hi]`.
#[inline]
fn periodic_interval_dist(p: f64, lo: f64, hi: f64, box_size: f64) -> f64 {
    if !p.is_finite() || !lo.is_finite() || !hi.is_finite() || box_size <= 0.0 {
        return 0.0;
    }
    let span = hi - lo;
    if span >= box_size {
        return 0.0;
    }
    let center = f64::midpoint(lo, hi);
    let half_w = 0.5 * span.max(0.0);
    (minimum_image(p - center, box_size).abs() - half_w).max(0.0)
}

/// Minimum-image squared distance from a point to an axis-aligned box.
///
/// Exact across periodic wraparound boundaries for any interval `[min, max]`.
#[expect(
    clippy::too_many_arguments,
    reason = "matches flat SoA AABB layout of lbvh.rs node arrays"
)]
#[must_use]
pub fn periodic_aabb_dist2(
    px: f64,
    py: f64,
    pz: f64,
    min_x: f64,
    min_y: f64,
    min_z: f64,
    max_x: f64,
    max_y: f64,
    max_z: f64,
    box_size: f64,
) -> f64 {
    let dx = periodic_interval_dist(px, min_x, max_x, box_size);
    let dy = periodic_interval_dist(py, min_y, max_y, box_size);
    let dz = periodic_interval_dist(pz, min_z, max_z, box_size);
    dx * dx + dy * dy + dz * dz
}

// - periodic sph density section                                                     - //

/// Result of a periodic density gather at smoothing length `h`.
#[derive(Debug, Clone, Copy)]
pub struct PeriodicDensityGather {
    /// SPH mass density estimate.
    pub rho: f64,
    /// Velocity divergence sum (unnormalized).
    pub div_v: f64,
    /// Curl x-component sum (unnormalized).
    pub curl_x: f64,
    /// Curl y-component sum (unnormalized).
    pub curl_y: f64,
    /// Curl z-component sum (unnormalized).
    pub curl_z: f64,
    /// Effective neighbor count (including self).
    pub n_ngb: f64,
}

/// Direct `O(N^2)` periodic density gather at particle `i` with smoothing `h`.
///
/// Serves as the exact reference for the stackless LBVH periodic gather path.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat SoA arguments of galaxy_sph_density_h CUDA kernel"
)]
#[must_use]
pub fn periodic_gather_density_at_h(
    i: usize,
    xi: f64,
    yi: f64,
    zi: f64,
    vxi: f64,
    vyi: f64,
    vzi: f64,
    mi: f64,
    h: f64,
    state: &GalaxyState,
    box_size: f64,
) -> PeriodicDensityGather {
    let search_r = 2.0 * h;
    let search_r2 = search_r * search_r;
    let mut rho = mi * wendland_c2(0.0, h);
    let mut div_v_sum = 0.0_f64;
    let mut cx = 0.0_f64;
    let mut cy = 0.0_f64;
    let mut cz = 0.0_f64;
    let mut ngb_w = 1.0_f64;

    for j in 0..state.len() {
        if j == i || state.kind.get(j).copied() != Some(ParticleKind::GasNebula) {
            continue;
        }
        let (Some(&xj), Some(&yj), Some(&zj), Some(&mj)) = (
            state.x.get(j),
            state.y.get(j),
            state.z.get(j),
            state.mass.get(j),
        ) else {
            continue;
        };
        let (rx, ry, rz) = periodic_displacement(xi, yi, zi, xj, yj, zj, box_size);
        let r2 = rx * rx + ry * ry + rz * rz;
        if r2 >= search_r2 || r2 <= 0.0 {
            continue;
        }
        let r = r2.sqrt();
        let q = r / h;
        let w = wendland_c2(q, h);
        let dw_dr = wendland_c2_grad(q, h);
        rho += mj * w;
        ngb_w += 1.0;

        let (Some(&vxj), Some(&vyj), Some(&vzj)) =
            (state.vx.get(j), state.vy.get(j), state.vz.get(j))
        else {
            continue;
        };
        let vx_rel = vxi - vxj;
        let vy_rel = vyi - vyj;
        let vz_rel = vzi - vzj;
        let dw_inv_r = dw_dr / r;
        let v_dot_r = vx_rel * rx + vy_rel * ry + vz_rel * rz;
        div_v_sum -= mj * v_dot_r * dw_inv_r;
        cx += mj * (vy_rel * rz - vz_rel * ry) * dw_inv_r;
        cy += mj * (vz_rel * rx - vx_rel * rz) * dw_inv_r;
        cz += mj * (vx_rel * ry - vy_rel * rx) * dw_inv_r;
    }

    PeriodicDensityGather {
        rho,
        div_v: div_v_sum,
        curl_x: cx,
        curl_y: cy,
        curl_z: cz,
        n_ngb: ngb_w,
    }
}

/// Stackless LBVH periodic density gather matching
/// [`periodic_gather_density_at_h`] with periodic AABB pruning.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat SoA arguments of galaxy_sph_density_h CUDA kernel"
)]
#[must_use]
pub fn periodic_lbvh_gather_density_at_h(
    i: usize,
    xi: f64,
    yi: f64,
    zi: f64,
    vxi: f64,
    vyi: f64,
    vzi: f64,
    mi: f64,
    h: f64,
    state: &GalaxyState,
    tree: &FlatLbvH,
    box_size: f64,
) -> PeriodicDensityGather {
    let search_r = 2.0 * h;
    let search_r2 = search_r * search_r;
    let mut rho = mi * wendland_c2(0.0, h);
    let mut div_v_sum = 0.0_f64;
    let mut cx = 0.0_f64;
    let mut cy = 0.0_f64;
    let mut cz = 0.0_f64;
    let mut ngb_w = 1.0_f64;

    let n_nodes = tree.left.len();
    let mut cur = 0_usize;
    while cur < n_nodes {
        let min_x = tree.aabb_min_x.get(cur).copied().unwrap_or(0.0);
        let min_y = tree.aabb_min_y.get(cur).copied().unwrap_or(0.0);
        let min_z = tree.aabb_min_z.get(cur).copied().unwrap_or(0.0);
        let max_x = tree.aabb_max_x.get(cur).copied().unwrap_or(0.0);
        let max_y = tree.aabb_max_y.get(cur).copied().unwrap_or(0.0);
        let max_z = tree.aabb_max_z.get(cur).copied().unwrap_or(0.0);
        let skip = tree.skip_index.get(cur).copied().unwrap_or(EMPTY);

        let d2_box = periodic_aabb_dist2(
            xi, yi, zi, min_x, min_y, min_z, max_x, max_y, max_z, box_size,
        );
        if d2_box >= search_r2 {
            if skip == EMPTY {
                break;
            }
            cur = usize::try_from(skip).unwrap_or(n_nodes);
            continue;
        }

        let lc = tree.left.get(cur).copied().unwrap_or(EMPTY);
        if lc == EMPTY {
            let ls = tree.leaf_start.get(cur).copied().unwrap_or(0);
            let cnt = tree.leaf_count.get(cur).copied().unwrap_or(0);
            if let (Ok(start), Ok(count)) = (usize::try_from(ls), usize::try_from(cnt)) {
                for slot in start..start.saturating_add(count) {
                    let Some(j_u32) = tree.sorted_indices.get(slot).copied() else {
                        continue;
                    };
                    let Ok(j) = usize::try_from(j_u32) else {
                        continue;
                    };
                    if j == i
                        || state.kind.get(j).copied() != Some(ParticleKind::GasNebula)
                    {
                        continue;
                    }
                    let (Some(&xj), Some(&yj), Some(&zj), Some(&mj)) = (
                        state.x.get(j),
                        state.y.get(j),
                        state.z.get(j),
                        state.mass.get(j),
                    ) else {
                        continue;
                    };
                    let (rx, ry, rz) =
                        periodic_displacement(xi, yi, zi, xj, yj, zj, box_size);
                    let r2 = rx * rx + ry * ry + rz * rz;
                    if r2 >= search_r2 || r2 <= 0.0 {
                        continue;
                    }
                    let r = r2.sqrt();
                    let q = r / h;
                    let w = wendland_c2(q, h);
                    let dw_dr = wendland_c2_grad(q, h);
                    rho += mj * w;
                    ngb_w += 1.0;

                    let (Some(&vxj), Some(&vyj), Some(&vzj)) =
                        (state.vx.get(j), state.vy.get(j), state.vz.get(j))
                    else {
                        continue;
                    };
                    let vx_rel = vxi - vxj;
                    let vy_rel = vyi - vyj;
                    let vz_rel = vzi - vzj;
                    let dw_inv_r = dw_dr / r;
                    let v_dot_r = vx_rel * rx + vy_rel * ry + vz_rel * rz;
                    div_v_sum -= mj * v_dot_r * dw_inv_r;
                    cx += mj * (vy_rel * rz - vz_rel * ry) * dw_inv_r;
                    cy += mj * (vz_rel * rx - vx_rel * rz) * dw_inv_r;
                    cz += mj * (vx_rel * ry - vy_rel * rx) * dw_inv_r;
                }
            }
            if skip == EMPTY {
                break;
            }
            cur = usize::try_from(skip).unwrap_or(n_nodes);
        } else {
            cur = cur.saturating_add(1);
        }
    }

    PeriodicDensityGather {
        rho,
        div_v: div_v_sum,
        curl_x: cx,
        curl_y: cy,
        curl_z: cz,
        n_ngb: ngb_w,
    }
}

// - sod shock tube exact riemann section                                             - //

/// Exact 1D Riemann solution for the Sod shock tube (`gamma = 1.4`).
///
/// Returns `(rho, P, vx)` at position `x` and time `t` for the canonical Sod
/// initial conditions (`rho_L=1, P_L=1, rho_R=0.125, P_R=0.1`, `u=0`).
/// Uses Newton-Raphson for the star-region pressure `p_star`.
#[must_use]
pub fn sod_exact_riemann_full(x: f64, t: f64) -> (f64, f64, f64) {
    let gamma = 1.4_f64;
    let (rho_l, p_l, u_l) = (1.0_f64, 1.0_f64, 0.0_f64);
    let (rho_r, p_r, u_r) = (0.125_f64, 0.1_f64, 0.0_f64);

    if t <= 0.0 {
        return if x < 0.0 {
            (rho_l, p_l, u_l)
        } else {
            (rho_r, p_r, u_r)
        };
    }

    let c_l = (gamma * p_l / rho_l).sqrt();
    let c_r = (gamma * p_r / rho_r).sqrt();
    let g1 = (gamma - 1.0) / (2.0 * gamma);
    let g2 = (gamma + 1.0) / (2.0 * gamma);
    let g3 = 2.0 * gamma / (gamma - 1.0);
    let g4 = 2.0 / (gamma - 1.0);
    let g5 = 2.0 / (gamma + 1.0);
    let g6 = (gamma - 1.0) / (gamma + 1.0);

    let fk = |p: f64, rho: f64, pk: f64, ck: f64| -> (f64, f64) {
        if p <= pk {
            let pr = p / pk;
            let f = g4 * ck * (pr.ln() * g1).exp_m1();
            let df = (1.0 / (rho * ck)) * (pr.ln() * (-g2)).exp();
            (f, df)
        } else {
            let a = g5 / rho;
            let b = g6 * pk;
            let sq = (a / (b + p)).sqrt();
            let f = (p - pk) * sq;
            let df = (1.0 - 0.5 * (p - pk) / (b + p)) * sq;
            (f, df)
        }
    };
    let mut p_star = 0.3_f64;
    for _ in 0..30_u32 {
        let (fl, dfl) = fk(p_star, rho_l, p_l, c_l);
        let (fr, dfr) = fk(p_star, rho_r, p_r, c_r);
        let dp = (fl + fr + (u_r - u_l)) / (dfl + dfr);
        p_star = (p_star - dp).max(1.0e-9);
        if dp.abs() < 1.0e-12 {
            break;
        }
    }
    let (fl, _) = fk(p_star, rho_l, p_l, c_l);
    let (fr, _) = fk(p_star, rho_r, p_r, c_r);
    let u_star = f64::midpoint(u_l, u_r) + 0.5 * (fr - fl);

    let s = x / t;
    if s <= u_star {
        let s_hl = u_l - c_l;
        let c_ml = c_l * ((p_star / p_l).ln() * g1).exp();
        let s_tl = u_star - c_ml;
        if s <= s_hl {
            (rho_l, p_l, u_l)
        } else if s >= s_tl {
            (rho_l * ((p_star / p_l).ln() / gamma).exp(), p_star, u_star)
        } else {
            let fac = g5 + (g6 / c_l) * (u_l - s);
            let rho = rho_l * (fac.ln() * g4).exp();
            let p = p_l * (fac.ln() * g3).exp();
            let u = g5 * (c_l + 0.5 * (gamma - 1.0) * u_l + s);
            (rho, p, u)
        }
    } else {
        let s_r = u_r + c_r * (g2 * p_star / p_r + g1).sqrt();
        if s >= s_r {
            (rho_r, p_r, u_r)
        } else {
            let pr = p_star / p_r;
            (rho_r * (pr + g6) / (g6 * pr + 1.0), p_star, u_star)
        }
    }
}

/// Exact 1D Riemann solution `(rho, P)` for the Sod shock tube (`gamma = 1.4`).
#[must_use]
pub fn sod_exact_riemann(x: f64, t: f64) -> (f64, f64) {
    let (rho, p, _) = sod_exact_riemann_full(x, t);
    (rho, p)
}

/// Sedov-Taylor self-similar shock radius for a point blast.
///
/// `R(t) = beta * (E * t^2 / rho_0)^(1/5)` where `beta ~ 1.15` for `gamma=5/3`.
#[must_use]
pub fn sedov_taylor_radius(t: f64, energy: f64, rho0: f64, gamma: f64) -> f64 {
    let beta = if (gamma - 5.0 / 3.0).abs() < 1.0e-6 {
        1.15167_f64
    } else if (gamma - 1.4).abs() < 1.0e-6 {
        1.033_f64
    } else {
        1.15_f64
    };
    beta * (energy * t * t / rho0).powf(0.2)
}

/// Exact 3D `gamma = 5/3` Sedov-Taylor self-similar profile `(rho, P, v_r)`
/// at normalized radius `xi = r / R_s(t)` (Landau & Lifshitz §106;
/// Kamm & Timmes 2007).
#[must_use]
pub fn sedov_taylor_exact_profile(
    xi: f64,
    t: f64,
    energy: f64,
    rho0: f64,
) -> (f64, f64, f64) {
    let g = 5.0 / 3.0;
    let t_pos = t.max(1.0e-12);
    let r_s = sedov_taylor_radius(t_pos, energy, rho0, g);
    let u_s = 0.4 * r_s / t_pos;
    let rho_2 = 4.0 * rho0;
    let p_2 = 0.75 * rho0 * u_s * u_s;
    let v_2 = 0.75 * u_s;
    if xi >= 1.0 {
        return (rho0, 0.0, 0.0);
    }
    if xi <= 1.0e-6 {
        return (0.0, 0.306_198 * p_2, 0.0);
    }
    let al_1 =
        (13.0 * g * g - 7.0 * g + 12.0) / (5.0 * (3.0 * g - 1.0) * (2.0 * g + 1.0));
    let al_2 = (g - 1.0) / (2.0 * g + 1.0);
    let al_3 = 3.0 / (2.0 * g + 1.0);
    let al_4 = 5.0 * al_1 / (2.0 - g);
    let al_5 = 2.0 / (2.0 - g);
    let v0 = 1.0 / g;
    let v2 = 2.0 / (g + 1.0);

    let eval_at = |v: f64| -> (f64, f64, f64, f64) {
        let x1 = f64::midpoint(g, 1.0) * v;
        let x2 = ((g + 1.0) / (g - 1.0)) * (g * v - 1.0);
        let x3 = ((g + 1.0) / (7.0 - g)) * (5.0 - (3.0 * g - 1.0) * v);
        let x4 = ((g + 1.0) / (g - 1.0)) * (1.0 - v);
        (x1, x2.max(1.0e-30), x3.max(1.0e-30), x4.max(1.0e-30))
    };

    let mut lo = v0 + 1.0e-15;
    let mut hi = v2;
    for _ in 0..72_u32 {
        let mid = f64::midpoint(lo, hi);
        let (x1, x2, x3, _) = eval_at(mid);
        let xi_m = x1.powf(-0.4) * x2.powf(al_2) * x3.powf(-al_1);
        if xi_m < xi {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let v_sol = f64::midpoint(lo, hi);
    let (x1, x2, x3, x4) = eval_at(v_sol);
    let xi_sol = x1.powf(-0.4) * x2.powf(al_2) * x3.powf(-al_1);
    let rho_r = x2.powf(al_3) * x3.powf(al_4) * x4.powf(-al_5);
    let p_r = rho_r * xi_sol * xi_sol * x1 * x1 * x4 / x2;
    let v_r = (v_sol * xi_sol / v2) * v_2;
    (rho_2 * rho_r, p_2 * p_r, v_r)
}

// - non-cubic periodic box and evolution section                                     - //

/// Anisotropic periodic domain `[-lx/2, lx/2) x [-ly/2, ly/2) x [-lz/2, lz/2)`.
#[derive(Debug, Clone, Copy)]
pub struct PeriodicBox {
    /// Box extent along `x`.
    pub lx: f64,
    /// Box extent along `y`.
    pub ly: f64,
    /// Box extent along `z`.
    pub lz: f64,
}

impl PeriodicBox {
    /// Creates a cubic periodic box.
    #[inline]
    #[must_use]
    pub const fn cube(size: f64) -> Self {
        Self {
            lx: size,
            ly: size,
            lz: size,
        }
    }

    /// Minimum-image squared distance from `(px, py, pz)` to AABB.
    #[expect(
        clippy::too_many_arguments,
        reason = "matches flat SoA AABB layout of lbvh.rs node arrays"
    )]
    #[inline]
    #[must_use]
    pub fn aabb_dist2(
        &self,
        px: f64,
        py: f64,
        pz: f64,
        min_x: f64,
        min_y: f64,
        min_z: f64,
        max_x: f64,
        max_y: f64,
        max_z: f64,
    ) -> f64 {
        let dx = periodic_interval_dist(px, min_x, max_x, self.lx);
        let dy = periodic_interval_dist(py, min_y, max_y, self.ly);
        let dz = periodic_interval_dist(pz, min_z, max_z, self.lz);
        dx * dx + dy * dy + dz * dz
    }
}

/// Detailed resolution-point summary for the 3D Sod shock tube convergence sweep.
#[derive(Debug, Clone, Copy)]
pub struct SodResolutionPoint {
    /// Glass cube side length (`m_side`).
    pub m_side: u32,
    /// Number of tiles across the right half-domain.
    pub tiles_x_r: u32,
    /// Total particle count.
    pub n_particles: usize,
    /// Number of integration steps executed.
    pub steps: u32,
    /// Evolution end time.
    pub t_end: f64,
    /// Weighted `L1` relative density error.
    pub l1_rho: f64,
    /// Weighted `L2` relative density error.
    pub l2_rho: f64,
    /// Weighted `L1` relative pressure error.
    pub l1_pressure: f64,
    /// Weighted `L2` relative pressure error.
    pub l2_pressure: f64,
    /// Weighted `L1` velocity error (`vx`).
    pub l1_vel: f64,
    /// `true` when both `l1_rho < 0.025` and `l1_pressure < 0.025`.
    pub passed: bool,
}

/// Detailed resolution-point summary for the 3D Sedov-Taylor convergence sweep.
#[derive(Debug, Clone, Copy)]
pub struct SedovResolutionPoint {
    /// Lattice side length (`n_side`).
    pub n_side: u32,
    /// Number of particles (`n_side^3`).
    pub n_particles: usize,
    /// Measured shock radius at `t1`.
    pub r1_meas: f64,
    /// Exact Sedov-Taylor radius at `t1`.
    pub r1_exact: f64,
    /// Measured shock radius at `t2`.
    pub r2_meas: f64,
    /// Exact Sedov-Taylor radius at `t2`.
    pub r2_exact: f64,
    /// Measured power-law exponent `ln(r2/r1) / ln(t2/t1)`.
    pub exponent: f64,
    /// Relative total-energy conservation error.
    pub rel_energy_err: f64,
    /// Radial-bin `L1` relative density profile error vs exact Sedov-Taylor.
    pub l1_rho_profile: f64,
    /// Radial-bin `L2` relative density profile error vs exact Sedov-Taylor.
    pub l2_rho_profile: f64,
    /// Radial-bin `L1` relative pressure profile error vs exact Sedov-Taylor.
    pub l1_p_profile: f64,
    /// `true` when both radii and exponent are within `3%`.
    pub passed: bool,
}

/// Summary of the periodic-box 3D Sod shock tube gate.
#[derive(Debug, Clone, Copy)]
pub struct SodGateReport {
    /// Evolution end time.
    pub t_end: f64,
    /// Number of particles.
    pub n_particles: usize,
    /// Number of integration steps executed.
    pub steps: u32,
    /// `L1` relative error in density against exact Riemann solution.
    pub l1_rho: f64,
    /// `L1` relative error in pressure against exact Riemann solution.
    pub l1_pressure: f64,
    /// `true` when both `l1_rho < 0.025` and `l1_pressure < 0.025`.
    pub passed: bool,
}

/// Summary of the periodic-box 3D Sedov-Taylor point blast gate.
#[derive(Debug, Clone, Copy)]
pub struct SedovGateReport {
    /// Number of particles (`n_side^3`).
    pub n_particles: usize,
    /// Measured shock radius at `t1`.
    pub r1_meas: f64,
    /// Exact Sedov-Taylor radius at `t1`.
    pub r1_exact: f64,
    /// Measured shock radius at `t2`.
    pub r2_meas: f64,
    /// Exact Sedov-Taylor radius at `t2`.
    pub r2_exact: f64,
    /// Measured power-law exponent `ln(r2/r1) / ln(t2/t1)`.
    pub exponent: f64,
    /// Relative total-energy conservation error.
    pub rel_energy_err: f64,
    /// `true` when both radii and exponent are within `3%`.
    pub passed: bool,
}

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors flat SoA arguments of periodic SPH density gather"
)]
fn pbox_gather_density_at_h(
    i: usize,
    xi: f64,
    yi: f64,
    zi: f64,
    vxi: f64,
    vyi: f64,
    vzi: f64,
    mi: f64,
    h: f64,
    state: &GalaxyState,
    tree: &FlatLbvH,
    pbox: PeriodicBox,
) -> (f64, f64, f64, f64, f64, f64) {
    let search_r = 2.0 * h;
    let search_r2 = search_r * search_r;
    let mut rho = mi * wendland_c2(0.0, h);
    let mut div_v_sum = 0.0_f64;
    let mut cx = 0.0_f64;
    let mut cy = 0.0_f64;
    let mut cz = 0.0_f64;
    let mut rdw = 0.0_f64;
    let n_nodes = tree.left.len();
    let mut cur = 0_usize;
    while cur < n_nodes {
        let skip = tree.skip_index.get(cur).copied().unwrap_or(EMPTY);
        let d2_box = pbox.aabb_dist2(
            xi,
            yi,
            zi,
            tree.aabb_min_x.get(cur).copied().unwrap_or(0.0),
            tree.aabb_min_y.get(cur).copied().unwrap_or(0.0),
            tree.aabb_min_z.get(cur).copied().unwrap_or(0.0),
            tree.aabb_max_x.get(cur).copied().unwrap_or(0.0),
            tree.aabb_max_y.get(cur).copied().unwrap_or(0.0),
            tree.aabb_max_z.get(cur).copied().unwrap_or(0.0),
        );
        if d2_box >= search_r2 {
            if skip == EMPTY {
                break;
            }
            cur = usize::try_from(skip).unwrap_or(n_nodes);
            continue;
        }
        let lc = tree.left.get(cur).copied().unwrap_or(EMPTY);
        if lc == EMPTY {
            let ls = tree.leaf_start.get(cur).copied().unwrap_or(0);
            let cnt = tree.leaf_count.get(cur).copied().unwrap_or(0);
            if let (Ok(start), Ok(count)) = (usize::try_from(ls), usize::try_from(cnt)) {
                for slot in start..start.saturating_add(count) {
                    let Some(j) = tree
                        .sorted_indices
                        .get(slot)
                        .copied()
                        .and_then(|v| usize::try_from(v).ok())
                    else {
                        continue;
                    };
                    if j == i {
                        continue;
                    }
                    let (Some(&xj), Some(&yj), Some(&zj), Some(&mj)) = (
                        state.x.get(j),
                        state.y.get(j),
                        state.z.get(j),
                        state.mass.get(j),
                    ) else {
                        continue;
                    };
                    let rx = minimum_image(xi - xj, pbox.lx);
                    let ry = minimum_image(yi - yj, pbox.ly);
                    let rz = minimum_image(zi - zj, pbox.lz);
                    let r2 = rx * rx + ry * ry + rz * rz;
                    if r2 >= search_r2 || r2 <= 0.0 {
                        continue;
                    }
                    let r = r2.sqrt();
                    let q = r / h;
                    rho += mj * wendland_c2(q, h);
                    let dw = wendland_c2_grad(q, h);
                    rdw += mj * r * dw;
                    let dw_inv_r = dw / r;
                    let vxr = vxi - state.vx.get(j).copied().unwrap_or(0.0);
                    let vyr = vyi - state.vy.get(j).copied().unwrap_or(0.0);
                    let vzr = vzi - state.vz.get(j).copied().unwrap_or(0.0);
                    div_v_sum -= mj * (vxr * rx + vyr * ry + vzr * rz) * dw_inv_r;
                    cx -= mj * (vyr * rz - vzr * ry) * dw_inv_r;
                    cy -= mj * (vzr * rx - vxr * rz) * dw_inv_r;
                    cz -= mj * (vxr * ry - vyr * rx) * dw_inv_r;
                }
            }
            if skip == EMPTY {
                break;
            }
            cur = usize::try_from(skip).unwrap_or(n_nodes);
        } else {
            cur = cur.saturating_add(1);
        }
    }
    (rho, div_v_sum, cx, cy, cz, rdw)
}

/// Computes periodic adaptive smoothing length `h`, density `rho`, pressure,
/// sound speed, and Balsara switch for all gas particles.
pub fn compute_periodic_sph_density_h(
    state: &GalaxyState,
    gas: &mut GasState,
    tree: &FlatLbvH,
    params: &SphParams,
    pbox: PeriodicBox,
) {
    let mut omega = vec![1.0_f64; state.len()];
    compute_periodic_sph_density_h_grad_h(state, gas, tree, params, pbox, &mut omega);
}

/// Computes periodic adaptive smoothing length `h`, density `rho`, pressure,
/// sound speed, Balsara switch, and Springel-Hernquist (2002) `grad_h` factor
/// `omega_i = max(0.25, -sum(m_j r dW/dr) / (3 rho_i))`.
#[allow(
    clippy::too_many_lines,
    reason = "periodic adaptive-h Wendland C2 SPH density + grad_h iteration"
)]
pub fn compute_periodic_sph_density_h_grad_h(
    state: &GalaxyState,
    gas: &mut GasState,
    tree: &FlatLbvH,
    params: &SphParams,
    pbox: PeriodicBox,
    omega_out: &mut [f64],
) {
    if gas.particle_to_gas.len() != state.len() {
        gas.rebuild_index_maps(state);
    }
    let n = state.len();
    if n == 0 {
        return;
    }
    let gamma = params.gamma;
    let gm1 = gamma - 1.0;
    let four_pi_3 = 4.0 * std::f64::consts::PI / 3.0;
    let vol_box = pbox.lx * pbox.ly * pbox.lz;
    let h_def =
        (deterministic_cbrt_pos(vol_box / f64::from(u32::try_from(n).unwrap_or(1)))
            * 1.35)
            .max(params.h_min);
    let h_max = (0.48 * pbox.lx.min(pbox.ly).min(pbox.lz)).max(h_def);
    let mut results = vec![
        (
            0.0_f64, h_def, 0.0_f64, 0.0_f64, 1.0_f64, 0.0_f64, 0.0_f64, 1.0_f64
        );
        n
    ];

    let eval_one = |i: usize| -> (f64, f64, f64, f64, f64, f64, f64, f64) {
        let xi = state.x.get(i).copied().unwrap_or(0.0);
        let yi = state.y.get(i).copied().unwrap_or(0.0);
        let zi = state.z.get(i).copied().unwrap_or(0.0);
        let vxi = state.vx.get(i).copied().unwrap_or(0.0);
        let vyi = state.vy.get(i).copied().unwrap_or(0.0);
        let vzi = state.vz.get(i).copied().unwrap_or(0.0);
        let mi = state.mass.get(i).copied().unwrap_or(0.0);
        let u_i = gas.u_int.get(i).copied().unwrap_or(0.0).max(0.0);
        let prev_h = gas.h_smooth.get(i).copied().unwrap_or(0.0);
        let mut h = if prev_h > params.h_min && prev_h.is_finite() {
            prev_h.min(h_max)
        } else {
            h_def
        };
        let (mut rho, mut dv, mut cx, mut cy, mut cz, mut rdw) =
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        for it in 0..14_u32 {
            let r = pbox_gather_density_at_h(
                i, xi, yi, zi, vxi, vyi, vzi, mi, h, state, tree, pbox,
            );
            rho = r.0;
            dv = r.1;
            cx = r.2;
            cy = r.3;
            cz = r.4;
            rdw = r.5;
            if it == 13 || mi <= 0.0 {
                break;
            }
            let n_eff = four_pi_3 * (2.0 * h) * (2.0 * h) * (2.0 * h) * rho / mi;
            if n_eff <= 0.0 {
                h = (h * 1.3).min(h_max);
                continue;
            }
            if (n_eff - params.n_ngb_target).abs() < 0.25 {
                break;
            }
            let ratio =
                deterministic_cbrt_pos(params.n_ngb_target / n_eff).clamp(0.7, 1.4);
            let h_next = (h * ratio).clamp(params.h_min, h_max);
            if (h_next - h).abs() <= 1.0e-5 * h {
                break;
            }
            h = h_next;
        }
        let inv_rho = if rho > 0.0 { 1.0 / rho } else { 0.0 };
        let div_v = dv * inv_rho;
        let curl_mag = (cx * cx + cy * cy + cz * cz).sqrt() * inv_rho;
        let cs = (gamma * gm1 * u_i.max(1.0e-8)).sqrt();
        let fi = balsara_factor(div_v, curl_mag, cs, h);
        let pi = gm1 * rho * u_i;
        let omega_i = (-rdw / (3.0 * rho.max(1.0e-12))).max(0.25);
        (rho, h, div_v, curl_mag, fi, pi, cs, omega_i)
    };

    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(16);
    let chunk = n.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (ci, slice) in results.chunks_mut(chunk).enumerate() {
            let base = ci * chunk;
            s.spawn(move || {
                for (loc, slot) in slice.iter_mut().enumerate() {
                    *slot = eval_one(base + loc);
                }
            });
        }
    });
    for (i, &(r, h, dv, cm, fi, pi, cs, om)) in results.iter().enumerate() {
        if let Some(d) = gas.rho.get_mut(i) {
            *d = r;
        }
        if let Some(d) = gas.h_smooth.get_mut(i) {
            *d = h;
        }
        if let Some(d) = gas.div_v.get_mut(i) {
            *d = dv;
        }
        if let Some(d) = gas.curl_v.get_mut(i) {
            *d = cm;
        }
        if let Some(d) = gas.balsara_f.get_mut(i) {
            *d = fi;
        }
        if let Some(d) = gas.pressure.get_mut(i) {
            *d = pi;
        }
        if let Some(d) = gas.sound_speed.get_mut(i) {
            *d = cs;
        }
        if let Some(d) = omega_out.get_mut(i) {
            *d = om;
        }
    }
}

/// Computes periodic SPH pressure + Monaghan viscosity + optional Price (2008)
/// artificial thermal conductivity (`alpha_u`).
#[expect(
    clippy::too_many_arguments,
    reason = "delegates to SH02 periodic force solver with unit grad_h"
)]
pub fn compute_periodic_sph_forces(
    state: &GalaxyState,
    gas: &GasState,
    tree: &FlatLbvH,
    params: &SphParams,
    pbox: PeriodicBox,
    use_balsara: bool,
    alpha_u: f64,
    ax_out: &mut [f64],
    ay_out: &mut [f64],
    az_out: &mut [f64],
    du_out: &mut [f64],
) {
    let omega = vec![1.0_f64; state.len()];
    compute_periodic_sph_forces_sh02(
        state,
        gas,
        tree,
        params,
        pbox,
        &omega,
        use_balsara,
        alpha_u,
        ax_out,
        ay_out,
        az_out,
        du_out,
    );
}

/// Computes periodic Springel-Hernquist (2002) `grad_h` SPH pressure +
/// Monaghan viscosity + Price (2008) artificial thermal conductivity.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::manual_midpoint,
    reason = "periodic SH02 grad_h SPH force loop + Price conductivity"
)]
pub fn compute_periodic_sph_forces_sh02(
    state: &GalaxyState,
    gas: &GasState,
    tree: &FlatLbvH,
    params: &SphParams,
    pbox: PeriodicBox,
    omega: &[f64],
    use_balsara: bool,
    alpha_u: f64,
    ax_out: &mut [f64],
    ay_out: &mut [f64],
    az_out: &mut [f64],
    du_out: &mut [f64],
) {
    let n = state.len();
    let n_nodes = tree.left.len();
    let mut res = vec![(0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64); n];

    let eval_one = |i: usize| -> (f64, f64, f64, f64) {
        let xi = state.x.get(i).copied().unwrap_or(0.0);
        let yi = state.y.get(i).copied().unwrap_or(0.0);
        let zi = state.z.get(i).copied().unwrap_or(0.0);
        let vxi = state.vx.get(i).copied().unwrap_or(0.0);
        let vyi = state.vy.get(i).copied().unwrap_or(0.0);
        let vzi = state.vz.get(i).copied().unwrap_or(0.0);
        let rho_i = gas.rho.get(i).copied().unwrap_or(0.0);
        let h_i = gas.h_smooth.get(i).copied().unwrap_or(0.0);
        let p_i = gas.pressure.get(i).copied().unwrap_or(0.0);
        let u_i = gas.u_int.get(i).copied().unwrap_or(0.0);
        let c_i = gas.sound_speed.get(i).copied().unwrap_or(0.0);
        let om_i = omega.get(i).copied().unwrap_or(1.0).max(0.25);
        let f_i = if use_balsara {
            gas.balsara_f.get(i).copied().unwrap_or(1.0)
        } else {
            1.0
        };
        if rho_i <= 0.0 || h_i <= 0.0 {
            return (0.0, 0.0, 0.0, 0.0);
        }
        let pt_i = p_i / (om_i * rho_i * rho_i);
        let (mut axi, mut ayi, mut azi, mut dui) = (0.0, 0.0, 0.0, 0.0);
        let mut cur = 0_usize;
        while cur < n_nodes {
            let skip = tree.skip_index.get(cur).copied().unwrap_or(EMPTY);
            let node_max_h = tree.max_h_smooth.get(cur).copied().unwrap_or(0.0);
            let sr = 2.0 * h_i.max(node_max_h);
            let d2_box = pbox.aabb_dist2(
                xi,
                yi,
                zi,
                tree.aabb_min_x.get(cur).copied().unwrap_or(0.0),
                tree.aabb_min_y.get(cur).copied().unwrap_or(0.0),
                tree.aabb_min_z.get(cur).copied().unwrap_or(0.0),
                tree.aabb_max_x.get(cur).copied().unwrap_or(0.0),
                tree.aabb_max_y.get(cur).copied().unwrap_or(0.0),
                tree.aabb_max_z.get(cur).copied().unwrap_or(0.0),
            );
            if d2_box >= sr * sr {
                if skip == EMPTY {
                    break;
                }
                cur = usize::try_from(skip).unwrap_or(n_nodes);
                continue;
            }
            let lc = tree.left.get(cur).copied().unwrap_or(EMPTY);
            if lc == EMPTY {
                let ls = tree.leaf_start.get(cur).copied().unwrap_or(0);
                let cnt = tree.leaf_count.get(cur).copied().unwrap_or(0);
                if let (Ok(start), Ok(count)) =
                    (usize::try_from(ls), usize::try_from(cnt))
                {
                    for slot in start..start.saturating_add(count) {
                        let Some(j) = tree
                            .sorted_indices
                            .get(slot)
                            .copied()
                            .and_then(|v| usize::try_from(v).ok())
                        else {
                            continue;
                        };
                        if j == i {
                            continue;
                        }
                        let rho_j = gas.rho.get(j).copied().unwrap_or(0.0);
                        let h_j = gas.h_smooth.get(j).copied().unwrap_or(0.0);
                        if rho_j <= 0.0 || h_j <= 0.0 {
                            continue;
                        }
                        let dx = minimum_image(
                            state.x.get(j).copied().unwrap_or(0.0) - xi,
                            pbox.lx,
                        );
                        let dy = minimum_image(
                            state.y.get(j).copied().unwrap_or(0.0) - yi,
                            pbox.ly,
                        );
                        let dz = minimum_image(
                            state.z.get(j).copied().unwrap_or(0.0) - zi,
                            pbox.lz,
                        );
                        let r2 = dx * dx + dy * dy + dz * dz;
                        let rmax = 2.0 * h_i.max(h_j);
                        if r2 >= rmax * rmax || r2 <= 0.0 {
                            continue;
                        }
                        let mj = state.mass.get(j).copied().unwrap_or(0.0);
                        let r = r2.sqrt();
                        let inv_r = 1.0 / r;
                        let dw_i = wendland_c2_grad(r / h_i, h_i);
                        let dw_j = wendland_c2_grad(r / h_j, h_j);
                        let grad_w = 0.5 * (dw_i + dw_j);
                        let p_j = gas.pressure.get(j).copied().unwrap_or(0.0);
                        let om_j = omega.get(j).copied().unwrap_or(1.0).max(0.25);
                        let pt_j = p_j / (om_j * rho_j * rho_j);
                        let vxr = vxi - state.vx.get(j).copied().unwrap_or(0.0);
                        let vyr = vyi - state.vy.get(j).copied().unwrap_or(0.0);
                        let vzr = vzi - state.vz.get(j).copied().unwrap_or(0.0);
                        let v_dot_r = vxr * (-dx) + vyr * (-dy) + vzr * (-dz);
                        let rho_bar = 0.5 * (rho_i + rho_j);
                        let mut visc = 0.0_f64;
                        if v_dot_r < 0.0 {
                            let c_j = gas.sound_speed.get(j).copied().unwrap_or(0.0);
                            let f_j = if use_balsara {
                                gas.balsara_f.get(j).copied().unwrap_or(1.0)
                            } else {
                                1.0
                            };
                            let h_bar = 0.5 * (h_i + h_j);
                            let c_bar = 0.5 * (c_i + c_j);
                            let mu = h_bar * v_dot_r / (r2 + 0.01 * h_bar * h_bar);
                            visc = (-params.alpha_visc * c_bar * mu
                                + params.beta_visc * mu * mu)
                                / rho_bar
                                * (0.5 * (f_i + f_j));
                        }
                        let fac =
                            mj * (pt_i * dw_i + pt_j * dw_j + visc * grad_w) * inv_r;
                        axi += fac * dx;
                        ayi += fac * dy;
                        azi += fac * dz;
                        dui += mj * (pt_i * dw_i + 0.5 * visc * grad_w) * v_dot_r * inv_r;
                        if alpha_u > 0.0 {
                            let u_j = gas.u_int.get(j).copied().unwrap_or(0.0);
                            let v_sig_u = ((p_i - p_j).abs() / rho_bar).sqrt();
                            dui +=
                                alpha_u * mj * v_sig_u * (u_i - u_j) * grad_w / rho_bar;
                        }
                    }
                }
                if skip == EMPTY {
                    break;
                }
                cur = usize::try_from(skip).unwrap_or(n_nodes);
            } else {
                cur = cur.saturating_add(1);
            }
        }
        (axi, ayi, azi, dui)
    };

    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(16);
    let chunk = n.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (ci, slice) in res.chunks_mut(chunk).enumerate() {
            let base = ci * chunk;
            s.spawn(move || {
                for (loc, slot) in slice.iter_mut().enumerate() {
                    *slot = eval_one(base + loc);
                }
            });
        }
    });
    for (i, &(ax, ay, az, du)) in res.iter().enumerate() {
        if let Some(d) = ax_out.get_mut(i) {
            *d = ax;
        }
        if let Some(d) = ay_out.get_mut(i) {
            *d = ay;
        }
        if let Some(d) = az_out.get_mut(i) {
            *d = az;
        }
        if let Some(d) = du_out.get_mut(i) {
            *d = du;
        }
    }
}

/// Generates a deterministic relaxed 3D periodic glass unit cube in `[0, 1)^3`.
fn make_periodic_glass_cube(m_side: u32) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    use atome_mc_kernel::rng::{CounterRng, SplitMix64};
    let n_side = m_side.max(2);
    let n = usize::try_from(n_side * n_side * n_side).unwrap_or(8);
    let m_f = f64::from(n_side);
    let mut rng = SplitMix64::from_state(0xCAFE_BABE_1234_5678);
    let mut gx = Vec::with_capacity(n);
    let mut gy = Vec::with_capacity(n);
    let mut gz = Vec::with_capacity(n);
    let wrap01 = |v: f64| -> f64 { v - v.floor() };
    for ix in 0..n_side {
        for iy in 0..n_side {
            for iz in 0..n_side {
                let jx = rng.next_f64().unwrap_or(0.5) - 0.5;
                let jy = rng.next_f64().unwrap_or(0.5) - 0.5;
                let jz = rng.next_f64().unwrap_or(0.5) - 0.5;
                gx.push(wrap01((f64::from(ix) + 0.5 + 0.6 * jx) / m_f));
                gy.push(wrap01((f64::from(iy) + 0.5 + 0.6 * jy) / m_f));
                gz.push(wrap01((f64::from(iz) + 0.5 + 0.6 * jz) / m_f));
            }
        }
    }
    let h = 1.35 / m_f;
    let h2_4 = 4.0 * h * h;
    let step = 0.08 / (m_f * m_f * f64::from(u32::try_from(n).unwrap_or(1)));
    let mut fx = vec![0.0_f64; n];
    let mut fy = vec![0.0_f64; n];
    let mut fz = vec![0.0_f64; n];
    for _ in 0..40_u32 {
        fx.fill(0.0);
        fy.fill(0.0);
        fz.fill(0.0);
        for i in 0..n {
            let xi = gx.get(i).copied().unwrap_or(0.0);
            let yi = gy.get(i).copied().unwrap_or(0.0);
            let zi = gz.get(i).copied().unwrap_or(0.0);
            let (mut fxi, mut fyi, mut fzi) = (0.0_f64, 0.0_f64, 0.0_f64);
            for j in 0..n {
                if i == j {
                    continue;
                }
                let dx = minimum_image(gx.get(j).copied().unwrap_or(0.0) - xi, 1.0);
                let dy = minimum_image(gy.get(j).copied().unwrap_or(0.0) - yi, 1.0);
                let dz = minimum_image(gz.get(j).copied().unwrap_or(0.0) - zi, 1.0);
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 > 0.0 && r2 < h2_4 {
                    let r = r2.sqrt();
                    let gw = wendland_c2_grad(r / h, h) / r;
                    fxi += gw * dx;
                    fyi += gw * dy;
                    fzi += gw * dz;
                }
            }
            if let Some(d) = fx.get_mut(i) {
                *d = fxi;
            }
            if let Some(d) = fy.get_mut(i) {
                *d = fyi;
            }
            if let Some(d) = fz.get_mut(i) {
                *d = fzi;
            }
        }
        for i in 0..n {
            if let Some(v) = gx.get_mut(i) {
                *v = wrap01(*v + step * fx.get(i).copied().unwrap_or(0.0));
            }
            if let Some(v) = gy.get_mut(i) {
                *v = wrap01(*v + step * fy.get(i).copied().unwrap_or(0.0));
            }
            if let Some(v) = gz.get_mut(i) {
                *v = wrap01(*v + step * fz.get(i).copied().unwrap_or(0.0));
            }
        }
    }
    (gx, gy, gz)
}

/// Runs the periodic-box 3D Sod shock tube at parameterized resolution
/// `(m_side, tiles_x_r)` and computes weighted `L1`/`L2` errors for density,
/// pressure, and velocity against the exact Riemann solution.
#[allow(
    clippy::too_many_lines,
    clippy::cognitive_complexity,
    reason = "sets up relaxed 3D glass Sod IC, evolves SH02 KDK, measures L1/L2"
)]
#[must_use]
pub fn run_periodic_sod_3d_at_res(m_side: u32, tiles_x_r: u32) -> SodResolutionPoint {
    let m_s = m_side.max(2);
    let txr = tiles_x_r.max(2);
    let (gx, gy, gz) = make_periodic_glass_cube(m_s);
    let ng = gx.len();
    let tile_r = 1.0 / f64::from(txr);
    let tile_l = 0.5 * tile_r;
    let pbox = PeriodicBox {
        lx: 2.0,
        ly: tile_r,
        lz: tile_r,
    };
    let gamma = 1.4_f64;
    let params = SphParams {
        gamma,
        n_ngb_target: 64.0,
        c_cfl: 0.25,
        alpha_visc: 1.0,
        beta_visc: 2.0,
        h_min: 0.001,
        ..SphParams::default()
    };
    let dx_l = tile_l / f64::from(m_s);
    let m_part = dx_l * dx_l * dx_l;

    let mut x = Vec::with_capacity(ng * usize::try_from(txr).unwrap_or(1) * 9);
    let mut y = Vec::with_capacity(x.capacity());
    let mut z = Vec::with_capacity(x.capacity());
    let mut u0 = Vec::with_capacity(x.capacity());
    for tx in 0..(2 * txr) {
        for ty in 0..2_u32 {
            for tz in 0..2_u32 {
                for k in 0..ng {
                    x.push(
                        -0.5 + (f64::from(tx) + gx.get(k).copied().unwrap_or(0.0))
                            * tile_l,
                    );
                    y.push(
                        -0.5 * pbox.ly
                            + (f64::from(ty) + gy.get(k).copied().unwrap_or(0.0))
                                * tile_l,
                    );
                    z.push(
                        -0.5 * pbox.lz
                            + (f64::from(tz) + gz.get(k).copied().unwrap_or(0.0))
                                * tile_l,
                    );
                    u0.push(1.0 / ((gamma - 1.0) * 1.0));
                }
            }
        }
    }
    for tx in 0..txr {
        for k in 0..ng {
            x.push(wrap_coord(
                0.5 + (f64::from(tx) + gx.get(k).copied().unwrap_or(0.0)) * tile_r,
                pbox.lx,
            ));
            y.push(-0.5 * pbox.ly + gy.get(k).copied().unwrap_or(0.0) * tile_r);
            z.push(-0.5 * pbox.lz + gz.get(k).copied().unwrap_or(0.0) * tile_r);
            u0.push(0.1 / ((gamma - 1.0) * 0.125));
        }
    }
    let n = x.len();
    let mut state = GalaxyState {
        x,
        y,
        z,
        vx: vec![0.0; n],
        vy: vec![0.0; n],
        vz: vec![0.0; n],
        ax: vec![0.0; n],
        ay: vec![0.0; n],
        az: vec![0.0; n],
        pot: vec![0.0; n],
        mass: vec![m_part; n],
        lum: vec![1.0; n],
        temp_k: vec![5000.0; n],
        kind: vec![ParticleKind::GasNebula; n],
        time: 0.0,
    };
    let mut gas = GasState::zeros(n);
    gas.u_int = u0;
    gas.h_smooth = vec![1.25 * tile_r / f64::from(m_s); n];
    gas.rebuild_index_maps(&state);
    let mut omega = vec![1.0_f64; n];
    let mut du = vec![0.0_f64; n];
    let mut ax = vec![0.0_f64; n];
    let mut ay = vec![0.0_f64; n];
    let mut az = vec![0.0_f64; n];
    let mut ws = crate::lbvh::LbvhWorkspace::new();
    let mut tree = FlatLbvH::default();
    let mut h_by_p = vec![0.0_f64; n];

    let failed_sod = |steps: u32, t_end: f64| SodResolutionPoint {
        m_side: m_s,
        tiles_x_r: txr,
        n_particles: n,
        steps,
        t_end,
        l1_rho: f64::NAN,
        l2_rho: f64::NAN,
        l1_pressure: f64::NAN,
        l2_pressure: f64::NAN,
        l1_vel: f64::NAN,
        passed: false,
    };
    if let Err(e) = tree.rebuild_into(&state, &mut ws) {
        tracing::error!(error = %e, "periodic_hydro LBVH rebuild failed");
        return failed_sod(0, 0.0);
    }
    compute_periodic_sph_density_h_grad_h(
        &state, &mut gas, &tree, &params, pbox, &mut omega,
    );
    h_by_p.copy_from_slice(&gas.h_smooth);
    tree.propagate_max_h_smooth(&h_by_p);
    compute_periodic_sph_forces_sh02(
        &state, &gas, &tree, &params, pbox, &omega, false, 1.0, &mut ax, &mut ay,
        &mut az, &mut du,
    );

    let t_end = 0.20_f64;
    let mut t = 0.0_f64;
    let mut steps = 0_u32;
    while t < t_end && steps < 400 {
        let mut dt = 0.01_f64;
        for i in 0..n {
            let h = gas.h_smooth.get(i).copied().unwrap_or(0.02);
            let cs = gas.sound_speed.get(i).copied().unwrap_or(1.0);
            let vx = state.vx.get(i).copied().unwrap_or(0.0);
            let vy = state.vy.get(i).copied().unwrap_or(0.0);
            let vz = state.vz.get(i).copied().unwrap_or(0.0);
            let vm = (vx * vx + vy * vy + vz * vz).sqrt();
            let cfl = params.c_cfl * h / (cs + 1.2 * vm).max(1.0e-6);
            if cfl < dt {
                dt = cfl;
            }
        }
        dt = dt.min(t_end - t).max(1.0e-6);
        let hdt = 0.5 * dt;
        for i in 0..n {
            if let Some(v) = state.vx.get_mut(i) {
                *v += hdt * ax.get(i).copied().unwrap_or(0.0);
            }
            if let Some(v) = state.vy.get_mut(i) {
                *v += hdt * ay.get(i).copied().unwrap_or(0.0);
            }
            if let Some(v) = state.vz.get_mut(i) {
                *v += hdt * az.get(i).copied().unwrap_or(0.0);
            }
            if let Some(p) = state.x.get_mut(i) {
                *p = wrap_coord(
                    *p + dt * state.vx.get(i).copied().unwrap_or(0.0),
                    pbox.lx,
                );
            }
            if let Some(p) = state.y.get_mut(i) {
                *p = wrap_coord(
                    *p + dt * state.vy.get(i).copied().unwrap_or(0.0),
                    pbox.ly,
                );
            }
            if let Some(p) = state.z.get_mut(i) {
                *p = wrap_coord(
                    *p + dt * state.vz.get(i).copied().unwrap_or(0.0),
                    pbox.lz,
                );
            }
            if let Some(u) = gas.u_int.get_mut(i) {
                *u = (*u + hdt * du.get(i).copied().unwrap_or(0.0)).max(1.0e-5);
            }
        }
        if let Err(e) = tree.rebuild_into(&state, &mut ws) {
            tracing::error!(error = %e, "periodic_hydro LBVH rebuild failed");
            break;
        }
        compute_periodic_sph_density_h_grad_h(
            &state, &mut gas, &tree, &params, pbox, &mut omega,
        );
        h_by_p.copy_from_slice(&gas.h_smooth);
        tree.propagate_max_h_smooth(&h_by_p);
        compute_periodic_sph_forces_sh02(
            &state, &gas, &tree, &params, pbox, &omega, false, 1.0, &mut ax, &mut ay,
            &mut az, &mut du,
        );
        for i in 0..n {
            if let Some(v) = state.vx.get_mut(i) {
                *v += hdt * ax.get(i).copied().unwrap_or(0.0);
            }
            if let Some(v) = state.vy.get_mut(i) {
                *v += hdt * ay.get(i).copied().unwrap_or(0.0);
            }
            if let Some(v) = state.vz.get_mut(i) {
                *v += hdt * az.get(i).copied().unwrap_or(0.0);
            }
            if let Some(u) = gas.u_int.get_mut(i) {
                *u = (*u + hdt * du.get(i).copied().unwrap_or(0.0)).max(1.0e-5);
            }
        }
        t += dt;
        steps = steps.saturating_add(1);
    }

    if let Err(e) = tree.rebuild_into(&state, &mut ws) {
        tracing::error!(error = %e, "periodic_hydro LBVH rebuild failed");
        return failed_sod(steps, t);
    }
    compute_periodic_sph_density_h_grad_h(
        &state, &mut gas, &tree, &params, pbox, &mut omega,
    );

    let (mut err_r, mut err_r2, mut sum_r, mut sum_r2) = (0.0, 0.0, 0.0, 0.0);
    let (mut err_p, mut err_p2, mut sum_p, mut sum_p2) = (0.0, 0.0, 0.0, 0.0);
    let (mut err_v, mut w_sum) = (0.0, 0.0);
    for i in 0..n {
        let px = state.x.get(i).copied().unwrap_or(0.0);
        let xi = px.abs() - 0.5;
        if xi.abs() > 0.42 {
            continue;
        }
        let (re, pe, ve_mag) = sod_exact_riemann_full(xi, t);
        let sign_x = if px >= 0.0 { 1.0 } else { -1.0 };
        let ve = sign_x * ve_mag;
        let rm = gas.rho.get(i).copied().unwrap_or(0.0);
        let pm = gas.pressure.get(i).copied().unwrap_or(0.0);
        let vm = state.vx.get(i).copied().unwrap_or(0.0);
        let w = 1.0 / rm.max(1.0e-3);
        let dr = rm - re;
        let dp = pm - pe;
        err_r += w * dr.abs();
        err_r2 += w * dr * dr;
        sum_r += w * re;
        sum_r2 += w * re * re;
        err_p += w * dp.abs();
        err_p2 += w * dp * dp;
        sum_p += w * pe;
        sum_p2 += w * pe * pe;
        err_v += w * (vm - ve).abs();
        w_sum += w;
    }
    let l1_rho = err_r / sum_r.max(1.0e-12);
    let l2_rho = (err_r2 / sum_r2.max(1.0e-12)).sqrt();
    let l1_pressure = err_p / sum_p.max(1.0e-12);
    let l2_pressure = (err_p2 / sum_p2.max(1.0e-12)).sqrt();
    let l1_vel = err_v / w_sum.max(1.0e-12);
    let passed = l1_rho < 0.025 && l1_pressure < 0.025;
    SodResolutionPoint {
        m_side: m_s,
        tiles_x_r: txr,
        n_particles: n,
        steps,
        t_end: t,
        l1_rho,
        l2_rho,
        l1_pressure,
        l2_pressure,
        l1_vel,
        passed,
    }
}

/// Runs the periodic-box 3D Sod shock tube validation gate (`L1 < 2.5%`)
/// using a relaxed 3D glass IC and Springel-Hernquist (2002) `grad_h` SPH.
#[must_use]
pub fn run_periodic_sod_3d_gate() -> SodGateReport {
    let pt = run_periodic_sod_3d_at_res(6, 12);
    SodGateReport {
        t_end: pt.t_end,
        n_particles: pt.n_particles,
        steps: pt.steps,
        l1_rho: pt.l1_rho,
        l1_pressure: pt.l1_pressure,
        passed: pt.passed,
    }
}

/// Runs the periodic-box 3D Sedov-Taylor point blast with exact radial-bin
/// `L1`/`L2` density and pressure profile comparison at `t2`.
#[allow(
    clippy::too_many_lines,
    clippy::cognitive_complexity,
    reason = "sets up 3D periodic Sedov lattice, evolves KDK, measures profile L1/L2"
)]
#[must_use]
pub fn run_periodic_sedov_3d_detailed(n_side: u32) -> SedovResolutionPoint {
    let box_size = 1.0_f64;
    let pbox = PeriodicBox::cube(box_size);
    let gamma = 5.0 / 3.0;
    let rho0 = 1.0_f64;
    let e0 = 1.0_f64;
    let dx = box_size / f64::from(n_side.max(8));
    let m_part = rho0 * dx * dx * dx;
    let params = SphParams {
        gamma,
        n_ngb_target: 50.0,
        c_cfl: 0.20,
        alpha_visc: 1.5,
        beta_visc: 3.0,
        h_min: 0.5 * dx,
        ..SphParams::default()
    };

    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut z = Vec::new();
    let mut w_blast = Vec::new();
    let h_dep = 1.6 * dx;
    let mut w_sum = 0.0_f64;
    for ix in 0..n_side {
        for iy in 0..n_side {
            for iz in 0..n_side {
                let px = -0.5 + (f64::from(ix) + 0.5) * dx;
                let py = -0.5 + (f64::from(iy) + 0.5) * dx;
                let pz = -0.5 + (f64::from(iz) + 0.5) * dx;
                let r = (px * px + py * py + pz * pz).sqrt();
                let wk = wendland_c2(r / h_dep, h_dep);
                w_sum += wk;
                x.push(px);
                y.push(py);
                z.push(pz);
                w_blast.push(wk);
            }
        }
    }
    let n = x.len();
    let u_bg = 1.0e-4_f64;
    let mut u_init = vec![u_bg; n];
    for (u, &wk) in u_init.iter_mut().zip(&w_blast) {
        if w_sum > 0.0 && wk > 0.0 {
            *u += (e0 * (wk / w_sum)) / m_part;
        }
    }
    let mut state = GalaxyState {
        x,
        y,
        z,
        vx: vec![0.0; n],
        vy: vec![0.0; n],
        vz: vec![0.0; n],
        ax: vec![0.0; n],
        ay: vec![0.0; n],
        az: vec![0.0; n],
        pot: vec![0.0; n],
        mass: vec![m_part; n],
        lum: vec![1.0; n],
        temp_k: vec![5000.0; n],
        kind: vec![ParticleKind::GasNebula; n],
        time: 0.0,
    };
    let mut gas = GasState::zeros(n);
    gas.u_int = u_init;
    gas.rebuild_index_maps(&state);
    let mut du = vec![0.0_f64; n];
    let mut ax = vec![0.0_f64; n];
    let mut ay = vec![0.0_f64; n];
    let mut az = vec![0.0_f64; n];
    let mut ws = crate::lbvh::LbvhWorkspace::new();
    let mut tree = FlatLbvH::default();
    let mut h_by_p = vec![0.0_f64; n];

    let total_energy = |st: &GalaxyState, g: &GasState| -> f64 {
        let mut e = 0.0_f64;
        for i in 0..st.len() {
            let m = st.mass.get(i).copied().unwrap_or(0.0);
            let vx = st.vx.get(i).copied().unwrap_or(0.0);
            let vy = st.vy.get(i).copied().unwrap_or(0.0);
            let vz = st.vz.get(i).copied().unwrap_or(0.0);
            let u = g.u_int.get(i).copied().unwrap_or(0.0);
            e += m * (0.5 * (vx * vx + vy * vy + vz * vz) + u);
        }
        e
    };
    let measure_shock_r = |st: &GalaxyState, g: &GasState| -> f64 {
        let n_b = 48_usize;
        let r_max = 0.48_f64;
        let mut rho_sum = vec![0.0_f64; n_b];
        let mut cnt = vec![0_u32; n_b];
        for i in 0..st.len() {
            let r = (st.x.get(i).copied().unwrap_or(0.0).powi(2)
                + st.y.get(i).copied().unwrap_or(0.0).powi(2)
                + st.z.get(i).copied().unwrap_or(0.0).powi(2))
            .sqrt();
            if r >= r_max {
                continue;
            }
            let b = ((r / r_max) * 48.0).clamp(0.0, 47.0);
            let mut bi = 0_usize;
            while f64::from(u32::try_from(bi + 1).unwrap_or(48)) <= b && bi < 47 {
                bi += 1;
            }
            if let (Some(rs), Some(c)) = (rho_sum.get_mut(bi), cnt.get_mut(bi)) {
                *rs += g.rho.get(i).copied().unwrap_or(0.0);
                *c = c.saturating_add(1);
            }
        }
        let mut peak = 0.0_f64;
        let mut r_w = 0.0_f64;
        let mut w_t = 0.0_f64;
        for b in 0..n_b {
            let c = cnt.get(b).copied().unwrap_or(0);
            if c == 0 {
                continue;
            }
            let avg = rho_sum.get(b).copied().unwrap_or(0.0) / f64::from(c);
            if avg > peak {
                peak = avg;
            }
        }
        for b in 0..n_b {
            let c = cnt.get(b).copied().unwrap_or(0);
            if c == 0 {
                continue;
            }
            let avg = rho_sum.get(b).copied().unwrap_or(0.0) / f64::from(c);
            if avg >= 0.85 * peak {
                let rb = (f64::from(u32::try_from(b).unwrap_or(0)) + 0.5) / 48.0 * r_max;
                r_w += avg * rb;
                w_t += avg;
            }
        }
        if w_t > 0.0 { r_w / w_t } else { 0.0 }
    };

    let e_init = total_energy(&state, &gas);
    let mut omega = vec![1.0_f64; n];
    if let Err(e) = tree.rebuild_into(&state, &mut ws) {
        tracing::error!(error = %e, "periodic_hydro LBVH rebuild failed");
        return SedovResolutionPoint {
            n_side,
            n_particles: n,
            r1_meas: 0.0,
            r1_exact: 0.0,
            r2_meas: 0.0,
            r2_exact: 0.0,
            exponent: 0.0,
            rel_energy_err: f64::NAN,
            l1_rho_profile: f64::NAN,
            l2_rho_profile: f64::NAN,
            l1_p_profile: f64::NAN,
            passed: false,
        };
    }
    compute_periodic_sph_density_h_grad_h(
        &state, &mut gas, &tree, &params, pbox, &mut omega,
    );
    h_by_p.copy_from_slice(&gas.h_smooth);
    tree.propagate_max_h_smooth(&h_by_p);
    compute_periodic_sph_forces_sh02(
        &state, &gas, &tree, &params, pbox, &omega, false, 0.50, &mut ax, &mut ay,
        &mut az, &mut du,
    );

    let t1 = 0.025_f64;
    let t2 = 0.050_f64;
    let mut t = 0.0_f64;
    let mut r1_meas = 0.0_f64;
    let mut recorded_1 = false;
    let mut steps = 0_u32;
    while t < t2 && steps < 500 {
        let mut dt = 0.004_f64;
        for i in 0..n {
            let h = gas.h_smooth.get(i).copied().unwrap_or(dx);
            let cs = gas.sound_speed.get(i).copied().unwrap_or(1.0);
            let vx = state.vx.get(i).copied().unwrap_or(0.0);
            let vy = state.vy.get(i).copied().unwrap_or(0.0);
            let vz = state.vz.get(i).copied().unwrap_or(0.0);
            let vm = (vx * vx + vy * vy + vz * vz).sqrt();
            let cfl = params.c_cfl * h / (cs + 1.2 * vm).max(1.0e-6);
            if cfl < dt {
                dt = cfl;
            }
        }
        let target = if recorded_1 { t2 } else { t1 };
        dt = dt.clamp(5.0e-5, (target - t).max(5.0e-5));
        let hdt = 0.5 * dt;
        for i in 0..n {
            if let Some(v) = state.vx.get_mut(i) {
                *v += hdt * ax.get(i).copied().unwrap_or(0.0);
            }
            if let Some(v) = state.vy.get_mut(i) {
                *v += hdt * ay.get(i).copied().unwrap_or(0.0);
            }
            if let Some(v) = state.vz.get_mut(i) {
                *v += hdt * az.get(i).copied().unwrap_or(0.0);
            }
            if let Some(p) = state.x.get_mut(i) {
                *p = wrap_coord(
                    *p + dt * state.vx.get(i).copied().unwrap_or(0.0),
                    box_size,
                );
            }
            if let Some(p) = state.y.get_mut(i) {
                *p = wrap_coord(
                    *p + dt * state.vy.get(i).copied().unwrap_or(0.0),
                    box_size,
                );
            }
            if let Some(p) = state.z.get_mut(i) {
                *p = wrap_coord(
                    *p + dt * state.vz.get(i).copied().unwrap_or(0.0),
                    box_size,
                );
            }
            if let Some(u) = gas.u_int.get_mut(i) {
                *u = (*u + hdt * du.get(i).copied().unwrap_or(0.0)).max(1.0e-6);
            }
        }
        if let Err(e) = tree.rebuild_into(&state, &mut ws) {
            tracing::error!(error = %e, "periodic_hydro LBVH rebuild failed");
            break;
        }
        compute_periodic_sph_density_h_grad_h(
            &state, &mut gas, &tree, &params, pbox, &mut omega,
        );
        h_by_p.copy_from_slice(&gas.h_smooth);
        tree.propagate_max_h_smooth(&h_by_p);
        compute_periodic_sph_forces_sh02(
            &state, &gas, &tree, &params, pbox, &omega, false, 0.50, &mut ax, &mut ay,
            &mut az, &mut du,
        );
        for i in 0..n {
            if let Some(v) = state.vx.get_mut(i) {
                *v += hdt * ax.get(i).copied().unwrap_or(0.0);
            }
            if let Some(v) = state.vy.get_mut(i) {
                *v += hdt * ay.get(i).copied().unwrap_or(0.0);
            }
            if let Some(v) = state.vz.get_mut(i) {
                *v += hdt * az.get(i).copied().unwrap_or(0.0);
            }
            if let Some(u) = gas.u_int.get_mut(i) {
                *u = (*u + hdt * du.get(i).copied().unwrap_or(0.0)).max(1.0e-6);
            }
        }
        t += dt;
        steps = steps.saturating_add(1);
        if !recorded_1 && t >= t1 - 1.0e-7 {
            r1_meas = measure_shock_r(&state, &gas);
            recorded_1 = true;
        }
    }
    let r2_meas = measure_shock_r(&state, &gas);
    let r1_exact = sedov_taylor_radius(t1, e0, rho0, gamma);
    let r2_exact = sedov_taylor_radius(t2, e0, rho0, gamma);
    let exponent = if r1_meas > 0.0 && r2_meas > r1_meas {
        (r2_meas / r1_meas).ln() / (t2 / t1).ln()
    } else {
        0.0
    };
    // Radial-bin L1/L2 profile residuals against exact Sedov-Taylor at t2.
    let n_prof = 24_usize;
    let mut pr_sum = vec![0.0_f64; n_prof];
    let mut pp_sum = vec![0.0_f64; n_prof];
    let mut pc_cnt = vec![0_u32; n_prof];
    let r_lim = 1.15 * r2_exact;
    for i in 0..n {
        let r = (state.x.get(i).copied().unwrap_or(0.0).powi(2)
            + state.y.get(i).copied().unwrap_or(0.0).powi(2)
            + state.z.get(i).copied().unwrap_or(0.0).powi(2))
        .sqrt();
        if r >= r_lim {
            continue;
        }
        let bf = (r / r_lim) * f64::from(u32::try_from(n_prof).unwrap_or(24));
        let mut bi = 0_usize;
        while f64::from(u32::try_from(bi + 1).unwrap_or(24)) <= bf && bi + 1 < n_prof {
            bi += 1;
        }
        if let (Some(rs), Some(ps), Some(c)) =
            (pr_sum.get_mut(bi), pp_sum.get_mut(bi), pc_cnt.get_mut(bi))
        {
            *rs += gas.rho.get(i).copied().unwrap_or(0.0);
            *ps += gas.pressure.get(i).copied().unwrap_or(0.0);
            *c = c.saturating_add(1);
        }
    }
    let (mut er1, mut er2, mut sr1, mut sr2) = (0.0, 0.0, 0.0, 0.0);
    let (mut ep1, mut sp1) = (0.0, 0.0);
    for b in 0..n_prof {
        let c = pc_cnt.get(b).copied().unwrap_or(0);
        if c == 0 {
            continue;
        }
        let rb = (f64::from(u32::try_from(b).unwrap_or(0)) + 0.5)
            / f64::from(u32::try_from(n_prof).unwrap_or(24))
            * r_lim;
        let (re, pe, _) = sedov_taylor_exact_profile(rb / r2_exact, t2, e0, rho0);
        let rm = pr_sum.get(b).copied().unwrap_or(0.0) / f64::from(c);
        let pm = pp_sum.get(b).copied().unwrap_or(0.0) / f64::from(c);
        let dr = rm - re;
        er1 += dr.abs();
        er2 += dr * dr;
        sr1 += re;
        sr2 += re * re;
        ep1 += (pm - pe).abs();
        sp1 += pe;
    }
    let l1_rho_profile = er1 / sr1.max(1.0e-12);
    let l2_rho_profile = (er2 / sr2.max(1.0e-12)).sqrt();
    let l1_p_profile = ep1 / sp1.max(1.0e-12);
    let e_fin = total_energy(&state, &gas);
    let rel_energy_err = (e_fin - e_init).abs() / e_init.max(1.0e-12);
    let e1 = (r1_meas - r1_exact).abs() / r1_exact.max(1.0e-12);
    let e2 = (r2_meas - r2_exact).abs() / r2_exact.max(1.0e-12);
    let passed = e1 < 0.03 && e2 < 0.03 && (exponent - 0.4).abs() < 0.03;
    SedovResolutionPoint {
        n_side,
        n_particles: n,
        r1_meas,
        r1_exact,
        r2_meas,
        r2_exact,
        exponent,
        rel_energy_err,
        l1_rho_profile,
        l2_rho_profile,
        l1_p_profile,
        passed,
    }
}

/// Runs the periodic-box 3D Sedov-Taylor point blast validation gate (`3%`).
#[must_use]
pub fn run_periodic_sedov_3d_gate(n_side: u32) -> SedovGateReport {
    let pt = run_periodic_sedov_3d_detailed(n_side);
    SedovGateReport {
        n_particles: pt.n_particles,
        r1_meas: pt.r1_meas,
        r1_exact: pt.r1_exact,
        r2_meas: pt.r2_meas,
        r2_exact: pt.r2_exact,
        exponent: pt.exponent,
        rel_energy_err: pt.rel_energy_err,
        passed: pt.passed,
    }
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;

    fn make_uniform_periodic_lattice(box_size: f64, n_side: u32) -> GalaxyState {
        let dx = box_size / f64::from(n_side);
        let half = 0.5 * box_size;
        let rho_true = 1.0_f64;
        let mut x = Vec::new();
        let mut y = Vec::new();
        let mut z = Vec::new();
        let mut mass = Vec::new();
        for ix in 0..n_side {
            for iy in 0..n_side {
                for iz in 0..n_side {
                    x.push(-half + (f64::from(ix) + 0.5) * dx);
                    y.push(-half + (f64::from(iy) + 0.5) * dx);
                    z.push(-half + (f64::from(iz) + 0.5) * dx);
                    mass.push(rho_true * dx * dx * dx);
                }
            }
        }
        let n = x.len();
        GalaxyState {
            x,
            y,
            z,
            vx: vec![0.0; n],
            vy: vec![0.0; n],
            vz: vec![0.0; n],
            ax: vec![0.0; n],
            ay: vec![0.0; n],
            az: vec![0.0; n],
            pot: vec![0.0; n],
            mass,
            lum: vec![1.0; n],
            temp_k: vec![5000.0; n],
            kind: vec![ParticleKind::GasNebula; n],
            time: 0.0,
        }
    }

    #[test]
    fn minimum_image_and_wrap_handle_boundaries_and_non_finite() {
        let b = 1.0_f64;
        assert!((minimum_image(0.3, b) - 0.3).abs() < 1.0e-15);
        assert!((minimum_image(0.7, b) - (-0.3)).abs() < 1.0e-15);
        assert!((minimum_image(-0.7, b) - 0.3).abs() < 1.0e-15);
        assert!((minimum_image(1.2, b) - 0.2).abs() < 1.0e-15);
        assert!((minimum_image(-1.2, b) - (-0.2)).abs() < 1.0e-15);
        assert!(minimum_image(f64::NAN, b).abs() < 1.0e-15);
        assert!(minimum_image(1.0, -1.0).abs() < 1.0e-15);

        assert!((wrap_coord(0.3, b) - 0.3).abs() < 1.0e-15);
        assert!((wrap_coord(0.7, b) - (-0.3)).abs() < 1.0e-15);
        assert!((wrap_coord(-0.7, b) - 0.3).abs() < 1.0e-15);
        assert!((wrap_coord(0.5, b) - (-0.5)).abs() < 1.0e-15);
        assert!(wrap_coord(f64::INFINITY, b).abs() < 1.0e-15);
    }

    #[test]
    fn periodic_displacement_uses_minimum_image() {
        let (rx, ry, rz) = periodic_displacement(0.45, 0.0, 0.0, -0.45, 0.0, 0.0, 1.0);
        assert!((rx - (-0.1)).abs() < 1.0e-15, "rx={rx}, expected -0.1");
        assert!(ry.abs() < 1.0e-15);
        assert!(rz.abs() < 1.0e-15);
    }

    #[test]
    fn periodic_aabb_dist2_handles_wraparound_exact() {
        let b = 1.0_f64;
        // Shortest wrapped distance from px=0.45 to [-0.5, -0.4] is 0.05 (to -0.5).
        let d2 = periodic_aabb_dist2(0.45, 0.0, 0.0, -0.5, -0.1, -0.1, -0.4, 0.1, 0.1, b);
        assert!((d2 - 0.05 * 0.05).abs() < 1.0e-15, "d2={d2}");

        // Regression test: px=-0.45 to [-0.2, 0.48] wraps across -0.5 == +0.5 -> 0.07.
        let d2_reg =
            periodic_aabb_dist2(-0.45, 0.0, 0.0, -0.2, -0.1, -0.1, 0.48, 0.1, 0.1, b);
        assert!((d2_reg - 0.07 * 0.07).abs() < 1.0e-15, "d2_reg={d2_reg}");

        let d2_in =
            periodic_aabb_dist2(0.0, 0.0, 0.0, -0.1, -0.1, -0.1, 0.1, 0.1, 0.1, b);
        assert!(d2_in.abs() < 1.0e-15, "d2_in={d2_in}");
    }

    #[test]
    fn sod_exact_riemann_consistent_and_shock_drops() {
        let (rho_l, p_l) = sod_exact_riemann(-0.1, 0.0);
        let (rho_r, p_r) = sod_exact_riemann(0.1, 0.0);
        assert!((rho_l - 1.0).abs() < 1.0e-12);
        assert!((p_l - 1.0).abs() < 1.0e-12);
        assert!((rho_r - 0.125).abs() < 1.0e-12);
        assert!((p_r - 0.1).abs() < 1.0e-12);

        let (_, p_left) = sod_exact_riemann(0.15, 0.2);
        let (_, p_right) = sod_exact_riemann(0.20, 0.2);
        assert!((p_left - 0.30313).abs() < 0.01, "p_left={p_left}");
        assert!((p_left - p_right).abs() < 1.0e-10);

        let (rho_before, _) = sod_exact_riemann(0.30, 0.2);
        let (rho_after, _) = sod_exact_riemann(0.40, 0.2);
        assert!(rho_before > rho_after, "density should drop across shock");
    }

    #[test]
    fn sedov_taylor_radius_scales_as_t_pow_2_5() {
        let r1 = sedov_taylor_radius(0.1, 1.0, 1.0, 5.0 / 3.0);
        let r2 = sedov_taylor_radius(0.2, 1.0, 1.0, 5.0 / 3.0);
        let ratio = r2 / r1;
        let expected = 2.0_f64.powf(0.4);
        assert!(
            (ratio - expected).abs() < 1.0e-10,
            "ratio={ratio}, expected {expected}"
        );
    }

    #[test]
    fn periodic_sod_3d_gate_passes() {
        let rep = run_periodic_sod_3d_gate();
        assert!(
            rep.passed && rep.l1_rho < 0.025 && rep.l1_pressure < 0.025,
            "Sod gate failed: {rep:?}"
        );
    }

    #[test]
    fn periodic_sedov_3d_gate_passes() {
        let rep = run_periodic_sedov_3d_gate(20);
        assert!(rep.passed, "Sedov gate failed: {rep:?}");
    }

    #[test]
    fn periodic_lbvh_matches_direct_density_gather() {
        let box_size = 1.0_f64;
        let n_side = 8_u32;
        let dx = box_size / f64::from(n_side);
        let state = make_uniform_periodic_lattice(box_size, n_side);
        let tree = match FlatLbvH::build(&state) {
            Ok(t) => t,
            Err(e) => {
                assert_eq!(e.to_string(), "", "LBVH build failed");
                return;
            }
        };
        let h = 2.0 * dx;
        for &idx in &[0_usize, 7, 56, 255, 511] {
            let xi = state.x.get(idx).copied().unwrap_or(0.0);
            let yi = state.y.get(idx).copied().unwrap_or(0.0);
            let zi = state.z.get(idx).copied().unwrap_or(0.0);
            let mi = state.mass.get(idx).copied().unwrap_or(0.0);
            let g_dir = periodic_gather_density_at_h(
                idx, xi, yi, zi, 0.0, 0.0, 0.0, mi, h, &state, box_size,
            );
            let g_bvh = periodic_lbvh_gather_density_at_h(
                idx, xi, yi, zi, 0.0, 0.0, 0.0, mi, h, &state, &tree, box_size,
            );
            let rel_rho = (g_bvh.rho - g_dir.rho).abs() / g_dir.rho.max(1.0e-12);
            assert!(rel_rho < 1.0e-13, "idx={idx} rel_rho={rel_rho:.3e}");
            assert!((g_bvh.n_ngb - g_dir.n_ngb).abs() < 1.0e-12);
            assert!((g_dir.rho - 1.0).abs() < 0.30, "rho={}", g_dir.rho);
            assert!(g_dir.n_ngb > 1.0);
        }
    }
}
