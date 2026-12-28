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
use crate::sph::{wendland_c2, wendland_c2_grad};
use crate::types::{GalaxyState, ParticleKind};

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
/// Returns `(rho, P)` at position `x` and time `t` for the canonical Sod
/// initial conditions (`rho_L=1, P_L=1, rho_R=0.125, P_R=0.1`, `u=0`).
/// Uses Newton-Raphson for the star-region pressure `p_star`.
#[must_use]
pub fn sod_exact_riemann(x: f64, t: f64) -> (f64, f64) {
    let gamma = 1.4_f64;
    let (rho_l, p_l, u_l) = (1.0_f64, 1.0_f64, 0.0_f64);
    let (rho_r, p_r, u_r) = (0.125_f64, 0.1_f64, 0.0_f64);

    if t <= 0.0 {
        return if x < 0.0 { (rho_l, p_l) } else { (rho_r, p_r) };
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
            (rho_l, p_l)
        } else if s >= s_tl {
            (rho_l * ((p_star / p_l).ln() / gamma).exp(), p_star)
        } else {
            let fac = g5 + (g6 / c_l) * (u_l - s);
            let rho = rho_l * (fac.ln() * g4).exp();
            let p = p_l * (fac.ln() * g3).exp();
            (rho, p)
        }
    } else {
        let s_r = u_r + c_r * (g2 * p_star / p_r + g1).sqrt();
        if s >= s_r {
            (rho_r, p_r)
        } else {
            let pr = p_star / p_r;
            (rho_r * (pr + g6) / (g6 * pr + 1.0), p_star)
        }
    }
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
