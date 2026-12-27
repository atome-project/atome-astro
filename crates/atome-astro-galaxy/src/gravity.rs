// SPDX-License-Identifier: MIT

//! # Direct gravitational summation, conservation diagnostics, and rotation curve
//!
//! [`compute_direct_accel`] evaluates Plummer-softened Newtonian gravity in
//! strict ascending index order `j = 0..n` so CPU and CUDA kernels match
//! bit-for-bit. Conservation integrals reduce through
//! [`atome_mc_cuda::reduce::canonical_reduce_f64`].

use atome_mc_cuda::reduce::canonical_reduce_f64;
use atome_mc_kernel::error::McError;

use crate::types::{
    ConservationReport, GalaxyState, ParticleKind, RotationBin, SimParams,
};

// - direct gravity section                                                           - //

/// Computes direct softened accelerations assuming pre-validated inputs.
pub(crate) fn compute_direct_accel_validated(
    state: &mut GalaxyState,
    params: &SimParams,
) {
    let n = state.x.len();
    let eps2 = params.softening * params.softening;
    let g = params.g_const;

    let x = &state.x;
    let y = &state.y;
    let z = &state.z;
    let mass = &state.mass;
    let ax_out = &mut state.ax;
    let ay_out = &mut state.ay;
    let az_out = &mut state.az;
    let pot_out = &mut state.pot;

    for i in 0..n {
        let (Some(&xi), Some(&yi), Some(&zi)) = (x.get(i), y.get(i), z.get(i)) else {
            break;
        };
        let mut ax_i = 0.0_f64;
        let mut ay_i = 0.0_f64;
        let mut az_i = 0.0_f64;
        let mut pot_i = 0.0_f64;

        for j in 0..n {
            if j == i {
                continue;
            }
            let (Some(&xj), Some(&yj), Some(&zj), Some(&mj)) =
                (x.get(j), y.get(j), z.get(j), mass.get(j))
            else {
                break;
            };
            let dx = xj - xi;
            let dy = yj - yi;
            let dz = zj - zi;
            let r2 = dx * dx + dy * dy + dz * dz + eps2;
            let inv_r = 1.0 / r2.sqrt();
            let inv_r3 = inv_r * inv_r * inv_r;
            let gm = g * mj;
            let s = gm * inv_r3;
            ax_i += s * dx;
            ay_i += s * dy;
            az_i += s * dz;
            pot_i -= gm * inv_r;
        }

        if let Some(dst) = ax_out.get_mut(i) {
            *dst = ax_i;
        }
        if let Some(dst) = ay_out.get_mut(i) {
            *dst = ay_i;
        }
        if let Some(dst) = az_out.get_mut(i) {
            *dst = az_i;
        }
        if let Some(dst) = pot_out.get_mut(i) {
            *dst = pot_i;
        }
    }
}

/// Computes softened Newtonian accelerations and potentials by direct summation.
///
/// Sums strictly over ascending source indices `j = 0..n` (skipping `j == i`)
/// matching CUDA `galaxy_direct_accel` bit-for-bit.
///
/// # Errors
///
/// Returns [`McError::Geometry`] when `state` or `params` fail validation.
pub fn compute_direct_accel(
    state: &mut GalaxyState,
    params: &SimParams,
) -> Result<(), McError> {
    state.validate()?;
    params.validate()?;
    compute_direct_accel_validated(state, params);
    Ok(())
}

// - diagnostics section                                                              - //

/// Populates `scratch` with one scalar term per particle and reduces canonically.
fn reduce_term(
    n: usize,
    scratch: &mut Vec<f64>,
    mut term: impl FnMut(usize) -> f64,
) -> Result<f64, McError> {
    scratch.clear();
    for i in 0..n {
        scratch.push(term(i));
    }
    canonical_reduce_f64(scratch)
}

/// Computes kinetic, potential, and total energy plus linear/angular momentum.
///
/// All scalar sums reuse a single scratch buffer and reduce through
/// [`canonical_reduce_f64`] for schedule-invariant, 0-ULP deterministic results.
///
/// # Errors
///
/// Returns [`McError::Geometry`] on invalid state or [`McError::Estimator`] on
/// empty input or non-finite reduction terms.
pub fn compute_conservation(state: &GalaxyState) -> Result<ConservationReport, McError> {
    state.validate()?;
    let n = state.len();
    let mut scratch = Vec::with_capacity(n);

    let kinetic = reduce_term(n, &mut scratch, |i| {
        let m = state.mass.get(i).copied().unwrap_or(0.0);
        let vx = state.vx.get(i).copied().unwrap_or(0.0);
        let vy = state.vy.get(i).copied().unwrap_or(0.0);
        let vz = state.vz.get(i).copied().unwrap_or(0.0);
        0.5 * m * (vx * vx + vy * vy + vz * vz)
    })?;
    let potential = 0.5
        * reduce_term(n, &mut scratch, |i| {
            let m = state.mass.get(i).copied().unwrap_or(0.0);
            let pot = state.pot.get(i).copied().unwrap_or(0.0);
            m * pot
        })?;
    let px = reduce_term(n, &mut scratch, |i| {
        state.mass.get(i).copied().unwrap_or(0.0)
            * state.vx.get(i).copied().unwrap_or(0.0)
    })?;
    let py = reduce_term(n, &mut scratch, |i| {
        state.mass.get(i).copied().unwrap_or(0.0)
            * state.vy.get(i).copied().unwrap_or(0.0)
    })?;
    let pz = reduce_term(n, &mut scratch, |i| {
        state.mass.get(i).copied().unwrap_or(0.0)
            * state.vz.get(i).copied().unwrap_or(0.0)
    })?;
    let lx = reduce_term(n, &mut scratch, |i| {
        let m = state.mass.get(i).copied().unwrap_or(0.0);
        let y = state.y.get(i).copied().unwrap_or(0.0);
        let z = state.z.get(i).copied().unwrap_or(0.0);
        let vy = state.vy.get(i).copied().unwrap_or(0.0);
        let vz = state.vz.get(i).copied().unwrap_or(0.0);
        y * (m * vz) - z * (m * vy)
    })?;
    let ly = reduce_term(n, &mut scratch, |i| {
        let m = state.mass.get(i).copied().unwrap_or(0.0);
        let x = state.x.get(i).copied().unwrap_or(0.0);
        let z = state.z.get(i).copied().unwrap_or(0.0);
        let vx = state.vx.get(i).copied().unwrap_or(0.0);
        let vz = state.vz.get(i).copied().unwrap_or(0.0);
        z * (m * vx) - x * (m * vz)
    })?;
    let lz = reduce_term(n, &mut scratch, |i| {
        let m = state.mass.get(i).copied().unwrap_or(0.0);
        let x = state.x.get(i).copied().unwrap_or(0.0);
        let y = state.y.get(i).copied().unwrap_or(0.0);
        let vx = state.vx.get(i).copied().unwrap_or(0.0);
        let vy = state.vy.get(i).copied().unwrap_or(0.0);
        x * (m * vy) - y * (m * vx)
    })?;

    let total_energy = kinetic + potential;
    let virial_ratio = 2.0 * kinetic / potential.abs().max(1.0e-30);
    Ok(ConservationReport {
        time: state.time,
        kinetic,
        potential,
        total_energy,
        virial_ratio,
        momentum: [px, py, pz],
        angular_momentum: [lx, ly, lz],
    })
}

/// Finds the radial bin index in `0..n_bins` for `r_xy` via binary search.
fn find_radial_bin(r_xy: f64, dr: f64, n_bins: usize) -> usize {
    let mut lo = 0_usize;
    let mut hi = n_bins;
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        let edge = u32::try_from(mid).map_or(f64::INFINITY, |m| f64::from(m) * dr);
        if r_xy < edge {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    lo
}

/// Computes an azimuthally averaged rotation curve over `n_bins` radial rings.
///
/// Uses `DiskStar` and `GasNebula` particles when present; otherwise falls back
/// to all non-`Smbh` particles.
#[must_use]
pub fn compute_rotation_curve(
    state: &GalaxyState,
    r_max: f64,
    n_bins: usize,
) -> Vec<RotationBin> {
    if n_bins == 0 || !r_max.is_finite() || r_max <= 0.0 {
        return Vec::new();
    }
    let Ok(n_bins_u32) = u32::try_from(n_bins) else {
        return Vec::new();
    };
    let dr = r_max / f64::from(n_bins_u32);
    let has_disk = state
        .kind
        .iter()
        .any(|k| matches!(k, ParticleKind::DiskStar | ParticleKind::GasNebula));

    let mut sums = vec![0.0_f64; n_bins];
    let mut counts = vec![0_u32; n_bins];

    for i in 0..state.len() {
        let Some(&kind) = state.kind.get(i) else {
            break;
        };
        let include = if has_disk {
            matches!(kind, ParticleKind::DiskStar | ParticleKind::GasNebula)
        } else {
            !matches!(kind, ParticleKind::Smbh)
        };
        if !include {
            continue;
        }
        let (Some(&x), Some(&y), Some(&vx), Some(&vy)) = (
            state.x.get(i),
            state.y.get(i),
            state.vx.get(i),
            state.vy.get(i),
        ) else {
            break;
        };
        let r_xy = x.hypot(y);
        if r_xy <= 1.0e-12 || r_xy >= r_max {
            continue;
        }
        let idx = find_radial_bin(r_xy, dr, n_bins);
        let v_phi = ((x * vy - y * vx) / r_xy).abs();
        if let Some(s) = sums.get_mut(idx) {
            *s += v_phi;
        }
        if let Some(c) = counts.get_mut(idx) {
            *c = c.saturating_add(1);
        }
    }

    let mut bins = Vec::with_capacity(n_bins);
    for idx in 0..n_bins {
        let Ok(idx_u32) = u32::try_from(idx) else {
            break;
        };
        let r_mid = (f64::from(idx_u32) + 0.5) * dr;
        let count = counts.get(idx).copied().unwrap_or(0);
        let sum = sums.get(idx).copied().unwrap_or(0.0);
        let v_circ_mean = if count > 0 {
            sum / f64::from(count)
        } else {
            0.0
        };
        bins.push(RotationBin {
            r_mid,
            v_circ_mean,
            count,
        });
    }
    bins
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ic::{GalaxyIcConfig, GalaxyPreset, generate_galaxy};

    #[test]
    fn direct_gravity_satisfies_newtons_third_law() -> Result<(), McError> {
        let cfg = GalaxyIcConfig {
            preset: GalaxyPreset::IsolatedSpiral,
            n_particles: 128,
            seed: 314,
        };
        let mut state = generate_galaxy(&cfg)?;
        compute_direct_accel(&mut state, &SimParams::default())?;

        let mut fx = 0.0_f64;
        let mut fy = 0.0_f64;
        let mut fz = 0.0_f64;
        for i in 0..state.len() {
            let m = state.mass.get(i).copied().unwrap_or(0.0);
            fx += m * state.ax.get(i).copied().unwrap_or(0.0);
            fy += m * state.ay.get(i).copied().unwrap_or(0.0);
            fz += m * state.az.get(i).copied().unwrap_or(0.0);
        }
        let net_force = (fx * fx + fy * fy + fz * fz).sqrt();
        assert!(
            net_force < 1.0e-13,
            "net internal force too large: {net_force}"
        );
        Ok(())
    }

    #[test]
    fn compute_conservation_rejects_empty_state() {
        let empty = GalaxyState {
            x: Vec::new(),
            y: Vec::new(),
            z: Vec::new(),
            vx: Vec::new(),
            vy: Vec::new(),
            vz: Vec::new(),
            ax: Vec::new(),
            ay: Vec::new(),
            az: Vec::new(),
            pot: Vec::new(),
            mass: Vec::new(),
            kind: Vec::new(),
            temp_k: Vec::new(),
            lum: Vec::new(),
            time: 0.0,
        };
        assert!(compute_conservation(&empty).is_err());
    }
}
