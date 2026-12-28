// SPDX-License-Identifier: MIT

//! # Symplectic kick-drift-kick (leapfrog) N-body time integrator
//!
//! Advances [`GalaxyState`] with strict IEEE-754 operation ordering matching
//! the CUDA kernel so CPU and GPU trajectories stay locked step-for-step.

use atome_mc_kernel::error::McError;

use crate::gravity::{
    compute_conservation, compute_direct_accel, compute_direct_accel_validated,
};
use crate::tree::{BarnesHutTree, BarnesHutWorkspace};
use crate::types::{
    ConservationReport, GalaxyState, GasState, SimParams, SolverKind, SphParams,
};

// - integrator section                                                               - //

/// Allocates and initializes a [`GasState`] aligned to `state`'s `GasNebula`
/// particles with default internal energy (`0.05`) and dust fraction (`0.015`).
#[must_use]
pub fn init_gas_state(state: &GalaxyState) -> GasState {
    let mut gas_tmp = GasState::default();
    gas_tmp.rebuild_index_maps(state);
    let n_gas = gas_tmp.gas_indices.len();
    let mut gas = GasState::zeros(n_gas);
    gas.u_int.fill(0.05);
    gas.dust_frac.fill(0.015);
    gas.gas_indices = gas_tmp.gas_indices;
    gas.particle_to_gas = gas_tmp.particle_to_gas;
    gas
}

/// Evaluates initial accelerations and potentials for the chosen `solver`.
///
/// # Errors
///
/// Returns [`McError::Geometry`] when `state` or `params` fail validation.
pub fn initialize_accel(
    state: &mut GalaxyState,
    params: &SimParams,
    solver: SolverKind,
) -> Result<(), McError> {
    match solver {
        SolverKind::Direct => compute_direct_accel(state, params),
        SolverKind::Tree => {
            let tree = BarnesHutTree::build(state)?;
            tree.compute_accel(state, params)
        }
        SolverKind::Lbvh | SolverKind::Sph => {
            let tree = crate::lbvh::FlatLbvH::build(state)?;
            let eps2 = params.softening * params.softening;
            tree.compute_accel(state, params.g_const, eps2, params.theta);
            Ok(())
        }
    }
}

/// Applies the opening half-kick and full position drift in-place.
fn kick_drift_in_place(state: &mut GalaxyState, dt: f64, half_dt: f64) {
    let n = state.len();
    for i in 0..n {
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
            *x += dt * vx;
        }
        if let (Some(y), Some(&vy)) = (state.y.get_mut(i), state.vy.get(i)) {
            *y += dt * vy;
        }
        if let (Some(z), Some(&vz)) = (state.z.get_mut(i), state.vz.get(i)) {
            *z += dt * vz;
        }
    }
}

/// Applies the closing half-kick using the refreshed accelerations.
fn kick_close_in_place(state: &mut GalaxyState, half_dt: f64) {
    let n = state.len();
    for i in 0..n {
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

/// Advances `state` by one symplectic kick-drift-kick step of size `params.dt`.
///
/// Assumes `state.ax/ay/az` already hold accelerations at the current
/// positions (call [`initialize_accel`] once before stepping).
///
/// # Errors
///
/// Returns [`McError::Geometry`] when `state` or `params` fail validation.
pub fn step_kdk(
    state: &mut GalaxyState,
    params: &SimParams,
    solver: SolverKind,
) -> Result<(), McError> {
    state.validate()?;
    params.validate()?;
    let dt = params.dt;
    let half_dt = 0.5 * dt;

    kick_drift_in_place(state, dt, half_dt);
    match solver {
        SolverKind::Direct => compute_direct_accel_validated(state, params),
        SolverKind::Tree => {
            let mut ws = BarnesHutWorkspace::new();
            ws.build_validated(state);
            ws.compute_accel_validated(state, params);
        }
        SolverKind::Lbvh | SolverKind::Sph => {
            let mut ws = crate::lbvh::LbvhWorkspace::new();
            let mut tree = crate::lbvh::FlatLbvH::default();
            tree.rebuild_into(state, &mut ws)?;
            let eps2 = params.softening * params.softening;
            tree.compute_accel(state, params.g_const, eps2, params.theta);
        }
    }
    kick_close_in_place(state, half_dt);
    state.time += dt;
    Ok(())
}

/// Evolves an already-initialized `state` (and optional SPH `gas` state) by
/// `steps` KDK steps, reusing tree workspaces across steps.
///
/// For [`SolverKind::Sph`], initializes `gas` via [`init_gas_state`] when
/// empty and gas particles exist, then runs coupled Wendland C2 SPH
/// hydrodynamics with radiative cooling and Kennicutt-Schmidt SFR.
///
/// # Errors
///
/// Returns [`McError::Geometry`] on invalid input or [`McError::Estimator`] on
/// empty or non-finite conservation reduction.
pub fn advance_steps_with_gas(
    state: &mut GalaxyState,
    gas: &mut GasState,
    params: &SimParams,
    sph_params: &SphParams,
    solver: SolverKind,
    steps: u32,
) -> Result<ConservationReport, McError> {
    state.validate()?;
    params.validate()?;
    let dt = params.dt;
    let half_dt = 0.5 * dt;

    match solver {
        SolverKind::Direct => {
            for _ in 0..steps {
                kick_drift_in_place(state, dt, half_dt);
                compute_direct_accel_validated(state, params);
                kick_close_in_place(state, half_dt);
                state.time += dt;
            }
        }
        SolverKind::Tree => {
            let mut ws = BarnesHutWorkspace::new();
            for _ in 0..steps {
                kick_drift_in_place(state, dt, half_dt);
                ws.build_validated(state);
                ws.compute_accel_validated(state, params);
                kick_close_in_place(state, half_dt);
                state.time += dt;
            }
        }
        SolverKind::Lbvh => {
            let mut ws = crate::lbvh::LbvhWorkspace::new();
            let mut tree = crate::lbvh::FlatLbvH::default();
            let eps2 = params.softening * params.softening;
            for _ in 0..steps {
                kick_drift_in_place(state, dt, half_dt);
                tree.rebuild_into(state, &mut ws)?;
                tree.compute_accel(state, params.g_const, eps2, params.theta);
                kick_close_in_place(state, half_dt);
                state.time += dt;
            }
        }
        SolverKind::Sph => {
            if gas.is_empty() {
                *gas = init_gas_state(state);
            }
            let mut ws = crate::lbvh::LbvhWorkspace::new();
            let mut tree = crate::lbvh::FlatLbvH::default();
            let eps2 = params.softening * params.softening;
            if gas.is_empty() {
                for _ in 0..steps {
                    kick_drift_in_place(state, dt, half_dt);
                    tree.rebuild_into(state, &mut ws)?;
                    tree.compute_accel(state, params.g_const, eps2, params.theta);
                    kick_close_in_place(state, half_dt);
                    state.time += dt;
                }
            } else {
                for _ in 0..steps {
                    crate::sph::advance_hydro_kdk_step(
                        state,
                        gas,
                        &mut tree,
                        &mut ws,
                        sph_params,
                        params.g_const,
                        eps2,
                        params.theta,
                        dt,
                        true,
                        true,
                    )?;
                }
            }
        }
    }
    compute_conservation(state)
}

/// Evolves an already-initialized `state` by `steps` KDK steps, reusing buffers.
///
/// Validates `state` and `params` once at entry and reuses a single
/// [`BarnesHutWorkspace`] across all steps when `solver == SolverKind::Tree`.
///
/// # Errors
///
/// Returns [`McError::Geometry`] on invalid input or [`McError::Estimator`] on
/// empty or non-finite conservation reduction.
pub fn advance_steps(
    state: &mut GalaxyState,
    params: &SimParams,
    solver: SolverKind,
    steps: u32,
) -> Result<ConservationReport, McError> {
    let mut gas = GasState::default();
    let sph_params = SphParams::default();
    advance_steps_with_gas(state, &mut gas, params, &sph_params, solver, steps)
}

/// Initializes accelerations, evolves `steps` KDK steps, and returns diagnostics.
///
/// # Errors
///
/// Returns [`McError::Geometry`] on invalid input or [`McError::Estimator`] on
/// empty or non-finite conservation reduction.
pub fn simulate_steps(
    state: &mut GalaxyState,
    params: &SimParams,
    solver: SolverKind,
    steps: u32,
) -> Result<ConservationReport, McError> {
    initialize_accel(state, params, solver)?;
    advance_steps(state, params, solver, steps)
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ic::{GalaxyIcConfig, GalaxyPreset, generate_galaxy};

    #[test]
    fn kdk_conserves_energy_and_momenta_over_100_steps() -> Result<(), McError> {
        let cfg = GalaxyIcConfig {
            preset: GalaxyPreset::PlummerSphere,
            n_particles: 64,
            seed: 1234,
        };
        let mut state = generate_galaxy(&cfg)?;
        let params = SimParams {
            dt: 0.015,
            softening: 0.12,
            ..SimParams::default()
        };
        initialize_accel(&mut state, &params, SolverKind::Direct)?;
        let initial = compute_conservation(&state)?;
        let final_rep = advance_steps(&mut state, &params, SolverKind::Direct, 100)?;

        let rel_de = (final_rep.total_energy - initial.total_energy).abs()
            / initial.total_energy.abs();
        assert!(rel_de < 1.0e-3, "relative energy drift too high: {rel_de}");

        let dp = ((final_rep.momentum[0] - initial.momentum[0]).powi(2)
            + (final_rep.momentum[1] - initial.momentum[1]).powi(2)
            + (final_rep.momentum[2] - initial.momentum[2]).powi(2))
        .sqrt();
        assert!(dp < 1.0e-11, "linear momentum drift too high: {dp}");

        let dl = ((final_rep.angular_momentum[0] - initial.angular_momentum[0]).powi(2)
            + (final_rep.angular_momentum[1] - initial.angular_momentum[1]).powi(2)
            + (final_rep.angular_momentum[2] - initial.angular_momentum[2]).powi(2))
        .sqrt();
        assert!(dl < 1.0e-11, "angular momentum drift too high: {dl}");
        Ok(())
    }

    #[test]
    fn kdk_is_time_reversible() -> Result<(), McError> {
        let cfg = GalaxyIcConfig {
            preset: GalaxyPreset::PlummerSphere,
            n_particles: 32,
            seed: 4242,
        };
        let params = SimParams {
            dt: 0.015,
            softening: 0.12,
            ..SimParams::default()
        };
        let initial = generate_galaxy(&cfg)?;
        let mut state = initial.clone();

        let _ = simulate_steps(&mut state, &params, SolverKind::Direct, 40)?;
        for v in state
            .vx
            .iter_mut()
            .chain(state.vy.iter_mut())
            .chain(state.vz.iter_mut())
        {
            *v = -*v;
        }
        let _ = advance_steps(&mut state, &params, SolverKind::Direct, 40)?;
        for v in state
            .vx
            .iter_mut()
            .chain(state.vy.iter_mut())
            .chain(state.vz.iter_mut())
        {
            *v = -*v;
        }

        let mut max_err = 0.0_f64;
        for i in 0..initial.len() {
            let ex = (state.x.get(i).copied().unwrap_or(0.0)
                - initial.x.get(i).copied().unwrap_or(0.0))
            .abs();
            let evx = (state.vx.get(i).copied().unwrap_or(0.0)
                - initial.vx.get(i).copied().unwrap_or(0.0))
            .abs();
            max_err = max_err.max(ex).max(evx);
        }
        assert!(max_err < 1.0e-10, "time-reversibility error: {max_err}");
        Ok(())
    }

    #[test]
    fn kdk_is_galilean_invariant() -> Result<(), McError> {
        let cfg = GalaxyIcConfig {
            preset: GalaxyPreset::PlummerSphere,
            n_particles: 32,
            seed: 9001,
        };
        let params = SimParams {
            dt: 0.015,
            softening: 0.12,
            ..SimParams::default()
        };
        let r0 = [3.5, -2.25, 1.75];
        let v0 = [0.4, -0.3, 0.2];
        let steps = 25_u32;
        let t_end = f64::from(steps) * params.dt;

        let mut base = generate_galaxy(&cfg)?;
        let mut boosted = base.clone();
        for x in &mut boosted.x {
            *x += r0[0];
        }
        for y in &mut boosted.y {
            *y += r0[1];
        }
        for z in &mut boosted.z {
            *z += r0[2];
        }
        for vx in &mut boosted.vx {
            *vx += v0[0];
        }
        for vy in &mut boosted.vy {
            *vy += v0[1];
        }
        for vz in &mut boosted.vz {
            *vz += v0[2];
        }

        let _ = simulate_steps(&mut base, &params, SolverKind::Direct, steps)?;
        let _ = simulate_steps(&mut boosted, &params, SolverKind::Direct, steps)?;

        let mut max_err = 0.0_f64;
        for i in 0..base.len() {
            let dx = (boosted.x.get(i).copied().unwrap_or(0.0)
                - (base.x.get(i).copied().unwrap_or(0.0) + r0[0] + v0[0] * t_end))
                .abs();
            let dy = (boosted.y.get(i).copied().unwrap_or(0.0)
                - (base.y.get(i).copied().unwrap_or(0.0) + r0[1] + v0[1] * t_end))
                .abs();
            let dz = (boosted.z.get(i).copied().unwrap_or(0.0)
                - (base.z.get(i).copied().unwrap_or(0.0) + r0[2] + v0[2] * t_end))
                .abs();
            let dvx = (boosted.vx.get(i).copied().unwrap_or(0.0)
                - (base.vx.get(i).copied().unwrap_or(0.0) + v0[0]))
                .abs();
            max_err = max_err.max(dx).max(dy).max(dz).max(dvx);
        }
        assert!(max_err < 1.0e-11, "Galilean boost error: {max_err}");
        Ok(())
    }
}
