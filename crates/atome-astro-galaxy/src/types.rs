// SPDX-License-Identifier: MIT

//! # Core types for galaxy N-body simulation state and diagnostics
//!
//! Structure-of-arrays (`SoA`) particle buffers, simulation parameters, solver
//! selection, and conservation/kinematic diagnostic structs.

use atome_mc_kernel::error::McError;

// - enumerations section                                                             - //

/// Physical component tag for each simulated particle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ParticleKind {
    /// Collisionless dark-matter halo particle supporting flat rotation curves.
    DarkMatter = 0,
    /// Evolved spheroidal central bulge star.
    Bulge = 1,
    /// Rotation-supported exponential disk star.
    DiskStar = 2,
    /// Star-forming gas nebula knot concentrated along spiral arms.
    GasNebula = 3,
    /// Central supermassive black hole anchor.
    Smbh = 4,
}

/// Gravitational acceleration solver backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolverKind {
    /// Exact `O(N^2)` strict-ascending direct summation.
    Direct,
    /// Approximate `O(N log N)` Barnes-Hut octree multipole evaluation.
    Tree,
}

// - state and parameter types section                                                - //

/// Structure-of-arrays state for an `N`-particle gravitational system.
#[derive(Debug, Clone)]
pub struct GalaxyState {
    /// Particle `x` coordinates.
    pub x: Vec<f64>,
    /// Particle `y` coordinates.
    pub y: Vec<f64>,
    /// Particle `z` coordinates.
    pub z: Vec<f64>,
    /// Particle `x` velocities.
    pub vx: Vec<f64>,
    /// Particle `y` velocities.
    pub vy: Vec<f64>,
    /// Particle `z` velocities.
    pub vz: Vec<f64>,
    /// Particle `x` accelerations.
    pub ax: Vec<f64>,
    /// Particle `y` accelerations.
    pub ay: Vec<f64>,
    /// Particle `z` accelerations.
    pub az: Vec<f64>,
    /// Specific gravitational potential at each particle.
    pub pot: Vec<f64>,
    /// Particle masses (strictly positive).
    pub mass: Vec<f64>,
    /// Physical component tag per particle.
    pub kind: Vec<ParticleKind>,
    /// Effective color temperature in Kelvin for rendering.
    pub temp_k: Vec<f64>,
    /// Bolometric luminosity proxy for rendering.
    pub lum: Vec<f64>,
    /// Current simulation time in code units.
    pub time: f64,
}

impl GalaxyState {
    /// Number of particles stored in this state.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.x.len()
    }

    /// Returns `true` when this state contains zero particles.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }

    /// Validates equal buffer lengths, finiteness, and strictly positive mass.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Geometry`] when vector lengths disagree, any scalar
    /// is non-finite, or any particle mass is non-positive.
    pub fn validate(&self) -> Result<(), McError> {
        let n = self.x.len();
        let lengths_match = self.y.len() == n
            && self.z.len() == n
            && self.vx.len() == n
            && self.vy.len() == n
            && self.vz.len() == n
            && self.ax.len() == n
            && self.ay.len() == n
            && self.az.len() == n
            && self.pot.len() == n
            && self.mass.len() == n
            && self.kind.len() == n
            && self.temp_k.len() == n
            && self.lum.len() == n;
        if !lengths_match {
            return Err(McError::Geometry(
                "galaxy state buffers have inconsistent lengths".into(),
            ));
        }
        if !self.time.is_finite() {
            return Err(McError::Geometry("simulation time must be finite".into()));
        }
        validate_finite_slice(&self.x, "x")?;
        validate_finite_slice(&self.y, "y")?;
        validate_finite_slice(&self.z, "z")?;
        validate_finite_slice(&self.vx, "vx")?;
        validate_finite_slice(&self.vy, "vy")?;
        validate_finite_slice(&self.vz, "vz")?;
        validate_finite_slice(&self.ax, "ax")?;
        validate_finite_slice(&self.ay, "ay")?;
        validate_finite_slice(&self.az, "az")?;
        validate_finite_slice(&self.pot, "pot")?;
        validate_finite_slice(&self.temp_k, "temp_k")?;
        validate_finite_slice(&self.lum, "lum")?;
        if self.mass.iter().any(|m| !m.is_finite() || *m <= 0.0) {
            return Err(McError::Geometry(
                "particle masses must be finite and positive".into(),
            ));
        }
        Ok(())
    }
}

/// Checks that every element in `values` is finite.
fn validate_finite_slice(values: &[f64], label: &str) -> Result<(), McError> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(McError::Geometry(format!(
            "galaxy state buffer `{label}` contains non-finite value"
        )));
    }
    Ok(())
}

/// Numerical parameters for gravitational N-body evolution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimParams {
    /// Gravitational constant `G` in code units.
    pub g_const: f64,
    /// Plummer gravitational softening length `eps`.
    pub softening: f64,
    /// Fixed leapfrog time step `dt`.
    pub dt: f64,
    /// Barnes-Hut multipole opening angle `theta` (`0.0` forces exact leaves).
    pub theta: f64,
}

impl Default for SimParams {
    fn default() -> Self {
        Self {
            g_const: 1.0,
            softening: 0.08,
            dt: 0.015,
            theta: 0.55,
        }
    }
}

impl SimParams {
    /// Validates that simulation parameters are finite and physically valid.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Geometry`] on non-finite or out-of-range parameters.
    pub fn validate(&self) -> Result<(), McError> {
        if !self.g_const.is_finite() || self.g_const <= 0.0 {
            return Err(McError::Geometry(
                "g_const must be finite and positive".into(),
            ));
        }
        if !self.softening.is_finite() || self.softening <= 0.0 {
            return Err(McError::Geometry(
                "softening must be finite and positive".into(),
            ));
        }
        if !self.dt.is_finite() || self.dt <= 0.0 {
            return Err(McError::Geometry("dt must be finite and positive".into()));
        }
        if !self.theta.is_finite() || self.theta < 0.0 {
            return Err(McError::Geometry(
                "theta must be finite and non-negative".into(),
            ));
        }
        Ok(())
    }
}

// - diagnostics types section                                                        - //

/// Snapshot of conserved integrals and virial equilibrium diagnostics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConservationReport {
    /// Simulation time of the snapshot.
    pub time: f64,
    /// Total kinetic energy `K = 0.5 * sum(m * v^2)`.
    pub kinetic: f64,
    /// Total gravitational potential energy `W = 0.5 * sum(m * pot)`.
    pub potential: f64,
    /// Total mechanical energy `E = K + W`.
    pub total_energy: f64,
    /// Virial ratio `2K / |W|` (unity for a virialized equilibrium).
    pub virial_ratio: f64,
    /// Total linear momentum `[Px, Py, Pz]`.
    pub momentum: [f64; 3],
    /// Total angular momentum `[Lx, Ly, Lz]` about the origin.
    pub angular_momentum: [f64; 3],
}

/// One radial annulus in an azimuthal rotation-curve diagnostic.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RotationBin {
    /// Midpoint cylindrical radius of the bin.
    pub r_mid: f64,
    /// Mean circular (tangential) velocity in the bin.
    pub v_circ_mean: f64,
    /// Number of particles contributing to the bin.
    pub count: u32,
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;

    fn single_particle_state() -> GalaxyState {
        GalaxyState {
            x: vec![0.0],
            y: vec![0.0],
            z: vec![0.0],
            vx: vec![0.0],
            vy: vec![0.0],
            vz: vec![0.0],
            ax: vec![0.0],
            ay: vec![0.0],
            az: vec![0.0],
            pot: vec![0.0],
            mass: vec![1.0],
            kind: vec![ParticleKind::DiskStar],
            temp_k: vec![6_000.0],
            lum: vec![1.0],
            time: 0.0,
        }
    }

    #[test]
    fn sim_params_reject_invalid_values() {
        let mut p = SimParams {
            dt: 0.0,
            ..SimParams::default()
        };
        assert!(p.validate().is_err());

        p.dt = -0.01;
        assert!(p.validate().is_err());

        p = SimParams {
            softening: 0.0,
            ..SimParams::default()
        };
        assert!(p.validate().is_err());

        p = SimParams {
            g_const: -1.0,
            ..SimParams::default()
        };
        assert!(p.validate().is_err());

        p = SimParams {
            theta: -0.1,
            ..SimParams::default()
        };
        assert!(p.validate().is_err());

        p = SimParams {
            dt: f64::NAN,
            ..SimParams::default()
        };
        assert!(p.validate().is_err());
    }

    #[test]
    fn galaxy_state_rejects_mismatched_lengths_and_bad_values() {
        let mut mismatched = single_particle_state();
        mismatched.y.push(1.0);
        assert!(mismatched.validate().is_err());

        let mut bad_mass = single_particle_state();
        bad_mass.mass = vec![0.0];
        assert!(bad_mass.validate().is_err());

        let mut non_finite = single_particle_state();
        non_finite.x = vec![f64::INFINITY];
        assert!(non_finite.validate().is_err());

        let mut bad_time = single_particle_state();
        bad_time.time = f64::NAN;
        assert!(bad_time.validate().is_err());
    }
}
