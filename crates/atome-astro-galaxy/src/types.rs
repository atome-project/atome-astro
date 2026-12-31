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
    /// Flat Morton-sorted stackless LBVH Barnes-Hut gravity.
    Lbvh,
    /// Stackless LBVH gravity coupled to 3D Wendland C2 SPH hydrodynamics.
    Sph,
}

// - state and parameter types section                                                - //

/// Structure-of-arrays state for an `N`-particle gravitational system.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use atome_astro_galaxy::types::{GalaxyState, ParticleKind};
///
/// let state = GalaxyState {
///     x: vec![-1.0, 1.0],
///     y: vec![0.0, 0.0],
///     z: vec![0.0, 0.0],
///     vx: vec![0.0, 0.0],
///     vy: vec![0.5, -0.5],
///     vz: vec![0.0, 0.0],
///     ax: vec![0.0, 0.0],
///     ay: vec![0.0, 0.0],
///     az: vec![0.0, 0.0],
///     pot: vec![0.0, 0.0],
///     mass: vec![1.0, 1.0],
///     kind: vec![ParticleKind::DiskStar, ParticleKind::DiskStar],
///     temp_k: vec![5_500.0, 5_500.0],
///     lum: vec![1.0, 1.0],
///     time: 0.0,
/// };
/// assert_eq!(state.len(), 2);
/// state.validate()?;
/// # Ok(())
/// # }
/// ```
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

/// Aligned `SoA` baryonic state for `SPH` gas particles (`GasNebula` kind).
///
/// All fields are optional and only populated when SPH hydrodynamics is
/// active. Empty vectors indicate a collisionless-only simulation.
#[derive(Debug, Clone, Default)]
pub struct GasState {
    /// SPH mass density `rho` per gas particle.
    pub rho: Vec<f64>,
    /// Adaptive smoothing length `h` targeting `N_ngb = 32` neighbors.
    pub h_smooth: Vec<f64>,
    /// Specific internal thermal energy `u_int` (`P = (gamma-1) * rho * u`).
    pub u_int: Vec<f64>,
    /// Time derivative of internal energy (`PdV` work + shock heating - cooling).
    pub du_dt: Vec<f64>,
    /// Velocity divergence `div_v` for the Balsara switch.
    pub div_v: Vec<f64>,
    /// Velocity curl magnitude `|curl_v|` for the Balsara switch.
    pub curl_v: Vec<f64>,
    /// Balsara shear-viscosity suppression factor `f_i` in `[0, 1]`.
    pub balsara_f: Vec<f64>,
    /// Star-formation rate proxy (`~ rho^1.5` above threshold).
    pub sfr: Vec<f64>,
    /// Dust-to-gas mass ratio `Z_i`.
    pub dust_frac: Vec<f64>,
    /// Stellar age driving population colors (young blue vs. old golden).
    pub star_age: Vec<f64>,
    /// Pressure `P = (gamma - 1) * rho * u_int` per gas particle.
    pub pressure: Vec<f64>,
    /// Sound speed `c_s = sqrt(gamma * (gamma - 1) * u_int)` per gas particle.
    pub sound_speed: Vec<f64>,
    /// Particle index for each gas slot `gi -> particle_idx`.
    pub gas_indices: Vec<u32>,
    /// Inverse LUT `particle_idx -> gi` (`u32::MAX` for non-gas particles).
    pub particle_to_gas: Vec<u32>,
}

impl GasState {
    /// Number of gas particles stored in this state.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.rho.len()
    }

    /// Returns `true` when no gas particles are tracked.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rho.is_empty()
    }

    /// Allocates zeroed gas state buffers for `n` gas particles.
    #[must_use]
    pub fn zeros(n: usize) -> Self {
        Self {
            rho: vec![0.0; n],
            h_smooth: vec![0.0; n],
            u_int: vec![0.0; n],
            du_dt: vec![0.0; n],
            div_v: vec![0.0; n],
            curl_v: vec![0.0; n],
            balsara_f: vec![1.0; n],
            sfr: vec![0.0; n],
            dust_frac: vec![0.0; n],
            star_age: vec![0.0; n],
            pressure: vec![0.0; n],
            sound_speed: vec![0.0; n],
            gas_indices: Vec::new(),
            particle_to_gas: Vec::new(),
        }
    }

    /// Rebuilds `gas_indices` and the `O(1)` inverse LUT `particle_to_gas`
    /// from `state.kind`.
    pub fn rebuild_index_maps(&mut self, state: &GalaxyState) {
        self.gas_indices.clear();
        self.particle_to_gas.clear();
        self.particle_to_gas.resize(state.len(), u32::MAX);
        for (i, &kind) in state.kind.iter().enumerate() {
            if kind == ParticleKind::GasNebula
                && let (Ok(i_u32), Ok(gi_u32)) =
                    (u32::try_from(i), u32::try_from(self.gas_indices.len()))
            {
                self.gas_indices.push(i_u32);
                if let Some(slot) = self.particle_to_gas.get_mut(i) {
                    *slot = gi_u32;
                }
            }
        }
    }

    /// Validates equal buffer lengths and finiteness.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Geometry`] when vector lengths disagree or any
    /// scalar is non-finite.
    pub fn validate(&self) -> Result<(), McError> {
        let n = self.rho.len();
        let ok = self.h_smooth.len() == n
            && self.u_int.len() == n
            && self.du_dt.len() == n
            && self.div_v.len() == n
            && self.curl_v.len() == n
            && self.balsara_f.len() == n
            && self.sfr.len() == n
            && self.dust_frac.len() == n
            && self.star_age.len() == n
            && self.pressure.len() == n
            && self.sound_speed.len() == n;
        if !ok {
            return Err(McError::Geometry(
                "gas state buffers have inconsistent lengths".into(),
            ));
        }
        validate_finite_slice(&self.rho, "rho")?;
        validate_finite_slice(&self.h_smooth, "h_smooth")?;
        validate_finite_slice(&self.u_int, "u_int")?;
        validate_finite_slice(&self.du_dt, "du_dt")?;
        validate_finite_slice(&self.div_v, "div_v")?;
        validate_finite_slice(&self.curl_v, "curl_v")?;
        validate_finite_slice(&self.balsara_f, "balsara_f")?;
        validate_finite_slice(&self.sfr, "sfr")?;
        validate_finite_slice(&self.dust_frac, "dust_frac")?;
        validate_finite_slice(&self.star_age, "star_age")?;
        validate_finite_slice(&self.pressure, "pressure")?;
        validate_finite_slice(&self.sound_speed, "sound_speed")?;
        Ok(())
    }
}

/// Pluggable equation of state shared across Tracks A/C (galaxies),
/// D3 (rocky planetary giant impacts), and E1 (polytropic TDE stars).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SphEos {
    /// Ideal monatomic/diatomic gas: `P = (gamma - 1) * rho * u`.
    IdealGas,
    /// Barotropic polytrope: `P = K * rho^gamma_poly`.
    Polytrope {
        /// Polytropic constant `K > 0`.
        k_poly: f64,
        /// Polytropic exponent `gamma_poly > 1`.
        gamma_poly: f64,
    },
    /// Condensed-phase Tillotson EOS for solid/rocky/icy impacts.
    Tillotson {
        /// Reference bulk density `rho_0 > 0`.
        rho0: f64,
        /// Linear bulk modulus `A >= 0`.
        a_bulk: f64,
        /// Quadratic bulk modulus `B`.
        b_bulk: f64,
        /// Asymptotic Gruneisen parameter `a >= 0`.
        a_lin: f64,
        /// Low-energy Gruneisen correction `b >= 0`.
        b_lin: f64,
        /// Reference specific energy `E_0 > 0`.
        e0: f64,
    },
}

impl SphEos {
    /// Returns a compact integer code for CUDA kernel dispatch.
    #[inline]
    #[must_use]
    pub const fn eos_code(self) -> u32 {
        match self {
            Self::IdealGas => 0,
            Self::Polytrope { .. } => 1,
            Self::Tillotson { .. } => 2,
        }
    }
}

/// SPH hydrodynamics parameters.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use atome_astro_galaxy::types::{SphEos, SphParams};
///
/// let params = SphParams::default();
/// assert_eq!(params.eos, SphEos::IdealGas);
/// params.validate()?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SphParams {
    /// Adiabatic index `gamma` (5/3 for monatomic gas, 1.4 for diatomic Sod).
    pub gamma: f64,
    /// Equation of state (`IdealGas` default preserves 0-ULP SPH hashes).
    pub eos: SphEos,
    /// Target neighbor count for adaptive smoothing length.
    pub n_ngb_target: f64,
    /// CFL coefficient for the hydro timestep.
    pub c_cfl: f64,
    /// Monaghan artificial viscosity `alpha` coefficient.
    pub alpha_visc: f64,
    /// Monaghan artificial viscosity `beta` coefficient.
    pub beta_visc: f64,
    /// Minimum smoothing length floor.
    pub h_min: f64,
    /// Minimum internal-energy floor in code units (`u >= t_min`).
    pub t_min: f64,
    /// Warm diffuse equilibrium temperature in code units.
    pub t_warm: f64,
    /// Radiative cooling timescale in code units.
    pub t_cool: f64,
    /// Critical density for star formation threshold.
    pub rho_crit_sfr: f64,
    /// Critical temperature below which star formation can occur.
    pub t_crit_sfr: f64,
    /// Kennicutt-Schmidt star-formation efficiency factor.
    pub eps_sf: f64,
}

impl Default for SphParams {
    fn default() -> Self {
        Self {
            gamma: 5.0 / 3.0,
            eos: SphEos::IdealGas,
            n_ngb_target: 32.0,
            c_cfl: 0.3,
            alpha_visc: 1.0,
            beta_visc: 2.0,
            h_min: 1.0e-4,
            t_min: 1.0e-2,
            t_warm: 0.2,
            t_cool: 0.5,
            rho_crit_sfr: 0.1,
            t_crit_sfr: 0.05,
            eps_sf: 0.02,
        }
    }
}

impl SphParams {
    /// Validates that SPH parameters are finite and physically valid.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Geometry`] on non-finite or out-of-range parameters.
    pub fn validate(&self) -> Result<(), McError> {
        if !self.gamma.is_finite() || self.gamma <= 1.0 {
            return Err(McError::Geometry("gamma must be finite and > 1".into()));
        }
        if !self.n_ngb_target.is_finite() || self.n_ngb_target <= 0.0 {
            return Err(McError::Geometry(
                "n_ngb_target must be finite and positive".into(),
            ));
        }
        if !self.c_cfl.is_finite() || self.c_cfl <= 0.0 {
            return Err(McError::Geometry(
                "c_cfl must be finite and positive".into(),
            ));
        }
        if !self.alpha_visc.is_finite() || self.alpha_visc < 0.0 {
            return Err(McError::Geometry(
                "alpha_visc must be finite and non-negative".into(),
            ));
        }
        if !self.beta_visc.is_finite() || self.beta_visc < 0.0 {
            return Err(McError::Geometry(
                "beta_visc must be finite and non-negative".into(),
            ));
        }
        if !self.h_min.is_finite() || self.h_min <= 0.0 {
            return Err(McError::Geometry(
                "h_min must be finite and positive".into(),
            ));
        }
        if !self.t_min.is_finite() || self.t_min <= 0.0 {
            return Err(McError::Geometry(
                "t_min must be finite and positive".into(),
            ));
        }
        if !self.t_warm.is_finite() || self.t_warm < self.t_min {
            return Err(McError::Geometry(
                "t_warm must be finite and >= t_min".into(),
            ));
        }
        if !self.t_cool.is_finite() || self.t_cool <= 0.0 {
            return Err(McError::Geometry(
                "t_cool must be finite and positive".into(),
            ));
        }
        if !self.rho_crit_sfr.is_finite() || self.rho_crit_sfr <= 0.0 {
            return Err(McError::Geometry(
                "rho_crit_sfr must be finite and positive".into(),
            ));
        }
        if !self.t_crit_sfr.is_finite() || self.t_crit_sfr <= 0.0 {
            return Err(McError::Geometry(
                "t_crit_sfr must be finite and positive".into(),
            ));
        }
        if !self.eps_sf.is_finite() || self.eps_sf < 0.0 {
            return Err(McError::Geometry(
                "eps_sf must be finite and non-negative".into(),
            ));
        }
        match self.eos {
            SphEos::IdealGas => {}
            SphEos::Polytrope { k_poly, gamma_poly } => {
                if !k_poly.is_finite() || k_poly <= 0.0 {
                    return Err(McError::Geometry(
                        "polytrope k_poly must be finite and > 0".into(),
                    ));
                }
                if !gamma_poly.is_finite() || gamma_poly <= 1.0 {
                    return Err(McError::Geometry(
                        "polytrope gamma_poly must be finite and > 1".into(),
                    ));
                }
            }
            SphEos::Tillotson {
                rho0,
                a_bulk,
                b_bulk,
                a_lin,
                b_lin,
                e0,
            } => {
                if !rho0.is_finite() || rho0 <= 0.0 || !e0.is_finite() || e0 <= 0.0 {
                    return Err(McError::Geometry(
                        "tillotson rho0 and e0 must be finite and > 0".into(),
                    ));
                }
                if !a_bulk.is_finite()
                    || a_bulk < 0.0
                    || !b_bulk.is_finite()
                    || !a_lin.is_finite()
                    || !b_lin.is_finite()
                {
                    return Err(McError::Geometry(
                        "tillotson moduli must be finite and a_bulk >= 0".into(),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Numerical parameters for gravitational N-body evolution.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use atome_astro_galaxy::types::SimParams;
///
/// let params = SimParams::default();
/// params.validate()?;
/// assert!(params.softening > 0.0);
/// assert!(SimParams { dt: 0.0, ..params }.validate().is_err());
/// # Ok(())
/// # }
/// ```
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
