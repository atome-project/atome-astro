// SPDX-License-Identifier: MIT

//! # atome-astro — verified astrophysics & cosmology radiative transfer
//!
//! Domain-level computational astrophysics and cosmology workspace built on
//! top of the physics-agnostic `atome-mc-kernel` Monte Carlo substrate.
//!
//! ## Capabilities
//!
//! - Relativistic null-geodesic ray tracing (`metric::SchwarzschildMetric`)
//!   coupled with Woodcock null-collision radiative transfer over 3D
//!   heterogeneous accretion disks and hot coronae (`medium::SchwarzschildDiskCorona`).
//! - Cosmological thin-lens gravitational lensing (`metric::PointMassLens`,
//!   `metric::SisHaloLens`) and heterogeneous cosmic-web filament / dark-matter
//!   halo gas fields (`medium::CosmicFilamentMedium`) verified directly with
//!   `atome_mc_kernel::woodcock::DeltaTracker`.
//! - Canonical two-pass deterministic 256-lane `f64` tally reduction
//!   (`reduce::canonical_reduce_f64`) invariant under arbitrary CTA arrival
//!   permutations.
//! - Deterministic PPM P6 frame rendering, 3-panel CPU/GPU parity triptychs,
//!   and SHA-256 provenance manifests ready for archiving into `atome-results`.
//! - Multi-population N-body galaxy simulation and HDR splatting renderer
//!   ([`galaxy`], crate `atome-astro-galaxy`) with strict ascending direct
//!   summation, arena Barnes-Hut octree (`SolverKind::Tree`), symplectic KDK
//!   leapfrog, and `0`-ULP CUDA `opgraph` parity.

#![forbid(unsafe_code)]

// - re-exports section                                                               - //

pub mod oracles;

pub use atome_astro_galaxy as galaxy;
pub use atome_astro_kernel as kernel;
pub use atome_astro_rt::{gpu, grmhd, kerr, medium, metric, pol, ppm, reduce, render};
pub use atome_astro_stars as stars;

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    #[test]
    fn facade_package_name_matches_manifest() {
        assert_eq!(env!("CARGO_PKG_NAME"), "atome-astro");
    }
}
