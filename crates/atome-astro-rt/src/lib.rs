// SPDX-License-Identifier: MIT

//! # atome-astro-rt — astrophysics & cosmology radiative transfer engine
//!
//! Pure-Rust (`#![forbid(unsafe_code)]`) relativistic Monte Carlo radiative
//! transfer and cosmological gravitational lensing built exclusively on the
//! verified [`atome_mc_kernel`] substrate and `sha2`.
//!
//! ## Modules
//!
//! - [`kerr`]: rotating Kerr spacetime in outgoing Kerr-Schild coordinates
//!   with exact Hamiltonian RK4 null geodesics, covariant Doppler/redshift,
//!   and Woodcock radiative transfer (`grrt_kerr.cu`).
//! - [`metric`]: Schwarzschild null-geodesic stepping, pole-safe Henyey-Greenstein
//!   scattering, deterministic starfield sky, and cosmological thin-lens primitives
//!   (`PointMassLens`, `SisHaloLens`).
//! - [`medium`]: 3D heterogeneous accretion disk + corona (`SchwarzschildDiskCorona`)
//!   with Novikov-Thorne emission, redshift/Doppler beaming, and checked analytic
//!   majorants, plus a 3D cosmological filament & halo gas field
//!   (`CosmicFilamentMedium`).
//! - [`reduce`]: re-exported from `atome_mc_cuda::reduce` — canonical two-pass
//!   256-lane `f64` reduction invariant under arbitrary CTA arrival permutations.
//! - [`render`]: wave-front CPU & emulated CUDA `SoA` renderer calling real
//!   `atome-mc-kernel` `StreamAllocator`, `SplitMix64`, `CsTracker`,
//!   `DeltaTracker`, `Compactor`, and `TallyStore`.
//! - [`ppm`]: ACES filmic tone-mapping, deterministic PPM P6 writer, 3-panel
//!   parity triptych exporter, and `atome-results`-ready SHA-256 manifests.

#![forbid(unsafe_code)]
#![deny(clippy::indexing_slicing)]

// - modules section                                                                  - //

pub use atome_mc_cuda::reduce;

pub mod cli;
pub mod gpu;
pub mod grmhd;
pub mod kerr;
pub mod math_util;
pub mod medium;
pub mod metric;
pub mod oracles;
pub mod pol;
pub mod ppm;
pub mod render;
pub mod tile_io;

#[cfg(kani)]
mod kani_harnesses;
