// SPDX-License-Identifier: MIT

//! # atome-astro-galaxy — deterministic N-body galaxy dynamics engine
//!
//! Pure-Rust (`#![forbid(unsafe_code)]`) gravitational N-body simulator built
//! on [`atome_mc_kernel`] and [`atome_mc_cuda::reduce`]:
//!
//! - [`types`]: particle classifications, `SoA` state, solver parameters, and
//!   diagnostic report types.
//! - [`ic`]: deterministic initial-condition generators for isolated spiral
//!   galaxies, major mergers, virialized Plummer spheres, and the 0-ULP parity
//!   cluster shared with the CUDA kernel and C++20 host emulation test.
//! - [`gravity`]: bit-reproducible strict-ascending direct-sum gravity,
//!   canonical energy/momentum conservation diagnostics, and rotation curves.
//! - [`tree`]: flat-array arena Barnes-Hut octree with overflow-safe leaf
//!   handling for coincident particles.
//! - [`integrator`]: symplectic kick-drift-kick (leapfrog) time integration.
//! - [`gpu`]: optional CUDA backend and host emulation entry points.
//! - [`render`]: galaxy frame projection and visual rendering pipeline.
//! - [`hubble`]: Hubble/JWST-grade grand-design spiral and merger renderer with
//!   resumable 18K IMAX strip tiling.

#![forbid(unsafe_code)]
#![deny(clippy::indexing_slicing)]

// - modules section                                                                  - //

pub use atome_mc_cuda::reduce;

pub mod agn;
pub mod diagnostics;
pub mod gpu;
pub mod gravity;
pub mod hubble;
pub mod ic;
pub mod integrator;
pub mod lbvh;
pub mod oracles;
pub mod periodic_hydro;
pub mod render;
pub mod sph;
pub mod tree;
pub mod types;
pub mod volrt;

#[cfg(kani)]
mod kani_harnesses;
