// SPDX-License-Identifier: MIT

//! # atome-astro-stars — Track E stars, compact objects, TDE, and transients
//!
//! Pure-Rust (`#![forbid(unsafe_code)]`) astrophysics engines completing
//! Track E (`v0.3.4`):
//!
//! - [`cram`]: pure-Rust CRAM-16 (`IPF`, Isotalo & Pusa 2016) stiff nuclear
//!   decay & stellar fusion burnup solver.
//! - [`geometry`]: shared `OblateSurface` (`AlGendy & Morsink`), radial
//!   `SphericalShellProfile`, and Nancy Grace Roman 12-point PSF helpers.
//! - [`tde`]: `E1` Lane-Emden polytrope + SPH tidal disruption event & `t^-5/3`
//!   fallback-rate diagnostics.
//! - [`neutron_star`]: `E2` GR TOV solver (`SLy4`/`AP4`/`MPA1`/`H4`) +
//!   self-lensed millisecond pulsar + NICER pulse profiles.
//! - [`stellar`]: `E3` 1D stellar structure + CRAM-16 fusion + Neckel & Labs
//!   (1994) solar limb darkening + 5 HR-diagram star presets.
//! - [`supernova`]: `E4` Type Ia W7 & GW170817 kilonova + CRAM-16 radioactive
//!   chains + MC light curves + Sobolev P-Cygni line synthesis.
//! - [`gpu`]: header-free CUDA C++20 kernel descriptors (`stars_rt.cu`) and
//!   optional live-GPU execution (`--features cuda`).

#![forbid(unsafe_code)]
#![deny(clippy::indexing_slicing)]

// - modules section                                                                  - //

pub mod cram;
pub mod geometry;
pub mod gpu;
pub mod neutron_star;
pub mod oracles;
pub mod stellar;
pub mod supernova;
pub mod tde;

#[cfg(kani)]
mod kani_harnesses;
