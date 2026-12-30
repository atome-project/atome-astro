// SPDX-License-Identifier: MIT

//! # Unified `atome-astro` quantitative external oracle suite (Phase 2.2)
//!
//! Re-exports all 11 pre-registered cross-code and literature validation
//! oracles from `atome-astro-rt` (black holes), `atome-astro-galaxy`
//! (galaxies & SPH/dust), and `atome-astro-stars` (Track E compact objects,
//! stellar structure, supernovae & CRAM-16).

use atome_mc_kernel::error::McError;

pub use atome_astro_galaxy::oracles as galaxy;
pub use atome_astro_rt::oracles as black_hole;
pub use atome_astro_stars::oracles as stars;

// - combined oracle suite section                                                    - //

/// Combined result across all 11 quantitative external oracles.
#[derive(Debug, Clone)]
pub struct AllOraclesReport {
    /// Oracles 1–2: Bardeen (1973) shadow & EHT Gold (2020) polarized ring.
    pub black_hole: black_hole::BlackHoleOraclesReport,
    /// Oracles 3–6: Sod, Sedov-Taylor, quadrupole gravity CDF, CCM89/Pascucci.
    pub galaxy: galaxy::GalaxyOraclesReport,
    /// Oracles 7–11: TOV, NICER, Neckel & Labs, Nomoto W7, CRAM-16/Bateman.
    pub stars: stars::StarsOraclesReport,
    /// `true` when all 11 quantitative external oracles passed.
    pub passed: bool,
}

/// Runs all 11 quantitative external oracles across black holes, galaxies, and
/// stars/transients.
///
/// # Errors
///
/// Returns [`McError`] if any underlying physics or radiative-transfer engine
/// returns an error.
pub fn run_all_oracles() -> Result<AllOraclesReport, McError> {
    let black_hole = black_hole::run_black_hole_oracles(48)?;
    let galaxy = galaxy::run_galaxy_oracles()?;
    let stars = stars::run_stars_oracles()?;
    let passed = black_hole.passed && galaxy.passed && stars.passed;
    Ok(AllOraclesReport {
        black_hole,
        galaxy,
        stars,
        passed,
    })
}
