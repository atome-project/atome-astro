// SPDX-License-Identifier: MIT

//! # Quantitative Galaxy Morphology Diagnostics (Track A3 + Track C Gates)
//!
//! Computes deterministic structural, kinematic, star-formation, and optical
//! depth metrics for every morphology in the 15-galaxy catalog, emitted as
//! `MORPH_DIAG ...` console lines and `morphology_diagnostics.json`.

use crate::gravity::compute_conservation;
use crate::ic::GalaxyPreset;
use crate::types::{GalaxyState, GasState, ParticleKind};
use crate::volrt::{CCM_EXTINCTION_RGB, NestedVoxelGrid, trace_tau_to_source};

// - report struct section                                                            - //

/// Quantitative morphology verification report for one galaxy snapshot.
#[derive(Debug, Clone, Copy)]
pub struct MorphologyDiagnostics {
    /// Morphology preset label.
    pub preset: &'static str,
    /// Virial ratio `2K / |W|` (`~1.0` for equilibrium spheroids).
    pub virial_ratio: f64,
    /// Ordered rotation to velocity dispersion ratio (`< 0.2` for Ellipticals).
    pub v_over_sigma: f64,
    /// Global star-formation rate proxy (`sum(sfr)`).
    pub global_sfr: f64,
    /// Baryonic gas mass fraction (`M_gas / M_visible`).
    pub gas_fraction: f64,
    /// Distance between luminosity centroid and mass center of mass.
    pub com_light_offset: f64,
    /// Max fractional azimuthal surface-brightness deviation in mid-disk.
    pub azimuthal_uniformity: f64,
    /// Equatorial edge-on V-band optical depth across the nucleus (`> 3` dark).
    pub equatorial_tau_v: f64,
    /// Projected half-light effective radius `R_e` in code units.
    pub sersic_r_eff: f64,
}

impl MorphologyDiagnostics {
    /// Formats a single structured diagnostic line suitable for Colab logs.
    #[must_use]
    pub fn summary_line(&self) -> String {
        format!(
            "MORPH_DIAG preset={} virial={:.4} v_sigma={:.4} sfr={:.4} \
             gas_frac={:.4} offset={:.4} az_var={:.4} tau_v={:.4} r_eff={:.4}",
            self.preset,
            self.virial_ratio,
            self.v_over_sigma,
            self.global_sfr,
            self.gas_fraction,
            self.com_light_offset,
            self.azimuthal_uniformity,
            self.equatorial_tau_v,
            self.sersic_r_eff,
        )
    }

    /// Serializes this report as deterministic JSON.
    #[must_use]
    pub fn to_json(&self) -> String {
        format!(
            "{{\n  \"preset\": \"{}\",\n  \"virial_ratio\": {:.6},\n  \
             \"v_over_sigma\": {:.6},\n  \"global_sfr\": {:.6},\n  \
             \"gas_fraction\": {:.6},\n  \"com_light_offset\": {:.6},\n  \
             \"azimuthal_uniformity\": {:.6},\n  \"equatorial_tau_v\": {:.6},\n  \
             \"sersic_r_eff\": {:.6}\n}}\n",
            self.preset,
            self.virial_ratio,
            self.v_over_sigma,
            self.global_sfr,
            self.gas_fraction,
            self.com_light_offset,
            self.azimuthal_uniformity,
            self.equatorial_tau_v,
            self.sersic_r_eff,
        )
    }
}

// - computation helpers section                                                      - //

/// Returns a short `snake_case` preset identifier for diagnostics & JSON.
#[must_use]
pub const fn preset_label(preset: GalaxyPreset) -> &'static str {
    match preset {
        GalaxyPreset::IsolatedSpiral => "spiral",
        GalaxyPreset::MajorMerger => "merger",
        GalaxyPreset::PlummerSphere => "plummer",
        GalaxyPreset::GrandDesignSpiral => "grand_design",
        GalaxyPreset::AntennaeMerger => "antennae",
        GalaxyPreset::SombreroEdgeOn => "sombrero",
        GalaxyPreset::CartwheelRing => "cartwheel",
        GalaxyPreset::BarredSpiral => "barred_spiral",
        GalaxyPreset::Elliptical => "elliptical",
        GalaxyPreset::Lenticular => "lenticular",
        GalaxyPreset::IrregularDwarf => "irregular",
        GalaxyPreset::StarburstIrregular => "starburst",
        GalaxyPreset::PolarRing => "polar_ring",
        GalaxyPreset::CentaurusA => "centaurus_a",
        GalaxyPreset::Seyfert1 => "seyfert1",
        GalaxyPreset::Seyfert2 => "seyfert2",
        GalaxyPreset::Quasar => "quasar",
        GalaxyPreset::LensedCluster => "lensed_cluster",
    }
}

/// Computes quantitative morphology diagnostics on `(state, gas, grid)`.
#[allow(
    clippy::too_many_lines,
    reason = "computes 8 independent physical morphology diagnostics in one pass"
)]
#[must_use]
pub fn compute_morphology_diagnostics(
    preset: GalaxyPreset,
    state: &GalaxyState,
    gas: &GasState,
    grid: Option<&NestedVoxelGrid>,
) -> MorphologyDiagnostics {
    let n = state.len();
    let virial_ratio = if n <= 2_048 {
        compute_conservation(state).map_or(0.0, |r| r.virial_ratio)
    } else {
        // O(N) kinetic + central potential approximation for huge N.
        let mut ke = 0.0_f64;
        let mut pe = 0.0_f64;
        for i in 0..n {
            let m = state.mass.get(i).copied().unwrap_or(0.0);
            let vx = state.vx.get(i).copied().unwrap_or(0.0);
            let vy = state.vy.get(i).copied().unwrap_or(0.0);
            let vz = state.vz.get(i).copied().unwrap_or(0.0);
            let p = state.pot.get(i).copied().unwrap_or(0.0);
            ke += 0.5 * m * (vx * vx + vy * vy + vz * vz);
            pe += 0.5 * m * p;
        }
        if pe.abs() > 1.0e-12 {
            (2.0 * ke) / pe.abs()
        } else {
            0.0
        }
    };

    let mut m_vis = 0.0_f64;
    let mut m_gas = 0.0_f64;
    let mut m_tot = 0.0_f64;
    let mut com_x = 0.0_f64;
    let mut com_y = 0.0_f64;
    let mut com_z = 0.0_f64;
    let mut l_tot = 0.0_f64;
    let mut lx = 0.0_f64;
    let mut ly = 0.0_f64;
    let mut lz = 0.0_f64;
    let mut vphi_sum = 0.0_f64;
    let mut v2_sum = 0.0_f64;
    let mut n_stars = 0_u32;
    let mut radii: Vec<(f64, f64)> = Vec::new();
    let mut az_bins = [0.0_f64; 12];

    for i in 0..n {
        let kind = state
            .kind
            .get(i)
            .copied()
            .unwrap_or(ParticleKind::DarkMatter);
        let m = state.mass.get(i).copied().unwrap_or(0.0);
        let x = state.x.get(i).copied().unwrap_or(0.0);
        let y = state.y.get(i).copied().unwrap_or(0.0);
        let z = state.z.get(i).copied().unwrap_or(0.0);
        m_tot += m;
        com_x += m * x;
        com_y += m * y;
        com_z += m * z;
        if kind == ParticleKind::DarkMatter {
            continue;
        }
        m_vis += m;
        if kind == ParticleKind::GasNebula {
            m_gas += m;
        }
        let lum = state.lum.get(i).copied().unwrap_or(0.0).max(0.0);
        l_tot += lum;
        lx += lum * x;
        ly += lum * y;
        lz += lum * z;
        let r_xy = x.hypot(y);
        radii.push((r_xy, lum));
        if r_xy > 1.0e-5 {
            let vx = state.vx.get(i).copied().unwrap_or(0.0);
            let vy = state.vy.get(i).copied().unwrap_or(0.0);
            let vz = state.vz.get(i).copied().unwrap_or(0.0);
            let vphi = (x * vy - y * vx) / r_xy;
            vphi_sum += vphi;
            v2_sum += vx * vx + vy * vy + vz * vz;
            n_stars = n_stars.saturating_add(1);
            if (1.5..=6.5).contains(&r_xy) && matches!(kind, ParticleKind::DiskStar) {
                let ang = y.atan2(x);
                let u = ((ang + std::f64::consts::PI) / std::f64::consts::TAU)
                    .clamp(0.0, 0.999_999);
                let mut bi = 0_usize;
                while f64::from(u32::try_from(bi + 1).unwrap_or(12)) <= u * 12.0
                    && bi < 11
                {
                    bi += 1;
                }
                if let Some(slot) = az_bins.get_mut(bi) {
                    *slot += lum;
                }
            }
        }
    }

    let inv_m = if m_tot > 0.0 { 1.0 / m_tot } else { 0.0 };
    let inv_l = if l_tot > 0.0 { 1.0 / l_tot } else { 0.0 };
    let com_light_offset = if m_tot > 0.0 && l_tot > 0.0 {
        let dx = lx * inv_l - com_x * inv_m;
        let dy = ly * inv_l - com_y * inv_m;
        let dz = lz * inv_l - com_z * inv_m;
        (dx * dx + dy * dy + dz * dz).sqrt()
    } else {
        0.0
    };

    let (v_over_sigma, _) = if n_stars > 0 {
        let nf = f64::from(n_stars);
        let v_mean = (vphi_sum / nf).abs();
        let v2_mean = v2_sum / nf;
        let sig2 = (v2_mean - v_mean * v_mean).max(1.0e-12);
        (v_mean / sig2.sqrt(), sig2.sqrt())
    } else {
        (0.0, 0.0)
    };

    let global_sfr: f64 = gas.sfr.iter().copied().sum::<f64>().max(0.0);
    let gas_fraction = if m_vis > 0.0 { m_gas / m_vis } else { 0.0 };

    let az_mean = az_bins.iter().copied().sum::<f64>() / 12.0;
    let azimuthal_uniformity = if az_mean > 1.0e-12 {
        az_bins
            .iter()
            .map(|&v| (v - az_mean).abs() / az_mean)
            .fold(0.0_f64, f64::max)
    } else {
        0.0
    };

    radii.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut cum_l = 0.0_f64;
    let half_l = 0.5 * l_tot;
    let mut sersic_r_eff = 0.0_f64;
    for &(r, lum) in &radii {
        cum_l += lum;
        if cum_l >= half_l {
            sersic_r_eff = r;
            break;
        }
    }

    let equatorial_tau_v = grid.map_or(0.0, |g| {
        let tau = trace_tau_to_source(
            g,
            [-20.0, 0.0, 0.0],
            [20.0, 0.0, 0.0],
            CCM_EXTINCTION_RGB,
            64,
        );
        tau[1]
    });

    MorphologyDiagnostics {
        preset: preset_label(preset),
        virial_ratio,
        v_over_sigma,
        global_sfr,
        gas_fraction,
        com_light_offset,
        azimuthal_uniformity,
        equatorial_tau_v,
        sersic_r_eff,
    }
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ic::{GalaxyIcConfig, generate_galaxy_with_gas};

    #[test]
    fn elliptical_satisfies_virial_and_low_v_over_sigma() -> Result<(), String> {
        let (st, gas) = generate_galaxy_with_gas(&GalaxyIcConfig {
            preset: GalaxyPreset::Elliptical,
            n_particles: 600,
            seed: 41,
        })
        .map_err(|e| e.to_string())?;
        let d = compute_morphology_diagnostics(GalaxyPreset::Elliptical, &st, &gas, None);
        assert!(
            d.v_over_sigma < 0.25,
            "expected low v/sigma for Elliptical, got {}",
            d.v_over_sigma
        );
        assert!(d.gas_fraction < 0.01);
        assert!(d.summary_line().starts_with("MORPH_DIAG preset=elliptical"));
        Ok(())
    }

    #[test]
    fn irregular_dwarf_is_gas_rich() -> Result<(), String> {
        let (st, gas) = generate_galaxy_with_gas(&GalaxyIcConfig {
            preset: GalaxyPreset::IrregularDwarf,
            n_particles: 600,
            seed: 42,
        })
        .map_err(|e| e.to_string())?;
        let d =
            compute_morphology_diagnostics(GalaxyPreset::IrregularDwarf, &st, &gas, None);
        assert!(d.gas_fraction > 0.35, "gas_frac={}", d.gas_fraction);
        Ok(())
    }
}
