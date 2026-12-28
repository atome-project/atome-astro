// SPDX-License-Identifier: MIT

//! # Kani 0.68 bounded model checking harnesses for `atome-astro-galaxy`

use crate::sph::{balsara_factor, wendland_c2};
use crate::types::{SimParams, SphParams};

// - parameter validation harnesses section                                           - //

#[kani::proof]
fn kani_sim_and_sph_params_validate() {
    let sim = SimParams {
        g_const: f64::from_bits(kani::any()),
        softening: f64::from_bits(kani::any()),
        dt: f64::from_bits(kani::any()),
        theta: f64::from_bits(kani::any()),
    };
    let _ = sim.validate();

    let sph = SphParams {
        gamma: f64::from_bits(kani::any()),
        n_ngb_target: f64::from_bits(kani::any()),
        c_cfl: f64::from_bits(kani::any()),
        alpha_visc: f64::from_bits(kani::any()),
        beta_visc: f64::from_bits(kani::any()),
        h_min: f64::from_bits(kani::any()),
        t_min: f64::from_bits(kani::any()),
        t_warm: f64::from_bits(kani::any()),
        t_cool: f64::from_bits(kani::any()),
        rho_crit_sfr: f64::from_bits(kani::any()),
        t_crit_sfr: f64::from_bits(kani::any()),
        eps_sf: f64::from_bits(kani::any()),
    };
    let _ = sph.validate();
}

// - sph kernel harnesses section                                                     - //

#[kani::proof]
fn kani_balsara_factor_unit_bounded() {
    let div_v = f64::from_bits(kani::any());
    let curl = f64::from_bits(kani::any());
    let cs = f64::from_bits(kani::any());
    let h = f64::from_bits(kani::any());
    kani::assume(div_v.is_finite() && curl.is_finite() && curl >= 0.0);
    kani::assume(cs.is_finite() && cs >= 0.0 && h.is_finite() && h > 0.0);
    let f = balsara_factor(div_v, curl, cs, h);
    assert!(f.is_finite() && (0.0..=1.0).contains(&f));
}

#[kani::proof]
fn kani_wendland_c2_nonneg_and_support() {
    let q = f64::from_bits(kani::any());
    let h = f64::from_bits(kani::any());
    kani::assume(q.is_finite() && h.is_finite() && h > 0.0 && h < 1.0e6);
    kani::assume(q >= -1.0 && q <= 4.0);
    let w = wendland_c2(q, h);
    if q < 0.0 || q >= 2.0 {
        assert!(w == 0.0);
    } else {
        assert!(w >= 0.0 || w.is_nan());
    }
}

// - periodic boundary harnesses section                                              - //

#[kani::proof]
fn kani_periodic_minimum_image_bounded() {
    let d = f64::from_bits(kani::any());
    let px = f64::from_bits(kani::any());
    let lo = f64::from_bits(kani::any());
    let hi = f64::from_bits(kani::any());
    let box_size = f64::from_bits(kani::any());
    kani::assume(box_size.is_finite() && box_size >= 1.0e-3 && box_size <= 1.0e6);
    kani::assume(d.is_finite() && d >= -1.0e6 && d <= 1.0e6);
    kani::assume(px.is_finite() && px >= -1.0e6 && px <= 1.0e6);
    kani::assume(lo.is_finite() && lo >= -1.0e6 && lo <= 1.0e6);
    kani::assume(hi.is_finite() && hi >= lo && hi <= 1.0e6);

    let mi = crate::periodic_hydro::minimum_image(d, box_size);
    assert!(mi.is_finite());
    let d2 = crate::periodic_hydro::periodic_aabb_dist2(
        px, 0.0, 0.0, lo, -1.0, -1.0, hi, 1.0, 1.0, box_size,
    );
    assert!(d2.is_finite() && d2 >= 0.0);
}
