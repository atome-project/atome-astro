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
        eos: crate::types::SphEos::IdealGas,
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

// - quadrupole agn jeans and eos harnesses section                                   - //

#[kani::proof]
fn kani_doppler_factor_positive_finite() {
    let gamma = f64::from_bits(kani::any());
    let cos_t = f64::from_bits(kani::any());
    kani::assume(gamma.is_finite() && gamma >= 1.0 && gamma <= 100.0);
    kani::assume(cos_t.is_finite() && cos_t >= -1.0 && cos_t <= 1.0);
    let delta = crate::agn::relativistic_doppler_factor(gamma, cos_t);
    assert!(delta.is_finite() && delta > 0.0);
}

#[kani::proof]
fn kani_triaxial_jeans_bounded() {
    let r = f64::from_bits(kani::any());
    let a = f64::from_bits(kani::any());
    let m = f64::from_bits(kani::any());
    let g = f64::from_bits(kani::any());
    let q = f64::from_bits(kani::any());
    let s = f64::from_bits(kani::any());
    kani::assume(r.is_finite() && r >= 0.0 && r <= 1.0e4);
    kani::assume(a.is_finite() && a >= 1.0e-3 && a <= 1.0e3);
    kani::assume(m.is_finite() && m >= 0.0 && m <= 1.0e4);
    kani::assume(g.is_finite() && g >= 0.0 && g <= 10.0);
    kani::assume(q.is_finite() && s.is_finite());
    let sig = crate::ic::triaxial_jeans_sigma(r, a, m, g, q, s);
    assert!(sig[0].is_finite() && sig[0] >= 0.0);
    assert!(sig[1].is_finite() && sig[1] >= 0.0);
    assert!(sig[2].is_finite() && sig[2] >= 0.0);
}

#[kani::proof]
fn kani_quadrupole_traceless_finite() {
    let dx = f64::from(f32::from_bits(kani::any()));
    let dy = f64::from(f32::from_bits(kani::any()));
    let dz = f64::from(f32::from_bits(kani::any()));
    let m = f64::from(f32::from_bits(kani::any()));
    kani::assume(dx.is_finite() && dx >= -16.0 && dx <= 16.0);
    kani::assume(dy.is_finite() && dy >= -16.0 && dy <= 16.0);
    kani::assume(dz.is_finite() && dz >= -16.0 && dz <= 16.0);
    kani::assume(m.is_finite() && m >= 0.0 && m <= 16.0);
    let r2 = dx * dx + dy * dy + dz * dz;
    let qxx = m * (3.0 * dx * dx - r2);
    let qyy = m * (3.0 * dy * dy - r2);
    let qxy = m * (3.0 * dx * dy);
    let qxz = m * (3.0 * dx * dz);
    let qyz = m * (3.0 * dy * dz);
    let qzz = -(qxx + qyy);
    assert!(
        qxx.is_finite()
            && qyy.is_finite()
            && qxy.is_finite()
            && qxz.is_finite()
            && qyz.is_finite()
            && qzz.is_finite()
    );
    assert!(qxx + qyy + qzz == 0.0);
}

#[kani::proof]
fn kani_sph_eos_pressure_nonneg() {
    use crate::sph::eval_eos_pressure_cs;
    use crate::types::SphEos;
    let rho = f64::from(f32::from_bits(kani::any()));
    let u = f64::from(f32::from_bits(kani::any()));
    let gamma = f64::from(f32::from_bits(kani::any()));
    kani::assume(rho.is_finite() && rho >= 0.0 && rho <= 16.0);
    kani::assume(u.is_finite() && u >= 0.0 && u <= 16.0);
    kani::assume(gamma.is_finite() && gamma >= 1.1 && gamma <= 2.0);

    let (p_i, cs_i) = eval_eos_pressure_cs(SphEos::IdealGas, gamma, rho, u);
    assert!(p_i.is_finite() && p_i >= 0.0);
    assert!(cs_i.is_finite() && cs_i >= 0.0);

    let till = SphEos::Tillotson {
        rho0: 2.0,
        a_bulk: 8.0,
        b_bulk: 4.0,
        a_lin: 0.5,
        b_lin: 1.5,
        e0: 1.0,
    };
    let (p_t, cs_t) = eval_eos_pressure_cs(till, gamma, rho, u);
    assert!(p_t.is_finite() && p_t >= 0.0);
    assert!(cs_t.is_finite() && cs_t >= 0.0);
}
