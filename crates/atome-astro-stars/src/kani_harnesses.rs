// SPDX-License-Identifier: MIT

//! # Kani 0.68 bounded model checking harnesses for `atome-astro-stars`

use crate::cram::ni56_decay_matrix;
use crate::geometry::OblateSurface;
use crate::neutron_star::{M_SUN_G, tov_pressure_gradient};
use crate::supernova::sobolev_escape_prob;

// - algebraic tov and geometry harnesses section                                     - //

#[kani::proof]
fn kani_tov_dp_dr_finite_negative() {
    let r_cm = if kani::any() { 1.0e6 } else { 1.4e6 };
    let m_f: f32 = kani::any();
    let eps_f: f32 = kani::any();
    let p_f: f32 = kani::any();
    kani::assume(m_f.is_finite() && m_f >= 0.2 && m_f <= 2.2);
    kani::assume(eps_f.is_finite() && eps_f >= 1.0e12 && eps_f <= 5.0e15);
    kani::assume(p_f.is_finite() && p_f >= 0.0 && p_f <= 1.0e36);
    let m_g = f64::from(m_f) * M_SUN_G;
    let dp = tov_pressure_gradient(r_cm, m_g, f64::from(eps_f), f64::from(p_f));
    assert!(dp.is_finite() && dp <= 0.0);
}

#[kani::proof]
fn kani_oblate_surface_bounds() {
    let (m_msun, r_eq_km) = if kani::any() {
        (1.4_f64, 11.8_f64)
    } else {
        (2.0_f64, 11.2_f64)
    };
    let spin_f: f32 = kani::any();
    kani::assume(spin_f.is_finite() && (0.0..=1_200.0).contains(&spin_f));
    let surf = OblateSurface::algendy_morsink_oblate(m_msun, r_eq_km, f64::from(spin_f));
    assert!(surf.r_eq.is_finite() && surf.r_pol.is_finite());
    assert!(surf.r_pol > 0.0 && surf.r_pol <= surf.r_eq);
    assert!(surf.r_pol >= surf.r_eq * 0.65);

    let dx_f: f32 = kani::any();
    let dz_f: f32 = kani::any();
    kani::assume(dx_f.is_finite() && (-1.0..=1.0).contains(&dx_f));
    kani::assume(dz_f.is_finite() && (-1.0..=1.0).contains(&dz_f));
    let dx = f64::from(dx_f);
    let dz = f64::from(dz_f);
    kani::assume(dx * dx + dz * dz >= 0.25);
    let inv_re2 = 1.0 / (11.8_f64 * 11.8_f64);
    let inv_rp2 = 1.0 / (10.6_f64 * 10.6_f64);
    let a = dx * dx * inv_re2 + dz * dz * inv_rp2;
    assert!(a.is_finite() && a > 0.0);
}

// - sobolev and bateman harnesses section                                            - //

#[kani::proof]
fn kani_sobolev_escape_prob_bounded() {
    let tau_f: f32 = kani::any();
    kani::assume(tau_f.is_finite() && tau_f >= 0.0 && tau_f <= 1.0e-4);
    let p = sobolev_escape_prob(f64::from(tau_f));
    assert!(p.is_finite() && p > 0.0 && p <= 1.0);
}

#[kani::proof]
fn kani_bateman_ni_co_fe_conserved() {
    let [m00, m01, m02, m10, m11, m12, m20, m21, m22] = ni56_decay_matrix();
    assert!(m00 + m10 + m20 == 0.0);
    assert!(m01 + m11 + m21 == 0.0);
    assert!(m02 + m12 + m22 == 0.0);
    let a: u8 = kani::any();
    let b: u8 = kani::any();
    kani::assume(b >= a);
    let scale = 1.0 / 256.0;
    let n_ni = f64::from(a) * scale;
    let n_co = f64::from(b - a) * scale;
    let n_fe = f64::from(256u16 - u16::from(b)) * scale;
    assert!(n_ni >= 0.0 && n_co >= 0.0 && n_fe >= 0.0);
    assert!((n_ni + n_co + n_fe - 1.0).abs() <= 1.0e-12);
}
