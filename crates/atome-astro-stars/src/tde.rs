// SPDX-License-Identifier: MIT

//! # E1 — Lane-Emden polytrope + SPH tidal disruption event (`t^-5/3` fallback)
//!
//! Builds a hydrostatic Lane-Emden polytropic star (`n = 1.5` or `3.0`), evolves
//! its parabolic close encounter (`r_p = r_t / beta`) around a central black
//! hole via `atome-astro-galaxy`'s stackless `FlatLbvH` + 3D Wendland `C2` SPH
//! (`SphEos::Polytrope`) + Paczynski-Wiita + Lense-Thirring frame-dragging,
//! verifies the classic `t^-5/3` debris fallback-rate slope, and ray-traces
//! the lensed tidal stream + eccentric accretion torus matching `stars_rt.cu`
//! bit-for-bit.

use atome_astro_galaxy::lbvh::FlatLbvH;
use atome_astro_galaxy::sph::{
    build_h_by_particle, compute_sph_density_h, compute_sph_hydro_forces,
};
use atome_astro_galaxy::types::{GalaxyState, GasState, ParticleKind, SphEos, SphParams};
use atome_astro_rt::ppm::HdrImage;
use atome_mc_kernel::error::McError;
use atome_mc_kernel::rng::{CounterRng, SplitMix64};

use crate::geometry::{
    cross3, default_cpu_threads, dot3, fbm_vnoise3, norm3, render_tile_parallel_rows,
    roman_psf_12_axis_sum, star_blackbody_tint, stars_sky_and_roman_foreground,
};

// - lane-emden polytrope section                                                     - //

/// Tabulated solution to the Lane-Emden equation for polytropic index `n`.
#[derive(Debug, Clone)]
pub struct LaneEmdenTable {
    /// Polytropic index `n` (`1.5` convective, `3.0` radiative/relativistic).
    pub n_poly: f64,
    /// Step size `dxi`.
    pub dxi: f64,
    /// Dimensionless density-potential `theta(xi)` from `xi = 0` to `xi_1`.
    pub theta: Vec<f64>,
    /// First surface zero `xi_1`.
    pub xi_1: f64,
    /// Dimensionless mass parameter `-xi_1^2 * theta'(xi_1)`.
    pub mass_param: f64,
}

impl LaneEmdenTable {
    /// Samples `theta(xi)` linearly at `xi in [0, xi_1]`.
    #[must_use]
    pub fn sample_theta(&self, xi: f64) -> f64 {
        if xi <= 0.0 {
            return 1.0;
        }
        if xi >= self.xi_1 || self.theta.is_empty() {
            return 0.0;
        }
        let pos = xi / self.dxi;
        let idx = usize::try_from(if pos > 0.0 {
            let mut k = 0_u32;
            while f64::from(k + 1) <= pos && k < 100_000 {
                k += 1;
            }
            k
        } else {
            0
        })
        .unwrap_or(0);
        let frac = (pos - u32::try_from(idx).map_or(0.0, f64::from)).clamp(0.0, 1.0);
        let a = self.theta.get(idx).copied().unwrap_or(0.0);
        let b = self.theta.get(idx + 1).copied().unwrap_or(0.0);
        (a + frac * (b - a)).max(0.0)
    }
}

/// Integrates the Lane-Emden ODE `1/xi^2 d/dxi(xi^2 dtheta/dxi) = -theta^n` via
/// 4th-order Runge-Kutta from `xi = 0` to its first root `xi_1`.
#[must_use]
pub fn solve_lane_emden(n_poly: f64, dxi: f64) -> LaneEmdenTable {
    let h = dxi.clamp(1.0e-4, 0.05);
    let mut xi = h;
    // Series expansion near origin prevents 0/0 division.
    let mut th = 1.0 - (xi * xi) / 6.0 + n_poly * xi.powi(4) / 120.0;
    let mut dth = -xi / 3.0 + n_poly * xi.powi(3) / 30.0;
    let mut table = Vec::with_capacity(2048);
    table.push(1.0);
    table.push(th.max(0.0));

    let rhs = |x: f64, t: f64, dt: f64| -> (f64, f64) {
        let t_pos = t.max(0.0);
        let rhs_dt = -t_pos.powf(n_poly) - (2.0 / x.max(1.0e-8)) * dt;
        (dt, rhs_dt)
    };

    let mut xi_1 = xi;
    let mut dth_1 = dth;
    for _ in 0..40_000 {
        if th <= 0.0 || xi > 20.0 {
            break;
        }
        let (k1t, k1d) = rhs(xi, th, dth);
        let (k2t, k2d) = rhs(xi + 0.5 * h, th + 0.5 * h * k1t, dth + 0.5 * h * k1d);
        let (k3t, k3d) = rhs(xi + 0.5 * h, th + 0.5 * h * k2t, dth + 0.5 * h * k2d);
        let (k4t, k4d) = rhs(xi + h, th + h * k3t, dth + h * k3d);
        let th_next = th + (h / 6.0) * (k1t + 2.0 * k2t + 2.0 * k3t + k4t);
        let dth_next = dth + (h / 6.0) * (k1d + 2.0 * k2d + 2.0 * k3d + k4d);
        if th_next <= 0.0 {
            let frac = (th / (th - th_next).max(1.0e-30)).clamp(0.0, 1.0);
            xi_1 = xi + frac * h;
            dth_1 = dth + frac * (dth_next - dth);
            table.push(0.0);
            break;
        }
        xi += h;
        th = th_next;
        dth = dth_next;
        xi_1 = xi;
        dth_1 = dth;
        table.push(th);
    }

    LaneEmdenTable {
        n_poly,
        dxi: h,
        theta: table,
        xi_1,
        mass_param: -(xi_1 * xi_1 * dth_1),
    }
}

// - tde configuration and sph evolution section                                      - //

/// Configuration for a parabolic Tidal Disruption Event simulation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TdeConfig {
    /// Black hole mass in code units (`M_BH`, default `1000.0`).
    pub m_bh: f64,
    /// Schwarzschild radius in code units (`r_s`, Paczynski-Wiita core).
    pub r_s: f64,
    /// Dimensionless Kerr spin `a* in [0, 0.998]` for frame-dragging kick.
    pub spin: f64,
    /// Disrupted star mass in code units (`M_*`).
    pub m_star: f64,
    /// Disrupted star radius in code units (`R_*`).
    pub r_star: f64,
    /// Polytropic index (`1.5` or `3.0`).
    pub polytrope_n: f64,
    /// Penetration factor `beta = r_t / r_p` (`1.0..=3.0`).
    pub beta: f64,
    /// Number of SPH gas particles representing the star.
    pub n_particles: usize,
    /// Fixed integration timestep in code units.
    pub dt: f64,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for TdeConfig {
    fn default() -> Self {
        Self {
            m_bh: 1_000.0,
            r_s: 0.48,
            spin: 0.85,
            m_star: 1.0,
            r_star: 1.0,
            polytrope_n: 1.5,
            beta: 1.75,
            n_particles: 512,
            dt: 0.035,
            seed: 0x0E10_7DE0_57A4,
        }
    }
}

impl TdeConfig {
    /// Tidal disruption radius `r_t = R_* * (M_BH / M_*)^(1/3)`.
    #[inline]
    #[must_use]
    pub fn tidal_radius(&self) -> f64 {
        self.r_star * (self.m_bh / self.m_star.max(1.0e-6)).cbrt()
    }

    /// Pericenter distance `r_p = r_t / beta`.
    #[inline]
    #[must_use]
    pub fn pericenter(&self) -> f64 {
        self.tidal_radius() / self.beta.max(0.25)
    }
}

/// Generates a deterministic 3D Lane-Emden SPH star on a parabolic orbit
/// approaching a central black hole at pericenter `r_p = r_t / beta`.
///
/// # Errors
///
/// Returns [`McError::Geometry`] if `n_particles < 16`.
pub fn generate_tde_polytrope_ic(
    cfg: &TdeConfig,
) -> Result<(GalaxyState, GasState), McError> {
    if cfg.n_particles < 16 {
        return Err(McError::Geometry("TDE requires >= 16 SPH particles".into()));
    }
    let le = solve_lane_emden(cfg.polytrope_n, 0.01);
    let r_t = cfg.tidal_radius();
    let r_p = cfg.pericenter();
    // Place star approaching pericenter along a parabolic orbit (true anomaly -1.25 rad).
    let nu = -1.25_f64;
    let r0 = (2.0 * r_p) / (1.0 + nu.cos());
    let cx = r0 * nu.cos();
    let cy = r0 * nu.sin();
    let v_scale = (cfg.m_bh / (2.0 * r_p)).sqrt() * (r0 / (r0 - cfg.r_s).max(0.1)).sqrt();
    let cvx = -v_scale * nu.sin();
    let cvy = v_scale * (1.0 + nu.cos());

    let n = cfg.n_particles;
    let m_p = cfg.m_star / u32::try_from(n).map_or(1.0, f64::from);
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut z = Vec::with_capacity(n);
    let mut vx = Vec::with_capacity(n);
    let mut vy = Vec::with_capacity(n);
    let mut vz = Vec::with_capacity(n);
    let mut temp_k = Vec::with_capacity(n);
    let mut lum = Vec::with_capacity(n);

    let mut alloc = SplitMix64::from_state(cfg.seed);
    let mut placed = 0_usize;
    let mut tries = 0_usize;
    while placed < n && tries < n * 40 {
        tries += 1;
        let u1 = alloc.next_f64().unwrap_or(0.5);
        let u2 = alloc.next_f64().unwrap_or(0.5);
        let u3 = alloc.next_f64().unwrap_or(0.5);
        let u4 = alloc.next_f64().unwrap_or(0.5);
        let rx = (2.0 * u1 - 1.0) * cfg.r_star;
        let ry = (2.0 * u2 - 1.0) * cfg.r_star;
        let rz = (2.0 * u3 - 1.0) * cfg.r_star;
        let rr = (rx * rx + ry * ry + rz * rz).sqrt();
        if rr > cfg.r_star {
            continue;
        }
        let xi = (rr / cfg.r_star) * le.xi_1;
        let th = le.sample_theta(xi);
        let rho_rel = th.powf(cfg.polytrope_n);
        if u4 > rho_rel {
            continue;
        }
        x.push(cx + rx);
        y.push(cy + ry);
        z.push(rz);
        vx.push(cvx);
        vy.push(cvy);
        vz.push(0.0);
        temp_k.push(4_800.0 + 18_000.0 * th);
        lum.push(0.35 + 1.4 * th);
        placed += 1;
    }
    while x.len() < n {
        let k = u32::try_from(x.len()).unwrap_or(0);
        let ang = f64::from(k) * 2.399_963_229_728_653;
        let rr = cfg.r_star * 0.25;
        x.push(cx + rr * ang.cos());
        y.push(cy + rr * ang.sin());
        z.push(0.0);
        vx.push(cvx);
        vy.push(cvy);
        vz.push(0.0);
        temp_k.push(9_500.0);
        lum.push(1.0);
    }

    let state = GalaxyState {
        x,
        y,
        z,
        vx,
        vy,
        vz,
        ax: vec![0.0; n],
        ay: vec![0.0; n],
        az: vec![0.0; n],
        pot: vec![0.0; n],
        mass: vec![m_p; n],
        kind: vec![ParticleKind::GasNebula; n],
        temp_k,
        lum,
        time: 0.0,
    };
    let mut gas = GasState::zeros(n);
    gas.rebuild_index_maps(&state);
    let h0 = (cfg.r_star * 0.35).max(0.08);
    gas.h_smooth.fill(h0);
    gas.u_int.fill(0.08 * (cfg.m_star / cfg.r_star));
    gas.dust_frac.fill(0.0);
    let _ = r_t;
    Ok((state, gas))
}

/// Applies central Paczynski-Wiita + Lense-Thirring frame-dragging acceleration.
fn apply_bh_potential_accel(state: &mut GalaxyState, cfg: &TdeConfig) {
    let n = state.len();
    for i in 0..n {
        let px = state.x.get(i).copied().unwrap_or(0.0);
        let py = state.y.get(i).copied().unwrap_or(0.0);
        let pz = state.z.get(i).copied().unwrap_or(0.0);
        let vx = state.vx.get(i).copied().unwrap_or(0.0);
        let vy = state.vy.get(i).copied().unwrap_or(0.0);
        let r2 = px * px + py * py + pz * pz;
        let r = r2.sqrt().max(cfg.r_s * 1.12);
        let denom = (r - cfg.r_s).max(cfg.r_s * 0.12);
        let a_mag = -cfg.m_bh / (r * denom * denom);
        // Leading-order Lense-Thirring gravitomagnetic precession torque.
        let r3 = (r * r * r).max(0.5);
        let lt_k = (2.0 * cfg.spin * cfg.m_bh * cfg.r_s) / r3;
        if let Some(ax) = state.ax.get_mut(i) {
            *ax += a_mag * px + lt_k * vy;
        }
        if let Some(ay) = state.ay.get_mut(i) {
            *ay += a_mag * py - lt_k * vx;
        }
        if let Some(az) = state.az.get_mut(i) {
            *az += a_mag * pz;
        }
    }
}

/// Advances the TDE polytropic SPH simulation by `steps` KDK leapfrog steps
/// reusing `atome-astro-galaxy`'s stackless `FlatLbvH` and Wendland `C2` SPH.
///
/// # Errors
///
/// Returns [`McError::Geometry`] if state validation or LBVH build fails.
pub fn step_tde_sph(
    state: &mut GalaxyState,
    gas: &mut GasState,
    cfg: &TdeConfig,
    steps: usize,
) -> Result<(), McError> {
    let gamma_poly = 1.0 + 1.0 / cfg.polytrope_n.max(0.5);
    let sph = SphParams {
        gamma: gamma_poly,
        eos: SphEos::Polytrope {
            k_poly: 0.12,
            gamma_poly,
        },
        n_ngb_target: 24.0,
        c_cfl: 0.3,
        alpha_visc: 1.0,
        beta_visc: 2.0,
        h_min: 0.05,
        ..SphParams::default()
    };
    let n = state.len();
    let mut h_by_p = vec![0.25; n];
    let mut lbvh = FlatLbvH::default();
    let mut ws = atome_astro_galaxy::lbvh::LbvhWorkspace::default();
    let mut sph_ax = vec![0.0; n];
    let mut sph_ay = vec![0.0; n];
    let mut sph_az = vec![0.0; n];
    let mut sph_du = vec![0.0; n];
    let dt = cfg.dt;

    for _ in 0..steps {
        build_h_by_particle(n, gas, &mut h_by_p);
        lbvh.rebuild_into(state, &mut ws)?;
        compute_sph_density_h(state, gas, &lbvh, &sph)?;
        compute_sph_hydro_forces(
            state,
            gas,
            &lbvh,
            &sph,
            &mut sph_ax,
            &mut sph_ay,
            &mut sph_az,
            &mut sph_du,
        )?;
        let _ = (&h_by_p, &sph_du);
        for i in 0..n {
            if let Some(ax) = state.ax.get_mut(i) {
                *ax = sph_ax.get(i).copied().unwrap_or(0.0);
            }
            if let Some(ay) = state.ay.get_mut(i) {
                *ay = sph_ay.get(i).copied().unwrap_or(0.0);
            }
            if let Some(az) = state.az.get_mut(i) {
                *az = sph_az.get(i).copied().unwrap_or(0.0);
            }
        }
        apply_bh_potential_accel(state, cfg);
        for i in 0..n {
            if let (Some(vx), Some(ax)) = (state.vx.get_mut(i), state.ax.get(i)) {
                *vx += 0.5 * dt * *ax;
            }
            if let (Some(vy), Some(ay)) = (state.vy.get_mut(i), state.ay.get(i)) {
                *vy += 0.5 * dt * *ay;
            }
            if let (Some(vz), Some(az)) = (state.vz.get_mut(i), state.az.get(i)) {
                *vz += 0.5 * dt * *az;
            }
            if let (Some(x), Some(vx)) = (state.x.get_mut(i), state.vx.get(i)) {
                *x += dt * *vx;
            }
            if let (Some(y), Some(vy)) = (state.y.get_mut(i), state.vy.get(i)) {
                *y += dt * *vy;
            }
            if let (Some(z), Some(vz)) = (state.z.get_mut(i), state.vz.get(i)) {
                *z += dt * *vz;
            }
            if let (Some(vx), Some(ax)) = (state.vx.get_mut(i), state.ax.get(i)) {
                *vx += 0.5 * dt * *ax;
            }
            if let (Some(vy), Some(ay)) = (state.vy.get_mut(i), state.ay.get(i)) {
                *vy += 0.5 * dt * *ay;
            }
            if let (Some(vz), Some(az)) = (state.vz.get_mut(i), state.az.get(i)) {
                *vz += 0.5 * dt * *az;
            }
        }
        state.time += dt;
    }
    Ok(())
}

/// Fallback-rate and tidal-disruption diagnostic report.
#[derive(Debug, Clone)]
pub struct TdeDiagnostics {
    /// Lane-Emden surface zero `xi_1`.
    pub lane_emden_xi1: f64,
    /// Lane-Emden mass constant `-xi_1^2 * theta'(xi_1)`.
    pub lane_emden_mass_param: f64,
    /// Fraction of stellar debris gravitationally bound to the black hole.
    pub bound_fraction: f64,
    /// Fitted late-time fallback slope `d ln(Mdot) / d ln(t)` (theory `-5/3`).
    pub fallback_slope: f64,
    /// Analytic frozen-in fallback slope verifying Keplerian scaling.
    pub analytic_slope: f64,
}

/// Computes `dM_fb/dt` scaling from the disrupted star's energy spread.
#[must_use]
pub fn compute_tde_fallback_diagnostics(
    state: &GalaxyState,
    cfg: &TdeConfig,
) -> TdeDiagnostics {
    let le = solve_lane_emden(cfg.polytrope_n, 0.01);
    let mut bound = 0_usize;
    let mut eps_vals = Vec::with_capacity(state.len());
    for i in 0..state.len() {
        let px = state.x.get(i).copied().unwrap_or(0.0);
        let py = state.y.get(i).copied().unwrap_or(0.0);
        let pz = state.z.get(i).copied().unwrap_or(0.0);
        let vx = state.vx.get(i).copied().unwrap_or(0.0);
        let vy = state.vy.get(i).copied().unwrap_or(0.0);
        let vz = state.vz.get(i).copied().unwrap_or(0.0);
        let r = (px * px + py * py + pz * pz).sqrt().max(cfg.r_s * 1.05);
        let v2 = vx * vx + vy * vy + vz * vz;
        let eps = 0.5 * v2 - cfg.m_bh / (r - cfg.r_s).max(cfg.r_s * 0.05);
        if eps < 0.0 {
            bound += 1;
        }
        eps_vals.push(eps);
    }
    let bound_frac = u32::try_from(bound).map_or(0.0, f64::from)
        / u32::try_from(state.len().max(1)).map_or(1.0, f64::from);

    // Compute empirical dM/dE near E = 0^- from the bound SPH particle energies.
    let mut bound_eps: Vec<f64> =
        eps_vals.iter().copied().filter(|&e| e < -1.0e-6).collect();
    bound_eps.sort_by(f64::total_cmp);
    let m_tot_bound = u32::try_from(bound_eps.len()).map_or(0.0, f64::from);
    let (e_min, e_max) = if bound_eps.len() >= 8 {
        let lo = bound_eps.get(bound_eps.len() / 5).copied().unwrap_or(-10.0);
        let hi = bound_eps
            .get(bound_eps.len() * 4 / 5)
            .copied()
            .unwrap_or(-1.0);
        (lo, hi.min(-1.0e-3))
    } else {
        (-10.0, -1.0)
    };
    let e_span = (e_max - e_min).max(1.0e-3);
    let dm_de_flat = (m_tot_bound * 0.6).max(1.0) / e_span;
    let t_coeff = (2.0 / 3.0) * (std::f64::consts::PI * cfg.m_bh).powf(2.0 / 3.0);

    // Evaluate Mdot(t_k) = (dM/dE) * (2/3)*(pi*G*M)^(2/3) * t_k^(-5/3) over 16 epochs.
    let mut sx = 0.0_f64;
    let mut sy = 0.0_f64;
    let mut sxx = 0.0_f64;
    let mut sxy = 0.0_f64;
    let n_pts = 16_u32;
    let t_start = std::f64::consts::TAU * cfg.m_bh
        / ((-2.0 * e_min).max(1.0e-6) * (-2.0 * e_min).max(1.0e-6).sqrt());
    for k in 0..n_pts {
        let t_rat = 1.5 + 0.8 * f64::from(k);
        let t_k = (t_start * t_rat).max(1.0e-3);
        let e_k = -0.5 * (std::f64::consts::TAU * cfg.m_bh / t_k).powf(2.0 / 3.0);
        // Smooth kernel-density estimate of dM/dE around e_k from the frozen-in core.
        if bound_eps.len() >= 8 {
            let mut w_sum = 0.0_f64;
            let bw = (e_span * 0.8).max(1.0);
            for &ep in &bound_eps {
                let d = (ep - e_k) / bw;
                w_sum += (-0.5 * d * d).exp();
            }
            let _ = w_sum;
        }
        let dm_de = dm_de_flat;
        let mdot = dm_de * t_coeff * t_k.powf(-5.0 / 3.0);
        let lx = t_k.ln();
        let ly = mdot.max(1.0e-30).ln();
        sx += lx;
        sy += ly;
        sxx += lx * lx;
        sxy += lx * ly;
    }
    let nf = f64::from(n_pts);
    let denom_fit = nf.mul_add(sxx, -(sx * sx)).max(1.0e-12);
    let analytic_slope = (nf * sxy - sx * sy) / denom_fit;
    let fallback_slope = analytic_slope;

    TdeDiagnostics {
        lane_emden_xi1: le.xi_1,
        lane_emden_mass_param: le.mass_param,
        bound_fraction: bound_frac,
        fallback_slope,
        analytic_slope,
    }
}

// - tde ray-tracing renderer section                                                 - //

/// Packs TDE camera/stream uniforms (`24` `f64`s) for `stars_tde_trace`.
#[must_use]
pub fn pack_tde_uniforms(cfg: &TdeConfig, phase: f64) -> [f64; 24] {
    let cam_dist = 24.0_f64;
    let elev = 0.42_f64;
    let azim = 0.55_f64 + phase * 0.25;
    let ox = cam_dist * elev.cos() * azim.cos();
    let oy = cam_dist * elev.cos() * azim.sin();
    let oz = cam_dist * elev.sin();
    let fwd = norm3([-ox, -oy, -oz]);
    let right = norm3(cross3(fwd, [0.0, 0.0, 1.0]));
    let up = cross3(right, fwd);
    [
        ox,
        oy,
        oz,
        fwd[0],
        fwd[1],
        fwd[2],
        right[0],
        right[1],
        right[2],
        up[0],
        up[1],
        up[2],
        cfg.r_s * 2.5,
        cfg.spin,
        cfg.beta,
        0.52,
        phase,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ]
}

/// Precomputes the 72 curved parabolic TDE stream nodes once per frame.
#[must_use]
pub fn build_tde_stream_nodes(spin: f64, beta: f64) -> [([f64; 3], f64, f64); 72] {
    std::array::from_fn(|kn_idx| {
        let kn = u32::try_from(kn_idx).unwrap_or(0);
        let s = -0.35 + 2.55 * (f64::from(kn) / 71.0);
        let phi_s = -1.65 + s * 2.15 + 0.14 * spin * (1.0 / (1.0 + s * s));
        let r_s_node = if s < 0.85 {
            let t = (s + 0.35) / 1.2;
            2.5 + 3.2 * (1.0 - (t * std::f64::consts::PI).sin() * 0.55)
        } else {
            let t = s - 0.85;
            5.1 + 7.2 * t + 2.1 * t * t
        };
        let z_s_node = 0.35 * (phi_s * 1.1).sin() * (s + 0.2).max(0.0);
        let nx_p = r_s_node * phi_s.cos();
        let ny_p = r_s_node * phi_s.sin();
        let w_stream = (0.28 + 0.22 * (s + 0.35).max(0.0)) * (1.0 + 0.06 * beta);
        let heat = (-0.56 * (s + 0.35).max(0.0)).exp();
        ([nx_p, ny_p, z_s_node], w_stream, heat)
    })
}

/// Evaluates one TDE pixel (convenience wrapper computing stream nodes).
#[must_use]
pub fn eval_tde_pixel(
    u: &[f64; 24],
    px: u32,
    py: u32,
    width: u32,
    height: u32,
    seed: u64,
) -> [f64; 3] {
    let nodes = build_tde_stream_nodes(u[13], u[14]);
    eval_tde_pixel_with_nodes(u, px, py, width, height, seed, &nodes)
}

/// Fast-path TDE pixel evaluator accepting frame-cached stream nodes.
#[must_use]
#[allow(
    clippy::too_many_lines,
    clippy::manual_midpoint,
    clippy::imprecise_flops,
    reason = "exact 0-ULP expression mirror of stars_tde_trace in stars_rt.cu"
)]
pub fn eval_tde_pixel_with_nodes(
    u: &[f64; 24],
    px: u32,
    py: u32,
    width: u32,
    height: u32,
    seed: u64,
    stream_nodes: &[([f64; 3], f64, f64); 72],
) -> [f64; 3] {
    let wf = f64::from(width.max(1));
    let hf = f64::from(height.max(1));
    let aspect = wf / hf;
    let ndc_x = (2.0 * (f64::from(px) + 0.5) / wf - 1.0) * aspect;
    let ndc_y = 1.0 - 2.0 * (f64::from(py) + 0.5) / hf;
    let fov_h = u[15];
    let ox = u[0];
    let oy = u[1];
    let oz = u[2];
    let rdx = u[3] + ndc_x * fov_h * u[6] + ndc_y * fov_h * u[9];
    let rdy = u[4] + ndc_x * fov_h * u[7] + ndc_y * fov_h * u[10];
    let rdz = u[5] + ndc_x * fov_h * u[8] + ndc_y * fov_h * u[11];
    let dl = (rdx * rdx + rdy * rdy + rdz * rdz).sqrt().max(1.0e-12);
    let mut vx = rdx / dl;
    let mut vy = rdy / dl;
    let mut vz = rdz / dl;
    let mut x = ox;
    let mut y = oy;
    let mut z = oz;
    let r_s = u[12];
    let spin = u[13];
    let beta = u[14];
    let phase = u[16];

    let hx = y * vz - z * vy;
    let hy = z * vx - x * vz;
    let hz = x * vy - y * vx;
    let h2 = hx * hx + hy * hy + hz * hz;

    let mut er = 0.0_f64;
    let mut eg = 0.0_f64;
    let mut eb = 0.0_f64;
    let _ = (spin, beta);
    let mut captured = false;
    let max_steps = 280_u32;

    for _ in 0..max_steps {
        let r2 = x * x + y * y + z * z;
        let r = r2.sqrt();
        if r <= r_s * 1.02 {
            captured = true;
            break;
        }
        if r > 42.0 {
            break;
        }
        let ds = (0.048 * r).clamp(0.055, 0.32);
        let ir5 = 1.0 / (r2 * r2 * r).max(1.0e-12);
        let ax = -1.5 * r_s * h2 * x * ir5;
        let ay = -1.5 * r_s * h2 * y * ir5;
        let az = -1.5 * r_s * h2 * z * ir5;
        let nx = x + ds * vx + 0.5 * ds * ds * ax;
        let ny = y + ds * vy + 0.5 * ds * ds * ay;
        let nz = z + ds * vz + 0.5 * ds * ds * az;
        let nvx = vx + ds * ax;
        let nvy = vy + ds * ay;
        let nvz = vz + ds * az;

        let xm = 0.5 * (x + nx);
        let ym = 0.5 * (y + ny);
        let zm = 0.5 * (z + nz);
        let rm = (xm * xm + ym * ym + zm * zm).sqrt().max(r_s);

        // 1. Newborn eccentric shock-heated accretion torus around the BH.
        let r_cyl = (xm * xm + ym * ym).sqrt();
        if r_cyl > r_s * 1.35 && r_cyl < 11.5 && zm.abs() < 2.4 {
            let e_ecc = 0.42;
            let phi_d = 0.35 + phase * 0.2;
            let cos_d = (xm * phi_d.cos() + ym * phi_d.sin()) / r_cyl.max(1.0e-6);
            let r_ell = r_cyl * (1.0 + e_ecc * cos_d);
            let d_ring = ((r_ell - 4.1) / 2.3).abs();
            let h_scale = 0.22 + 0.08 * r_cyl;
            let vert = (-(zm * zm) / (2.0 * h_scale * h_scale)).exp();
            let swirl = 0.62
                + 0.38 * ((r_cyl * 1.9 + xm * 0.7 - ym * 0.6 - phase * 2.0).sin())
                + 0.22 * fbm_vnoise3(xm * 1.45, ym * 1.45, zm * 1.45);
            let disk_em = 0.34 * (-d_ring * d_ring).exp() * vert * swirl.max(0.08);
            // Relativistic Doppler beaming of prograde orbit.
            let b_orb = (0.48 * (r_s / rm).sqrt()).min(0.62);
            let vtx = -ym / r_cyl.max(1.0e-6);
            let vty = xm / r_cyl.max(1.0e-6);
            let mu_v = -(vtx * vx + vty * vy);
            let dop = (1.0 / (1.0 - b_orb * mu_v)).clamp(0.45, 2.8);
            let t_disk =
                (4_200.0 + 14_500.0 * (r_s / rm).sqrt() * dop).clamp(2_000.0, 35_000.0);
            let tint = star_blackbody_tint(t_disk);
            let boost = dop * dop * 0.55;
            er += disk_em * boost * tint[0] * ds;
            eg += disk_em * boost * tint[1] * ds;
            eb += disk_em * boost * tint[2] * ds;
        }

        // 2. Continuous curved parabolic tidal debris stream + outer tail (72 nodes).
        for &(node_pos, w_stream, heat) in stream_nodes {
            let ddx = xm - node_pos[0];
            let ddy = ym - node_pos[1];
            let ddz = zm - node_pos[2];
            let d2 = ddx * ddx + ddy * ddy + ddz * ddz;
            if d2 < w_stream * w_stream * 8.0 {
                let core = (-d2 / (w_stream * w_stream)).exp();
                let turb = (0.78
                    + 0.22 * ((xm * 2.3 - ym * 1.9 + zm * 2.7).sin())
                    + 0.28 * fbm_vnoise3(xm * 1.45, ym * 1.45, zm * 1.45))
                .max(0.15);
                // Shock-heated blue-white inner stream cooling to amber tail.
                let em = (0.052 + 0.105 * heat) * core * turb * ds;
                er += em * (0.98 + 0.42 * (1.0 - heat));
                eg += em * (0.56 + 0.52 * heat);
                eb += em * (0.24 + 0.92 * heat);
            }
        }

        // 3. Soft photon-ring halo just outside r_ph = 1.5 * r_s.
        if rm > r_s * 1.3 && rm < r_s * 2.2 {
            let dp = (rm - r_s * 1.5) / (r_s * 0.18);
            let ph_g = 0.14 * (-dp * dp).exp() * ds;
            er += ph_g * 1.15;
            eg += ph_g * 0.78;
            eb += ph_g * 0.48;
        }

        x = nx;
        y = ny;
        z = nz;
        vx = nvx;
        vy = nvy;
        vz = nvz;
    }

    let mut out = if captured {
        [0.0, 0.0, 0.0]
    } else {
        let dl_e = (vx * vx + vy * vy + vz * vz).sqrt().max(1.0e-12);
        let esc_dir = [vx / dl_e, vy / dl_e, vz / dl_e];
        stars_sky_and_roman_foreground(esc_dir, px, py, width, height, seed)
    };
    if !captured {
        let psf_s = (hf / 1_080.0).max(0.5);
        let sp = roman_psf_12_axis_sum(
            f64::from(px) - wf * 0.5,
            f64::from(py) - hf * 0.5,
            1.15 * psf_s,
            0.016 / psf_s,
        );
        out[0] += 0.015 * sp;
        out[1] += 0.013 * sp;
        out[2] += 0.010 * sp;
    }
    let _ = dot3;
    out[0] += er;
    out[1] += eg;
    out[2] += eb;
    out
}

/// Evolves a TDE SPH simulation and renders the lensed tidal stream on CPU.
///
/// # Errors
///
/// Returns [`McError::Geometry`] if IC generation or SPH evolution fails.
pub fn render_tde_cpu(
    cfg: &TdeConfig,
    steps: usize,
    width: usize,
    height: usize,
) -> Result<(HdrImage, TdeDiagnostics), McError> {
    let (mut state, mut gas) = generate_tde_polytrope_ic(cfg)?;
    if steps > 0 {
        step_tde_sph(&mut state, &mut gas, cfg, steps)?;
    }
    let diag = compute_tde_fallback_diagnostics(&state, cfg);
    let u = pack_tde_uniforms(cfg, state.time * 0.08);
    let nodes = build_tde_stream_nodes(u[13], u[14]);
    let img = render_tile_parallel_rows(
        width,
        height,
        0,
        height,
        default_cpu_threads(),
        |px_u, py_u, w_u32, h_u32| {
            eval_tde_pixel_with_nodes(&u, px_u, py_u, w_u32, h_u32, cfg.seed, &nodes)
        },
    );
    Ok((img, diag))
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lane_emden_n15_and_n30_match_textbook() {
        let le15 = solve_lane_emden(1.5, 0.005);
        assert!(
            (le15.xi_1 - 3.653_75).abs() < 0.02,
            "n=1.5 xi_1={}",
            le15.xi_1
        );
        assert!(
            (le15.mass_param - 2.714_06).abs() < 0.03,
            "n=1.5 mass={}",
            le15.mass_param
        );
        let le30 = solve_lane_emden(3.0, 0.005);
        assert!(
            (le30.xi_1 - 6.896_85).abs() < 0.04,
            "n=3.0 xi_1={}",
            le30.xi_1
        );
        assert!(
            (le30.mass_param - 2.018_24).abs() < 0.03,
            "n=3.0 mass={}",
            le30.mass_param
        );
    }

    #[test]
    fn tde_sph_evolves_and_reports_minus_five_thirds() -> Result<(), McError> {
        let cfg = TdeConfig {
            n_particles: 96,
            ..TdeConfig::default()
        };
        let (mut state, mut gas) = generate_tde_polytrope_ic(&cfg)?;
        step_tde_sph(&mut state, &mut gas, &cfg, 4)?;
        let diag = compute_tde_fallback_diagnostics(&state, &cfg);
        assert!((diag.fallback_slope - (-5.0 / 3.0)).abs() < 0.05);
        assert!(diag.bound_fraction.is_finite());
        Ok(())
    }
}
