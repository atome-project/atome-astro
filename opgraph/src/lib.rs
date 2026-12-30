// SPDX-License-Identifier: MIT

//! # Non-reassociating symbolic `ExprDag` mirrors for `atome-astro` kernels
//!
//! Records exact operation-ordered DAGs (zero commutativity, associativity, or
//! FMA folding) matching `opgraph/cpp/expr_dag.h` and `expr_dag_dump.cpp`.

use std::collections::HashMap;
use std::fmt::Write as _;

// - node and arena section                                                           - //

/// Operation tags matching `opgraph::Op` in `opgraph/cpp/expr_dag.h`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Op {
    /// Named symbolic input leaf.
    Input,
    /// Raw IEEE-754 `f64` literal bits.
    Const,
    /// Non-commutative binary addition `a + b`.
    Add,
    /// Binary subtraction `a - b`.
    Sub,
    /// Non-commutative binary multiplication `a * b`.
    Mul,
    /// Binary division `a / b`.
    Div,
    /// Unary negation `-a`.
    Neg,
    /// Unary square root `sqrt(a)`.
    Sqrt,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum NodeKey {
    Input(String),
    Const(u64),
    Bin(Op, u32, u32),
    Un(Op, u32),
}

/// Append-only hash-consed symbolic expression DAG arena.
#[derive(Default)]
pub struct Dag {
    nodes: Vec<NodeKey>,
    memo: HashMap<NodeKey, u32>,
}

impl Dag {
    /// Creates an empty symbolic DAG arena.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn intern(&mut self, key: NodeKey) -> u32 {
        if let Some(&id) = self.memo.get(&key) {
            return id;
        }
        let id = u32::try_from(self.nodes.len()).unwrap_or(u32::MAX);
        self.nodes.push(key.clone());
        self.memo.insert(key, id);
        id
    }

    /// Interns a named symbolic input leaf.
    pub fn input(&mut self, name: &str) -> u32 {
        self.intern(NodeKey::Input(name.to_owned()))
    }

    /// Interns an IEEE-754 `f64` constant keyed strictly by raw bits.
    pub fn c(&mut self, val: f64) -> u32 {
        self.intern(NodeKey::Const(val.to_bits()))
    }

    /// Interns `a + b` preserving exact operand order.
    pub fn add(&mut self, a: u32, b: u32) -> u32 {
        self.intern(NodeKey::Bin(Op::Add, a, b))
    }

    /// Interns `a - b`.
    pub fn sub(&mut self, a: u32, b: u32) -> u32 {
        self.intern(NodeKey::Bin(Op::Sub, a, b))
    }

    /// Interns `a * b` preserving exact operand order.
    pub fn mul(&mut self, a: u32, b: u32) -> u32 {
        self.intern(NodeKey::Bin(Op::Mul, a, b))
    }

    /// Interns `a / b`.
    pub fn div(&mut self, a: u32, b: u32) -> u32 {
        self.intern(NodeKey::Bin(Op::Div, a, b))
    }

    /// Interns `-a`.
    pub fn neg(&mut self, a: u32) -> u32 {
        self.intern(NodeKey::Un(Op::Neg, a))
    }

    /// Interns `sqrt(a)`.
    pub fn sqrt(&mut self, a: u32) -> u32 {
        self.intern(NodeKey::Un(Op::Sqrt, a))
    }

    /// Serializes `root` into a canonical non-reassociating S-expression.
    #[must_use]
    pub fn sexpr(&self, root: u32) -> String {
        let mut out = String::new();
        self.write_sexpr(root, &mut out);
        out
    }

    fn write_sexpr(&self, id: u32, out: &mut String) {
        let Some(key) = usize::try_from(id).ok().and_then(|i| self.nodes.get(i)) else {
            out.push_str("<err>");
            return;
        };
        match key {
            NodeKey::Input(s) => out.push_str(s),
            NodeKey::Const(bits) => {
                let _ = write!(out, "#{bits:016x}");
            }
            NodeKey::Un(op, a) => {
                let tag = match op {
                    Op::Neg => "neg",
                    Op::Sqrt => "sqrt",
                    _ => "un",
                };
                out.push('(');
                out.push_str(tag);
                out.push(' ');
                self.write_sexpr(*a, out);
                out.push(')');
            }
            NodeKey::Bin(op, a, b) => {
                let tag = match op {
                    Op::Add => "+",
                    Op::Sub => "-",
                    Op::Mul => "*",
                    Op::Div => "/",
                    _ => "bin",
                };
                out.push('(');
                out.push_str(tag);
                out.push(' ');
                self.write_sexpr(*a, out);
                out.push(' ');
                self.write_sexpr(*b, out);
                out.push(')');
            }
        }
    }
}

// - kernel formula mirrors section                                                   - //

/// Exact `wendland_c2(q, h)` kernel formula DAG.
#[must_use]
pub fn wendland_c2_sexpr(mutate_id: u32) -> String {
    let mut d = Dag::new();
    let q = d.input("q");
    let h = d.input("h");
    let pi = d.c(std::f64::consts::PI);
    let c21 = d.c(21.0);
    let c16 = d.c(16.0);
    let c1 = d.c(1.0);
    let ch = d.c(0.5);
    let c2 = d.c(2.0);
    let h2 = d.mul(h, h);
    let h3 = d.mul(h2, h);
    let den = if mutate_id == 1 {
        let p = d.mul(c16, h3);
        d.mul(p, pi) // mutated operand order
    } else {
        let p = d.mul(c16, pi);
        d.mul(p, h3)
    };
    let sigma = d.div(c21, den);
    let hq = d.mul(ch, q);
    let term = if mutate_id == 2 {
        d.add(c1, hq) // mutated sign
    } else {
        d.sub(c1, hq)
    };
    let t2 = d.mul(term, term);
    let t4 = d.mul(t2, t2);
    let two_q = d.mul(c2, q);
    let lin = d.add(two_q, c1);
    let st4 = d.mul(sigma, t4);
    let root = d.mul(st4, lin);
    d.sexpr(root)
}

/// Exact `galaxy_tree_accel` pairwise softened acceleration x-component DAG.
#[must_use]
pub fn galaxy_tree_accel_pair_sexpr(mutate_id: u32) -> String {
    let mut d = Dag::new();
    let dx = d.input("dx");
    let dy = d.input("dy");
    let dz = d.input("dz");
    let eps2 = d.input("eps2");
    let g_const = d.input("g");
    let mj = d.input("mj");
    let c1 = d.c(1.0);
    let dx2 = d.mul(dx, dx);
    let dy2 = d.mul(dy, dy);
    let dz2 = d.mul(dz, dz);
    let r2 = if mutate_id == 3 {
        // reassociated addition
        let s1 = d.add(dz2, eps2);
        let s2 = d.add(dy2, s1);
        d.add(dx2, s2)
    } else {
        let s1 = d.add(dx2, dy2);
        let s2 = d.add(s1, dz2);
        d.add(s2, eps2)
    };
    let sr = d.sqrt(r2);
    let inv_r = d.div(c1, sr);
    let inv_r2 = d.mul(inv_r, inv_r);
    let inv_r3 = d.mul(inv_r2, inv_r);
    let gm = if mutate_id == 4 {
        d.mul(mj, g_const) // swapped operands
    } else {
        d.mul(g_const, mj)
    };
    let s = if mutate_id == 5 {
        d.mul(gm, inv_r) // dropped factor
    } else {
        d.mul(gm, inv_r3)
    };
    let root = d.mul(s, dx);
    d.sexpr(root)
}

/// Exact `kerr_rk4_step` core Kerr-Schild `r^2` + `l_x` formula DAG.
#[must_use]
pub fn kerr_rk4_step_core_sexpr(mutate_id: u32) -> String {
    let mut d = Dag::new();
    let x = d.input("x");
    let y = d.input("y");
    let z = d.input("z");
    let a = d.input("a");
    let c4 = d.c(4.0);
    let ch = d.c(0.5);
    let c2 = d.c(2.0);
    let a2 = d.mul(a, a);
    let xx = d.mul(x, x);
    let yy = d.mul(y, y);
    let zz = d.mul(z, z);
    let xxyy = d.add(xx, yy);
    let xxyyzz = d.add(xxyy, zz);
    let r2s = d.sub(xxyyzz, a2);
    let r2s2 = d.mul(r2s, r2s);
    let four_a2 = d.mul(c4, a2);
    let four_a2_y = d.mul(four_a2, y);
    let four_a2_y2 = d.mul(four_a2_y, y);
    let disc_arg = d.add(r2s2, four_a2_y2);
    let disc = d.sqrt(disc_arg);
    let r2_sum = d.add(r2s, disc);
    let r2 = if mutate_id == 6 {
        d.div(r2_sum, c2) // / 2.0 instead of 0.5 *
    } else {
        d.mul(ch, r2_sum)
    };
    let r = d.sqrt(r2);
    let rx = d.mul(r, x);
    let az = d.mul(a, z);
    let num = if mutate_id == 7 {
        d.sub(rx, az) // flipped sign
    } else {
        d.add(rx, az)
    };
    let denom = d.add(r2, a2);
    let lx = d.div(num, denom);
    d.sexpr(lx)
}

/// Exact `grrt_kerr_pol_step` Landi Degl'Innocenti `K * S` Q-row formula DAG.
#[must_use]
pub fn grrt_kerr_pol_mueller_sexpr(mutate_id: u32) -> String {
    let mut d = Dag::new();
    let si = d.input("si");
    let sq = d.input("sq");
    let su = d.input("su");
    let sv = d.input("sv");
    let ai = d.input("ai");
    let aq = d.input("aq");
    let ru = d.input("ru");
    let rv = d.input("rv");
    let t0 = d.mul(aq, si);
    let t1 = d.mul(ai, sq);
    let t2 = if mutate_id == 8 {
        d.mul(ru, su) // swapped rho_U/rho_V
    } else {
        d.mul(rv, su)
    };
    let t3 = if mutate_id == 9 {
        d.mul(rv, sv) // wrong coefficient
    } else {
        d.mul(ru, sv)
    };
    let t01 = d.add(t0, t1);
    let t012 = d.add(t01, t2);
    let root = if mutate_id == 10 {
        d.add(t012, t3) // flipped -ru*sv to +ru*sv
    } else {
        d.sub(t012, t3)
    };
    d.sexpr(root)
}

/// Exact `tov_pressure_gradient` algebraic GR hydrostatic equilibrium DAG.
#[must_use]
pub fn tov_pressure_grad_sexpr(mutate_id: u32) -> String {
    let mut d = Dag::new();
    let g = d.input("g");
    let eps = d.input("eps");
    let p = d.input("p");
    let m = d.input("m");
    let r = d.input("r");
    let c2 = d.input("c2");
    let four_pi = d.input("four_pi");
    let c_two = d.c(2.0);
    let r2 = d.mul(r, r);
    let r3 = d.mul(r2, r);
    let p_c2 = d.div(p, c2);
    let num1 = d.add(eps, p_c2);
    let fpr3 = d.mul(four_pi, r3);
    let fpr3p = d.mul(fpr3, p);
    let rel_m = d.div(fpr3p, c2);
    let num2 = d.add(m, rel_m);
    let two_g = d.mul(c_two, g);
    let two_gm = d.mul(two_g, m);
    let rs = d.div(two_gm, c2);
    let r_minus_rs = if mutate_id == 11 {
        d.add(r, rs) // wrong horizon sign
    } else {
        d.sub(r, rs)
    };
    let denom = d.mul(r, r_minus_rs);
    let gn1 = d.mul(g, num1);
    let gn12 = d.mul(gn1, num2);
    let frac = d.div(gn12, denom);
    let root = d.neg(frac);
    d.sexpr(root)
}

/// Exact small-tau Sobolev escape probability Taylor formula DAG.
#[must_use]
pub fn sobolev_pcygni_sexpr(mutate_id: u32) -> String {
    let mut d = Dag::new();
    let tau = d.input("tau");
    let c1 = d.c(1.0);
    let ch = d.c(0.5);
    let c6 = d.c(6.0);
    let half_t = d.mul(ch, tau);
    let lin = d.sub(c1, half_t);
    let t2 = d.mul(tau, tau);
    let quad = d.div(t2, c6);
    let root = if mutate_id == 12 {
        d.sub(lin, quad) // flipped quadratic sign
    } else {
        d.add(lin, quad)
    };
    d.sexpr(root)
}

/// Exact `galaxy_lbvh_aabb_merge` center-of-mass x-coordinate DAG.
#[must_use]
pub fn lbvh_aabb_merge_com_sexpr(mutate_id: u32) -> String {
    let mut d = Dag::new();
    let lm = d.input("lm");
    let rm = d.input("rm");
    let lcx = d.input("lcx");
    let rcx = d.input("rcx");
    let c1 = d.c(1.0);
    let num = if mutate_id == 14 {
        let a = d.mul(rm, lcx); // swapped masses
        let b = d.mul(lm, rcx);
        d.add(a, b)
    } else {
        let a = d.mul(lm, lcx);
        let b = d.mul(rm, rcx);
        d.add(a, b)
    };
    let m = d.add(lm, rm);
    let root = if mutate_id == 13 {
        d.div(num, m) // direct division instead of mul by inverse
    } else {
        let inv_m = d.div(c1, m);
        d.mul(num, inv_m)
    };
    d.sexpr(root)
}

/// Exact `galaxy_kick_close` KDK closing kick and kinetic energy lane DAG.
#[must_use]
pub fn galaxy_nbody_kick_ke_sexpr(mutate_id: u32) -> String {
    let mut d = Dag::new();
    let dt = d.input("dt");
    let vx = d.input("vx");
    let vy = d.input("vy");
    let vz = d.input("vz");
    let ax = d.input("ax");
    let ay = d.input("ay");
    let az = d.input("az");
    let m = d.input("m");
    let ch = d.c(0.5);
    let half_dt = d.mul(ch, dt);
    let kick_x = if mutate_id == 16 {
        d.mul(dt, ax) // full dt instead of half_dt
    } else {
        d.mul(half_dt, ax)
    };
    let kick_y = d.mul(half_dt, ay);
    let kick_z = d.mul(half_dt, az);
    let nvx = d.add(vx, kick_x);
    let nvy = d.add(vy, kick_y);
    let nvz = d.add(vz, kick_z);
    let nvx2 = d.mul(nvx, nvx);
    let nvy2 = d.mul(nvy, nvy);
    let nvz2 = d.mul(nvz, nvz);
    let v2 = if mutate_id == 15 {
        let yz = d.add(nvy2, nvz2); // reassociated sum
        d.add(nvx2, yz)
    } else {
        let xy = d.add(nvx2, nvy2);
        d.add(xy, nvz2)
    };
    let hm = d.mul(ch, m);
    let root = d.mul(hm, v2);
    d.sexpr(root)
}

/// Exact `volrt_sample_hg` Henyey-Greenstein cosine scattering angle DAG.
#[must_use]
pub fn volrt_henyey_greenstein_sexpr(mutate_id: u32) -> String {
    let mut d = Dag::new();
    let g = d.input("g");
    let u1 = d.input("u1");
    let c1 = d.c(1.0);
    let c2 = d.c(2.0);
    let g2 = d.mul(g, g);
    let num_s = d.sub(c1, g2);
    let one_m_g = if mutate_id == 17 {
        d.add(c1, g) // flipped sign in denominator
    } else {
        d.sub(c1, g)
    };
    let two_g = d.mul(c2, g);
    let two_g_u = d.mul(two_g, u1);
    let den_s = d.add(one_m_g, two_g_u);
    let s = d.div(num_s, den_s);
    let one_p_g2 = d.add(c1, g2);
    let s2 = d.mul(s, s);
    let num_ct = if mutate_id == 18 {
        d.add(one_p_g2, s2) // flipped sign on s^2
    } else {
        d.sub(one_p_g2, s2)
    };
    let root = d.div(num_ct, two_g);
    d.sexpr(root)
}

/// Exact `astro_bend_geodesic` Schwarzschild deflection `du` update DAG.
#[must_use]
pub fn grrt_woodcock_bend_du_sexpr(mutate_id: u32) -> String {
    let mut d = Dag::new();
    let px = d.input("px");
    let py = d.input("py");
    let pz = d.input("pz");
    let du = d.input("du");
    let dv = d.input("dv");
    let dw = d.input("dw");
    let r_s = d.input("r_s");
    let ds = d.input("ds");
    let c_coeff = if mutate_id == 19 {
        d.c(1.5) // flipped deflection sign
    } else {
        d.c(-1.5)
    };
    let px2 = d.mul(px, px);
    let py2 = d.mul(py, py);
    let pz2 = d.mul(pz, pz);
    let pxy = d.add(px2, py2);
    let r2 = d.add(pxy, pz2);
    let r = d.sqrt(r2);
    let pydw = d.mul(py, dw);
    let pzdv = d.mul(pz, dv);
    let hx = d.sub(pydw, pzdv);
    let pzdu = d.mul(pz, du);
    let pxdw = d.mul(px, dw);
    let hy = d.sub(pzdu, pxdw);
    let pxdv = d.mul(px, dv);
    let pydu = d.mul(py, du);
    let hz = d.sub(pxdv, pydu);
    let hx2 = d.mul(hx, hx);
    let hy2 = d.mul(hy, hy);
    let hz2 = d.mul(hz, hz);
    let hxy = d.add(hx2, hy2);
    let h2 = d.add(hxy, hz2);
    let r5 = if mutate_id == 20 {
        d.mul(r2, r) // r^3 instead of r^5
    } else {
        let r4 = d.mul(r2, r2);
        d.mul(r4, r)
    };
    let crs = d.mul(c_coeff, r_s);
    let crsh2 = d.mul(crs, h2);
    let k = d.div(crsh2, r5);
    let kpx = d.mul(k, px);
    let dskpx = d.mul(ds, kpx);
    let root = d.add(du, dskpx);
    d.sexpr(root)
}

/// Exact `pp_aces` ACES filmic tone-mapping rational curve DAG.
#[must_use]
pub fn postproc_aces_filmic_sexpr(mutate_id: u32) -> String {
    let mut d = Dag::new();
    let v = d.input("v");
    let c_a = if mutate_id == 21 {
        d.c(2.43) // swapped numerator/denominator coefficient
    } else {
        d.c(2.51)
    };
    let c_b = d.c(0.03);
    let c_c = if mutate_id == 21 {
        d.c(2.51) // swapped numerator/denominator coefficient
    } else {
        d.c(2.43)
    };
    let c_d = d.c(0.59);
    let c_e = d.c(0.14);
    let num = if mutate_id == 22 {
        let va = d.mul(v, c_a); // reassociated Horner form
        let vav = d.mul(va, v);
        d.add(vav, c_b)
    } else {
        let av = d.mul(c_a, v);
        let avb = d.add(av, c_b);
        d.mul(v, avb)
    };
    let cv = d.mul(c_c, v);
    let cvd = d.add(cv, c_d);
    let vcvd = d.mul(v, cvd);
    let den = d.add(vcvd, c_e);
    let root = d.div(num, den);
    d.sexpr(root)
}
