// SPDX-License-Identifier: MIT
// Emits canonical non-reassociating ExprDag S-expressions for the 4 core
// atome-astro kernel formulas so opgraph/tests/opgraph_equiv.rs verifies exact
// structural DAG isomorphism with Rust.

#include <cstdio>

#include "expr_dag.h"

int main()
{
    using namespace astro_opgraph;

    // 1. wendland_c2_kernel
    {
        const Expr q     = input("q");
        const Expr h     = input("h");
        const Expr pi    = c(3.141592653589793);
        const Expr h3    = (h * h) * h;
        const Expr sigma = c(21.0) / ((c(16.0) * pi) * h3);
        const Expr term  = c(1.0) - c(0.5) * q;
        const Expr t2    = term * term;
        const Expr t4    = t2 * t2;
        const Expr out   = (sigma * t4) * (c(2.0) * q + c(1.0));
        std::printf("wendland_c2_kernel=%s\n", out.s.c_str());
    }

    // 2. galaxy_tree_accel_pair
    {
        const Expr dx    = input("dx");
        const Expr dy    = input("dy");
        const Expr dz    = input("dz");
        const Expr eps2  = input("eps2");
        const Expr g     = input("g");
        const Expr mj    = input("mj");
        const Expr r2    = dx * dx + dy * dy + dz * dz + eps2;
        const Expr inv_r = c(1.0) / e_sqrt(r2);
        const Expr ir3   = inv_r * inv_r * inv_r;
        const Expr gm    = g * mj;
        const Expr out   = (gm * ir3) * dx;
        std::printf("galaxy_tree_accel_pair=%s\n", out.s.c_str());
    }

    // 3. kerr_rk4_step_core
    {
        const Expr x    = input("x");
        const Expr y    = input("y");
        const Expr z    = input("z");
        const Expr a    = input("a");
        const Expr a2   = a * a;
        const Expr r2s  = x * x + y * y + z * z - a2;
        const Expr disc = e_sqrt(r2s * r2s + c(4.0) * a2 * y * y);
        const Expr r2   = c(0.5) * (r2s + disc);
        const Expr r    = e_sqrt(r2);
        const Expr lx   = (r * x + a * z) / (r2 + a2);
        std::printf("kerr_rk4_step_core=%s\n", lx.s.c_str());
    }

    // 4. grrt_kerr_pol_mueller
    {
        const Expr si  = input("si");
        const Expr sq  = input("sq");
        const Expr su  = input("su");
        const Expr sv  = input("sv");
        const Expr ai  = input("ai");
        const Expr aq  = input("aq");
        const Expr ru  = input("ru");
        const Expr rv  = input("rv");
        const Expr out = aq * si + ai * sq + rv * su - ru * sv;
        std::printf("grrt_kerr_pol_mueller=%s\n", out.s.c_str());
    }

    // 5. tov_pressure_grad
    {
        const Expr g       = input("g");
        const Expr eps     = input("eps");
        const Expr p       = input("p");
        const Expr m       = input("m");
        const Expr r       = input("r");
        const Expr c2      = input("c2");
        const Expr four_pi = input("four_pi");
        const Expr r2      = r * r;
        const Expr r3      = r2 * r;
        const Expr num1    = eps + p / c2;
        const Expr num2    = m + (four_pi * r3 * p) / c2;
        const Expr rs      = (c(2.0) * g * m) / c2;
        const Expr denom   = r * (r - rs);
        const Expr out     = -((g * num1 * num2) / denom);
        std::printf("tov_pressure_grad=%s\n", out.s.c_str());
    }

    // 6. sobolev_pcygni
    {
        const Expr tau = input("tau");
        const Expr out = (c(1.0) - c(0.5) * tau) + (tau * tau) / c(6.0);
        std::printf("sobolev_pcygni=%s\n", out.s.c_str());
    }
    return 0;
}
