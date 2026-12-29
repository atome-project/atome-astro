// SPDX-License-Identifier: MIT

//! # Symbolic `ExprDag` equivalence & 100% mutation-kill tests

use std::collections::HashMap;
use std::process::Command;

use atome_astro_opgraph::{
    galaxy_tree_accel_pair_sexpr, grrt_kerr_pol_mueller_sexpr, kerr_rk4_step_core_sexpr,
    sobolev_pcygni_sexpr, tov_pressure_grad_sexpr, wendland_c2_sexpr,
};

// - equivalence and mutation section                                                 - //

fn run_cpp_dump() -> Result<HashMap<String, String>, String> {
    let bin = "build/expr_dag_dump";
    let compile = Command::new("c++")
        .args([
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Icpp",
            "cpp/expr_dag_dump.cpp",
            "-o",
            bin,
        ])
        .status()
        .map_err(|e| format!("failed to invoke c++: {e}"))?;
    if !compile.success() {
        return Err("expr_dag_dump compilation failed".into());
    }
    let out = Command::new(bin)
        .output()
        .map_err(|e| format!("failed to execute {bin}: {e}"))?;
    if !out.status.success() {
        return Err("expr_dag_dump exited non-zero".into());
    }
    let text = String::from_utf8(out.stdout)
        .map_err(|e| format!("invalid UTF-8 from {bin}: {e}"))?;
    let mut map = HashMap::new();
    for line in text.lines() {
        if let Some((k, v)) = line.split_once('=') {
            map.insert(k.to_owned(), v.to_owned());
        }
    }
    Ok(map)
}

type DagCheck<'a> = (&'a str, fn(u32) -> String, &'a [u32]);

#[test]
fn expr_dag_matches_cpp20_and_kills_all_mutations() -> Result<(), String> {
    let cpp = run_cpp_dump()?;

    let checks: [DagCheck<'_>; 6] = [
        ("wendland_c2_kernel", wendland_c2_sexpr, &[1, 2]),
        (
            "galaxy_tree_accel_pair",
            galaxy_tree_accel_pair_sexpr,
            &[3, 4, 5],
        ),
        ("kerr_rk4_step_core", kerr_rk4_step_core_sexpr, &[6, 7]),
        (
            "grrt_kerr_pol_mueller",
            grrt_kerr_pol_mueller_sexpr,
            &[8, 9, 10],
        ),
        ("tov_pressure_grad", tov_pressure_grad_sexpr, &[11]),
        ("sobolev_pcygni", sobolev_pcygni_sexpr, &[12]),
    ];

    let mut total_muts = 0_u32;
    let mut killed = 0_u32;
    for (name, builder, mut_ids) in checks {
        let Some(cpp_s) = cpp.get(name) else {
            return Err(format!("missing C++ ExprDag entry '{name}'"));
        };
        let rs_s = builder(0);
        assert_eq!(&rs_s, cpp_s, "ExprDag mismatch for {name}");
        for &mid in mut_ids {
            total_muts += 1;
            let mutated = builder(mid);
            assert_ne!(&mutated, cpp_s, "mutation {mid} survived on {name}!");
            killed += 1;
        }
    }
    assert_eq!(total_muts, 12);
    assert_eq!(killed, total_muts);
    Ok(())
}
