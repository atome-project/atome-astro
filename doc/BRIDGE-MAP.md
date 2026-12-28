# `atome-astro` Layer 1 -> Layer 5 Proof Bridge Map

| ID | Mathematical Statement | L1 Rocq | L2 Creusot | L3 Kani | L4/L5 CUDA & `opgraph` |
| --- | --- | --- | --- | --- | --- |
| ASTRO-MORT-01 | 21-bit Morton encoding bound `< 2^63` & determinism | `rocq/theories/L1_Astro_Morton.v` | `crates/atome-astro-kernel/src/morton.rs` | `crates/atome-astro-kernel/src/lib.rs` | `crates/atome-astro-galaxy/kernels/galaxy_tree.cu` |
| ASTRO-MORT-02 | DFS-preorder `[u, skip[u])` termination & disjointness | `rocq/theories/L1_Astro_Morton.v` | `crates/atome-astro-kernel/src/lbvh_index.rs` | `crates/atome-astro-kernel/src/lib.rs` | `opgraph/cpp/galaxy_tree_sph_emulation_test.cpp` |
| ASTRO-KDK-01 | KDK leapfrog time-reversibility & Jacobian `det = 1` | `rocq/theories/L1_Astro_Leapfrog.v` | `crates/atome-astro-kernel/src/bounds.rs` | `crates/atome-astro-galaxy/src/lib.rs` | `crates/atome-astro-galaxy/kernels/galaxy_nbody.cu` |
| ASTRO-KDK-02 | CFL timestep strict positivity (`dt > 0`) | `rocq/theories/L1_Astro_Leapfrog.v` | `crates/atome-astro-kernel/src/bounds.rs` | `crates/atome-astro-galaxy/src/lib.rs` | `crates/atome-astro-galaxy/kernels/galaxy_sph.cu` |
| ASTRO-SPH-01 | Wendland `C2` non-negativity, compact support, `W' <= 0` | `rocq/theories/L1_Astro_Sph.v` | `crates/atome-astro-kernel/src/grid_index.rs` | `crates/atome-astro-galaxy/src/lib.rs` | `opgraph/cpp/expr_dag_dump.cpp` |
| ASTRO-SPH-02 | Balsara switch in `[0, 1]` & pairwise momentum balance | `rocq/theories/L1_Astro_Sph.v` | `crates/atome-astro-kernel/src/bounds.rs` | `crates/atome-astro-galaxy/src/lib.rs` | `opgraph/cpp/galaxy_tree_sph_emulation_test.cpp` |
| ASTRO-VRT-01 | Cardelli `0 < tau_R < tau_G < tau_B` & majorant dominance | `rocq/theories/L1_Astro_Majorant.v` | `crates/atome-astro-kernel/src/grid_index.rs` | `crates/atome-astro-kernel/src/lib.rs` | `crates/atome-astro-galaxy/kernels/galaxy_volrt.cu` |
| ASTRO-VRT-02 | Woodcock acceptance in `[0, 1]` & unbiased effective rate | `rocq/theories/L1_Astro_Majorant.v` | `crates/atome-astro-kernel/src/grid_index.rs` | `crates/atome-astro-rt/src/lib.rs` | `opgraph/cpp/galaxy_volrt_emulation_test.cpp` |
| ASTRO-KERR-01 | Kerr horizon `M < r_+ <= 2M`, KS symmetry & nullity | `rocq/theories/L1_Astro_KerrPol.v` | `crates/atome-astro-kernel/src/bounds.rs` | `crates/atome-astro-rt/src/lib.rs` | `crates/atome-astro-rt/kernels/grrt_kerr.cu` |
| ASTRO-POL-01 | Faraday rotation norm invariance & Stokes physicality | `rocq/theories/L1_Astro_KerrPol.v` | `crates/atome-astro-kernel/src/bounds.rs` | `crates/atome-astro-rt/src/lib.rs` | `crates/atome-astro-rt/kernels/grrt_kerr_pol.cu` |
