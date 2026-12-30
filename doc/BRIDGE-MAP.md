# `atome-astro` Layer 1 -> Layer 5 Proof Bridge Map

**Status (2026-12-30):** `8` Rocq `9.3.1` theories (`88` `Qed.`, `60/60` audited
theorems: `10` closed + `50` stdlib-classical/Flocq, `0` `Admitted`, `0` custom
axioms), `22/22` Creusot `0.16` `.coma`/`.json` (`0/0` warnings, `0/0`
`#[trusted]`), `26/26` Kani `0.68.0` harnesses across `4` crates, `10/10` `.cu`
Faial DRF-ready & `opgraph` C++20 emulated (`11` `ExprDag` / `22/22`
mutation-kill, `9/9` binaries with permuted CTA schedules).

**Count:** 26 rows

| ID | Mathematical Statement | L1 Rocq | L2 Creusot | L3 Kani | L4/L5 CUDA & `opgraph` |
| --- | --- | --- | --- | --- | --- |
| ASTRO-MORT-01 | 21-bit Morton encoding bound `< 2^63` & determinism | `rocq/theories/L1_Astro_Morton.v` | `crates/atome-astro-kernel/src/morton.rs` | `crates/atome-astro-kernel/src/lib.rs` | `crates/atome-astro-galaxy/kernels/galaxy_tree.cu` |
| ASTRO-MORT-02 | DFS-preorder `[u, skip[u])` termination & disjointness | `rocq/theories/L1_Astro_Morton.v` | `crates/atome-astro-kernel/src/lbvh_index.rs` | `crates/atome-astro-kernel/src/lib.rs` | `opgraph/cpp/galaxy_tree_sph_emulation_test.cpp` |
| ASTRO-MORT-03 | 63-bit Morton decode/encode round-trip & injectivity (closed) | `rocq/theories/L1_Astro_Morton.v` | `crates/atome-astro-kernel/src/morton.rs` | `crates/atome-astro-kernel/src/kani_harnesses.rs` | `crates/atome-astro-galaxy/kernels/galaxy_lbvh_build.cu` |
| ASTRO-KDK-01 | KDK leapfrog time-reversibility & Jacobian `det = 1` | `rocq/theories/L1_Astro_Leapfrog.v` | `crates/atome-astro-kernel/src/bounds.rs` | `crates/atome-astro-galaxy/src/lib.rs` | `crates/atome-astro-galaxy/kernels/galaxy_nbody.cu` |
| ASTRO-KDK-02 | CFL timestep strict positivity (`dt > 0`) | `rocq/theories/L1_Astro_Leapfrog.v` | `crates/atome-astro-kernel/src/bounds.rs` | `crates/atome-astro-galaxy/src/lib.rs` | `crates/atome-astro-galaxy/kernels/galaxy_sph.cu` |
| ASTRO-SPH-01 | Wendland `C2` non-negativity, compact support, `W' <= 0` | `rocq/theories/L1_Astro_Sph.v` | `crates/atome-astro-kernel/src/grid_index.rs` | `crates/atome-astro-galaxy/src/lib.rs` | `opgraph/cpp/expr_dag_dump.cpp` |
| ASTRO-SPH-02 | Balsara switch in `[0, 1]` & pairwise momentum balance | `rocq/theories/L1_Astro_Sph.v` | `crates/atome-astro-kernel/src/bounds.rs` | `crates/atome-astro-galaxy/src/lib.rs` | `opgraph/cpp/galaxy_tree_sph_emulation_test.cpp` |
| ASTRO-VRT-01 | Cardelli `0 < tau_R < tau_G < tau_B` & majorant dominance | `rocq/theories/L1_Astro_Majorant.v` | `crates/atome-astro-kernel/src/grid_index.rs` | `crates/atome-astro-kernel/src/lib.rs` | `crates/atome-astro-galaxy/kernels/galaxy_volrt.cu` |
| ASTRO-VRT-02 | Woodcock acceptance in `[0, 1]` & unbiased effective rate | `rocq/theories/L1_Astro_Majorant.v` | `crates/atome-astro-kernel/src/grid_index.rs` | `crates/atome-astro-rt/src/lib.rs` | `opgraph/cpp/galaxy_volrt_emulation_test.cpp` |
| ASTRO-VRT-03 | Flocq `binary64` Woodcock acceptance unit bound & relative error | `rocq/theories/L1_Astro_Majorant.v` | `crates/atome-astro-kernel/src/grid_index.rs` | `crates/atome-astro-rt/src/kani_harnesses.rs` | `crates/atome-astro-rt/kernels/grrt_woodcock.cu` |
| ASTRO-RED-01 | Two-pass CTA arrival invariance & Flocq `binary64` Higham bound | `rocq/theories/L1_Astro_Reduction.v` | `crates/atome-astro-kernel/src/bounds.rs` | `crates/atome-astro-kernel/src/kani_harnesses.rs` | `opgraph/cpp/galaxy_emulation_test.cpp` |
| ASTRO-KERR-01 | Kerr horizon `M < r_+ <= 2M`, KS symmetry & nullity | `rocq/theories/L1_Astro_KerrPol.v` | `crates/atome-astro-kernel/src/bounds.rs` | `crates/atome-astro-rt/src/lib.rs` | `crates/atome-astro-rt/kernels/grrt_kerr.cu` |
| ASTRO-KERR-02 | Kerr-Schild ellipsoid `l^mu` nullity & Penrose-Walker gauge invariance | `rocq/theories/L1_Astro_KerrPol.v` | `crates/atome-astro-kernel/src/bounds.rs` | `crates/atome-astro-rt/src/kani_harnesses.rs` | `crates/atome-astro-rt/src/pol.rs` |
| ASTRO-POL-01 | Faraday rotation norm invariance & Stokes physicality | `rocq/theories/L1_Astro_KerrPol.v` | `crates/atome-astro-kernel/src/bounds.rs` | `crates/atome-astro-rt/src/lib.rs` | `crates/atome-astro-rt/kernels/grrt_kerr_pol.cu` |
| ASTRO-QUAD-01 | Quadrupole multipole symmetry & tracelessness (`Q_xx+Q_yy+Q_zz=0`) | `rocq/theories/L1_Astro_V032.v` | `crates/atome-astro-kernel/src/lbvh_index.rs` | `crates/atome-astro-galaxy/src/kani_harnesses.rs` | `crates/atome-astro-galaxy/kernels/galaxy_tree.cu` |
| ASTRO-AGN-01 | Relativistic Doppler beaming positivity & approaching asymmetry | `rocq/theories/L1_Astro_V032.v` | `crates/atome-astro-kernel/src/bounds.rs` | `crates/atome-astro-galaxy/src/kani_harnesses.rs` | `crates/atome-astro-galaxy/kernels/galaxy_volrt.cu` |
| ASTRO-PER-01 | Periodic minimum-image wrap norm bound `|d| <= L/2` | `rocq/theories/L1_Astro_V032.v` | `crates/atome-astro-kernel/src/grid_index.rs` | `crates/atome-astro-galaxy/src/kani_harnesses.rs` | `crates/atome-astro-galaxy/src/periodic_hydro.rs` |
| ASTRO-EOS-01 | Ideal-gas & polytropic SPH EOS pressure non-negativity | `rocq/theories/L1_Astro_V032.v` | `crates/atome-astro-kernel/src/bounds.rs` | `crates/atome-astro-galaxy/src/kani_harnesses.rs` | `crates/atome-astro-galaxy/kernels/galaxy_sph.cu` |
| ASTRO-TOV-01 | GR TOV pressure gradient negativity & exceeds Newtonian | `rocq/theories/L1_Astro_V034_Stars.v` | `crates/atome-astro-kernel/src/bounds.rs` | `crates/atome-astro-stars/src/kani_harnesses.rs` | `crates/atome-astro-stars/kernels/stars_rt.cu` |
| ASTRO-TDE-01 | TDE `t^-5/3` fallback monotonicity & shell index bounds | `rocq/theories/L1_Astro_V034_Stars.v` | `crates/atome-astro-kernel/src/bounds.rs` | `crates/atome-astro-stars/src/kani_harnesses.rs` | `crates/atome-astro-stars/kernels/stars_rt.cu` |
| ASTRO-CRAM-01 | Bateman `56Ni->56Co->56Fe` chain mass conservation | `rocq/theories/L1_Astro_V034_Stars.v` | `crates/atome-astro-kernel/src/bounds.rs` | `crates/atome-astro-stars/src/kani_harnesses.rs` | `crates/atome-astro-stars/src/cram.rs` |
| ASTRO-CRAM-02 | CRAM-16 shifted-solve mass invariant & stiff resolvent bound | `rocq/theories/L1_Astro_V034_Stars.v` | `crates/atome-astro-kernel/src/bounds.rs` | `crates/atome-astro-stars/src/kani_harnesses.rs` | `crates/atome-astro-stars/src/cram.rs` |
| ASTRO-SN-01 | Sobolev escape probability strictly in `(0, 1]` | `rocq/theories/L1_Astro_V034_Stars.v` | `crates/atome-astro-kernel/src/bounds.rs` | `crates/atome-astro-stars/src/kani_harnesses.rs` | `crates/atome-astro-stars/kernels/stars_rt.cu` |
| ASTRO-SKY-01 | Shared 3D cube-map face index in `0..6` & UV in `[-1, 1]^2` | `rocq/theories/L1_Astro_V034_Stars.v` | `crates/atome-astro-kernel/src/bounds.rs` | `crates/atome-astro-rt/src/kani_harnesses.rs` | `crates/atome-astro-stars/kernels/stars_rt.cu` |
| ASTRO-STARS-01 | Bipolar chimney, limb darkening, & Doppler positivity bounds | `rocq/theories/L1_Astro_V034_Stars.v` | `crates/atome-astro-kernel/src/bounds.rs` | `crates/atome-astro-stars/src/kani_harnesses.rs` | `crates/atome-astro-stars/kernels/stars_rt.cu` |
| ASTRO-PAR-01 | Work-stealing chunk count bounds & overflow-free indexing | `rocq/theories/L1_Astro_V034_Stars.v` | `crates/atome-astro-kernel/src/bounds.rs` | `crates/atome-astro-kernel/src/kani_harnesses.rs` | `crates/atome-astro-rt/src/ppm.rs` |
