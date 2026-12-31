# Threat Model & Trusted Computing Base (TCB) — `atome-astro`

Assurance boundaries, residual trust assumptions, explicit non-goals, and
**mandatory mathematical, physical, and model-simplification caveats** for the
`atome-astro` 5-layer proof stack. Mirrors `atome-core` and `atome-mc`.

**Status (2026-12-30):**
- **Layer 1 (Rocq 9.3.1):** `8` theories, **`88` `Qed.`**, `0` `Admitted`,
  **`60/60` audited theorems** (`10` closed under the global context + `50`
  stdlib-classical/Flocq, **`0` custom axioms**), enforced in CI via
  `ghcr.io/atome-project/rocq:9.3.1` with the `10/10` mandatory (`24/24` local)
  opam switch lock (`rocq/atome-rocq.opam.switch`).
- **Layer 2 (Creusot 0.16 + Why3):** **`22/22`** `.coma` modules in `verif/` and
  **`22/22`** replayed `.json` sessions in `why3find.proofs/`, **`0/0`**
  frontend warnings locked (`scripts/check_creusot_warnings.sh`), **`0/0`**
  `#[trusted]` locked (`scripts/check_trusted_count.sh`), enforced in CI via
  `ghcr.io/atome-project/creusot-why3:0.16`.
- **Layer 3 (Kani 0.68.0):** **`26/26`** symbolic harnesses across all `4`
  library crates (`atome-astro-kernel` `6`, `atome-astro-rt` `5`,
  `atome-astro-galaxy` `8`, `atome-astro-stars` `7`), run in fail-closed CI.
- **Layer 4 (Faial Static DRF):** **`10/10`** header-free `.cu` kernels
  annotated and checked via `ghcr.io/atome-project/faial-drf:2026.12`
  (`ATOME_REQUIRE_FAIAL=1`).
- **Layer 5 (`opgraph` C++20 Emulation & `ExprDag`):** **`10/10`** `.cu`
  kernels syntax-checked under `-std=c++20 -ffp-contract=off -Werror`, `9/9`
  host-emulation parity binaries with permuted multi-CTA arrival checks (`0`
  ULP vs Rust CPU), and **`11` symbolic `ExprDag` formulas with `22/22`
  (`100%`) mutation-kill**.

---

## 1. Trusted Computing Base Matrix

| Component | Verification mechanism | Assured property | Residual TCB (unproved) |
| :--- | :--- | :--- | :--- |
| Layer 1 (`rocq/theories/`, `AtomeAstro`) | Rocq `9.3.1` + Flocq `4.2.2`, `atome-rocq` lock (`10/10` CI / `24/24` local); `88` `Qed.`, `60/60` audited (`10` closed + `50` stdlib-classical, `0` custom axioms) | Morton 63-bit bound, round-trip & injectivity; DFS-preorder termination; KDK reversibility & symplectic Jacobian; Wendland `C2`/Balsara/momentum; Cardelli & Flocq `binary64` Woodcock acceptance; Kerr horizon, KS ellipsoid nullity, Faraday & Penrose-Walker gauge invariance; quadrupole/Doppler/periodic/EOS; TOV/TDE/Bateman/Sobolev/CRAM-16; two-pass CTA invariance & Flocq `binary64` Higham bound | Rocq kernel; stdlib classical-reals axioms for the `50` `R`/Flocq theorems; fidelity between `.v` models and Rust/CUDA |
| Layer 2 (`atome-astro-kernel`, Creusot `0.16`) | `22/22` `.coma`/`.json`, `0/0` warnings, `0/0` `#[trusted]`, `#![forbid(unsafe_code)]`, zero `as` casts in public API | Overflow-free VRAM chunking, `.atgrmhd` header/payload checks, 3D/GRMHD grid index round-trips, LBVH node count & topology, Morton 63-bit expansion, phase-bin, shell-index, cube-map face, and work-steal chunk bounds | `rustc`/LLVM; `creusot-std`; Why3; Alt-Ergo/Z3 |
| Layer 3 (Kani `0.68.0`) | `26/26` harnesses across `4` crates | Bounded panic-freedom, IEEE-754 tone-mapping bounds, header parsing, cube-map projection, Roman PSF finiteness, galaxy & stars invariants | CBMC unwind bounds |
| Layer 4 (`faial-drf:2026.12`) | `10/10` `.cu` files (`68` kernels, `ATOME_REQUIRE_FAIAL=1`), header-free, zero `atomicAdd`: `4/10` full files (`17/17` kernels) + `38/51` split-file kernels (`55/68` total) strict zero-alarm; `13/68` data-dependent indirect-index/bijection kernels (`6` LBVH/radix + `2` SPH + `2` tree + `galaxy_volrt_deposit` + `grrt_kerr_step` + `grrt_woodcock_step`) checked with `--find-true-dr` (zero CIDI true alarms, `--list-kernels` locked) | Static CUDA DRF within modeled kernel annotations (plus Caveat 6) | GPU driver, NVRTC/PTXAS, silicon |
| Layer 5 (`opgraph/` C++20) | `10/10` `.cu`, `9/9` emulation binaries, permuted multi-CTA schedules, `11` `ExprDag` / `22/22` mutation-kill | Non-reassociating DAG isomorphism and `0`-ULP CPU vs C++20 host-emulated kernel identity on exercised inputs | Unexercised branch paths; GPU compiler & hardware |
| Drift & style locks | `check_rust_style.sh`, `check_cuda_style.sh`, `check_rocq_style.sh`, `check_bridge_map.sh` (`26` rows), `check_status_claims.sh`, `cargo deny`, `cargo machete` | SPDX headers, column limits, zero `unsafe` in workspace, doc-vs-code count integrity | — |

---

## 2. Explicit Non-Goals

1. **No verified GPU compiler or hardware.** NVRTC, PTXAS, CUDA driver, and
   NVIDIA silicon remain inside the TCB; live-GPU assurance comes from
   `compute-sanitizer`, `ATOME_REQUIRE_GPU=1` parity, and `ptxas` `0`-spill checks.
2. **No monolithic astrophysical validation proof.** Oracle agreement against
   EHT, Toro Sod, Sedov-Taylor, GADGET, Pascucci, Read TOV, NICER, Neckel & Labs,
   and Nomoto W7 is empirical validation evidence (see
   [`VALIDATION-THRESHOLDS.md`](VALIDATION-THRESHOLDS.md)), not a formal theorem.
3. **No continuum measure-theoretic or full 3D GRMHD convergence proof.** Layer 1
   proves algebraic, bit-vector, geometric, and Flocq `binary64` core properties;
   discrete spacetime/hydro convergence is measured numerically.
4. **No statistical PRNG entropy proof.** `SplitMix64` algebraic properties are
   inherited from `atome-mc`; statistical quality rests on empirical suites.

---

## 3. Mandatory Mathematical, Physical & Model-Simplification Caveats

1. **Track E field coupling (Phase 2.1 DONE):** `tde` rendering samples the
   deposited 3D SPH voxel grid (`step_tde_sph` + `deposit_tde_sph_voxel_grid`),
   `stellar` rendering samples the solved `SphericalShellProfile` + CRAM-16
   core burn table, and `supernova` (`snia-w7`, `type-ii`, `kilonova`)
   rendering samples the CRAM-16 decay/heating and `w7_ejecta_shell`
   composition tables (`0`-ULP CPU vs CUDA parity across `7/7` keys);
   procedural `fbm` noise is restricted to sub-grid turbulence and filament
   modulation.
2. **Analytic black-hole disk/corona approximations:** `SchwarzschildDiskCorona`
   and analytic Kerr emission profiles represent idealized Novikov-Thorne/RIAF
   models; `.atgrmhd` snapshots provide 3D GRMHD data when supplied.
3. **Bitwise determinism != exact real accuracy:** Counter-based RNG and two-pass
   canonical reduction guarantee bit-reproducibility across CTA schedules;
   floating-point error vs exact reals is bounded separately by Flocq theorems
   (`ASTRO-VRT-03`, `ASTRO-RED-01`) under explicit finiteness/no-overflow hypotheses.
4. **Path-wise `opgraph` equivalence:** Host-emulation `0`-ULP checks hold on
   exercised input paths; `ExprDag` covers core formula kernels symbolically.
5. **Morton mask drift prevention:** `L1_Astro_Morton.v` now locks the exact
   decimal equivalents of `crates/atome-astro-kernel/src/morton.rs` hex constants
   (`0x001F00000000FFFF`, `0x001F0000FF0000FF`, `0x100F00F00F00F00F`,
   `0x10C30C30C30C30C3`, `0x1249249249249249`), verified by the closed round-trip
   and injectivity theorems (`ASTRO-MORT-03`).
6. **Faial data-dependent indirect-index/bijection kernels (`galaxy_lbvh_build.cu`,
   `galaxy_sph.cu`, `galaxy_tree.cu`, `galaxy_volrt.cu`, `grrt_kerr.cu`,
   `grrt_woodcock.cu`):** `4/10` `.cu` files (`17/17` kernels) and `38/51`
   kernels across `galaxy_lbvh_build.cu` (`21/27`, incl. the single-threaded
   upper-level merge kernels `galaxy_lbvh_merge_upper`,
   `galaxy_lbvh_merge_h_upper`, and `galaxy_lbvh_quad_merge_upper_f32`),
   `galaxy_sph.cu` (`3/5`), `galaxy_tree.cu` (`0/2`), `galaxy_volrt.cu`
   (`7/8`), `grrt_kerr.cu` (`5/6`), and `grrt_woodcock.cu` (`2/3`) —
   **`55/68`** total kernels — pass strict zero-alarm `faial-drf` (zero CIDI
   and zero CIDD). The remaining `13/68` data-dependent indirect-index/bijection
   kernels (`galaxy_radix_scatter`, `galaxy_lbvh_init_parents`,
   `galaxy_lbvh_aabb_merge`, `galaxy_lbvh_merge_depth`,
   `galaxy_lbvh_merge_h_depth`, `galaxy_lbvh_quad_merge_depth_f32`,
   `galaxy_sph_density_h`, `galaxy_sph_forces`, `galaxy_tree_accel`,
   `galaxy_tree_accel_quad_f32`, `galaxy_volrt_deposit`, `grrt_kerr_step`, and
   `grrt_woodcock_step`) are exhaustively enumerated via `--list-kernels` and
   checked with `--find-true-dr` (zero CIDI true alarms, zero shared-memory
   races, zero parse/unsupported errors); their data-dependent injectivity,
   Morton/gas permutation uniqueness, tiled `8x8x4` voxel bijection,
   compacted-queue uniqueness, and level-disjointness invariants are backed by
   Layer 1 Rocq `lbvh_subtree_disjoint` (`L1_Astro_Morton.v`), permuted
   multi-CTA C++20 host emulation, and live-GPU `compute-sanitizer --tool
   racecheck`.

---

## 4. Per-Module Hypothesis-Preservation Matrix

| Layer 1 Module | Key Formal Preconditions | Runtime / Layer 2 Discharge | Residual Gap |
| :--- | :--- | :--- | :--- |
| `L1_Astro_Morton.v` | `0 <= x, y, z <= 2^21 - 1`, DFS preorder `u < skip <= n` | `morton_code_3d` (Creusot), `validate_lbvh_topology` (Creusot), Kani | Float-to-int quantization clamping |
| `L1_Astro_Leapfrog.v` | Exact `R`, `dt_grav, c_cfl, h, cs > 0`, `vabs >= 0` | `galaxy_nbody.cu`, CFL check in SPH host/kernel | FP rounding over long integrations |
| `L1_Astro_Sph.v` | `0 <= q <= 2`, `curl_mag >= 0`, `eps > 0` | `galaxy_sph.cu`, `ExprDag` `wendland_c2_kernel` | Discrete neighbor truncation |
| `L1_Astro_Majorant.v` | Finite `st, sm`, `0 <= st <= sm`, `sm > 0`, normal quotient | `check_majorant_array` (Creusot), `ATOME_REQUIRE_GPU=1` | Unseen data corruption if bypassed |
| `L1_Astro_KerrPol.v` | `0 <= a < m`, `r > 0`, Kerr-Schild ellipsoid identity | `grrt_kerr.cu`, `grrt_kerr_pol.cu`, `pol.rs` PW drift test | RK4 step discretization error |
| `L1_Astro_V032.v` | `gamma > 1`, `0 <= beta < 1`, `-L <= d <= L` | `galaxy_tree.cu`, `galaxy_volrt.cu`, `periodic_hydro.rs` | Quadrupole truncation beyond `l = 2` |
| `L1_Astro_V034_Stars.v` | `r > r_s`, `lam >= 0`, `theta_i != 0`, column-conservative `A` | `stars_rt.cu`, `cram.rs`, `checked_shell_index` (Creusot) | Sub-grid `fbm` filament detail |
| `L1_Astro_Reduction.v` | Finite inputs/partials, `INR (max_len + n_blk) * u64 < 1`, `--ftz=false` | `atome-mc-cuda::reduce`, `opgraph` permuted CTA schedules | Live-GPU NVRTC flag enforcement |

---

## 5. Layer 1 -> Layer 5 Semantic Seam Contracts

| Seam Boundary | Crosses the Seam | Mechanized Enforcement | Outside Seam |
| :--- | :--- | :--- | :--- |
| Rocq `Z`/`Q`/`R` <-> Creusot `Int`/`Real` | Algorithm definitions, bitmasks, bounds | `BRIDGE-MAP.md` (`26` rows) + `check_bridge_map.sh` | Automated extraction |
| Creusot <-> IEEE-754 `f64` | Checked arithmetic, index/header guards | Kani (`26/26` harnesses) + unit tests | Unbounded symbolic `f64::exp` |
| Rust <-> Live `.cu` (`opgraph/`) | `9/9` emulation binaries, `11` `ExprDag`, `22/22` mutation-kill | `ATOME_REQUIRE_CXX=1 make opgraph` + `faial-drf` (`10/10`) | Unexercised branch paths |
| Host `opgraph` <-> GPU Silicon | PTX binaries, launch geometry, VRAM budgets | `ATOME_REQUIRE_GPU=1` + 4-tool `compute-sanitizer` (Phase 2) | NVRTC, PTXAS, driver, silicon |

---

## 6. Threat Model & Fail-Closed Controls

| Failure Mode | Impact | Detecting Gate | Residual Risk |
| :--- | :--- | :--- | :--- |
| Silent CI proof skip | Unverified PR passes green | Fail-closed `.github/workflows/ci.yml` (`ATOME_REQUIRE_*=1`, `ci-gate`) | None once live CI runs |
| Silent `Admitted` / custom `Axiom` | Breaks Layer 1 soundness | `check_rocq_axioms.sh --strict` + `check_rocq_assumptions.sh` (`60/60`) | None (fail-closed) |
| Constant drift (e.g. Morton masks) | Theory disagrees with kernel | `ASTRO-MORT-03` round-trip proof + `ExprDag` bit-exact literals | Unmodeled constants |
| GPU race / nondeterminism | Breaks `0`-ULP CPU/GPU parity | `faial-drf` (`10/10`) + permuted CTA checks + two-pass reduction | Hardware/driver defects |
| `#[trusted]` or `unsafe` creep | Expands Layer 2 TCB | `#![forbid(unsafe_code)]` + `check_trusted_count.sh` (`0/0`) | None (fail-closed) |
| Status-claim drift in docs | Stale counts in README/docs | `scripts/check_status_claims.sh` in `make check-all` & CI | Human prose review |
