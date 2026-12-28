# `atome-astro` v0.3.0 Roadmap — Galaxy Baryonic Hydro + 3D Dust RT & Research-Grade Black Hole GRRT

> **Status:** A100-SXM4-80GB Stage 1 CERTIFIED (`8/8` `.cu` `0`-spill, `7/7` `0`-ULP `opgraph`, live parity + 4-tool `compute-sanitizer`) + Stage 2 Benchmarks Complete — Stages 3–5 Showcase/18K Renders Running
> **Baseline:** `atome-astro` `main` @ `f0fdaf9` (`NVIDIA A100-SXM4-80GB`, `sm_80`, `12` vCPUs)
> **Target:** `v0.3.0` → `v0.3.1` Optimization Pass
> **Updated:** `2026-12-28`

## Non-Negotiable ATOME Invariants

Every milestone in this plan MUST preserve:
- **`0`-ULP CPU ↔ CUDA bit-parity** (strict ascending/preorder traversal, `--fmad=false --ftz=false --prec-div=true --prec-sqrt=true`).
- **`0` `atomicAdd`** anywhere in `.cu` kernels (deterministic gather/disjoint-write kernels only).
- **`0 bytes spill stores, 0 bytes spill loads`** verified via `nvcc -cubin -Xptxas=-v`.
- **4-tool `compute-sanitizer`** clean (`memcheck`, `racecheck`, `synccheck`, `initcheck`, `0` errors).
- **Header-free NVRTC kernels**, `/*@ ... @*/` **Faial DRF** annotations, **79-col CUDA / 90-col Rust** style, and **zero `unsafe`** in Rust.
- **VRAM envelope `< 8 GiB`** so every campaign runs seamlessly on L4 (24 GB), A100 (40/80 GB), and G4 Blackwell (96 GB).

---

## Sprint Cadence & Status Board

| Sprint | Milestone | Scope | Drive Script Target (`MyDrive/atome/scripts/astro/`) | Status |
| :---: | :---: | :--- | :--- | :--- |
| **1** | **A1** | GPU Morton-LBVH Barnes-Hut + 3D Wendland `C2` SPH Hydro + Sod/Sedov/Disk gates | `run_galaxy_sph_v030.sh` | **Stage 1 A100 CERTIFIED** (`0`-spill, `0`-ULP, 4-tool sanitize); Stage 2 benched; Stage 3 running |
| **2** | **A2 + A3** | Nested 3D Volumetric/MC Dust RT (`SKIRT`-lite) + 4 Emergent Galaxy Showcases (`250k–500k`) | `run_galaxy_volrt_v030.sh` | **Stage 1 A100 CERTIFIED** (`0`-spill, `0`-ULP, 4-tool sanitize); Stage 2 benched; Stage 3 running |
| **3** | **B1 + B2** | Exact Slow-Light + Orbiting ISCO Flare + 3D GRMHD Loader (`.atgrmhd` / `HARM`/`BHAC`) & Jet Sheath | `run_kerr_grmhd_v030.sh` | **Stage 1 A100 CERTIFIED** (`0`-spill, `0`-ULP, 4-tool sanitize); Stage 2 benched; Stages 4–5 running |
| **4** | **B3** | 4-Stokes Polarized Multi-Frequency Synchrotron GRRT (`ipole`/`RAPTOR` parity) + EHT EVPA | `run_kerr_pol_v030.sh` | **Stage 1 A100 CERTIFIED** (`0`-spill, `0`-ULP, 4-tool sanitize); raw kernel `5.92 Gsteps/s`; Stage 5 running |

---

## Track A — Galaxy Overhaul (`atome-astro-galaxy`)

> **Why first:** highest leverage on both physics and visuals. Replaces the collisionless `32k` + flat-slab `hubble.rs` path (which clipped diagonally across `merger_last.png` and decoupled tidal H-II knots from the planar continuum) with emergent `500k–1M` baryonic physics and angle-independent 3D dust radiative transfer.

### Milestone A1 — GPU Morton-LBVH Barnes-Hut Gravity + 3D SPH Hydrodynamics

#### 1. Data Model (`crates/atome-astro-galaxy/src/types.rs`)
- [x] Preserve existing collisionless `GalaxyState` layout for 100% backward compatibility with existing tests.
- [x] Add aligned SoA baryonic state (`GasState` / optional fields for `GasNebula` particles):
  - `rho`: SPH mass density
  - `h_smooth`: adaptive smoothing length targeting $N_{\mathrm{ngb}} = 32$
  - `u_int`: specific internal thermal energy ($P = (\gamma - 1)\rho u$, $c_s = \sqrt{\gamma(\gamma - 1)u}$)
  - `du_dt`: $PdV$ work + Monaghan artificial shock heating − radiative cooling $\Lambda(T)$
  - `div_v`, `curl_v`: velocity divergence and curl magnitude for the **Balsara switch**
    $$f_i = \frac{|\nabla \cdot \mathbf{v}_i|}{|\nabla \cdot \mathbf{v}_i| + |\nabla \times \mathbf{v}_i| + 10^{-4} c_{s,i} / h_i}$$
    (prevents artificial shear viscosity from collapsing rotating galactic disks; Kani-hardened against `+Inf` denominator overflow in both `sph.rs` and `galaxy_sph.cu`)
  - `sfr`: shock/density-triggered star-formation rate proxy ($\propto \rho^{3/2}$ where $\rho > \rho_{\mathrm{crit}}$, $\nabla \cdot \mathbf{v} < 0$, $T < T_{\mathrm{crit}}$)
  - `dust_frac`: dust-to-gas mass ratio $Z_i$
  - `star_age`: stellar age driving physically motivated population colors (young blue OB associations vs. old golden bulge giants)

#### 2. Flat Morton-Sorted Binary Radix Tree (`src/lbvh.rs` + `kernels/galaxy_tree.cu`)
- [x] Quantize particle positions into 63-bit Morton codes (`21` bits/axis) and sort deterministically.
- [x] Build a flat Karras-style binary BVH (`2N - 1` nodes, contiguous SoA arrays: `left`, `right`, `aabb_min/max`, `mass`, `com_x/y/z`, `max_h_smooth`, `leaf_start`, `leaf_count`).
- [x] Traverse read-only BVH in strict deterministic DFS preorder via **stackless `parent`/`escape` (`skip`) links** (upgraded beyond fixed `uint32_t stack[64]` to `0 B` CUDA traversal stack / zero spill) — zero `atomicAdd`, exact `0`-ULP CPU ↔ GPU parity.
- [x] Reuse the exact same flat BVH for both $O(N \log N)$ gravity ($\theta = 0.5$) and $O(N \log N)$ SPH neighbor queries (`aabb` overlap with $2 h_i$).

#### 3. 3D Wendland $C^2$ SPH Hydrodynamics (`src/sph.rs` + `kernels/galaxy_sph.cu`)
- [x] Use pure-polynomial Wendland $C^2$ smoothing kernel ($r \le 2h$, pairing-instability-free, zero `powf`, zero `atan2`).
- [x] Implement 4 strictly race-free CUDA kernels (each writes disjoint particle slot `i`) plus `O(1)` `particle_to_gas` LUT:
  1. `galaxy_sph_density_h`: adaptive $h_i$ (4–6 Newton/bisection iterations to $N_{\mathrm{ngb}} = 32$), $\rho_i$, $\nabla\cdot\mathbf{v}_i$, $|\nabla\times\mathbf{v}_i|$, Balsara $f_i$, pressure $P_i$.
  2. `galaxy_sph_forces`: symmetric pressure gradient + Monaghan–Balsara artificial viscosity + `du_dt` ($PdV$ + shock heating).
  3. `galaxy_sph_cool_sfr`: exact implicit exponential relaxation toward ISM equilibrium temperature $T_{\mathrm{eq}}(\rho)$ (floor $T_{\min} \sim 10^3\text{–}10^4\,\mathrm{K}$) + Kennicutt–Schmidt shock-triggered `sfr` + optional deterministic Counter-PRNG gas→OB-star conversion.
  4. `galaxy_kdk_hydro_step`: symplectic KDK leapfrog with global CFL-bounded step
     $$\Delta t = \min\!\left(\Delta t_{\mathrm{grav}},\, C_{\mathrm{CFL}} \min_i \frac{h_i}{c_{s,i} + 1.2 |\mathbf{v}_i|}\right).$$

#### 4. Target Budget (A100 / G4)
- `N = 500,000` particles: `~220 MiB` VRAM total (`~100 MB` SoA particles + `~96 MB` flat BVH); `~15–30 ms/step` (`600` steps in `~20–30 s`).
- `N = 2,000,000` particles: `< 1.0 GiB` VRAM total.

#### 5. Milestone A1 Quantitative Verification Gates
- [x] `opgraph/cpp/galaxy_tree_sph_emulation_test.cpp`: exact `0`-ULP CPU ↔ CUDA identity on `galaxy_tree_accel`, `galaxy_sph_density_h`, and `galaxy_sph_forces` (`TREE_AX`, `SPH_RHO`, `SPH_H`, `SPH_FX`, `SPH_DU`, `SPH_U`).
- [x] `nvcc -cubin -Xptxas=-v`: `0 bytes spill` on `galaxy_tree.cu` (`48` regs) and `galaxy_sph.cu` (`80` / `85` regs) *(certified on A100-80GB `sm_80`)*.
- [x] 4-tool `compute-sanitizer`: `0` errors on both kernels *(certified on A100-80GB Stage 1)*.
- [x] Gravity accuracy: `theta = 0.0` matches direct $O(N^2)$ to `< 1e-13`; `theta = 0.5` keeps $|\Delta E / E| < 10^{-4}$ over `200` steps.
- [ ] **3D Sod shock tube:** $L_1$ density & pressure error `< 2.5%` vs. exact Riemann solution on periodic box *(local open-slab shock-monotonicity & Rankine-Hugoniot test passes; full periodic-box `< 2.5%` Riemann gate deferred to `v0.3.1+`)*.
- [ ] **Sedov–Taylor 3D point blast:** shock radius $R(t) \propto t^{2/5}$ within `3%` on periodic high-$N$ grid *(local energy-conservation & shock-front expansion test passes; full periodic high-$N$ `3%` power-law gate deferred to `v0.3.1+`)*.
- [x] **Differentially rotating gas disk:** Balsara switch keeps angular-momentum drift `< 0.5%` over 5 inner orbits (no artificial viscous collapse).

---

### Milestone A2 — Physical 3D Volumetric & Monte Carlo Dust Radiative Transfer (`SKIRT`-lite)

#### 1. Nested 3D Emission & Dust Grid (`src/volrt.rs` + `kernels/galaxy_volrt.cu`)
- [x] 2-level nested 3D grid centered on system CoM (`204.0 MiB` VRAM total, `< 250 MiB` budget via compact `16 B/voxel` `f32` storage via bitwise `uint32_t*` + `8×8×8` chromatic block majorants — `15.3×` reduction from naive `3.12 GiB`):
  - Inner high-res grid: `320 × 320 × 128` (`±18 kpc × ±18 kpc × ±5 kpc`) covering core & spiral arms.
  - Outer wide grid: `256 × 256 × 256` (`±60 kpc`) covering extended merger tidal tails.
- [x] **Deterministic gather-based deposition (zero `atomicAdd`):** each voxel `(vx, vy, vz)` gathers overlapping particles (`2 h_i`) via the same read-only flat LBVH — zero races, Faial DRF, `0`-ULP CPU ↔ GPU parity.
- [x] Store per voxel:
  - Dust extinction $\kappa_{\mathrm{dust}} \propto \rho_{\mathrm{gas}} \cdot Z_{\mathrm{dust}}$ (zero dust in vacuum — eliminates slab-clipping artifacts structurally).
  - RGB emissivities $j_{\mathrm{bulge}}, j_{\mathrm{disk}}, j_{\mathrm{OB}}, j_{\mathrm{HII}}$ driven strictly by live 3D particles (`Bulge` golden-cream, `DiskStar` age-colored, `sfr`-active `GasNebula` emitting H-α crimson + O-III teal).

#### 2. 3D Radiative Transfer Kernel (`kernels/galaxy_volrt.cu`)
- [x] Primary camera pass via exact unbiased Woodcock delta-tracking (`atome-mc-kernel` / `atome-mc-cuda`) with per-voxel/per-block majorant $\Sigma_{\max}$.
- [x] **Cardelli–Clayton–Mathis Milky Way extinction law:** $\tau_R : \tau_G : \tau_B = 0.68 : 1.00 : 1.44$ (real reddening & pitch-dark edge-on dust lanes).
- [x] **Henyey–Greenstein dust scattering:** $g_{\mathrm{dust}} = 0.60$, albedo $\omega_{\mathrm{dust}} = 0.58$ (physical blue reflection nebulae around young OB arms).
- [x] **Line-of-sight attenuated star clusters & diffraction spikes:** attenuate individual luminous clusters by exact $\tau(\mathbf{x}_i \to \mathbf{x}_{\mathrm{cam}})$, plus crisp 4-point diffraction spikes on bright foreground stars.
- [x] Reuse `atome-astro-rt`'s `HdrImage`, resumable `.hdrf32` tiles (`18K IMAX` ready), 5-octave pyramid bloom, and `LuptonAsinh` / `AcesFilmic` tone-mapping.
- [ ] Target GPU speed on A100 / G4: `1920×1080` @ `16–32 spp` in `~1–2 s/frame` (`240`-frame movie in `~4–8 min`); `18000×12588` 18K IMAX @ `32 spp` in `~15–25 min` *(silicon measurement pending)*.

#### 3. Milestone A2 Quantitative Verification Gates
- [x] **Beer–Lambert analytic slab:** $I / I_0 = e^{-\tau}$ within `< 0.2%` MC error across $\tau \in [0.1, 5.0]$.
- [x] **Cardelli reddening ratio:** $A_B / A_V = 1.44 \pm 0.01$, $A_R / A_V = 0.68 \pm 0.01$.
- [x] **360° inclination sweep (`0°` face-on → `45°` oblique → `90°` edge-on):** zero diagonal slab artifacts, zero NaNs, monotonic edge-on optical-depth increase.
- [x] `opgraph/cpp/galaxy_volrt_emulation_test.cpp`: exact `0`-ULP CPU ↔ CUDA identity (`VOLRT_KAPPA`, `VOLRT_JR`, `VOLRT_SIGMA`, `VOLRT_TR0`).
- [x] `nvcc -cubin -Xptxas=-v`: `0 bytes spill` (`96` / `119` regs on `sm_80`) + 4-tool `compute-sanitizer` `0` errors on `galaxy_volrt.cu` *(certified on A100-80GB Stage 1)*.

---

### Milestone A3 — Four Emergent Galaxy Showcase Studies (`N = 250k–500k`)

- [x] All 4 IC generators (`GrandDesign`, `AntennaeMerger`, `EdgeOnSombrero`, `CartwheelRing`), CLI showcase modes (`--mode grand-design|antennae|sombrero|cartwheel`), and CPU sanity render verified locally.
- [ ] **1. Emergent Grand-Design Spiral (`M51` / `M74`):** GPU `250k–500k` `18K IMAX` + `1080p` movie & flat rotation curve / shock-aligned `sfr` validation *(silicon pending)*.
- [ ] **2. Antennae Major Merger (`1:1`, `500k` particles):** GPU `18K IMAX` + `1080p` movie, pericenter `SFR(t)` spike, zero slab clip & tidal H-II/dust coupling *(silicon pending)*.
- [ ] **3. Edge-On Sombrero (`M104`):** GPU `18K IMAX` + `4K` hero, Jeans equilibrium & equatorial $\tau_V > 3$ *(silicon pending)*.
- [ ] **4. Cartwheel Collisional Ring:** GPU `18K IMAX` + `1080p` movie, radial starburst ring speed vs. **Lynds & Toomre (1976)** *(silicon pending)*.

---

## Track B — Black Hole Next-Level Upgrades (`atome-astro-rt`)

> **Why second:** static 18K Kerr and Schwarzschild stills are already near visual ceiling; these three surgical upgrades transform **videos** (light echoes, boiling 3D turbulence, relativistic jets) and deliver **EHT-grade science parity**.

### Milestone B1 — Exact Slow-Light Retardation & Orbiting ISCO Magnetic Flare
- [x] Integrate coordinate time $t_{\mathrm{ks}}$ inside `kerr_derivs` / `kerr_rk4_step_with_time` (`kerr.rs` + `grrt_kerr.cu`):
  $$\frac{dt_{\mathrm{ks}}}{ds} = -\left(p_t + 2 H (l \cdot p)\right) \quad (p_t = -1).$$
- [x] Evaluate plasma at retarded emission time $t_{\mathrm{emit}} = t_{\mathrm{obs}} - \Delta t_{\mathrm{ks}}$ behind `--slow-light` (default off so existing `c5b97c4` `t = 0` hashes stay bit-exact).
- [x] Add optional orbiting magnetized hotspot flare (`--flare`, Gaussian plasmoid orbiting at `r_flare = 2.2 M` at exact prograde $\Omega_K(r_{\mathrm{flare}})$).
- [x] Verify exact gravitational light-echo delay $\Delta t_{\mathrm{echo}} = t_{n=1} - t_{n=0} \approx \pi b_c \approx 16.3\,M$ on Schwarzschild and asymmetric prograde/retrograde echo timing on Kerr $a^* = 0.998$ (plus ergosphere static-limit root safety guard).
- [x] Verify C++20 `0`-ULP CPU ↔ CUDA emulation parity (`c5b97c4` baseline hashes 100% preserved).
- [x] Live GPU `nvcc` `0`-spill audit (`232` regs on `sm_80`) + 4-tool `compute-sanitizer` clean *(certified on A100-80GB Stage 1)*.
- [ ] `kerr-live --slow-light --flare` 1080p GPU render *(Stages 4–5 running)*.

### Milestone B2 — 3D GRMHD Fluid Snapshot Loader (`HARM`/`BHAC`) + Relativistic Jet Sheath
- [x] Implement `crates/atome-astro-rt/src/grmhd.rs` with lean, zero-C-dep binary format `.atgrmhd` (`ATOMEGR1` header + pure zero-allocation `parse_grmhd_header` + 3D spherical MKS/BL `(nr, ntheta, nphi)` arrays of $\rho, u, u^{1,2,3}, B^{1,2,3}$ + exact per-cell Woodcock majorants).
- [x] Add standalone converter `scripts/convert_harm_h5.py` for public `iharm3d` / `HARM` / `BHAC` / `KORAL` HDF5 snapshots (`--synthetic` verified locally).
- [x] Add built-in synthetic 3D magnetized MAD torus + Blandford–Znajek parabolic jet sheath generator (`--mode kerr-grmhd --synthetic-mad`) and parallel CPU geodesic ray tracer (`render_kerr_grmhd_frame_cpu`).
- [x] Verify `sigma_maj >= sigma_tot` on 100% of grid cells and corrupt-header/overflow rejection.
- [x] Live GPU `nvcc` `0`-spill & 4-tool `compute-sanitizer` clean *(certified on A100-80GB Stage 1)*.
- [ ] External `HARM`/`BHAC` HDF5 GPU render *(pending)*.

### Milestone B3 — 4-Stokes Polarized Multi-Frequency Synchrotron GRRT (`ipole` / `RAPTOR` Parity)
- [x] Implement `crates/atome-astro-rt/src/pol.rs` + `kernels/grrt_kerr_pol.cu` (contraction-first Kerr-Schild Christoffel + exact oblate-spheroidal `ks_vec_to_bl` twist Jacobian).
- [x] Parallel-transport polarization 4-vector $f^\mu$ along Kerr-Schild geodesics ($\frac{df^\mu}{d\lambda} = -\Gamma^\mu_{\alpha\beta} k^\alpha f^\beta$) and project onto the observer screen orthonormal tetrad.
- [x] Evaluate CGS thermal synchrotron polarized coefficients $(j_{I,Q,U,V}, \alpha_{I,Q,U,V}, \rho_{Q,U,V})$ at configurable frequencies (`86 / 230 / 345 GHz`, $j_U = \rho_U = 0$) with covariant Landi Degl'Innocenti exponential transfer (incl. optically thin $\alpha_i \to 0$ limit).
- [x] Emit linear `.hdrf32` Stokes $(I, Q, U, V)$ maps, linear polarization fraction $|m| = \sqrt{Q^2 + U^2}/I$, circular polarization $v = V/I$, complex $\beta_2$ spiral mode, and EVPA tick overlay PPM.
- [x] **Local Verification Gates:**
  - [x] Penrose–Walker constant conserved to $|\Delta \kappa_{\mathrm{PW}} / \kappa_{\mathrm{PW}}| < 10^{-7}$ along null Kerr geodesics (measured `< 1e-10` over 400 steps).
  - [x] Analytic uniform-field Faraday rotation $\Delta \chi = \frac{1}{2} \rho_V L$ accurate to `< 1e-6`.
  - [x] `opgraph/cpp/kerr_pol_emulation_test.cpp`: exact `0`-ULP CPU ↔ CUDA identity (`KERR_POL_STOKES`, `KERR_POL_F`).
- [x] Live GPU `nvcc` `0`-spill (`78` / `88` regs on `sm_80`) + 4-tool `compute-sanitizer` clean *(certified on A100-80GB Stage 1)*.
- [ ] Full EHT Gold (2020) `ipole` snapshot cross-benchmark *(pending)*.

---

## 5-Layer Formal Verification Gates (Locally Verified `2026-12-28`)

| Layer | Tooling | Verified Scope & Exact Counts | Result |
| :---: | :--- | :--- | :---: |
| **L1** | **Rocq `9.3.1`** | `5` theories (`L1_Astro_{Morton,Leapfrog,Sph,Majorant,KerrPol}.v`), `21` proved theorems (`4` closed + `17` stdlib-classical-R), `0` `Admitted`, `9` banners / `0` style issues, `10/10` `doc/BRIDGE-MAP.md` rows | PASS |
| **L2** | **Creusot `0.16`** | `atome-astro-kernel` (`morton`, `grid_index`, `lbvh_index`, `bounds`), `Proved (16 files)`, `0` warnings, `0/0` `#[trusted]` | PASS |
| **L3** | **Kani `0.68.0`** | `13/13` harnesses across 3 crates: `atome-astro-kernel` (`5`: `0.09–3.07 s`), `atome-astro-rt` (`4`: `0.28–0.90 s`), `atome-astro-galaxy` (`4`: `0.65–12.54 s`, incl. `kani_periodic_minimum_image_bounded`). Caught & fixed 2 real FP edge-case bugs: `ppm::aces_filmic(f64::MAX)` (`Inf/Inf = NaN`) and `sph::balsara_factor` (`+Inf` denominator overflow, hardened in both `sph.rs` and `galaxy_sph.cu`) | PASS |
| **L4** | **Faial DRF + CheckedLaunch + CI** | `8/8` `.cu` kernels (`24` `__global__` entry points, `24` Faial annotation blocks, `0` `atomicAdd`, `0` `#include`, `0` mutable `__ldg`, `0 bytes spill` certified on A100 `sm_80`), `check_rust_style.sh` (`42` files, `130` banners, `0` `unsafe`, `0` issues), `check_cuda_style.sh` (`8` files, `0` issues), `clippy -D warnings` (incl. `+stable` & `--features cuda`), `cargo deny check` & `cargo machete` clean, `.github/workflows/ci.yml` 7-job matrix | PASS |
| **L5** | **`opgraph` (0-ULP + `ExprDag`)** | `7/7` C++20 `-Wall -Wextra -Werror` host-emulation binaries hit exact `0`-ULP (`c5b97c4` baseline hashes for `grrt`/`galaxy`/`kerr` 100% preserved + `17/17` new `v0.3.0+` digests incl. Karras `2012` `galaxy_lbvh_build`, nested `VolRT`, and deterministic IEEE-754 `cbrt` from `f0fdaf9`), `4/4` symbolic `ExprDag` mirrors + `10/10` (`100%`) mutation-kill | PASS |

**Preserved `c5b97c4` baseline & `v0.3.0` (`f0fdaf9`) 0-ULP digests:**
- GRRT: `SHA-256=1ced514ac343e33b92a4813f9b5885db6b7656533ace8cb0196db8bcad9805e9`, `red_bits=0x4025fa74ef3d6b55`
- Galaxy: `energy_bits=0xbfc12202d169361a`, `pos_bits=0x4042a20e43582700`
- Kerr: `SHA-256=ed6d46813e8b14f88665e8adeba5970b17e2094ac6dd9cce434b92f505af09e6`, `red_bits=0x401e6ca62b2c0710`
- LBVH+SPH (`6/6`, deterministic IEEE-754 `cbrt` @ `f0fdaf9`): `TREE_AX=0x3fa17a511d8d4bd7`, `SPH_RHO=0x400cf324c6e0d481`, `SPH_H=0x4060ad9d8b3db794`, `SPH_FX=0x3c7c000000000000`, `SPH_DU=0x3fcc470b64083dea`, `SPH_U=0x4019fabf2bb161bf`
- GPU LBVH Build (`4/4`): `MORTON=0x285f339f10d40dc2`, `TOPO=0xe97f695daba2b1f2`, `AABB=0x404202ad20508ec2`, `COM=0x40558d81f1ec8298`
- VolRT (`5/5`, incl. nested render): `VOLRT_KAPPA=0x3f61d2771e5fad00`, `VOLRT_JR=0x4029fb4a6fd52000`, `VOLRT_SIGMA=0x3f40e4866ac5941e`, `VOLRT_TR0=0x3ff0000000000000`, `VOLRT_NESTED=0x40372766e8fbf32c`
- Kerr Polarized (`2/2`): `KERR_POL_STOKES=0x405fe049fb65fee5`, `KERR_POL_F=0x4051412f0193fd8d`

---

## Performance & Memory Audit Summary (`v0.3.0` Pass)

| Optimization / Benchmark | Before / Baseline | After / Measured | Gain / Notes |
| :--- | :---: | :---: | :--- |
| **VolRT 2-level nested grid VRAM** | `3.12 GiB` naive | **`204.0 MiB`** | **`15.3×`** reduction (`16 B/voxel` `f32` via bitwise `uint32_t*` + `8×8×8` chromatic block majorants) |
| **LBVH CUDA traversal stack** | `256 B/thread` (`stack[64]`) | **`0 B/thread`** | Stackless DFS-preorder (`parent`/`escape` links, zero local-memory spill) |
| **SPH `particle_to_gas` lookup** | `O(N²)` linear scan | **`O(1)` LUT** | Contiguous indexed lookup across density & force kernels |
| **CPU release: Direct vs. LBVH (`N=4096`, `4` steps, `64×48`)** | `220.4 ms` (`56.12 ms/step`, `dE/E=+3.425e-6`) | **`70.9 ms`** (`18.55 ms/step`, `dE/E=+8.552e-5`) | **`3.03×` wall / `3.11×` internal speedup** at `N=4096` (`theta=0.5`) |
| **CPU release: LBVH + 3D SPH (`grand-design`, `N=2048`, `5` steps)** | — | **`31.9 ms`** (`7.07 ms/step`, `dE/E=-2.857e-4`) | `virial=1.092`, full Wendland `C2` + Balsara + cooling |
| **Planck inversion (`invert_planck_temp_k`)** | Full bisection | **`128`-entry `OnceLock` LUT + 7-step binary + 2 secant** | Matches reference bisection tightly (`0.00 s` release test) |
| **CPU parallelism & hot paths** | Single-threaded | `std::thread::scope` | Parallel Kerr (`0`-ULP vs wavefront), GRMHD, 4-Stokes, separable bloom & orange regrade; in-place RK4 + contraction-first Christoffel |
| **4/4 CPU visual sanity renders** | — | `grand-design --volrt` (`160×120`, `N=2048`, `2` steps): **`57.9 ms`**; `kerr --slow-light --flare` (`160×120`, `4 spp`): **`0.99 s`**; `kerr-grmhd --synthetic-mad` (`160×120`, `32×24×32`): **`0.20 s`**; `kerr-pol --freq 230` (`128×128`): **`0.26 s`** | `F_230=47.94`, `|m|=0.1633`, `v=-0.000305`, `beta_2=(-0.1158, +0.0518)` |

---

## Live A100-SXM4-80GB (`sm_80`) Benchmark Baseline (Stage 2, `f0fdaf9`)

Measured on `NVIDIA A100-SXM4-80GB` (`81920 MiB` VRAM, `12` host vCPUs, campaign `astro_v030_a100_gpu_extreme`, `8/8` `.cu` kernels `0 bytes spill`):

**Key `sm_80` register counts (`nvcc -cubin -Xptxas=-v`):** `galaxy_lbvh_build` (`18–48`), `galaxy_nbody` (`30–44`), `galaxy_tree` (`48`), `galaxy_sph` (`28–85`, `density_h=80`), `galaxy_volrt` (`40–119`, `render_nested=119`), `grrt_kerr_pol` (`78–88`), `grrt_woodcock` (`36–206`), `grrt_kerr` (`36–232`, `step=232`).

| Benchmark | Backend | Scale / Dims | Wall / Step | Throughput | Speedup / Note |
| :--- | :---: | :---: | ---: | ---: | :--- |
| `schwarzschild_grrt` | cpu / gpu | `256×144`, `4 spp`, `512s` | `1755.60` / **`17.88 ms`** | `0.084` / **`8.25 mrays/s`** | **`98.2×`** |
| `schwarzschild_grrt_1080p` | gpu | `1920×1080`, `16 spp`, `1024s` | `822.46 ms` | **`40.34 mrays/s`** | Register-limited @ `206` |
| `kerr_grrt` | cpu / gpu | `256×144`, `4 spp`, `512s` | `955.36` / **`18.21 ms`** | `0.154` / **`8.10 mrays/s`** | **`52.5×`** |
| `kerr_grrt_1080p` | gpu | `1920×1080`, `16 spp`, `1536s` | `2006.89 ms` | **`16.53 mrays/s`** | 1 block/SM @ `232` regs |
| `kerr_slowlight_flare` | cpu | `256×144`, `4 spp`, `512s` | `2101.72 ms` | `0.070 mrays/s` | Not yet wired to GPU |
| `kerr_grmhd_mad` | cpu | `256×144`, `2 spp`, `512s` | `513.19 ms` | `0.144 mrays/s` | Not yet wired to GPU |
| `kerr_pol_230ghz` | cpu | `128×128`, `1 spp`, `512s` | `320.60 ms` | `0.051 mrays/s` | CLI still CPU-only |
| `kerr_pol_step_kernel` | gpu | `256×256`, `64 spp`, `64s` | **`0.71 ms`** | **`5916.89 msteps/s`** | Raw kernel ready |
| `postproc_bloom_ppm` | cpu | `1280×720` | `208.40 ms` | `4.42 mpx/s` | `~51 s` at 18K IMAX |
| `direct_nbody` | cpu / gpu | `N=2048` / `16384` (gpu) | `40.37` / **`0.71` / `5.52 ms`** | `24.8` / **`1403.6` / `181.1 steps/s`** | **`56.7×`** at `N=2048` |
| `lbvh_gravity` | cpu / gpu | `N=4096` / `16384` / `65536` | `13.03` / `4.60` / `14.45` / `62.24 ms` | `16.1–217.3 steps/s` | **73% CPU LBVH rebuild** |
| `sph_coupled` | cpu / gpu | `N=2048` cpu; `4k`/`16k`/`65k` gpu | `16.15` cpu; `21.98`/`62.97`/**`180.63 ms`** gpu | `5.54 steps/s` @ `65k` | `lbvh=45.16` `grav=2.74` `dens=128.62` `force=0.02` `cool=0.01 ms` |
| `volrt_standard_1080p` | gpu | `1920×1080`, `N=16384` | `512.75 ms` | `4.04 mrays/s` | `dens=0.03` `maj=0.02 ms` |
| `volrt_high_1080p` | gpu | `1920×1080`, `N=16384` | `535.66 ms` | `3.87 mrays/s` | Only `+23 ms` for `2.5×` voxels |

**4 quantified bottlenecks exposed:**
1. **`sph_coupled` (`180.63 ms/step` @ `N=65k`):** `dens` (`128.62 ms`, 71% — includes async `grav` `~16 ms` overlap + unsorted gas threads walking non-gas leaves) + host CPU LBVH rebuild (`45.16 ms`, 25% + 15 H2D uploads/step).
2. **`VolRT` 1080p (`512.8` vs `535.7 ms`):** `~85–90%` (`~460 ms`) is per-tile `6× f64` GPU alloc/D2H (`96 MB` @ 1080p) + CPU `composite_volrt_background_and_stars`, not the raymarcher.
3. **CPU-only advanced BH modes + Kerr register ceiling:** `kerr_slowlight_flare`, `kerr_grmhd_mad`, and `kerr_pol_230ghz` still run on CPU while `grrt_kerr_step` sits at `232` regs (12.5% occupancy).
4. **CPU bloom + tonemap post-processing (`4.42 Mpx/s`):** `~51 s` per tonemap at 18K IMAX (`226.6 Mpx`).

---

## Next-Phase Big Performance Upgrade Gates (`v0.3.1+`)

Ranked strictly by measured A100 ROI:

- [~] **P1 — GPU-Resident LBVH Build + Morton-Ordered Gas-Pruned SPH (`step_lbvh_n` / `step_sph_n`):** wire `galaxy_lbvh_build.cu` + GPU radix sort + DFS-preorder escape-link pass + GPU `propagate_max_h_smooth` (0 D2H/H2D per step), sort `gas_idx` by Morton code, and prune non-gas subtrees in `galaxy_sph_density_h`. **Measured baseline → gate:** `sph_coupled` `N=65536`: `180.63 ms/step` → **`<= 15 ms/step` (`~12–18×`)**; `lbvh_gravity` `N=65536`: `62.24 ms/step` → **`<= 8 ms/step` (`~8–10×`)**; `N=500k` rebuild `< 5 ms`, `0`-ULP vs CPU, `0` `atomicAdd`. **Progress `2026-12-28`:** `kernels/galaxy_lbvh_build.cu` (`4/4` `0`-ULP keys), `GpuLbvhBuilder`, and `gpu_galaxy_lbvh_build_matches_cpu_parity` certified on A100; remaining: GPU radix sort, escape links, and wiring into `step_lbvh_n`/`step_sph_n`.
- [ ] **P2 — GPU `VolRT` Sky Composite + Packed `f32` Output + Persistent Scratch Buffers + `8×8×8` Macrocell DDA:** composite `background_sky_rgb` inside `galaxy_volrt.cu`, reuse device/host scratch buffers across tiles, download packed `f32` RGB (`12 MB` vs `96 MB` @ 1080p), and add `O(1)` `8×8×8` macrocell DDA empty-space skipping. **Measured baseline → gate:** `volrt_standard_1080p`: `512.75 ms` → **`<= 60 ms` (`~10×`)**; 18K IMAX raytracing `~56 s` → **`<= 6 s`** with `< 0.1%` MC bias.
- [ ] **P3 — End-to-End GPU Backends for `kerr-pol`, `kerr --slow-light --flare`, and `kerr-grmhd`:** wire the verified `grrt_kerr_pol.cu` (`5.92 Gsteps/s` raw kernel) and extended `grrt_kerr.cu` paths into the CLI runners. **Measured baseline → gate:** `>= 100×` speedup over CPU (`0.051–0.144 mrays/s`), turning multi-minute Stage 5 renders into sub-second A100 frames.
- [ ] **P4 — GPU 5-Octave Pyramid Bloom + Tonemap + `grrt_kerr_step` Register Trim (`232 → <= 128` regs):** move pyramid bloom/tonemap onto GPU and reduce `grrt_kerr_step` register pressure from `232` (`12.5%` occ.) to `<= 128` regs (`>= 50%` occ., `0` spill on `sm_80`/`sm_120`). **Measured baseline → gate:** 18K post-proc `~51 s` → **`< 1 s` (`~50×`)**; `kerr_grrt_1080p` `16.53` → **`>= 30 mrays/s` (`~1.8–2×`)**.
- [ ] **P5 — Accurate Per-Phase CUDA Event / Stream-Sync Timing in `--mode bench`:** add `stream.synchronize()` (or CUDA events) around `grav`, `dens`, `force`, and `cool` so `t_d` stops absorbing async `launch_tree_accel` latency.
- [ ] **Mixed-Precision FP32-Storage / FP64-Accumulation SoA + Quadrupole LBVH Multipoles:** cut particle + BVH memory footprint by `~1.8×` (`N = 2M` `< 700 MiB` VRAM) and raise multipole accuracy at `theta = 0.65` (`2×` fewer node openings at `|dE/E| < 1e-4`).
- [~] **Periodic-Box High-$N$ Hydro Validation Suite:** periodic boundary LBVH/SPH + exact Riemann 3D Sod shock tube (`L1 < 2.5%`) and 3D Sedov–Taylor blast (`R(t) ~ t^(2/5)` within `3%`). **Progress `2026-12-28`:** `src/periodic_hydro.rs` polished with zero `#![allow]`, `O(1)` non-finite-safe `minimum_image`/`wrap_coord`, exact wraparound `periodic_aabb_dist2` (with regression test), `sod_exact_riemann`, `sedov_taylor_radius`, `periodic_lbvh_gather_density_at_h` matching direct `O(N^2)` (`< 1e-13`), and Kani `kani_periodic_minimum_image_bounded` (`0 of 63 failed`). Remaining: full time-evolved 3D Sod `L1 < 2.5%` / Sedov `3%` power-law simulation gates.
- [~] **Live NVIDIA GPU Silicon Certification (`MyDrive/atome/scripts/astro/`):** Stage 1 (`8/8` `.cu` `0`-spill, `7/7` `0`-ULP `opgraph`, `ATOME_REQUIRE_GPU=1` parity, 4-tool `compute-sanitizer`) and Stage 2 (A100-80GB CPU/GPU benchmark suite) **PASSED** on `f0fdaf9`. Remaining: inspect Stages 3–5 showcase & 18K IMAX outputs + G4 Blackwell verification.

---

## Verification & Release Cadence (Per Milestone)

1. `ATOME_REQUIRE_CXX=1 make check-all` (in `atome-astro`)
2. `cargo clippy --workspace --all-targets --features cuda -- -D warnings`
3. `cargo deny check && cargo machete`
4. `make rocq check-axioms-strict check-rocq-style check-assumptions check-bridge-map && make creusot check-trusted && make kani`
5. Fast local CPU visual sanity render inspected directly before pushing
6. Standalone GPU script in `MyDrive/atome/scripts/astro/` enforcing `nvcc -cubin -Xptxas=-v` (`0 bytes spill`), `ATOME_REQUIRE_GPU=1` parity, and 4-tool `compute-sanitizer` (`0` errors)
