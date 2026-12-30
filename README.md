# atome-astro

**Verified Monte Carlo radiative transfer and gravitational lensing for astrophysics and cosmology**, built on the physics-agnostic [`atome-mc-kernel`](../atome-mc/crates/atome-mc-kernel) substrate.

---

## Role in `atome-project`

`atome-project` separates reusable mathematical/Monte Carlo verification substrates from domain physics repositories and published result archives:

| Repository | Responsibility |
|---|---|
| `atome-core` | Verified foundational numerical & geometry contracts |
| `atome-mc` | Verified **physics-agnostic** Monte Carlo substrate (`atome-mc-kernel`, `atome-mc-adapter`, and pure-Rust `atome-mc-cuda`: `ParticleBank`, `CheckedLaunch`, `cudarc` driver/PTX cache, `compact_queue.cu`, `reduce_tallies.cu`, canonical two-pass `reduce`) |
| `atome-nuclear` | Nuclear & fusion physics: deterministic reactor solvers plus continuous-energy Monte Carlo (`crates/atome-continuous-mc`) |
| **`atome-astro`** | **Astrophysics & cosmology physics**: relativistic null geodesics, heterogeneous Woodcock radiative transfer (accretion disks, coronae, cosmic filaments / halo gas), and cosmological gravitational lensing |
| `atome-results` | Versioned, SHA-256-indexed benchmark artifacts, rendered frames, and parity manifests |

Because `atome-astro` depends **solely** on physics-agnostic `atome-mc-kernel`,
`atome-mc-cuda`, and `sha2`, it stays **100% pure Rust**
(`#![forbid(unsafe_code)]`, zero nuclear or `libhdf5` dependencies) and directly
reuses the verified RNG, geometry, Woodcock delta-tracking, compaction,
canonical reduction, and core CUDA kernels (`compact_queue.cu`, `reduce_tallies.cu`).

---

## Modules (`crates/atome-astro-rt`)

- **`metric`**:
  - `SchwarzschildMetric`: adaptive null-geodesic sub-stepping near the photon sphere ($r_{\mathrm{ph}} = 1.5\,r_s$) and horizon ($r_s = 2M$), exact rational/square-root deflection kick, pole-safe Henyey-Greenstein anisotropic scattering, and deterministic starfield sky.
  - Cosmological thin-lens gravitational lensing: `PointMassLens` (Einstein radius $\theta_E$, deflection, two-image positions and magnifications) and `SisHaloLens` (Singular Isothermal Sphere dark-matter halo deflection, convergence $\kappa$, and shear $\gamma$).
- **`kerr`** & **`kernels/grrt_kerr.cu`**:
  - Rotating Kerr black hole engine in horizon-penetrating outgoing Kerr-Schild coordinates (`spin` $a_* \in [0, 1)$, Bardeen D-shaped shadow, exact 6D Hamiltonian RK4 null geodesics, covariant Doppler/redshift factor, unclamped Planck spectral radiance), verified at **0-ULP pixel-for-pixel SHA-256 identity** against Rust CPU in `make opgraph`.
- **`medium`**:
  - `SchwarzschildDiskCorona`: 3D heterogeneous Novikov-Thorne accretion disk with Keplerian-sheared turbulent filaments and spherical hot corona, exact unclamped Liouville-invariant Planck blackbody radiance (`planck_blackbody_rgb`), checked analytic radial majorant $\Sigma_{\mathrm{maj}}(r, \Delta s) \ge \Sigma_t(\mathbf{x})$, and real `atome_mc_kernel::geometry::Sphere` horizon/escape shell.
  - `CosmicFilamentMedium`: 3D heterogeneous isothermal filament + beta-model halo gas density field implementing `atome_mc_kernel::woodcock::TotalXs` with a checked analytic majorant for cosmological radiative transfer.
- **`reduce`**:
  - Re-exported directly from `atome_mc_cuda::reduce` (canonical two-pass
    256-lane `f64` reduction matching `atome-mc`'s Rocq `L1_MC_Reduction.v`
    `MC-RED-1`, bit-invariant under arbitrary CTA arrival schedules).
- **`render`** & **`ppm`**:
  - Wave-front SoA renderer invoking real `atome-mc-kernel` `StreamAllocator`, `SplitMix64`, `CsTracker`, `DeltaTracker`, `Compactor`, and `TallyStore`.
  - ACES filmic tone-mapping, deterministic PPM P6 output, 3-panel CPU/GPU/residual parity triptychs, and deterministic SHA-256 `manifest.txt` provenance ledgers formatted for archiving into `atome-results`.
- **`kernels/grrt_woodcock.cu`**:
  - Domain-specific header-free C++20 CUDA kernel (zero `#include`, zero `atomicAdd`, balanced Faial `/*@ ... @*/` DRF annotations), paired directly with `atome-mc-cuda`'s shared `compact_queue.cu` and `reduce_tallies.cu` and verified at **0-ULP pixel-for-pixel SHA-256 identity** against Rust CPU via `make opgraph`.

## N-body Galaxy Simulation & Rendering (`crates/atome-astro-galaxy`)

Re-exported from the root facade as `atome_astro::galaxy`, with CLI binary `atome-galaxy`:

- **`types` / `ic`**: multi-population `SoA` `GalaxyState` (`Smbh`, `Bulge`, `DiskStar`, `GasNebula`, `DarkMatter`) with deterministic presets (`IsolatedSpiral`, `MajorMerger`, `PlummerSphere`) and a bit-exact `generate_parity_cluster` fixture.
- **`gravity` / `tree` / `integrator`**: strict ascending direct summation (`0`-ULP CPU/CUDA match), flat-array arena Barnes-Hut octree (`SolverKind::Tree`), symplectic KDK leapfrog, canonical `atome_mc_cuda::reduce::canonical_reduce_f64` conservation checks, and rotation-curve binning.
- **`render`**: multi-population additive HDR Gaussian + Airy-core splatting with Planckian stellar colors, H-alpha/O-III nebulae, optional translucent dark-matter halo (`--show-dm`), and subtle deep-space background (`--no-bg` to disable).
- **`kernels/galaxy_nbody.cu` & `gpu`**: header-free C++20 CUDA kernels (`galaxy_direct_accel`, `galaxy_kick_drift`, `galaxy_kick_close`) paired with `reduce_tallies.cu`, verified at **0-ULP bit-for-bit identity** against Rust CPU in `make opgraph`.

---

## Quick Start

```bash
# Full Rust + CUDA style, clippy, rustdoc, unit/doc tests, and Faial DRF checks
make check-all

# Live C++20 .cu host-emulation parity (verifies 0-ULP SHA-256 identity vs Rust CPU)
ATOME_REQUIRE_CXX=1 make opgraph

# Render a CPU vs GPU-emulated parity triptych + provenance manifest
cargo run --release -p atome-astro-rt -- \
  --mode parity --width 128 --height 96 --spp 4 --out-dir export/parity

# Render an orbital flyaround sequence and encode MP4/GIF (requires ffmpeg)
cargo run --release -p atome-astro-rt -- \
  --mode orbit --width 256 --height 144 --spp 8 --frames 24 --out-dir export/orbit
./scripts/encode_frames.sh export/orbit orbit

# Verify 0-ULP N-body galaxy CPU parity (pass --gpu with --features cuda on NVIDIA)
cargo run --release -p atome-astro-galaxy --bin atome-galaxy -- --mode parity

# Render an isolated spiral or major merger still with HDR pyramid bloom
cargo run --release -p atome-astro-galaxy --bin atome-galaxy -- \
  --mode spiral --particles 4096 --steps 120 --frames 1 --bloom --out-dir export/spiral
cargo run --release -p atome-astro-galaxy --bin atome-galaxy -- \
  --mode merger --particles 4096 --steps 240 --frames 1 --bloom --out-dir export/merger
```

Verified outputs and manifests from `export/` can be promoted directly into `atome-results` following the same provenance workflow used for Superphénix benchmarks.

---

## Formal Verification Status (5-Layer Proof Stack)

| Layer | Status | Details |
| :--- | :--- | :--- |
| L1 — Rocq `9.3.1` + Flocq `4.2.2` | Active | `8` theories, **`88` `Qed.`**, **`60/60` audited theorems** (`10` closed + `50` stdlib-classical, `0` `Admitted`, `0` custom axioms), `10/10` CI / `24/24` local switch lock ([`rocq/README.md`](rocq/README.md)) |
| L2 — Creusot `0.16` / Why3 | Active | **`22/22`** `.coma` & `.json` proofs in `atome-astro-kernel`, **`0/0`** warnings, **`0/0`** `#[trusted]` ([`verif/README.md`](verif/README.md)) |
| L3 — Kani `0.68.0` | Active | **`26/26`** symbolic harnesses across `4` crates (`kernel` `6`, `rt` `5`, `galaxy` `8`, `stars` `7`) |
| L4 — Faial DRF | Active | **`10/10`** header-free `.cu` kernels (`ghcr.io/atome-project/faial-drf:2026.12`, `ATOME_REQUIRE_FAIAL=1`) |
| L5 — `opgraph` C++20 & `ExprDag` | Active | **`10/10`** `.cu`, `9/9` host-emulation binaries with permuted CTA schedules (`0` ULP), **`11` `ExprDag` / `22/22` mutation-kill** |

Governance: [`doc/BRIDGE-MAP.md`](doc/BRIDGE-MAP.md) (`26` rows) ·
[`doc/TCB-BOUNDARIES.md`](doc/TCB-BOUNDARIES.md) ·
[`doc/VALIDATION-THRESHOLDS.md`](doc/VALIDATION-THRESHOLDS.md)

---

## License

MIT — see [LICENSE](LICENSE).
