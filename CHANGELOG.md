# Changelog

All notable changes to `atome-astro` are documented in this file.

## [0.2.0] - 2026-12-31

### Added
- **Track E stellar transients (`crates/atome-astro-stars`):** Type II supernova, kilonova (`GW170817`), and tidal disruption event (`TDE`) models with real-field coupling and 18K IMAX rendering support.
- **Cosmology (`FLRW` / `ΛCDM` / HUDF deep field):** Extragalactic deep-sky generation integrated alongside black-hole and galaxy renderers.
- `crates/atome-astro-galaxy` (re-exported as `atome_astro::galaxy`) and
  `atome-galaxy` CLI supporting `parity`, `spiral`, `merger`, `plummer`, and
  `snapshot` modes with population-normalized multi-population HDR splatting
  (`Smbh`, `Bulge`, Planckian `DiskStar`, H-alpha/O-III `GasNebula`, and
  optional `DarkMatter` halo).
- Header-free `crates/atome-astro-galaxy/kernels/galaxy_nbody.cu` CUDA kernels
  (`galaxy_direct_accel`, `galaxy_kick_drift`, `galaxy_kick_close`) paired with
  `reduce_tallies.cu` and verified at `0`-ULP bit-for-bit identity in
  `make opgraph` (`opgraph/cpp/galaxy_emulation_test.cpp`).
- Reusable zero-per-node-allocation `BarnesHutWorkspace` and `advance_steps`
  KDK loop in `atome-astro-galaxy` plus batched GPU `step_kdk_n`.
- Tiled resumable 18K IMAX (`18000x12588`) rendering pipeline, 5-octave
  pyramid HDR bloom, and realistic deep-space sky + turbulent disk in
  `atome-astro-rt`.

### Performance & Hygiene (2026-12-31)
- **CPU Pass 3 (Apple M2 PMU):** `karras_build` `4.44×`, `lbvh_gravity` `2.36×` (`-87%` L1D load MPKI), `kerr_grrt` `2.08×` at `0`-ULP parity, `sph_coupled` `1.71×`, and full recovery of Pass 2 dips on `kerr_slowlight_flare` and `kerr_pol_230ghz`.
- **L4 `sm_89` Pass 2 GPU silicon cert:** 5-stage cert with `10/10` `.cu` kernels passing `0`-spill compilation and `0`-hazard `compute-sanitizer` (memcheck/racecheck/synccheck/initcheck) + Faial DRF.
- **Error, logging & documentation hygiene:** Unified `AstroCliError`, `tracing` stderr/JSON logging, fail-closed `--gpu`, LBVH status checks, and crate-root doc-tests.

### Changed
- Bumped workspace version to `0.2.0` (`atome-mc-kernel` stays pinned at `0.1.0`).
- Replaced trigonometric `sin*cos` lattice starfield with a deterministic
  perspective-corrected SplitMix64 cube-map jittered starfield (bit-identical
  between Rust CPU and `grrt_woodcock.cu`, zero polar streaks or dot-lattice).
- Eliminated per-step heap allocations in `render::step_single_ray` via
  `delta_track_scalar` (matching `DeltaTracker::step` bit-for-bit).
- Validated live on NVIDIA `A100-SXM4-40GB` (`sm_80`): `HERO` `3840x2160`
  `512 spp` in `58.74 s` (`72.30 Mrays/s`), `360`-frame `1080p` `256 spp` orbit
  at `73.6–74.3 Mrays/s`.
- Checked `compact_status` after batched GPU compaction in `gpu.rs`.
- Re-exported `gpu` module from the top-level `atome-astro` facade crate.
- Fixed stale `r_in`/`r_out` docstrings in `medium.rs` (`2.4 * r_s` /
  `12.5 * r_s`).
- Fixed `atome-astro-rt` black hole inner-lip cusps and outer front-lip
  translucency: raised default `max_steps` from `512` to `1024` so grazing
  photon-sphere rays finish their `n = 1` secondary orbit cleanly, shifted
  `r_in` to `2.0 * r_s` with a `1.15 * r_s` smoothstep taper and `s_in * s_out`
  emission rolloff, raised `disk_sigma0` to `14.0` with `(r_in / rho)^0.75`
  radial profile, tightened `t_out` to `2.0 * r_s`, and lifted the `density_tex`
  floor to `0.65` (exact `0`-ULP parity kept across `medium.rs`,
  `grrt_woodcock.cu`, and `grrt_emulation_test.cpp`).
- Fixed `atome-astro-galaxy` rendering issues in `render.rs`: aligned camera
  basis with the `XY` galactic disk (`+Z` spin axis), lowered high-`N`
  `compute_pop_weights` clamp floor from `0.18` to `0.002` to prevent core
  blowout on GPU-scale galaxies, and removed `h_f^2` splat-size double-scaling
  at 4K–18K resolutions.
- Replaced clamped `blackbody_ramp` and compressed `g^3` beaming with exact
  Liouville-invariant unclamped Planck spectral radiance
  (`medium::planck_blackbody_rgb`, `(650, 540, 450) nm`, `6000 K` neutral
  white, exact Rayleigh-Jeans asymptote for `x < 1e-4`) paired with a
  zero-`powf` Lupton et al. (2004) astronomical `asinh` HDR stretch
  (`ppm::ToneMapMode::LuptonAsinh`, selectable via `--tonemap asinh|aces`).
- Added full rotating Kerr spacetime engine (`crates/atome-astro-rt/src/kerr.rs`,
  `kernels/grrt_kerr.cu`, `opgraph/cpp/kerr_emulation_test.cpp`, CLI modes
  `kerr`, `kerr-imax`, `kerr-parity`, `--spin`, `--t-peak`) integrating exact
  6D Hamiltonian RK4 null geodesics in outgoing Kerr-Schild coordinates with
  covariant redshift/Doppler beaming, Bardeen D-shaped shadow verification,
  and `0`-ULP CPU <-> CUDA emulation parity.
- Normalized all TOML section banners to 90-column canonical form.
- Added `.github/workflows/ci.yml`, `deny.toml`, and `cuda-check`/`opgraph` to
  `make check-all`.

## [0.1.0] - 2026-12-26

### Added
- Schwarzschild null-geodesic + Woodcock radiative-transfer renderer
  (`atome-astro-rt`), Gargantua flared Novikov-Thorne disk, deterministic
  optical bloom, `grrt_woodcock.cu` (`0`-ULP C++20 `opgraph` parity),
  persistent `GpuRenderer`, and `ffmpeg` orbit/short/GIF encoding script.
