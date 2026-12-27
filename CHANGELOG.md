# Changelog

All notable changes to `atome-astro` are documented in this file.

## [0.2.0] - 2026-12-27

### Added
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
- Normalized all TOML section banners to 90-column canonical form.
- Added `.github/workflows/ci.yml`, `deny.toml`, and `cuda-check`/`opgraph` to
  `make check-all`.

## [0.1.0] - 2026-12-26

### Added
- Schwarzschild null-geodesic + Woodcock radiative-transfer renderer
  (`atome-astro-rt`), Gargantua flared Novikov-Thorne disk, deterministic
  optical bloom, `grrt_woodcock.cu` (`0`-ULP C++20 `opgraph` parity),
  persistent `GpuRenderer`, and `ffmpeg` orbit/short/GIF encoding script.
