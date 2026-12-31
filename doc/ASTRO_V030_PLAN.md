# `atome-astro` `v0.3.x` Plan & Remaining Open Items

Tracks A–C and E are **implemented, formally verified, oracle-validated, and L4 (`sm_89`) GPU-certified**. This document preserves the remaining open items referenced by `periodic_hydro.rs` and `sph.rs`.

## Completed Summary (`v0.3.0`–`v0.3.5`)

- **Track A (`atome-astro-galaxy`):** GPU Morton-LBVH Barnes-Hut gravity, 3D Wendland `C^2` SPH hydrodynamics, 3D volumetric/MC dust RT (`SKIRT`-lite, 3D brick skip + Morton gas deposit), and periodic Riemann/Sedov-Taylor verification runners.
- **Track B (`atome-astro-rt`):** exact slow-light retardation & orbiting ISCO flare, 3D GRMHD snapshot loader + relativistic jet sheath, and 4-Stokes polarized synchrotron GRRT (`ipole`/`RAPTOR` parity).
- **Track C (Hubble Sequence & AGN):** full 15-scene Hubble/peculiar/AGN morphology catalog wired to Colab 4K default + optional 18K.
- **Track E (`atome-astro-stars`):** TOV neutron stars/pulsars, 1D LTE stellar structure & photospheres, W7/Type-II/kilonova supernovae, 3D SPH TDE disruption, and CRAM-16 decay — coupled to live solver state (`0`-ULP CPU ↔ CUDA).
- **Verification & Performance:** `8` Rocq modules (`88 Qed.`, `60/60` audited), `22/22` Creusot, `26/26` Kani, `10/10` `.cu` Faial DRF & `0/0 B` spill on L4 `sm_89`, `11/11` external quantitative oracles PASS, CPU Pass 3 (`karras` `4.44×`, `kerr_grrt` `2.08×` 0-ULP), and GPU Pass 2 (`tde_stream` `45.73×`, `volrt_high_1080p` `2.67×` deposit).

---

## Remaining Open Items

### High-Resolution GPU Showcase Renders (Optional A100 / G4 Runs)
- [ ] Periodic 3D Riemann `L1 < 2.5%` convergence target (noted in `sph.rs`).
- [ ] `1920×1080` @ `16–32 spp` and `18K` IMAX volumetric showcase timings on A100 / G4 (`M51`/`M74`, Antennae `500k`, Sombrero `M104`, Cartwheel ring, `kerr-live --slow-light --flare`).

### Track D — Planetary Systems, Atmospheres, Rings & Giant Impacts (`v0.4+`)
- [ ] **D1 — Oblate Surface + Physical BRDFs:** ray–oblate-spheroid intersection, Hapke / Oren–Nayar regolith BRDF, Fresnel ocean glint, procedural/DEM terrain.
- [ ] **D2 — Spherical-Shell Atmosphere & Planetary Rings:** analytic radial exponential shell + cloud-deck map feeding Woodcock/scatter RT.
- [ ] **D3 — Solid/Rock/Ice SPH Physics (`Tillotson` / Mie–Grüneisen EOS):** giant impacts, rocky tidal disruption, and ring dynamics.
- [ ] **D4 — Molecular Opacity JWST Exoplanet Tier (optional):** correlated-`k` / line opacities on `atome-mc-cuda` benchmarked against `petitRADTRANS` / `POSEIDON`.
