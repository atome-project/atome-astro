# Validation Thresholds — `atome-astro`

Pre-registered numeric pass/fail gates governing `atome-astro` formal proofs,
live-GPU silicon qualification, and Phase 2 external community oracle validation.
Mirroring `atome-mc/doc/VALIDATION-THRESHOLDS.md`.

## Black Holes (`atome-astro-rt`)

| Benchmark | External Reference / Oracle | Acceptance Gate |
| :--- | :--- | :--- |
| Bardeen D-shaped shadow (`a* = 0, 0.5, 0.9, 0.998`, 32 angles, `r_cam = 1e5 M`) | Analytic Bardeen (1973) contour | `max_rel_err < 1e-4` |
| Polarized Kerr ring (`86, 230, 345 GHz`) | EHT Gold 2020 (`ipole` / `RAPTOR`) metrics | flux, diameter & FWHM width (`w/d`), `|m|_net`, `v_net`, complex `beta_2` reported; `sqrt(Q^2+U^2+V^2) <= I` |
| Penrose-Walker parallel transport | Analytic constant along Kerr null geodesics | `|d kappa_PW| / |kappa_PW,0| < 1e-7` |
| CPU <-> C++20 / CUDA GRRT parity | Fixed-seed host/device comparison | `0` ULP, identical SHA-256 |

## Galaxies (`atome-astro-galaxy`)

| Benchmark | External Reference / Oracle | Acceptance Gate |
| :--- | :--- | :--- |
| Sod shock tube 3D SPH (`m = 3, 4, 6`) | Exact Toro Riemann solution (`rho, P, vx`) | monotone convergence; finest `L1_rho < 0.025`, `L1_P < 0.025` |
| Sedov-Taylor 3D blast (`n_side = 12, 16, 20`) | Self-similar Landau & Lifshitz §106 / Kamm & Timmes (2007) | shock radii & exponent `< 3%`; monotone profile `L1_rho` reduction |
| Quadrupole tree gravity (`theta = 0.3, 0.5, 0.7`, `N = 1024`) | Direct `O(N^2)` summation (Barnes-Hut / `GADGET` CDF) | monotone `p90/rms`; quad beats mono at all `theta`; `quad p90(0.3) < 1e-3` & `< 0.5 * mono p90(0.3)` |
| Dust radiative transfer (flared disk, optical/NIR only) | Cardelli (1989) 8-band `U..K` & Pascucci et al. (2004) (`tau_mid = 0.1, 1, 10`) | CCM89 `abs_err < 1e-3`; Woodcock MC `|T_mc - T_an| < 0.025` (thermal MIR/FIR re-emission outside scope) |
| CPU <-> C++20 / CUDA N-body, LBVH, SPH, VolRT parity | Fixed-seed bit-exact comparison | `0` ULP across all parity keys |

## Stars & Transients (`atome-astro-stars`)

| Benchmark | External Reference / Oracle | Acceptance Gate |
| :--- | :--- | :--- |
| Piecewise-polytropic TOV (`SLy4`, `AP4`, `MPA1`, `H4`, 4-segment SLy crust) | Read et al. (2009) Table II/III | `M_max` rel err `< 1.5%`, `R_1.4` rel err `< 2.0%` |
| Self-lensed pulsar waveform (GL-32 exact bending + Binet RK4) | Bogdanov et al. (2019) / Beloborodov (2002) NICER | waveform `max_rel < 0.5%`, Binet `max_err < 1e-4 rad`, `vis > 0.55` |
| Solar limb darkening (`373.7, 450, 550, 650, 850 nm`, 1D LTE RT) | Neckel & Labs (1994) Table 1 (IAU 2015 `T_eff = 5772 K`) | `max_rms < 0.025` across all 5 wavelengths (zero fitted params) |
| Type Ia `W7` bolometric curve & `Si II 6355 Å` | Nomoto et al. (1984) + Arnett (1982) + CRAM-16 | `t_peak in [17.0, 20.5] d`, `L_peak in [1.15e43, 1.65e43]`, `arnett in [0.90, 1.12]`, `|v_SiII - 11500| < 1000 km/s` |
| CRAM-16 `56Ni -> 56Co -> 56Fe` & 8-species r-process | Exact Bateman analytical solution | `rel_inf_err < 1e-13`, active species `max_rel_err < 1e-13`, mass-cons `< 1e-14` |
| CPU <-> C++20 / CUDA `stars_rt` parity | Fixed-seed bit-exact comparison | `0` ULP across `7/7` keys |

## GPU Silicon & Formal Proof Gates (Every Release)

| Gate | Threshold |
| :--- | :--- |
| Hardened `nvcc` (`--fmad=false --ftz=false --prec-div=true --prec-sqrt=true`) | `0` bytes spill on `sm_80` / `sm_89` / `sm_120` |
| `compute-sanitizer` (`memcheck`, `racecheck`, `synccheck`, `initcheck`) | `0` errors across `10/10` `.cu` kernels |
| `ATOME_REQUIRE_GPU=1` parity suite | `0` ULP / bit-identical on fixed seeds |
| Rocq `9.3.1` + Flocq `4.2.2` | `8` theories, `0` `Admitted`, `0` custom axioms, `10/10` switch lock |
| Creusot `0.16` / Why3 | `22/22` `.coma`/`.json`, `0/0` warnings, `0/0` `#[trusted]` |
| Kani `0.68.0` | `26/26` harnesses across `4` crates |
| Faial DRF (`faial-drf:2026.12`) | `10/10` `.cu` clean |
| `opgraph` C++20 + `ExprDag` | `10/10` `.cu`, `9/9` emulation binaries, `11` formulas, `22/22` mutation-kill |
| Style, deps & drift locks | `make check-all`, `cargo deny`, `cargo machete`, `check_status_claims.sh` green |
