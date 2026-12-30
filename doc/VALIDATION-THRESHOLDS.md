# Validation Thresholds — `atome-astro`

Pre-registered numeric pass/fail gates governing `atome-astro` formal proofs,
live-GPU silicon qualification, and Phase 2 external community oracle validation.
Mirroring `atome-mc/doc/VALIDATION-THRESHOLDS.md`.

## Black Holes (`atome-astro-rt`)

| Benchmark | External Reference / Oracle | Acceptance Gate |
| :--- | :--- | :--- |
| Bardeen D-shaped shadow (`a* = 0, 0.5, 0.9, 0.998`) | Analytic Bardeen (1973) contour | relative error `< 1e-4` |
| Polarized Kerr ring (`230 GHz`) | EHT Gold 2020 (`ipole` / `RAPTOR`) metrics | flux, diameter/width, `|m|_net`, `v_net`, complex `beta_2` reported & within spec |
| Penrose-Walker parallel transport | Analytic constant along Kerr null geodesics | `|d kappa_PW| / |kappa_PW,0| < 1e-7` |
| CPU <-> C++20 / CUDA GRRT parity | Fixed-seed host/device comparison | `0` ULP, identical SHA-256 |

## Galaxies (`atome-astro-galaxy`)

| Benchmark | External Reference / Oracle | Acceptance Gate |
| :--- | :--- | :--- |
| Sod shock tube (1D/3D SPH) | Exact Toro Riemann solution | convergent `L1`/`L2` error tables with resolution |
| Sedov-Taylor blast wave | Self-similar Sedov (1959) solution | convergent shock-radius & profile `L1`/`L2` tables |
| Quadrupole tree gravity (`theta = 0.3, 0.5, 0.7`) | Direct `O(N^2)` summation (Barnes-Hut / `GADGET` CDF) | monotonic force-error CDF improvement as `theta -> 0` |
| Dust radiative transfer (disk) | Pascucci et al. (2004) / Cardelli (`SKIRT` lit.) | quantitative SED / optical-depth residual table |
| CPU <-> C++20 / CUDA N-body, LBVH, SPH, VolRT parity | Fixed-seed bit-exact comparison | `0` ULP across all parity keys |

## Stars & Transients (`atome-astro-stars`)

| Benchmark | External Reference / Oracle | Acceptance Gate |
| :--- | :--- | :--- |
| Piecewise-polytropic TOV (`SLy4`, `AP4`, `MPA1`, `H4`) | Read et al. (2009) | tabulated `M(R)` residuals |
| Self-lensed pulsar waveform | Bogdanov et al. (2019) / Beloborodov (2002) NICER | `< 0.5%` relative residual |
| Solar limb darkening (5 wavelengths) | Neckel & Labs (1994) | tabulated residual profile |
| Type Ia `W7` bolometric curve & `Si II 6355 Å` | Nomoto et al. (1984) | peak epoch & velocity residuals |
| CRAM-16 `56Ni -> 56Co -> 56Fe` decay | Exact Bateman analytical solution | relative error `< 1e-13` |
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
