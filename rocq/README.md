# `atome-astro/rocq/` — Layer 1 Formal Proofs (`AtomeAstro`)

Out-of-tree **Dune** (`3.21` / `rocq 0.11`) Rocq `9.3.1` + Flocq `4.2.2` build
for the `8` astrophysics Layer 1 theory modules.

**Status (2026-12-30):** All Layer 1 obligations proved across all `8` modules
(`26` rows in `doc/BRIDGE-MAP.md`). **`88` `Qed.` total**, `0` `Admitted`, `0`
custom axioms — **`60/60` audited theorems** pass `make check-assumptions`:
**`10` closed** under the global context (pure `ZArith`/`QArith`/`nat`) and
**`50` stdlib-classical** (`R` & Flocq `binary64` theorems using only standard
Rocq stdlib classical-reals axioms). `make check-axioms-strict` and
`make check-rocq-style` are green across all `8` files and enforced in both
`make check-all` and the CI `rocq-replay` job running in
`ghcr.io/atome-project/rocq:9.3.1`.

## Shared Locked Opam Switch (`atome-rocq`)

Mirrors `atome-mc/rocq/atome-rocq.opam.switch` (`10/10` mandatory base packages
matching `ghcr.io/atome-project/rocq:9.3.1` byte-for-byte; `24/24` with optional
`mathcomp-analysis` installed locally). Override with `ROCQ_SWITCH=<name>`.

```bash
opam switch create atome-rocq ocaml-base-compiler.5.3.0
opam repo add --all-switches --set-default coq-released https://rocq-prover.org/opam/released
opam switch import --switch=atome-rocq rocq/atome-rocq.opam.switch
ATOME_REQUIRE_ROCQ=1 make check-rocq-switch rocq check-axioms-strict check-rocq-style check-assumptions
```

## Modules

| File | `Qed.` | Audited Theorems | Scope |
| :--- | :---: | :---: | :--- |
| `theories/L1_Astro_Morton.v` | `22` | `7` (`7` closed) | 63-bit Morton bound, round-trip & injectivity, DFS-preorder termination & disjointness |
| `theories/L1_Astro_Leapfrog.v` | `3` | `3` (`3` real) | KDK time-reversibility, symplectic Jacobian `det = 1`, CFL `dt > 0` |
| `theories/L1_Astro_Sph.v` | `5` | `5` (`5` real) | Wendland `C2` bounds, Balsara switch, pairwise momentum balance |
| `theories/L1_Astro_Majorant.v` | `8` | `7` (`7` real/Flocq) | Cardelli ordering, Woodcock unbiasedness, Flocq `binary64` acceptance bound & relative error |
| `theories/L1_Astro_KerrPol.v` | `10` | `10` (`10` real) | Kerr horizon, Kerr-Schild ellipsoid nullity, Faraday invariance, Penrose-Walker gauge invariance |
| `theories/L1_Astro_V032.v` | `7` | `7` (`7` real) | Quadrupole tracelessness, Doppler beaming, minimum-image wrap, SPH EOS non-negativity |
| `theories/L1_Astro_V034_Stars.v` | `13` | `12` (`12` real) | TOV, redshift, TDE fallback, Bateman, Sobolev, bipolar chimney, limb darkening, CRAM-16 mass & stiff resolvent |
| `theories/L1_Astro_Reduction.v` | `20` | `9` (`3` closed, `6` Flocq) | Two-pass CTA arrival invariance (`Q`) and Flocq `binary64` Higham & scatter invariance |
| **Total** | **`88`** | **`60/60`** | **`0` `Admitted`, `10` closed + `50` stdlib-classical, `0` custom axioms** |

## Conventions

- Line 1: `(* SPDX-License-Identifier: MIT *)`, max `80` columns (`scripts/check_rocq_style.sh`).
- Canonical exact 80-column unique section banners: `(* - <name> section ... - *)`.
- ASCII comparisons (`<=` / `>=`) only; zero stray `.vo`/`.glob`/`.aux` files in `rocq/theories/`.
