# verif/ — replayed Creusot/Why3 verification modules

Generated directory: replayed Creusot 0.16 / Why3 `.coma` modules for
`atome-astro-kernel`, produced by `cargo creusot -p atome-astro-kernel --replay`
(`make creusot`). Tracked in git (mirroring `atome-core/verif/` and
`atome-mc/verif/`) so proof state is reviewable in PRs.

**Status (2026-12-30):** Populated with `22` generated `.coma` files under
`verif/atome_astro_kernel_rlib/` (**`22/22` proved (`100%`, `0` unproved)** in
`make creusot`; backed by **`22/22`** replayed `.json` sessions in
`why3find.proofs/`, including `cubemap_face_index_checked` and
`worksteal_chunk_count`).

- **`0/0` `#[trusted]`** locked in `scripts/check_trusted_count.sh`.
- **`0/0` Creusot frontend warnings** locked in
  `scripts/check_creusot_warnings.sh` (zero `extern_spec!`).
- Replayed live in CI via `ghcr.io/atome-project/creusot-why3:0.16`
  (`ATOME_REQUIRE_CREUSOT=1`). Do not edit generated `.coma` files by hand.
