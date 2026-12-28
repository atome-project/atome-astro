(* SPDX-License-Identifier: MIT *)

(* - kerr horizon and metric section                                        - *)

From Stdlib Require Import Reals Lra.
Open Scope R_scope.

Definition kerr_r_plus (m a : R) : R :=
  m + sqrt (m * m - a * a).

Theorem kerr_horizon_real_and_ge_mass : forall m a : R,
  0 < m ->
  0 <= a < m ->
  m < kerr_r_plus m a /\ kerr_r_plus m a <= 2 * m.
Proof.
  intros m a Hm [Ha0 Ham].
  unfold kerr_r_plus.
  assert (Hd : 0 < m * m - a * a).
  { nra. }
  assert (Hsp : 0 < sqrt (m * m - a * a)).
  { apply sqrt_lt_R0. exact Hd. }
  assert (Hsu : sqrt (m * m - a * a) <= m).
  { apply Rle_trans with (r2 := sqrt (m * m)).
    - apply sqrt_le_1_alt. nra.
    - rewrite sqrt_square by lra. lra. }
  split; lra.
Qed.

Definition ks_inner (h : R) (eta_uv lu lv : R) : R :=
  eta_uv + 2 * h * lu * lv.

Theorem ks_metric_symmetric : forall (h eta_uv lu lv : R),
  ks_inner h eta_uv lu lv = ks_inner h eta_uv lv lu.
Proof.
  intros h eta_uv lu lv. unfold ks_inner. ring.
Qed.

Theorem ks_null_vector_self_orthogonal : forall (h lx ly lz : R),
  lx * lx + ly * ly + lz * lz = 1 ->
  let eta_ll := -1 + lx * lx + ly * ly + lz * lz in
  let l_dot_l := -1 + lx * lx + ly * ly + lz * lz in
  ks_inner h eta_ll l_dot_l l_dot_l = 0.
Proof.
  intros h lx ly lz Hunit eta_ll l_dot_l.
  unfold ks_inner, eta_ll, l_dot_l.
  assert (Hz : -1 + lx * lx + ly * ly + lz * lz = 0) by lra.
  rewrite Hz. ring.
Qed.

(* - faraday and stokes section                                             - *)

Theorem faraday_rotation_preserves_linear_pol : forall (q u c s : R),
  c * c + s * s = 1 ->
  let nq := q * c - u * s in
  let nu := q * s + u * c in
  nq * nq + nu * nu = q * q + u * u.
Proof.
  intros q u c s Hcs nq nu.
  unfold nq, nu.
  assert (Hexp : (q * c - u * s) * (q * c - u * s)
                 + (q * s + u * c) * (q * s + u * c)
                 = (q * q + u * u) * (c * c + s * s)) by ring.
  rewrite Hexp, Hcs. ring.
Qed.

Theorem faraday_rotation_preserves_stokes_physical :
  forall (i q u v c s : R),
  c * c + s * s = 1 ->
  q * q + u * u + v * v <= i * i ->
  let nq := q * c - u * s in
  let nu := q * s + u * c in
  nq * nq + nu * nu + v * v <= i * i.
Proof.
  intros i q u v c s Hcs Hphys nq nu.
  assert (Hinv : nq * nq + nu * nu = q * q + u * u)
    by (apply faraday_rotation_preserves_linear_pol; exact Hcs).
  lra.
Qed.
