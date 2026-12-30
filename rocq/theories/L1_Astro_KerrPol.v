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

(* - kerr schild ellipsoid nullity section                                  - *)

Definition ks_lx (r a x z : R) : R :=
  (r * x + a * z) / (r * r + a * a).

Definition ks_ly (r y : R) : R := y / r.

Definition ks_lz (r a x z : R) : R :=
  (r * z - a * x) / (r * r + a * a).

Theorem ks_spatial_l_unit_norm :
  forall (r a x y z : R),
  0 < r ->
  (x * x + z * z) / (r * r + a * a) + (y * y) / (r * r) = 1 ->
  ks_lx r a x z * ks_lx r a x z
    + ks_ly r y * ks_ly r y
    + ks_lz r a x z * ks_lz r a x z = 1.
Proof.
  intros r a x y z Hr Hell.
  assert (Hr2 : r * r + a * a <> 0) by nra.
  assert (Hr0 : r <> 0) by lra.
  unfold ks_lx, ks_ly, ks_lz.
  rewrite <- Hell.
  field.
  split; assumption.
Qed.

Theorem ks_full_l_self_orthogonal :
  forall (h r a x y z : R),
  0 < r ->
  (x * x + z * z) / (r * r + a * a) + (y * y) / (r * r) = 1 ->
  let lx := ks_lx r a x z in
  let ly := ks_ly r y in
  let lz := ks_lz r a x z in
  let eta_ll := -1 + lx * lx + ly * ly + lz * lz in
  ks_inner h eta_ll eta_ll eta_ll = 0.
Proof.
  intros h r a x y z Hr Hell lx ly lz eta_ll.
  apply ks_null_vector_self_orthogonal.
  unfold lx, ly, lz.
  apply ks_spatial_l_unit_norm; assumption.
Qed.

(* - penrose walker invariance section                                      - *)

Definition pw_a (a sin2 kt kr kth kph ft fr fth fph : R) : R :=
  (kt * fr - kr * ft) + a * sin2 * (kr * fph - kph * fr).

Definition pw_b (r a sin_t kt kr kth kph ft fr fth fph : R) : R :=
  sin_t * ((r * r + a * a) * (kph * fth - kth * fph)
           - a * (kt * fth - kth * ft)).

Definition pw_re (r a sin_t cos_t kt kr kth kph ft fr fth fph : R) : R :=
  let a_t := pw_a a (sin_t * sin_t) kt kr kth kph ft fr fth fph in
  let b_t := pw_b r a sin_t kt kr kth kph ft fr fth fph in
  r * a_t - a * cos_t * b_t.

Definition pw_im (r a sin_t cos_t kt kr kth kph ft fr fth fph : R) : R :=
  let a_t := pw_a a (sin_t * sin_t) kt kr kth kph ft fr fth fph in
  let b_t := pw_b r a sin_t kt kr kth kph ft fr fth fph in
  -(r * b_t + a * cos_t * a_t).

Theorem penrose_walker_gauge_invariant :
  forall (r a sin_t cos_t lam kt kr kth kph ft fr fth fph : R),
  pw_re r a sin_t cos_t kt kr kth kph
    (ft + lam * kt) (fr + lam * kr) (fth + lam * kth) (fph + lam * kph) =
  pw_re r a sin_t cos_t kt kr kth kph ft fr fth fph /\
  pw_im r a sin_t cos_t kt kr kth kph
    (ft + lam * kt) (fr + lam * kr) (fth + lam * kth) (fph + lam * kph) =
  pw_im r a sin_t cos_t kt kr kth kph ft fr fth fph.
Proof.
  intros. unfold pw_re, pw_im, pw_a, pw_b. split; ring.
Qed.

Theorem penrose_walker_norm_sq_factorized :
  forall (r a sin_t cos_t kt kr kth kph ft fr fth fph : R),
  let a_t := pw_a a (sin_t * sin_t) kt kr kth kph ft fr fth fph in
  let b_t := pw_b r a sin_t kt kr kth kph ft fr fth fph in
  let re := pw_re r a sin_t cos_t kt kr kth kph ft fr fth fph in
  let im := pw_im r a sin_t cos_t kt kr kth kph ft fr fth fph in
  re * re + im * im = (r * r + a * a * cos_t * cos_t) * (a_t * a_t + b_t * b_t)
  /\ 0 <= re * re + im * im.
Proof.
  intros r a sin_t cos_t kt kr kth kph ft fr fth fph a_t b_t re im.
  assert (Hfac : re * re + im * im
                 = (r * r + a * a * cos_t * cos_t) * (a_t * a_t + b_t * b_t))
    by (unfold re, im, pw_re, pw_im; fold a_t b_t; ring).
  split; [exact Hfac |].
  rewrite Hfac.
  nra.
Qed.

Theorem penrose_walker_self_vanishes :
  forall (r a sin_t cos_t kt kr kth kph : R),
  pw_re r a sin_t cos_t kt kr kth kph kt kr kth kph = 0 /\
  pw_im r a sin_t cos_t kt kr kth kph kt kr kth kph = 0.
Proof.
  intros. unfold pw_re, pw_im, pw_a, pw_b. split; ring.
Qed.
