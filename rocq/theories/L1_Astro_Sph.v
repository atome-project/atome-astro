(* SPDX-License-Identifier: MIT *)

(* - wendland c2 kernel section                                             - *)

From Stdlib Require Import Reals Lra.
Open Scope R_scope.

Definition wendland_c2_poly (q : R) : R :=
  let t := 1 - q / 2 in
  (t * t) * (t * t) * (2 * q + 1).

Definition wendland_c2_deriv_poly (q : R) : R :=
  let t := 1 - q / 2 in
  -5 * (t * t * t) * q.

Theorem wendland_c2_nonneg : forall q : R,
  0 <= q <= 2 ->
  0 <= wendland_c2_poly q.
Proof.
  intros q [H0 H2].
  unfold wendland_c2_poly.
  apply Rmult_le_pos.
  - apply Rmult_le_pos; apply Rle_0_sqr.
  - lra.
Qed.

Theorem wendland_c2_compact_boundary : wendland_c2_poly 2 = 0.
Proof.
  unfold wendland_c2_poly. lra.
Qed.

Theorem wendland_c2_deriv_nonpos : forall q : R,
  0 <= q <= 2 ->
  wendland_c2_deriv_poly q <= 0.
Proof.
  intros q [H0 H2].
  unfold wendland_c2_deriv_poly.
  assert (Ht : 0 <= 1 - q / 2) by lra.
  assert (Ht3 : 0 <= (1 - q / 2) * (1 - q / 2) * (1 - q / 2)).
  { apply Rmult_le_pos; [apply Rmult_le_pos |]; exact Ht. }
  assert (Hp : 0 <= (1 - q / 2) * (1 - q / 2) * (1 - q / 2) * q).
  { apply Rmult_le_pos; assumption. }
  lra.
Qed.

(* - balsara and momentum section                                           - *)

Definition balsara_switch (div_v curl_mag eps : R) : R :=
  Rabs div_v / (Rabs div_v + curl_mag + eps).

Theorem balsara_bounded : forall div_v curl_mag eps : R,
  0 <= curl_mag ->
  0 < eps ->
  0 <= balsara_switch div_v curl_mag eps <= 1.
Proof.
  intros div_v curl_mag eps Hc He.
  unfold balsara_switch.
  assert (Ha : 0 <= Rabs div_v) by apply Rabs_pos.
  assert (Hd : 0 < Rabs div_v + curl_mag + eps) by lra.
  split.
  - unfold Rdiv. apply Rmult_le_pos;
      [lra | apply Rlt_le, Rinv_0_lt_compat; lra].
  - apply Rmult_le_reg_r with (r := Rabs div_v + curl_mag + eps); [exact Hd |].
    unfold Rdiv. rewrite Rmult_assoc, Rinv_l, Rmult_1_r by lra. lra.
Qed.

Theorem sph_pairwise_momentum_conserved :
  forall (mi mj p_term_i p_term_j visc grad_w inv_r dx : R),
  let f_mag := (p_term_i + p_term_j + visc) * grad_w * inv_r in
  mi * (mj * f_mag * dx) + mj * (mi * f_mag * (-dx)) = 0.
Proof.
  intros mi mj p_term_i p_term_j visc grad_w inv_r dx f_mag.
  ring.
Qed.
