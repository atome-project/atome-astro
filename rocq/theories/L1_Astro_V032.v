(* SPDX-License-Identifier: MIT *)

(* - quadrupole multipole section                                           - *)

From Stdlib Require Import Reals Lra.
Open Scope R_scope.

Definition quad_diag (m da r2 : R) : R := m * (3 * da * da - r2).

Theorem quadrupole_symmetric_and_traceless :
  forall (m dx dy dz : R),
  let r2 := dx * dx + dy * dy + dz * dz in
  quad_diag m dx r2 + quad_diag m dy r2 + quad_diag m dz r2 = 0.
Proof.
  intros m dx dy dz r2.
  unfold quad_diag, r2.
  ring.
Qed.

Theorem quadrupole_sum_traceless :
  forall (a1 a2 a3 b1 b2 b3 : R),
  a1 + a2 + a3 = 0 ->
  b1 + b2 + b3 = 0 ->
  (a1 + b1) + (a2 + b2) + (a3 + b3) = 0.
Proof.
  intros a1 a2 a3 b1 b2 b3 Ha Hb.
  lra.
Qed.

(* - relativistic doppler beaming section                                   - *)

Definition doppler_factor (gamma beta cos_t : R) : R :=
  / (gamma * (1 - beta * cos_t)).

Theorem doppler_factor_positive :
  forall (gamma beta cos_t : R),
  1 <= gamma ->
  0 <= beta ->
  beta < 1 ->
  -1 <= cos_t <= 1 ->
  0 < doppler_factor gamma beta cos_t.
Proof.
  intros gamma beta cos_t Hg Hb0 Hb1 [Hc0 Hc1].
  unfold doppler_factor.
  apply Rinv_0_lt_compat.
  apply Rmult_lt_0_compat; [lra |].
  nra.
Qed.

Theorem doppler_approaching_exceeds_receding :
  forall (gamma beta cos_t : R),
  1 <= gamma ->
  0 < beta ->
  beta < 1 ->
  0 < cos_t <= 1 ->
  doppler_factor gamma beta (- cos_t) < doppler_factor gamma beta cos_t.
Proof.
  intros gamma beta cos_t Hg Hb0 Hb1 [Hc0 Hc1].
  unfold doppler_factor.
  assert (Hbc : 0 < beta * cos_t) by (apply Rmult_lt_0_compat; lra).
  assert (Hbc1 : beta * cos_t < 1) by nra.
  assert (Hd1 : 0 < gamma * (1 - beta * cos_t))
    by (apply Rmult_lt_0_compat; lra).
  assert (Hd2 : 0 < gamma * (1 - beta * (- cos_t)))
    by (apply Rmult_lt_0_compat; lra).
  apply Rinv_lt_contravar.
  - apply Rmult_lt_0_compat; assumption.
  - apply Rmult_lt_compat_l; lra.
Qed.

(* - periodic minimum image section                                         - *)

Definition min_image_1step (d L : R) : R :=
  if Rlt_dec (L / 2) d then d - L
  else if Rlt_dec d (- (L / 2)) then d + L
  else d.

Theorem periodic_min_image_norm_bound :
  forall (d L : R),
  0 < L ->
  - L <= d <= L ->
  Rabs (min_image_1step d L) <= L / 2.
Proof.
  intros d L HL [Hd0 Hd1].
  unfold min_image_1step.
  destruct (Rlt_dec (L / 2) d); [| destruct (Rlt_dec d (- (L / 2)))];
    apply Rabs_le; lra.
Qed.

(* - sph equation of state section                                          - *)

Definition sph_ideal_pressure (gamma rho u : R) : R :=
  (gamma - 1) * rho * u.

Definition sph_polytrope_pressure (k_poly gamma rho : R) : R :=
  k_poly * exp (gamma * ln rho).

Theorem sph_ideal_pressure_nonneg :
  forall (gamma rho u : R),
  1 < gamma ->
  0 <= rho ->
  0 <= u ->
  0 <= sph_ideal_pressure gamma rho u.
Proof.
  intros gamma rho u Hg Hr Hu.
  unfold sph_ideal_pressure.
  apply Rmult_le_pos; [apply Rmult_le_pos; lra | exact Hu].
Qed.

Theorem sph_polytrope_pressure_nonneg :
  forall (k_poly gamma rho : R),
  0 <= k_poly ->
  0 <= sph_polytrope_pressure k_poly gamma rho.
Proof.
  intros k_poly gamma rho Hk.
  unfold sph_polytrope_pressure.
  apply Rmult_le_pos; [exact Hk | apply Rlt_le, exp_pos].
Qed.
