(* SPDX-License-Identifier: MIT *)

(* - woodcock majorant section                                              - *)

From Stdlib Require Import Reals Lra.
Open Scope R_scope.

Definition ccm_r : R := 68 / 100.
Definition ccm_g : R := 1.
Definition ccm_b : R := 144 / 100.

Theorem cardelli_extinction_ordering :
  0 < ccm_r /\ ccm_r < ccm_g /\ ccm_g < ccm_b.
Proof.
  unfold ccm_r, ccm_g, ccm_b. lra.
Qed.

Theorem chromatic_majorant_dominates : forall (kappa kappa_max c_band : R),
  0 <= kappa ->
  kappa <= kappa_max ->
  0 <= c_band <= ccm_b ->
  c_band * kappa <= ccm_b * kappa_max.
Proof.
  intros kappa kappa_max c_band Hk Hkm [Hcb0 Hcb1].
  apply Rle_trans with (r2 := c_band * kappa_max).
  - apply Rmult_le_compat_l; assumption.
  - apply Rmult_le_compat_r; lra.
Qed.

Theorem woodcock_accept_prob_in_unit : forall (sigma_t sigma_maj : R),
  0 <= sigma_t ->
  sigma_t <= sigma_maj ->
  0 < sigma_maj ->
  0 <= sigma_t / sigma_maj <= 1.
Proof.
  intros sigma_t sigma_maj Ht Htm Hm.
  split.
  - unfold Rdiv. apply Rmult_le_pos;
      [lra | apply Rlt_le, Rinv_0_lt_compat; lra].
  - apply Rmult_le_reg_r with (r := sigma_maj); [exact Hm |].
    unfold Rdiv. rewrite Rmult_assoc, Rinv_l, Rmult_1_r by lra. lra.
Qed.

(* Unbiased collision + null-collision rate identity. *)
Theorem woodcock_effective_rate_unbiased :
  forall (sigma_t sigma_maj : R),
  0 < sigma_maj ->
  sigma_maj * (sigma_t / sigma_maj)
    + sigma_maj * (1 - sigma_t / sigma_maj) = sigma_maj /\
  sigma_maj * (sigma_t / sigma_maj) = sigma_t.
Proof.
  intros sigma_t sigma_maj Hm.
  split; field; lra.
Qed.
