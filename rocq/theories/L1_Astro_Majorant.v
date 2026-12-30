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

(* - flocq binary64 woodcock acceptance section                             - *)

From Stdlib Require Import ZArith Lia.
From Flocq Require Import Core.Core Core.Generic_fmt Core.FLT
  IEEE754.BinarySingleNaN.
From Flocq.Prop Require Import Relative.

Definition astro_binary64 : Type := binary_float 53 1024.
Definition astro_fexp64 : Z -> Z := FLT_exp (-1074) 53.

#[local] Instance astro_prec53_pos : Prec_gt_0 53 := eq_refl.
#[local] Instance astro_prec53_lt_1024 : Prec_lt_emax 53 1024 := eq_refl.
#[local] Instance astro_fexp64_valid : Valid_exp astro_fexp64 :=
  FLT_exp_valid (-1074) 53.

Definition astro_u64 : R := bpow radix2 (-53).
Definition astro_fl64 (x : R) : R := round radix2 astro_fexp64 ZnearestE x.
Definition astro_b64_div (x y : astro_binary64) : astro_binary64 :=
  Bdiv mode_NE x y.

Lemma astro_fmt_zero : generic_format radix2 astro_fexp64 0.
Proof. apply generic_format_0. Qed.

Lemma astro_fmt_one : generic_format radix2 astro_fexp64 1.
Proof.
  change 1 with (bpow radix2 0).
  apply generic_format_bpow.
  unfold astro_fexp64, FLT_exp.
  lia.
Qed.

Theorem woodcock_accept_b64_in_unit :
  forall (st sm : astro_binary64),
  is_finite st = true ->
  is_finite sm = true ->
  0 <= B2R st ->
  B2R st <= B2R sm ->
  0 < B2R sm ->
  is_finite (astro_b64_div st sm) = true ->
  0 <= B2R (astro_b64_div st sm) <= 1.
Proof.
  intros st sm Hfst Hfsm Hst0 Hstsm Hsm0 Hfd.
  assert (Hnz : B2R sm <> 0) by lra.
  pose proof (Bdiv_correct 53 1024 astro_prec53_pos astro_prec53_lt_1024
                mode_NE st sm Hnz) as Hd.
  change (Bdiv mode_NE st sm) with (astro_b64_div st sm) in Hd.
  change (SpecFloat.fexp 53 1024) with astro_fexp64 in Hd.
  change (round_mode mode_NE) with ZnearestE in Hd.
  fold (astro_fl64 (B2R st / B2R sm)) in Hd.
  assert (Hlt : Rabs (astro_fl64 (B2R st / B2R sm)) < bpow radix2 1024).
  { destruct (Rlt_le_dec (Rabs (astro_fl64 (B2R st / B2R sm)))
                         (bpow radix2 1024)) as [H|H]; [exact H|].
    rewrite (Rlt_bool_false _ _ H) in Hd.
    destruct (astro_b64_div st sm); simpl in Hd, Hfd; discriminate. }
  rewrite (Rlt_bool_true _ _ Hlt) in Hd.
  destruct Hd as [Hval _].
  rewrite Hval.
  assert (Hq0 : 0 <= B2R st / B2R sm).
  { unfold Rdiv. apply Rmult_le_pos;
      [exact Hst0 | apply Rlt_le, Rinv_0_lt_compat; exact Hsm0]. }
  assert (Hq1 : B2R st / B2R sm <= 1).
  { apply Rmult_le_reg_r with (r := B2R sm); [exact Hsm0 |].
    unfold Rdiv. rewrite Rmult_assoc, Rinv_l, Rmult_1_r, Rmult_1_l; lra. }
  unfold astro_fl64.
  split.
  - rewrite <- (round_generic radix2 astro_fexp64 ZnearestE 0 astro_fmt_zero).
    apply round_le; [exact astro_fexp64_valid | apply valid_rnd_N | exact Hq0].
  - rewrite <- (round_generic radix2 astro_fexp64 ZnearestE 1 astro_fmt_one).
    apply round_le; [exact astro_fexp64_valid | apply valid_rnd_N | exact Hq1].
Qed.

Theorem woodcock_accept_b64_rel_error :
  forall (st sm : astro_binary64),
  is_finite st = true ->
  is_finite sm = true ->
  0 <= B2R st ->
  0 < B2R sm ->
  bpow radix2 (-1022) <= B2R st / B2R sm ->
  is_finite (astro_b64_div st sm) = true ->
  Rabs (B2R (astro_b64_div st sm) - B2R st / B2R sm) <=
    astro_u64 * (B2R st / B2R sm).
Proof.
  intros st sm Hfst Hfsm Hst0 Hsm0 Hnorm Hfd.
  assert (Hnz : B2R sm <> 0) by lra.
  pose proof (Bdiv_correct 53 1024 astro_prec53_pos astro_prec53_lt_1024
                mode_NE st sm Hnz) as Hd.
  change (Bdiv mode_NE st sm) with (astro_b64_div st sm) in Hd.
  change (SpecFloat.fexp 53 1024) with astro_fexp64 in Hd.
  change (round_mode mode_NE) with ZnearestE in Hd.
  fold (astro_fl64 (B2R st / B2R sm)) in Hd.
  assert (Hlt : Rabs (astro_fl64 (B2R st / B2R sm)) < bpow radix2 1024).
  { destruct (Rlt_le_dec (Rabs (astro_fl64 (B2R st / B2R sm)))
                         (bpow radix2 1024)) as [H|H]; [exact H|].
    rewrite (Rlt_bool_false _ _ H) in Hd.
    destruct (astro_b64_div st sm); simpl in Hd, Hfd; discriminate. }
  rewrite (Rlt_bool_true _ _ Hlt) in Hd.
  destruct Hd as [Hval _].
  rewrite Hval.
  assert (Hq0 : 0 <= B2R st / B2R sm).
  { unfold Rdiv. apply Rmult_le_pos;
      [exact Hst0 | apply Rlt_le, Rinv_0_lt_compat; exact Hsm0]. }
  pose proof (relative_error_N_FLT_ex radix2 (-1074) 53 (eq_refl _)
                (fun n => negb (Z.even n)) (B2R st / B2R sm)) as Hrel.
  assert (Hn' : bpow radix2 (-1074 + 53 - 1) <= Rabs (B2R st / B2R sm)).
  { rewrite Rabs_right by lra.
    replace (-1074 + 53 - 1)%Z with (-1022)%Z by lia.
    exact Hnorm. }
  destruct (Hrel Hn') as [eps [Heps Heq]].
  unfold astro_fl64, astro_fexp64.
  replace (round radix2 (FLT_exp (-1074) 53) ZnearestE (B2R st / B2R sm))
    with ((B2R st / B2R sm) * (1 + eps)) by (symmetry; exact Heq).
  replace ((B2R st / B2R sm) * (1 + eps) - B2R st / B2R sm)
    with (eps * (B2R st / B2R sm)) by ring.
  rewrite Rabs_mult, (Rabs_pos_eq (B2R st / B2R sm) Hq0).
  apply Rmult_le_compat_r; [exact Hq0 |].
  eapply Rle_trans; [exact Heps |].
  change (bpow radix2 (- (53) + 1)) with (bpow radix2 (1 + -53)).
  rewrite bpow_plus. change (bpow radix2 1) with 2.
  unfold astro_u64. lra.
Qed.

Definition b64_half : astro_binary64 :=
  @B754_finite 53 1024 false 4503599627370496 (-53) eq_refl.
Definition b64_one : astro_binary64 :=
  @B754_finite 53 1024 false 4503599627370496 (-52) eq_refl.
Definition b64_two : astro_binary64 :=
  @B754_finite 53 1024 false 4503599627370496 (-51) eq_refl.

Example witness_woodcock_accept_half :
  B2SF (astro_b64_div b64_one b64_two) = B2SF b64_half.
Proof.
  reflexivity.
Qed.
