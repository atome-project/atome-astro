(* SPDX-License-Identifier: MIT *)

(* - two pass model section                                                 - *)

From Stdlib Require Import QArith QNsatz Arith Lia Bool Lists.List
  Sorting.Permutation.
Import ListNotations.
Open Scope nat_scope.

Definition astro_pass1_partial (block : list Q) : Q :=
  fold_right Qplus (0 : Q) block.

Definition astro_scheduled_reduce (schedule : list (list Q)) : Q :=
  fold_right Qplus (0 : Q) (map astro_pass1_partial schedule).

Definition astro_canonical_reduce (blocks : list (list Q)) : Q :=
  astro_scheduled_reduce blocks.

Lemma astro_fold_right_Qplus_perm : forall l1 l2,
  Permutation l1 l2 ->
  Qeq (fold_right Qplus (0 : Q) l1) (fold_right Qplus (0 : Q) l2).
Proof.
  intros l1 l2 H.
  induction H as [|x l l' Hperm IH|x y l|l1 l2 l3 H1 IH1 H2 IH2].
  - reflexivity.
  - simpl. rewrite IH. reflexivity.
  - simpl. nsatz.
  - eapply Qeq_trans; [exact IH1 | exact IH2].
Qed.

Theorem astro_two_pass_cta_arrival_independent : forall s1 s2,
  Permutation s1 s2 ->
  Qeq (astro_scheduled_reduce s1) (astro_scheduled_reduce s2).
Proof.
  intros s1 s2 H. unfold astro_scheduled_reduce.
  apply astro_fold_right_Qplus_perm.
  apply Permutation_map. exact H.
Qed.

Theorem astro_two_pass_canonical_arrival_independent : forall blocks s,
  Permutation s blocks ->
  Qeq (astro_scheduled_reduce s) (astro_canonical_reduce blocks).
Proof.
  intros blocks s H. unfold astro_canonical_reduce.
  apply astro_two_pass_cta_arrival_independent. exact H.
Qed.

Example witness_astro_cta_perm :
  Qeq (astro_scheduled_reduce
         [[(1 : Q); (2 : Q)]; [(3 : Q); (4 : Q)]; [(5 : Q)]])
      (astro_scheduled_reduce
         [[(5 : Q)]; [(1 : Q); (2 : Q)]; [(3 : Q); (4 : Q)]]).
Proof.
  apply (proj1 (Qeq_bool_iff _ _)). vm_compute. reflexivity.
Qed.

(* - binary64 reduction section                                             - *)

From Stdlib Require Import Reals ZArith Lra.
From Flocq Require Import Core.Core Core.Generic_fmt Core.FLT
  IEEE754.BinarySingleNaN.
From Flocq.Prop Require Import Relative Plus_error.
Open Scope R_scope.

Definition red_binary64 : Type := binary_float 53 1024.
Definition red_fexp64 : Z -> Z := FLT_exp (-1074) 53.

#[local] Instance astro_red_prec53_pos : Prec_gt_0 53 := eq_refl.
#[local] Instance astro_red_prec53_lt_1024 : Prec_lt_emax 53 1024 := eq_refl.
#[local] Instance astro_red_fexp64_valid : Valid_exp red_fexp64 :=
  FLT_exp_valid (-1074) 53.

Definition red_u64 : R := bpow radix2 (-53).
Definition red_fl64 (x : R) : R := round radix2 red_fexp64 ZnearestE x.
Definition red_b64_add (x y : red_binary64) : red_binary64 := Bplus mode_NE x y.

Definition red_gamma_u (k : nat) : R := (1 + red_u64) ^ k - 1.
Definition red_higham_gamma (k : nat) : R :=
  (INR k * red_u64) / (1 - INR k * red_u64).

Fixpoint astro_seq_sum_f64
    (acc : red_binary64) (xs : list red_binary64) : red_binary64 :=
  match xs with
  | [] => acc
  | x :: rest => astro_seq_sum_f64 (red_b64_add acc x) rest
  end.

Fixpoint astro_seq_sum_all_finite
    (acc : red_binary64) (xs : list red_binary64) : Prop :=
  is_finite acc = true /\
  match xs with
  | [] => True
  | x :: rest =>
      is_finite x = true /\ astro_seq_sum_all_finite (red_b64_add acc x) rest
  end.

Definition astro_pass1_f64 (block : list red_binary64) : red_binary64 :=
  astro_seq_sum_f64 (B754_zero false) block.

Definition astro_two_pass_f64
    (blocks : list (list red_binary64)) : red_binary64 :=
  astro_seq_sum_f64 (B754_zero false) (map astro_pass1_f64 blocks).

Fixpoint astro_sum_R (xs : list R) : R :=
  match xs with
  | [] => 0
  | x :: rest => x + astro_sum_R rest
  end.

Definition astro_block_sum_R (block : list red_binary64) : R :=
  astro_sum_R (map B2R block).

Definition astro_block_sum_abs_R (block : list red_binary64) : R :=
  astro_sum_R (map (fun x => Rabs (B2R x)) block).

Definition astro_two_pass_exact_R (blocks : list (list red_binary64)) : R :=
  astro_sum_R (map astro_block_sum_R blocks).

Definition astro_two_pass_abs_R (blocks : list (list red_binary64)) : R :=
  astro_sum_R (map astro_block_sum_abs_R blocks).

Fixpoint astro_scatter_blocks (perm : list nat) (slot : nat -> red_binary64)
    (buf : nat -> red_binary64) : nat -> red_binary64 :=
  match perm with
  | [] => buf
  | bid :: rest =>
      let buf' := fun j => if Nat.eqb j bid then slot bid else buf j in
      astro_scatter_blocks rest slot buf'
  end.

Definition astro_two_pass_scatter_f64 (n_blocks : nat) (perm : list nat)
    (block_lanes : nat -> list red_binary64)
    (init_buf : nat -> red_binary64) : red_binary64 :=
  let part :=
    astro_scatter_blocks perm (fun b => astro_pass1_f64 (block_lanes b))
      init_buf in
  astro_seq_sum_f64 (B754_zero false) (map part (seq 0 n_blocks)).

Theorem astro_b64_plus_rel_error : forall x y : red_binary64,
  is_finite x = true ->
  is_finite y = true ->
  is_finite (red_b64_add x y) = true ->
  Rabs (B2R (red_b64_add x y) - (B2R x + B2R y)) <=
    red_u64 * Rabs (B2R x + B2R y).
Proof.
  intros x y Hfx Hfy Hfs.
  pose proof (Bplus_correct 53 1024 astro_red_prec53_pos
                astro_red_prec53_lt_1024 mode_NE x y Hfx Hfy) as Hp.
  change (Bplus mode_NE x y) with (red_b64_add x y) in Hp.
  change (SpecFloat.fexp 53 1024) with red_fexp64 in Hp.
  change (round_mode mode_NE) with ZnearestE in Hp.
  fold (red_fl64 (B2R x + B2R y)) in Hp.
  assert (Hlt : Rabs (red_fl64 (B2R x + B2R y)) < bpow radix2 1024).
  { destruct (Rlt_le_dec (Rabs (red_fl64 (B2R x + B2R y)))
                         (bpow radix2 1024)) as [H|H]; [exact H|].
    rewrite (Rlt_bool_false _ _ H) in Hp.
    destruct Hp as [Hsf _].
    destruct (red_b64_add x y); simpl in Hsf, Hfs; discriminate. }
  rewrite (Rlt_bool_true _ _ Hlt) in Hp.
  destruct Hp as [Hval _].
  rewrite Hval.
  destruct (Rle_or_lt (bpow radix2 (-1022)) (Rabs (B2R x + B2R y)))
    as [Hnorm | Hsub].
  - pose proof (relative_error_N_FLT_ex radix2 (-1074) 53 (eq_refl _)
                  (fun n => negb (Z.even n)) (B2R x + B2R y)) as Hrel.
    assert (Hn' : bpow radix2 (-1074 + 53 - 1) <= Rabs (B2R x + B2R y)).
    { replace (-1074 + 53 - 1)%Z with (-1022)%Z by lia. exact Hnorm. }
    destruct (Hrel Hn') as [eps [Heps Heq]].
    unfold red_fl64, red_fexp64.
    replace (round radix2 (FLT_exp (-1074) 53) ZnearestE (B2R x + B2R y))
      with ((B2R x + B2R y) * (1 + eps)) by (symmetry; exact Heq).
    replace ((B2R x + B2R y) * (1 + eps) - (B2R x + B2R y))
      with (eps * (B2R x + B2R y)) by ring.
    rewrite Rabs_mult. apply Rmult_le_compat_r; [apply Rabs_pos|].
    eapply Rle_trans; [exact Heps|].
    change (bpow radix2 (- (53) + 1)) with (bpow radix2 (1 + -53)).
    rewrite bpow_plus. change (bpow radix2 1) with 2.
    unfold red_u64. lra.
  - assert (Hflt_s : generic_format radix2 red_fexp64 (B2R x + B2R y)).
    { unfold red_fexp64.
      apply FLT_format_plus_small; try apply generic_format_B2R; try assumption.
      - exact astro_red_prec53_pos.
      - apply Rlt_le. eapply Rlt_le_trans; [exact Hsub|].
        apply bpow_le. lia. }
    unfold red_fl64.
    rewrite (round_generic radix2 red_fexp64 ZnearestE _ Hflt_s).
    rewrite Rminus_diag, Rabs_R0.
    apply Rmult_le_pos; [apply bpow_ge_0 | apply Rabs_pos].
Qed.

Lemma red_gamma_u_nonneg : forall k : nat, 0 <= red_gamma_u k.
Proof.
  intro k. unfold red_gamma_u, red_u64.
  assert (H1 : 1 <= (1 + bpow radix2 (-53)) ^ k).
  { induction k as [|k' IH]; [simpl; lra|].
    cbn [pow]. pose proof (bpow_ge_0 radix2 (-53)). nra. }
  lra.
Qed.

Lemma red_gamma_u_mono : forall k1 k2 : nat,
  (k1 <= k2)%nat -> red_gamma_u k1 <= red_gamma_u k2.
Proof.
  intros k1 k2 Hle. unfold red_gamma_u, red_u64.
  assert (Hstep : forall k,
    (1 + bpow radix2 (-53)) ^ k <= (1 + bpow radix2 (-53)) ^ S k).
  { intro k. cbn [pow]. pose proof (bpow_ge_0 radix2 (-53)).
    assert (0 <= (1 + bpow radix2 (-53)) ^ k) by (apply pow_le; lra).
    nra. }
  induction Hle; [lra | pose proof (Hstep m); lra].
Qed.

Lemma red_gamma_u_le_higham : forall k : nat,
  INR k * red_u64 < 1 -> red_gamma_u k <= red_higham_gamma k.
Proof.
  intros k Hlt. unfold red_gamma_u, red_higham_gamma.
  assert (Hu : 0 <= red_u64) by apply bpow_ge_0.
  assert (Hpow : forall j : nat,
    INR j * red_u64 < 1 -> (1 + red_u64) ^ j <= / (1 - INR j * red_u64)).
  { induction j as [|j' IH]; intro Hj; cbn [pow].
    - cbn [INR pow]. rewrite Rmult_0_l, Rminus_0_r, Rinv_1. lra.
    - rewrite S_INR in Hj |- *.
      assert (Hj' : INR j' * red_u64 < 1) by nra.
      specialize (IH Hj').
      apply Rle_trans with ((1 + red_u64) * / (1 - INR j' * red_u64)).
      + apply Rmult_le_compat_l; [lra | exact IH].
      + apply Rmult_le_reg_r with (1 - INR j' * red_u64); [lra|].
        apply Rmult_le_reg_r with (1 - (INR j' + 1) * red_u64); [lra|].
        assert (H1 :
          (1 + red_u64) * / (1 - INR j' * red_u64) * (1 - INR j' * red_u64)
          * (1 - (INR j' + 1) * red_u64) =
          (1 + red_u64) * (1 - (INR j' + 1) * red_u64)) by (field; lra).
        assert (H2 :
          / (1 - (INR j' + 1) * red_u64) * (1 - INR j' * red_u64)
          * (1 - (INR j' + 1) * red_u64) =
          1 - INR j' * red_u64) by (field; lra).
        rewrite H1, H2.
        assert (Hsq : 0 <= (INR j' + 1) * (red_u64 * red_u64)).
        { apply Rmult_le_pos; [pose proof (pos_INR j'); lra
                             | apply Rle_0_sqr]. }
        assert (Hexp :
          (1 + red_u64) * (1 - (INR j' + 1) * red_u64) =
          1 - INR j' * red_u64 - (INR j' + 1) * (red_u64 * red_u64)) by ring.
        lra. }
  specialize (Hpow k Hlt).
  apply Rle_trans with (/ (1 - INR k * red_u64) - 1); [lra|].
  assert (Heq :
    / (1 - INR k * red_u64) - 1 = (INR k * red_u64) / (1 - INR k * red_u64))
    by (field; lra).
  lra.
Qed.

Lemma astro_block_sum_abs_nonneg : forall block : list red_binary64,
  0 <= astro_block_sum_abs_R block.
Proof.
  unfold astro_block_sum_abs_R.
  induction block as [|x rest IH]; simpl; [lra|].
  pose proof (Rabs_pos (B2R x)). lra.
Qed.

Lemma astro_block_sum_R_le_abs : forall block : list red_binary64,
  Rabs (astro_block_sum_R block) <= astro_block_sum_abs_R block.
Proof.
  unfold astro_block_sum_R, astro_block_sum_abs_R.
  induction block as [|x rest IH]; simpl.
  - rewrite Rabs_R0. lra.
  - eapply Rle_trans; [apply Rabs_triang | lra].
Qed.

Lemma astro_two_pass_abs_nonneg : forall blocks : list (list red_binary64),
  0 <= astro_two_pass_abs_R blocks.
Proof.
  unfold astro_two_pass_abs_R.
  induction blocks as [|b rest IH]; simpl; [lra|].
  pose proof (astro_block_sum_abs_nonneg b). lra.
Qed.

Lemma astro_seq_sum_lanes_error :
  forall (xs : list red_binary64) (acc : red_binary64)
    (acc_R acc_abs : R) (d_acc : nat),
    astro_seq_sum_all_finite acc xs ->
    0 <= acc_abs ->
    Rabs acc_R <= acc_abs ->
    Rabs (B2R acc - acc_R) <= red_gamma_u d_acc * acc_abs ->
    Rabs (B2R (astro_seq_sum_f64 acc xs) - (acc_R + astro_block_sum_R xs)) <=
      red_gamma_u (d_acc + length xs) * (acc_abs + astro_block_sum_abs_R xs).
Proof.
  unfold astro_block_sum_R, astro_block_sum_abs_R.
  induction xs as [|x rest IH];
    intros acc acc_R acc_abs d_acc Hfin Hnn Habs Hacc; simpl in *.
  - rewrite Rplus_0_r, Rplus_0_r, Nat.add_0_r. exact Hacc.
  - destruct Hfin as [Hacc_fin [Hx_fin Hrest_fin]].
    assert (Hnext_fin : is_finite (red_b64_add acc x) = true).
    { destruct rest; simpl in Hrest_fin; tauto. }
    pose proof (astro_b64_plus_rel_error acc x Hacc_fin Hx_fin Hnext_fin)
      as Hadd.
    pose proof (Rabs_pos (B2R x)) as Hx_nn.
    pose proof (red_gamma_u_nonneg d_acc) as Hgnn.
    assert (Hu : 0 <= red_u64) by apply bpow_ge_0.
    assert (Hstep_lin :
      Rabs (B2R acc + B2R x - (acc_R + B2R x)) <=
        red_gamma_u d_acc * (acc_abs + Rabs (B2R x))).
    { replace (B2R acc + B2R x - (acc_R + B2R x))
        with (B2R acc - acc_R) by ring.
      nra. }
    assert (Habs_sum :
      Rabs (B2R acc + B2R x) <=
        (1 + red_gamma_u d_acc) * (acc_abs + Rabs (B2R x))).
    { replace (B2R acc + B2R x)
        with ((acc_R + B2R x) + (B2R acc - acc_R)) by ring.
      eapply Rle_trans; [apply Rabs_triang|].
      eapply Rle_trans; [apply Rplus_le_compat_r; apply Rabs_triang|].
      nra. }
    assert (Hnext_err :
      Rabs (B2R (red_b64_add acc x) - (acc_R + B2R x)) <=
        red_gamma_u (S d_acc) * (acc_abs + Rabs (B2R x))).
    { replace (B2R (red_b64_add acc x) - (acc_R + B2R x))
        with ((B2R (red_b64_add acc x) - (B2R acc + B2R x))
              + (B2R acc + B2R x - (acc_R + B2R x))) by ring.
      eapply Rle_trans; [apply Rabs_triang|].
      unfold red_gamma_u in *. cbn [pow]. nra. }
    assert (Hih := IH (red_b64_add acc x) (acc_R + B2R x)
                      (acc_abs + Rabs (B2R x)) (S d_acc)
                      Hrest_fin ltac:(lra)
                      ltac:(eapply Rle_trans; [apply Rabs_triang | lra])
                      Hnext_err).
    replace (acc_R + (B2R x + astro_sum_R (map B2R rest)))
      with (acc_R + B2R x + astro_sum_R (map B2R rest)) by ring.
    replace (acc_abs
             + (Rabs (B2R x)
                + astro_sum_R (map (fun x0 => Rabs (B2R x0)) rest)))
      with (acc_abs + Rabs (B2R x)
            + astro_sum_R (map (fun x0 => Rabs (B2R x0)) rest)) by ring.
    replace (d_acc + S (length rest))%nat
      with (S d_acc + length rest)%nat by lia.
    exact Hih.
Qed.

Theorem astro_pass1_f64_error_bound : forall block : list red_binary64,
  astro_seq_sum_all_finite (B754_zero false) block ->
  Rabs (B2R (astro_pass1_f64 block) - astro_block_sum_R block) <=
    red_gamma_u (length block) * astro_block_sum_abs_R block.
Proof.
  intros block Hfin. unfold astro_pass1_f64.
  assert (H0 : Rabs (B2R (B754_zero false : red_binary64) - 0) <=
               red_gamma_u 0%nat * 0).
  { simpl. rewrite Rminus_0_r, Rabs_R0, Rmult_0_r. lra. }
  pose proof (astro_seq_sum_lanes_error block (B754_zero false) 0 0 0%nat
                Hfin ltac:(lra) ltac:(rewrite Rabs_R0; lra) H0) as Hb.
  rewrite Rplus_0_l, Rplus_0_l, Nat.add_0_l in Hb.
  exact Hb.
Qed.

Lemma astro_pass2_seq_error :
  forall (blocks : list (list red_binary64)) (acc : red_binary64)
    (acc_R acc_abs : R) (d_acc max_len : nat),
    Forall (fun b => astro_seq_sum_all_finite (B754_zero false) b) blocks ->
    Forall (fun b => (length b <= max_len)%nat) blocks ->
    astro_seq_sum_all_finite acc (map astro_pass1_f64 blocks) ->
    0 <= acc_abs ->
    Rabs acc_R <= acc_abs ->
    Rabs (B2R acc - acc_R) <= red_gamma_u d_acc * acc_abs ->
    Rabs (B2R (astro_seq_sum_f64 acc (map astro_pass1_f64 blocks))
          - (acc_R + astro_two_pass_exact_R blocks)) <=
      red_gamma_u (Nat.max d_acc max_len + length blocks)
      * (acc_abs + astro_two_pass_abs_R blocks).
Proof.
  unfold astro_two_pass_exact_R, astro_two_pass_abs_R.
  induction blocks as [|b rest IH];
    intros acc acc_R acc_abs d_acc max_len Hfin Hlen Hseq Hnn Habs Hacc;
    simpl in *.
  - rewrite Rplus_0_r, Rplus_0_r, Nat.add_0_r.
    eapply Rle_trans; [exact Hacc|].
    apply Rmult_le_compat_r; [exact Hnn | apply red_gamma_u_mono; lia].
  - inversion Hfin as [|? ? Hbf Hfin_r]; subst.
    inversion Hlen as [|? ? Hbl Hlen_r]; subst.
    destruct Hseq as [Hacc_fin [Hb_fin Hseq_r]].
    assert (Hnext_fin : is_finite (red_b64_add acc (astro_pass1_f64 b)) = true).
    { destruct rest; simpl in Hseq_r; tauto. }
    pose proof (astro_b64_plus_rel_error acc (astro_pass1_f64 b)
                  Hacc_fin Hb_fin Hnext_fin) as Hadd.
    pose proof (astro_pass1_f64_error_bound b Hbf) as Hbe.
    pose proof (astro_block_sum_abs_nonneg b) as Hb_nn.
    pose proof (astro_block_sum_R_le_abs b) as Hb_le.
    set (d0 := Nat.max d_acc max_len).
    assert (Hg_acc : red_gamma_u d_acc <= red_gamma_u d0)
      by (apply red_gamma_u_mono; lia).
    assert (Hg_b : red_gamma_u (length b) <= red_gamma_u d0)
      by (apply red_gamma_u_mono; lia).
    assert (Hg0_nn : 0 <= red_gamma_u d0) by apply red_gamma_u_nonneg.
    assert (Hu : 0 <= red_u64) by apply bpow_ge_0.
    assert (Hstep_lin :
      Rabs (B2R acc + B2R (astro_pass1_f64 b) - (acc_R + astro_block_sum_R b))
        <= red_gamma_u d0 * (acc_abs + astro_block_sum_abs_R b)).
    { replace (B2R acc + B2R (astro_pass1_f64 b)
               - (acc_R + astro_block_sum_R b))
        with ((B2R acc - acc_R)
              + (B2R (astro_pass1_f64 b) - astro_block_sum_R b)) by ring.
      eapply Rle_trans; [apply Rabs_triang | nra]. }
    assert (Habs_sum :
      Rabs (B2R acc + B2R (astro_pass1_f64 b)) <=
        (1 + red_gamma_u d0) * (acc_abs + astro_block_sum_abs_R b)).
    { replace (B2R acc + B2R (astro_pass1_f64 b))
        with ((acc_R + astro_block_sum_R b)
              + (B2R acc + B2R (astro_pass1_f64 b)
                 - (acc_R + astro_block_sum_R b))) by ring.
      eapply Rle_trans; [apply Rabs_triang|].
      eapply Rle_trans;
        [apply Rplus_le_compat_r; apply Rabs_triang | lra]. }
    assert (Hnext_err :
      Rabs (B2R (red_b64_add acc (astro_pass1_f64 b))
            - (acc_R + astro_block_sum_R b)) <=
        red_gamma_u (S d0) * (acc_abs + astro_block_sum_abs_R b)).
    { replace (B2R (red_b64_add acc (astro_pass1_f64 b))
               - (acc_R + astro_block_sum_R b))
        with ((B2R (red_b64_add acc (astro_pass1_f64 b))
               - (B2R acc + B2R (astro_pass1_f64 b)))
              + (B2R acc + B2R (astro_pass1_f64 b)
                 - (acc_R + astro_block_sum_R b))) by ring.
      eapply Rle_trans; [apply Rabs_triang|].
      unfold red_gamma_u in *. cbn [pow]. nra. }
    assert (Hih := IH (red_b64_add acc (astro_pass1_f64 b))
                      (acc_R + astro_block_sum_R b)
                      (acc_abs + astro_block_sum_abs_R b)
                      (S d0) max_len Hfin_r Hlen_r Hseq_r
                      ltac:(lra)
                      ltac:(eapply Rle_trans; [apply Rabs_triang | lra])
                      Hnext_err).
    replace (acc_R + (astro_block_sum_R b
                      + astro_sum_R (map astro_block_sum_R rest)))
      with (acc_R + astro_block_sum_R b
            + astro_sum_R (map astro_block_sum_R rest)) by ring.
    replace (acc_abs + (astro_block_sum_abs_R b
                        + astro_sum_R (map astro_block_sum_abs_R rest)))
      with (acc_abs + astro_block_sum_abs_R b
            + astro_sum_R (map astro_block_sum_abs_R rest)) by ring.
    eapply Rle_trans; [exact Hih|].
    apply Rmult_le_compat_r.
    + pose proof (astro_two_pass_abs_nonneg rest).
      unfold astro_two_pass_abs_R in *. lra.
    + apply red_gamma_u_mono. unfold d0. lia.
Qed.

Theorem astro_two_pass_f64_error_bound :
  forall (blocks : list (list red_binary64)) (max_block_len : nat),
    Forall (fun b => astro_seq_sum_all_finite (B754_zero false) b) blocks ->
    Forall (fun b => (length b <= max_block_len)%nat) blocks ->
    astro_seq_sum_all_finite (B754_zero false) (map astro_pass1_f64 blocks) ->
    INR (max_block_len + length blocks) * red_u64 < 1 ->
    Rabs (B2R (astro_two_pass_f64 blocks) - astro_two_pass_exact_R blocks) <=
      red_gamma_u (max_block_len + length blocks)
      * astro_two_pass_abs_R blocks /\
    Rabs (B2R (astro_two_pass_f64 blocks) - astro_two_pass_exact_R blocks) <=
      red_higham_gamma (max_block_len + length blocks)
      * astro_two_pass_abs_R blocks.
Proof.
  intros blocks max_block_len Hfin Hlen Hseq Hsmall.
  unfold astro_two_pass_f64.
  assert (H0 : Rabs (B2R (B754_zero false : red_binary64) - 0) <=
               red_gamma_u 0%nat * 0).
  { simpl. rewrite Rminus_0_r, Rabs_R0, Rmult_0_r. lra. }
  pose proof (astro_pass2_seq_error blocks (B754_zero false) 0 0 0%nat
                max_block_len Hfin Hlen Hseq ltac:(lra)
                ltac:(rewrite Rabs_R0; lra) H0) as Hbase.
  rewrite Rplus_0_l, Rplus_0_l, Nat.max_0_l in Hbase.
  pose proof (astro_two_pass_abs_nonneg blocks) as Hnn.
  assert (Hhg : red_gamma_u (max_block_len + length blocks) <=
                red_higham_gamma (max_block_len + length blocks)).
  { apply red_gamma_u_le_higham. exact Hsmall. }
  split; [exact Hbase | nra].
Qed.

Lemma astro_scatter_write_present :
  forall (perm : list nat) (slot buf : nat -> red_binary64) (bid : nat),
    In bid perm ->
    astro_scatter_blocks perm slot buf bid = slot bid.
Proof.
  induction perm as [|h rest IH]; intros slot buf bid Hin;
    [contradiction|].
  simpl in Hin |- *.
  destruct Hin as [-> | Hin_rest].
  - assert (Hstay : forall l b,
      astro_scatter_blocks l slot b bid = b bid \/
      astro_scatter_blocks l slot b bid = slot bid).
    { clear. induction l as [|x xs IHx]; intro b; [left; reflexivity|].
      simpl.
      destruct (IHx (fun j => if Nat.eqb j x then slot x else b j))
        as [H|H]; [|right; exact H].
      rewrite H. destruct (Nat.eqb bid x) eqn:Heq.
      - apply Nat.eqb_eq in Heq; subst x. right; reflexivity.
      - left; reflexivity. }
    destruct (Hstay rest
                (fun j => if Nat.eqb j bid then slot bid else buf j))
      as [H|H]; [rewrite H, Nat.eqb_refl; reflexivity | exact H].
  - exact (IH slot (fun j => if Nat.eqb j h then slot h else buf j)
              bid Hin_rest).
Qed.

Lemma astro_scatter_perm_exact :
  forall (n_blocks : nat) (perm : list nat)
    (slot init_buf : nat -> red_binary64) (bid : nat),
    Permutation perm (seq 0 n_blocks) ->
    (bid < n_blocks)%nat ->
    astro_scatter_blocks perm slot init_buf bid = slot bid.
Proof.
  intros n_blocks perm slot init_buf bid Hperm Hlt.
  apply astro_scatter_write_present.
  eapply Permutation_in; [apply Permutation_sym; exact Hperm|].
  apply in_seq. lia.
Qed.

Theorem astro_two_pass_f64_cta_perm_independent :
  forall (n_blocks : nat) (perm1 perm2 : list nat)
    (block_lanes : nat -> list red_binary64)
    (init1 init2 : nat -> red_binary64),
    Permutation perm1 (seq 0 n_blocks) ->
    Permutation perm2 (seq 0 n_blocks) ->
    astro_two_pass_scatter_f64 n_blocks perm1 block_lanes init1 =
    astro_two_pass_scatter_f64 n_blocks perm2 block_lanes init2.
Proof.
  intros n_blocks perm1 perm2 block_lanes init1 init2 Hp1 Hp2.
  unfold astro_two_pass_scatter_f64.
  f_equal.
  apply map_ext_in. intros bid Hin.
  apply in_seq in Hin.
  rewrite (astro_scatter_perm_exact n_blocks perm1 _ init1 bid Hp1 ltac:(lia)).
  rewrite (astro_scatter_perm_exact n_blocks perm2 _ init2 bid Hp2 ltac:(lia)).
  reflexivity.
Qed.

(* - binary64 witnesses section                                             - *)

Definition ab64_1 : red_binary64 :=
  @B754_finite 53 1024 false 4503599627370496 (-52) eq_refl.
Definition ab64_2 : red_binary64 :=
  @B754_finite 53 1024 false 4503599627370496 (-51) eq_refl.
Definition ab64_3 : red_binary64 :=
  @B754_finite 53 1024 false 6755399441055744 (-51) eq_refl.
Definition ab64_4 : red_binary64 :=
  @B754_finite 53 1024 false 4503599627370496 (-50) eq_refl.
Definition ab64_5 : red_binary64 :=
  @B754_finite 53 1024 false 5629499534213120 (-50) eq_refl.
Definition ab64_15 : red_binary64 :=
  @B754_finite 53 1024 false 8444249301319680 (-49) eq_refl.

Definition astro_witness_f64_blocks : list (list red_binary64) :=
  [[ab64_1; ab64_2]; [ab64_3; ab64_4]; [ab64_5]].

Example witness_astro_two_pass_f64_value :
  B2SF (astro_two_pass_f64 astro_witness_f64_blocks) = B2SF ab64_15.
Proof.
  reflexivity.
Qed.

Example witness_astro_two_pass_error_bound_nonvac :
  Rabs (B2R (astro_two_pass_f64 astro_witness_f64_blocks)
        - astro_two_pass_exact_R astro_witness_f64_blocks) <=
    red_higham_gamma (2 + length astro_witness_f64_blocks)
    * astro_two_pass_abs_R astro_witness_f64_blocks.
Proof.
  refine (proj2 (astro_two_pass_f64_error_bound astro_witness_f64_blocks 2%nat
                   _ _ _ _)).
  - unfold astro_witness_f64_blocks.
    repeat constructor; repeat split; try exact I; reflexivity.
  - unfold astro_witness_f64_blocks.
    repeat constructor; simpl; lia.
  - unfold astro_witness_f64_blocks.
    repeat split; try exact I; reflexivity.
  - unfold astro_witness_f64_blocks. simpl.
    assert (Hu : red_u64 <= / 16).
    { unfold red_u64.
      eapply Rle_trans; [apply bpow_le with (e2 := (-4)%Z); lia|].
      change (bpow radix2 (-4)) with (/ 16).
      lra. }
    pose proof (bpow_ge_0 radix2 (-53)) as Hu0.
    fold red_u64 in Hu0.
    lra.
Qed.
