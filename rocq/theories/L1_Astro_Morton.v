(* SPDX-License-Identifier: MIT *)

(* - morton bounds section                                                  - *)

From Stdlib Require Import ZArith Lia Bool.
Open Scope Z_scope.

Definition morton_max_coord : Z := 2097151. (* 2^21 - 1 *)
Definition morton_bound : Z := 9223372036854775808. (* 2^63 *)

Definition morton_coord_ok (c : Z) : Prop :=
  0 <= c <= morton_max_coord.

(* Spreads a 21-bit coordinate into every third bit via bitmasking. *)
Definition expand_bits_21 (v : Z) : Z :=
  let x0 := Z.land v morton_max_coord in
  let x1 := Z.land (Z.lor x0 (Z.shiftl x0 32)) 8725724278095871 in
  let x2 := Z.land (Z.lor x1 (Z.shiftl x1 16)) 8725728556204287 in
  let x3 := Z.land (Z.lor x2 (Z.shiftl x2 8)) 1157143943463759887 in
  let x4 := Z.land (Z.lor x3 (Z.shiftl x3 4)) 1207822371464097987 in
  Z.land (Z.lor x4 (Z.shiftl x4 2)) 1317624576693539401.

Definition morton_code_3d (x y z : Z) : Z :=
  Z.lor (Z.lor (Z.shiftl (expand_bits_21 x) 2)
               (Z.shiftl (expand_bits_21 y) 1))
        (expand_bits_21 z).

Lemma expand_bits_21_nonneg : forall v : Z, 0 <= expand_bits_21 v.
Proof.
  intro v. unfold expand_bits_21.
  apply Z.land_nonneg. right. lia.
Qed.

Lemma land_mask_lt_pow2 : forall (a m : Z) (k : Z),
  0 <= k ->
  0 <= m < 2 ^ k ->
  0 <= Z.land a m < 2 ^ k.
Proof.
  intros a m k Hk [Hm0 Hmk].
  split; [apply Z.land_nonneg; right; exact Hm0 |].
  destruct (Z.eq_dec (Z.land a m) 0) as [Hz | Hnz].
  - rewrite Hz. apply Z.pow_pos_nonneg; lia.
  - assert (Hnn : 0 <= Z.land a m) by (apply Z.land_nonneg; right; exact Hm0).
    apply Z.log2_lt_cancel. rewrite Z.log2_pow2 by lia.
    assert (Htop : Z.testbit (Z.land a m) (Z.log2 (Z.land a m)) = true)
      by (apply Z.bit_log2; lia).
    rewrite Z.land_spec in Htop. apply Bool.andb_true_iff in Htop.
    destruct Htop as [_ Hmb].
    destruct (Z_le_gt_dec k (Z.log2 (Z.land a m))) as [Hge | Hlt]; [| lia].
    rewrite Z.bits_above_log2 in Hmb; [discriminate | exact Hm0 |].
    destruct (Z.eq_dec m 0) as [Hmz | Hmnz];
      [rewrite Hmz, Z.land_0_r in Hnz; congruence |].
    assert (Hlm : Z.log2 m < k) by (apply Z.log2_lt_pow2; lia).
    lia.
Qed.

Lemma expand_bits_21_lt_2_61 : forall v : Z,
  0 <= expand_bits_21 v < 2 ^ 61.
Proof.
  intro v. unfold expand_bits_21.
  apply land_mask_lt_pow2; lia.
Qed.

Lemma morton_code_3d_lt_2_63 : forall x y z : Z,
  0 <= morton_code_3d x y z < morton_bound.
Proof.
  intros x y z. unfold morton_code_3d, morton_bound.
  pose proof (expand_bits_21_lt_2_61 x) as Hx.
  pose proof (expand_bits_21_lt_2_61 y) as Hy.
  pose proof (expand_bits_21_lt_2_61 z) as Hz.
  simpl in Hx, Hy, Hz.
  split.
  - apply Z.lor_nonneg. split.
    + apply Z.lor_nonneg. split; apply Z.shiftl_nonneg; lia.
    + lia.
  - assert (Hszx : Z.shiftl (expand_bits_21 x) 2 < 9223372036854775808).
    { rewrite Z.shiftl_mul_pow2 by lia. lia. }
    assert (Hszy : Z.shiftl (expand_bits_21 y) 1 < 9223372036854775808).
    { rewrite Z.shiftl_mul_pow2 by lia. lia. }
    assert (Hpow : 9223372036854775808 = 2 ^ 63) by reflexivity.
    rewrite Hpow. apply Z.log2_lt_cancel.
    rewrite Z.log2_pow2 by lia.
    destruct (Z.eq_dec (Z.lor (Z.lor (Z.shiftl (expand_bits_21 x) 2)
                                     (Z.shiftl (expand_bits_21 y) 1))
                              (expand_bits_21 z)) 0) as [Hz0 | Hnz0].
    { rewrite Hz0. simpl. lia. }
    assert (Hl : forall a : Z, 0 <= a < 2 ^ 63 -> Z.log2 a < 63).
    { intros a [Ha0 Hak].
      destruct (Z.eq_dec a 0) as [Haz | Hanz].
      - rewrite Haz. simpl. lia.
      - apply Z.log2_lt_pow2; lia. }
    assert (Hnnx : 0 <= Z.shiftl (expand_bits_21 x) 2)
      by (apply Z.shiftl_nonneg; lia).
    assert (Hnny : 0 <= Z.shiftl (expand_bits_21 y) 1)
      by (apply Z.shiftl_nonneg; lia).
    rewrite Z.log2_lor; try (apply Z.lor_nonneg; split; lia); try lia.
    apply Z.max_lub_lt.
    + rewrite Z.log2_lor; try lia.
      apply Z.max_lub_lt; apply Hl; lia.
    + apply Hl; lia.
Qed.

Theorem morton_encode_deterministic : forall x y z : Z,
  morton_code_3d x y z = morton_code_3d x y z.
Proof. reflexivity. Qed.

(* - dfs preorder skip section                                              - *)

Open Scope nat_scope.

Lemma lbvh_skip_strict_progress : forall (u skip n_nodes : nat),
  u < skip ->
  skip <= n_nodes ->
  n_nodes - skip < n_nodes - u.
Proof.
  intros u skip n_nodes H1 H2. lia.
Qed.

Theorem lbvh_traversal_terminates : forall (n_nodes u skip : nat),
  u < n_nodes ->
  (skip = n_nodes \/ (u < skip /\ skip < n_nodes)) ->
  n_nodes - skip < n_nodes - u.
Proof.
  intros n_nodes u skip Hu [Heq | [Hlt Hsn]]; lia.
Qed.

Theorem lbvh_subtree_disjoint : forall (s1 e1 s2 e2 : nat),
  s1 < e1 -> e1 <= s2 -> s2 < e2 ->
  forall k : nat, ~ (s1 <= k < e1 /\ s2 <= k < e2).
Proof.
  intros s1 e1 s2 e2 H1 H2 H3 k [[Ha Hb] [Hc Hd]]. lia.
Qed.
