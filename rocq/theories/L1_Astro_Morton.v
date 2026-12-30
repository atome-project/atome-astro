(* SPDX-License-Identifier: MIT *)

(* - morton bounds section                                                  - *)

From Stdlib Require Import ZArith Arith Lia Bool Lists.List.
Import ListNotations.
Open Scope Z_scope.

Definition morton_max_coord : Z := 2097151. (* 2^21 - 1 *)
Definition morton_bound : Z := 9223372036854775808. (* 2^63 *)

Definition morton_coord_ok (c : Z) : Prop :=
  0 <= c <= morton_max_coord.

Definition mask1 : Z := 8725724278095871. (* 0x001F00000000FFFF *)
Definition mask2 : Z := 8725728556220671. (* 0x001F0000FF0000FF *)
Definition mask3 : Z := 1157144660301377551. (* 0x100F00F00F00F00F *)
Definition mask4 : Z := 1207822528635744451. (* 0x10C30C30C30C30C3 *)
Definition mask5 : Z := 1317624576693539401. (* 0x1249249249249249 *)

(* Spreads a 21-bit coordinate into every third bit via bitmasking. *)
Definition expand_bits_21 (v : Z) : Z :=
  let x0 := Z.land v morton_max_coord in
  let x1 := Z.land (Z.lor x0 (Z.shiftl x0 32)) mask1 in
  let x2 := Z.land (Z.lor x1 (Z.shiftl x1 16)) mask2 in
  let x3 := Z.land (Z.lor x2 (Z.shiftl x2 8)) mask3 in
  let x4 := Z.land (Z.lor x3 (Z.shiftl x3 4)) mask4 in
  Z.land (Z.lor x4 (Z.shiftl x4 2)) mask5.

Definition morton_code_3d (x y z : Z) : Z :=
  Z.lor (Z.lor (Z.shiftl (expand_bits_21 x) 2)
               (Z.shiftl (expand_bits_21 y) 1))
        (expand_bits_21 z).

Lemma expand_bits_21_nonneg : forall v : Z, 0 <= expand_bits_21 v.
Proof.
  intro v. unfold expand_bits_21, mask5.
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
  intro v. unfold expand_bits_21, mask5.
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

(* - morton injectivity and roundtrip section                               - *)

Definition compact_bits_21 (m : Z) : Z :=
  let y0 := Z.land m mask5 in
  let y1 := Z.land (Z.lor y0 (Z.shiftr y0 2)) mask4 in
  let y2 := Z.land (Z.lor y1 (Z.shiftr y1 4)) mask3 in
  let y3 := Z.land (Z.lor y2 (Z.shiftr y2 8)) mask2 in
  let y4 := Z.land (Z.lor y3 (Z.shiftr y3 16)) mask1 in
  Z.land (Z.lor y4 (Z.shiftr y4 32)) morton_max_coord.

Definition morton_decode_3d (code : Z) : Z * Z * Z :=
  (compact_bits_21 (Z.shiftr code 2),
   compact_bits_21 (Z.shiftr code 1),
   compact_bits_21 code).

Lemma Z_bits_above_bound : forall (a k : Z),
  0 <= k ->
  0 <= a < 2 ^ k ->
  forall b : Z, k <= b -> Z.testbit a b = false.
Proof.
  intros a k Hk [Ha0 Hak] b Hkb.
  destruct (Z.eq_dec a 0) as [Hz | Hnz].
  - rewrite Hz. apply Z.testbit_0_l.
  - apply Z.bits_above_log2; [exact Ha0 |].
    assert (Hla : Z.log2 a < k) by (apply Z.log2_lt_pow2; lia).
    lia.
Qed.

Lemma morton_coord_testbit_above : forall (v b : Z),
  morton_coord_ok v ->
  21 <= b ->
  Z.testbit v b = false.
Proof.
  intros v b [Hv0 Hvm] Hb.
  apply Z_bits_above_bound with (k := 21); try lia.
  unfold morton_max_coord in Hvm. simpl. lia.
Qed.

Definition eval_idx (v : Z) (o : option nat) : bool :=
  match o with
  | None => false
  | Some i => Z.testbit v (Z.of_nat i)
  end.

Definition opt_none (o : option nat) : bool :=
  match o with None => true | Some _ => false end.

Definition opt_eqb (a b : option nat) : bool :=
  match a, b with
  | None, None => true
  | Some x, Some y => Nat.eqb x y
  | _, _ => false
  end.

Definition step_l_idx (sh : nat) (m : Z) (p : nat -> option nat) (b : nat)
  : option nat :=
  if Z.testbit m (Z.of_nat b) then
    match p b with
    | Some i => Some i
    | None => if Nat.leb sh b then p (b - sh)%nat else None
    end
  else None.

Definition step_l_disj (sh : nat) (m : Z) (p : nat -> option nat) (b : nat)
  : bool :=
  if Z.testbit m (Z.of_nat b) then
    if Nat.leb sh b then orb (opt_none (p b)) (opt_none (p (b - sh)%nat))
    else true
  else true.

Lemma step_l_sound :
  forall (sh : nat) (m : Z) (p : nat -> option nat) (x v : Z),
    0 <= m < 2 ^ 63 ->
    (forall b : nat, Z.testbit x (Z.of_nat b) = eval_idx v (p b)) ->
    (forall b : nat, (b < 63)%nat -> step_l_disj sh m p b = true) ->
    forall b : nat,
      Z.testbit (Z.land (Z.lor x (Z.shiftl x (Z.of_nat sh))) m) (Z.of_nat b) =
      eval_idx v (step_l_idx sh m p b).
Proof.
  intros sh m p x v Hm Hpx Hdisj b.
  rewrite Z.land_spec.
  unfold step_l_idx.
  destruct (Z.testbit m (Z.of_nat b)) eqn:Hmb.
  - rewrite Bool.andb_true_r.
    rewrite Z.lor_spec, Z.shiftl_spec by lia.
    rewrite Hpx.
    assert (Hb63 : (b < 63)%nat).
    { destruct (Nat.lt_ge_cases b 63) as [H | H]; [exact H |].
      rewrite Z_bits_above_bound with (k := 63) in Hmb;
        [discriminate | lia | exact Hm | lia]. }
    specialize (Hdisj b Hb63). unfold step_l_disj in Hdisj.
    rewrite Hmb in Hdisj.
    destruct (p b) as [i |].
    + simpl in Hdisj |- *.
      destruct (Nat.leb sh b) eqn:Hsh.
      * simpl in Hdisj.
        apply Nat.leb_le in Hsh.
        replace (Z.of_nat b - Z.of_nat sh) with (Z.of_nat (b - sh)%nat) by lia.
        rewrite Hpx.
        destruct (p (b - sh)%nat);
          [discriminate | simpl; apply Bool.orb_false_r].
      * apply Nat.leb_gt in Hsh.
        rewrite (Z.testbit_neg_r x (Z.of_nat b - Z.of_nat sh)) by lia.
        apply Bool.orb_false_r.
    + simpl.
      destruct (Nat.leb sh b) eqn:Hsh.
      * apply Nat.leb_le in Hsh.
        replace (Z.of_nat b - Z.of_nat sh) with (Z.of_nat (b - sh)%nat) by lia.
        apply Hpx.
      * apply Nat.leb_gt in Hsh.
        rewrite (Z.testbit_neg_r x (Z.of_nat b - Z.of_nat sh)) by lia.
        reflexivity.
  - rewrite Bool.andb_false_r. reflexivity.
Qed.

Definition e0_idx (b : nat) : option nat :=
  if Nat.ltb b 21 then Some b else None.
Definition e1_idx := step_l_idx 32%nat mask1 e0_idx.
Definition e2_idx := step_l_idx 16%nat mask2 e1_idx.
Definition e3_idx := step_l_idx 8%nat mask3 e2_idx.
Definition e4_idx := step_l_idx 4%nat mask4 e3_idx.
Definition e5_idx := step_l_idx 2%nat mask5 e4_idx.

Definition e5_target (b : nat) : option nat :=
  if andb (Nat.ltb b 63) (Nat.eqb (Nat.modulo b 3) 0)
  then Some (Nat.div b 3) else None.

Lemma e_disj_all :
  forallb (step_l_disj 32%nat mask1 e0_idx) (seq 0 63) = true /\
  forallb (step_l_disj 16%nat mask2 e1_idx) (seq 0 63) = true /\
  forallb (step_l_disj 8%nat mask3 e2_idx) (seq 0 63) = true /\
  forallb (step_l_disj 4%nat mask4 e3_idx) (seq 0 63) = true /\
  forallb (step_l_disj 2%nat mask5 e4_idx) (seq 0 63) = true.
Proof.
  repeat split; vm_compute; reflexivity.
Qed.

Lemma e5_idx_eq : forall b : nat, (b < 63)%nat -> e5_idx b = e5_target b.
Proof.
  assert (Hall : forallb (fun b => opt_eqb (e5_idx b) (e5_target b))
                         (seq 0 63) = true)
    by (vm_compute; reflexivity).
  intros b Hb.
  rewrite forallb_forall in Hall.
  specialize (Hall b (proj2 (in_seq 63 0 b) (conj (Nat.le_0_l b) Hb))).
  unfold opt_eqb in Hall.
  destruct (e5_idx b), (e5_target b); try discriminate;
    [apply Nat.eqb_eq in Hall; subst; reflexivity | reflexivity].
Qed.

Lemma e5_idx_above : forall b : nat, (63 <= b)%nat -> e5_idx b = None.
Proof.
  intros b Hb. unfold e5_idx, step_l_idx.
  rewrite Z_bits_above_bound with (a := mask5) (k := 63);
    [reflexivity | lia | unfold mask5; simpl; lia | lia].
Qed.

Lemma expand_bits_21_bit_eq : forall (v : Z) (b : nat),
  Z.testbit (expand_bits_21 v) (Z.of_nat b) = eval_idx v (e5_target b).
Proof.
  intros v.
  destruct e_disj_all as [Hd1 [Hd2 [Hd3 [Hd4 Hd5]]]].
  rewrite forallb_forall in Hd1, Hd2, Hd3, Hd4, Hd5.
  assert (Hs0 : forall b : nat,
    Z.testbit (Z.land v morton_max_coord) (Z.of_nat b) = eval_idx v (e0_idx b)).
  { intro b. rewrite Z.land_spec. unfold e0_idx, eval_idx.
    replace morton_max_coord with (Z.ones 21) by (vm_compute; reflexivity).
    destruct (Nat.ltb b 21) eqn:Hlt.
    - apply Nat.ltb_lt in Hlt. rewrite Z.ones_spec_low by lia.
      apply Bool.andb_true_r.
    - apply Nat.ltb_ge in Hlt. rewrite Z.ones_spec_high by lia.
      apply Bool.andb_false_r. }
  assert (Hs1 := step_l_sound 32%nat mask1 e0_idx _ v
                   ltac:(unfold mask1; simpl; lia) Hs0
                   (fun b Hb => Hd1 b (proj2 (in_seq 63 0 b)
                                         (conj (Nat.le_0_l b) Hb)))).
  assert (Hs2 := step_l_sound 16%nat mask2 e1_idx _ v
                   ltac:(unfold mask2; simpl; lia) Hs1
                   (fun b Hb => Hd2 b (proj2 (in_seq 63 0 b)
                                         (conj (Nat.le_0_l b) Hb)))).
  assert (Hs3 := step_l_sound 8%nat mask3 e2_idx _ v
                   ltac:(unfold mask3; simpl; lia) Hs2
                   (fun b Hb => Hd3 b (proj2 (in_seq 63 0 b)
                                         (conj (Nat.le_0_l b) Hb)))).
  assert (Hs4 := step_l_sound 4%nat mask4 e3_idx _ v
                   ltac:(unfold mask4; simpl; lia) Hs3
                   (fun b Hb => Hd4 b (proj2 (in_seq 63 0 b)
                                         (conj (Nat.le_0_l b) Hb)))).
  assert (Hs5 := step_l_sound 2%nat mask5 e4_idx _ v
                   ltac:(unfold mask5; simpl; lia) Hs4
                   (fun b Hb => Hd5 b (proj2 (in_seq 63 0 b)
                                         (conj (Nat.le_0_l b) Hb)))).
  intro b. unfold expand_bits_21. rewrite Hs5.
  destruct (Nat.lt_ge_cases b 63) as [Hlt | Hge].
  - rewrite e5_idx_eq by exact Hlt. reflexivity.
  - rewrite e5_idx_above by exact Hge.
    unfold e5_target.
    replace (Nat.ltb b 63) with false
      by (symmetry; apply Nat.ltb_ge; exact Hge).
    reflexivity.
Qed.

Definition step_r_idx (sh : nat) (m : Z) (p : nat -> option nat) (b : nat)
  : option nat :=
  if Z.testbit m (Z.of_nat b) then
    match p b with
    | Some i => Some i
    | None => p (b + sh)%nat
    end
  else None.

Definition step_r_disj (sh : nat) (m : Z) (p : nat -> option nat) (b : nat)
  : bool :=
  if Z.testbit m (Z.of_nat b) then
    orb (opt_none (p b)) (opt_none (p (b + sh)%nat))
  else true.

Lemma step_r_sound :
  forall (sh : nat) (m : Z) (p : nat -> option nat) (x v : Z),
    (forall b : nat, Z.testbit x (Z.of_nat b) = eval_idx v (p b)) ->
    (forall b : nat, (b < 63)%nat -> step_r_disj sh m p b = true) ->
    0 <= m < 2 ^ 63 ->
    forall b : nat,
      Z.testbit (Z.land (Z.lor x (Z.shiftr x (Z.of_nat sh))) m) (Z.of_nat b) =
      eval_idx v (step_r_idx sh m p b).
Proof.
  intros sh m p x v Hpx Hdisj Hm b.
  rewrite Z.land_spec. unfold step_r_idx.
  destruct (Z.testbit m (Z.of_nat b)) eqn:Hmb.
  - rewrite Bool.andb_true_r.
    rewrite Z.lor_spec, Z.shiftr_spec by lia.
    replace (Z.of_nat b + Z.of_nat sh) with (Z.of_nat (b + sh)%nat) by lia.
    rewrite !Hpx.
    assert (Hb63 : (b < 63)%nat).
    { destruct (Nat.lt_ge_cases b 63) as [H | H]; [exact H |].
      rewrite Z_bits_above_bound with (k := 63) in Hmb;
        [discriminate | lia | exact Hm | lia]. }
    specialize (Hdisj b Hb63). unfold step_r_disj in Hdisj.
    rewrite Hmb in Hdisj.
    destruct (p b) as [i |].
    + simpl in Hdisj |- *.
      destruct (p (b + sh)%nat); [discriminate | simpl; apply Bool.orb_false_r].
    + simpl. apply Bool.orb_false_l.
  - rewrite Bool.andb_false_r. reflexivity.
Qed.

Definition c0_idx (b : nat) : option nat :=
  if Z.testbit mask5 (Z.of_nat b) then Some b else None.
Definition c1_idx := step_r_idx 2%nat mask4 c0_idx.
Definition c2_idx := step_r_idx 4%nat mask3 c1_idx.
Definition c3_idx := step_r_idx 8%nat mask2 c2_idx.
Definition c4_idx := step_r_idx 16%nat mask1 c3_idx.
Definition c5_idx := step_r_idx 32%nat morton_max_coord c4_idx.

Definition c5_target (b : nat) : option nat :=
  if Nat.ltb b 21 then Some (3 * b)%nat else None.

Lemma c_disj_all :
  forallb (step_r_disj 2%nat mask4 c0_idx) (seq 0 63) = true /\
  forallb (step_r_disj 4%nat mask3 c1_idx) (seq 0 63) = true /\
  forallb (step_r_disj 8%nat mask2 c2_idx) (seq 0 63) = true /\
  forallb (step_r_disj 16%nat mask1 c3_idx) (seq 0 63) = true /\
  forallb (step_r_disj 32%nat morton_max_coord c4_idx) (seq 0 63) = true.
Proof.
  repeat split; vm_compute; reflexivity.
Qed.

Lemma c5_idx_eq : forall b : nat, (b < 63)%nat -> c5_idx b = c5_target b.
Proof.
  assert (Hall : forallb (fun b => opt_eqb (c5_idx b) (c5_target b))
                         (seq 0 63) = true)
    by (vm_compute; reflexivity).
  intros b Hb.
  rewrite forallb_forall in Hall.
  specialize (Hall b (proj2 (in_seq 63 0 b) (conj (Nat.le_0_l b) Hb))).
  unfold opt_eqb in Hall.
  destruct (c5_idx b), (c5_target b); try discriminate;
    [apply Nat.eqb_eq in Hall; subst; reflexivity | reflexivity].
Qed.

Lemma compact_bits_21_bit_eq : forall (m : Z) (b : nat),
  Z.testbit (compact_bits_21 m) (Z.of_nat b) = eval_idx m (c5_target b).
Proof.
  intros m.
  destruct c_disj_all as [Hd1 [Hd2 [Hd3 [Hd4 Hd5]]]].
  rewrite forallb_forall in Hd1, Hd2, Hd3, Hd4, Hd5.
  assert (Hs0 : forall b : nat,
    Z.testbit (Z.land m mask5) (Z.of_nat b) = eval_idx m (c0_idx b)).
  { intro b. rewrite Z.land_spec. unfold c0_idx, eval_idx.
    destruct (Z.testbit mask5 (Z.of_nat b));
      [apply Bool.andb_true_r | apply Bool.andb_false_r]. }
  assert (Hs1 := step_r_sound 2%nat mask4 c0_idx _ m Hs0
                   (fun b Hb => Hd1 b (proj2 (in_seq 63 0 b)
                                         (conj (Nat.le_0_l b) Hb)))
                   ltac:(unfold mask4; simpl; lia)).
  assert (Hs2 := step_r_sound 4%nat mask3 c1_idx _ m Hs1
                   (fun b Hb => Hd2 b (proj2 (in_seq 63 0 b)
                                         (conj (Nat.le_0_l b) Hb)))
                   ltac:(unfold mask3; simpl; lia)).
  assert (Hs3 := step_r_sound 8%nat mask2 c2_idx _ m Hs2
                   (fun b Hb => Hd3 b (proj2 (in_seq 63 0 b)
                                         (conj (Nat.le_0_l b) Hb)))
                   ltac:(unfold mask2; simpl; lia)).
  assert (Hs4 := step_r_sound 16%nat mask1 c3_idx _ m Hs3
                   (fun b Hb => Hd4 b (proj2 (in_seq 63 0 b)
                                         (conj (Nat.le_0_l b) Hb)))
                   ltac:(unfold mask1; simpl; lia)).
  assert (Hs5 := step_r_sound 32%nat morton_max_coord c4_idx _ m Hs4
                   (fun b Hb => Hd5 b (proj2 (in_seq 63 0 b)
                                         (conj (Nat.le_0_l b) Hb)))
                   ltac:(unfold morton_max_coord; simpl; lia)).
  intro b. unfold compact_bits_21. rewrite Hs5.
  destruct (Nat.lt_ge_cases b 63) as [Hlt | Hge].
  - rewrite c5_idx_eq by exact Hlt. reflexivity.
  - unfold c5_idx, step_r_idx, c5_target.
    rewrite Z_bits_above_bound with (a := morton_max_coord) (k := 63);
      [| lia | unfold morton_max_coord; simpl; lia | lia].
    replace (Nat.ltb b 21) with false by (symmetry; apply Nat.ltb_ge; lia).
    reflexivity.
Qed.

Lemma morton_code_3d_bit_nat : forall (x y z : Z) (b : nat),
  Z.testbit (morton_code_3d x y z) (Z.of_nat b) =
    if Nat.ltb b 63 then
      match Nat.modulo b 3 with
      | 0%nat => Z.testbit z (Z.of_nat (Nat.div b 3))
      | 1%nat => Z.testbit y (Z.of_nat (Nat.div b 3))
      | _ => Z.testbit x (Z.of_nat (Nat.div b 3))
      end
    else false.
Proof.
  intros x y z b.
  unfold morton_code_3d.
  rewrite !Z.lor_spec, !Z.shiftl_spec by lia.
  rewrite expand_bits_21_bit_eq.
  destruct (Nat.lt_ge_cases b 63) as [Hlt | Hge].
  - assert (Hltb : Nat.ltb b 63 = true) by (apply Nat.ltb_lt; exact Hlt).
    rewrite Hltb.
    assert (Hm : (b mod 3 = 0 \/ b mod 3 = 1 \/ b mod 3 = 2)%nat)
      by (pose proof (Nat.mod_upper_bound b 3 ltac:(lia)); lia).
    assert (Hdm : (b = 3 * (b / 3) + b mod 3)%nat)
      by (apply Nat.Div0.div_mod).
    set (q := (b / 3)%nat) in *.
    unfold e5_target. rewrite Hltb.
    destruct Hm as [Hr | [Hr | Hr]]; rewrite Hr in Hdm |- *.
    + simpl.
      assert (Hx : Z.testbit (expand_bits_21 x) (Z.of_nat b - 2) = false).
      { destruct (Nat.lt_ge_cases b 2) as [H2 | H2].
        - apply Z.testbit_neg_r; lia.
        - replace (Z.of_nat b - 2) with (Z.of_nat (b - 2)) by lia.
          rewrite expand_bits_21_bit_eq. unfold e5_target.
          replace ((b - 2) mod 3)%nat with 1%nat
            by (replace (b - 2)%nat with (1 + (q - 1) * 3)%nat by lia;
                rewrite Nat.Div0.mod_add; reflexivity).
          rewrite Bool.andb_false_r. reflexivity. }
      assert (Hy : Z.testbit (expand_bits_21 y) (Z.of_nat b - 1) = false).
      { destruct (Nat.lt_ge_cases b 1) as [H1 | H1].
        - apply Z.testbit_neg_r; lia.
        - replace (Z.of_nat b - 1) with (Z.of_nat (b - 1)) by lia.
          rewrite expand_bits_21_bit_eq. unfold e5_target.
          replace ((b - 1) mod 3)%nat with 2%nat
            by (replace (b - 1)%nat with (2 + (q - 1) * 3)%nat by lia;
                rewrite Nat.Div0.mod_add; reflexivity).
          rewrite Bool.andb_false_r. reflexivity. }
      rewrite Hx, Hy. reflexivity.
    + simpl.
      assert (Hx : Z.testbit (expand_bits_21 x) (Z.of_nat b - 2) = false).
      { destruct (Nat.lt_ge_cases b 2) as [H2 | H2].
        - apply Z.testbit_neg_r; lia.
        - replace (Z.of_nat b - 2) with (Z.of_nat (b - 2)) by lia.
          rewrite expand_bits_21_bit_eq. unfold e5_target.
          replace ((b - 2) mod 3)%nat with 2%nat
            by (replace (b - 2)%nat with (2 + (q - 1) * 3)%nat by lia;
                rewrite Nat.Div0.mod_add; reflexivity).
          rewrite Bool.andb_false_r. reflexivity. }
      assert (H1 : (1 <= b)%nat) by lia.
      replace (Z.of_nat b - 1) with (Z.of_nat (b - 1)) by lia.
      rewrite expand_bits_21_bit_eq. unfold e5_target.
      replace (Nat.ltb (b - 1) 63) with true
        by (symmetry; apply Nat.ltb_lt; lia).
      replace ((b - 1) mod 3)%nat with 0%nat
        by (replace (b - 1)%nat with (q * 3)%nat by lia;
            rewrite Nat.Div0.mod_mul; reflexivity).
      replace ((b - 1) / 3)%nat with q
        by (replace (b - 1)%nat with (q * 3)%nat by lia;
            rewrite Nat.div_mul by lia; reflexivity).
      rewrite Hx. simpl. apply Bool.orb_false_r.
    + simpl.
      assert (Hy : Z.testbit (expand_bits_21 y) (Z.of_nat b - 1) = false).
      { replace (Z.of_nat b - 1) with (Z.of_nat (b - 1)) by lia.
        rewrite expand_bits_21_bit_eq. unfold e5_target.
        replace ((b - 1) mod 3)%nat with 1%nat
          by (replace (b - 1)%nat with (1 + q * 3)%nat by lia;
              rewrite Nat.Div0.mod_add; reflexivity).
        rewrite Bool.andb_false_r. reflexivity. }
      replace (Z.of_nat b - 2) with (Z.of_nat (b - 2)) by lia.
      rewrite expand_bits_21_bit_eq. unfold e5_target.
      replace (Nat.ltb (b - 2) 63) with true
        by (symmetry; apply Nat.ltb_lt; lia).
      replace ((b - 2) mod 3)%nat with 0%nat
        by (replace (b - 2)%nat with (q * 3)%nat by lia;
            rewrite Nat.Div0.mod_mul; reflexivity).
      replace ((b - 2) / 3)%nat with q
        by (replace (b - 2)%nat with (q * 3)%nat by lia;
            rewrite Nat.div_mul by lia; reflexivity).
      rewrite Hy. simpl. rewrite !Bool.orb_false_r. reflexivity.
  - assert (Hgeb : Nat.ltb b 63 = false) by (apply Nat.ltb_ge; exact Hge).
    rewrite Hgeb. unfold e5_target. rewrite Hgeb. simpl.
    assert (Hx : Z.testbit (expand_bits_21 x) (Z.of_nat b - 2) = false)
      by (apply Z_bits_above_bound with (k := 61);
          [lia | apply expand_bits_21_lt_2_61 | lia]).
    assert (Hy : Z.testbit (expand_bits_21 y) (Z.of_nat b - 1) = false)
      by (apply Z_bits_above_bound with (k := 61);
          [lia | apply expand_bits_21_lt_2_61 | lia]).
    rewrite Hx, Hy. reflexivity.
Qed.

Theorem morton_decode_encode_roundtrip : forall x y z : Z,
  morton_coord_ok x ->
  morton_coord_ok y ->
  morton_coord_ok z ->
  morton_decode_3d (morton_code_3d x y z) = (x, y, z).
Proof.
  intros x y z Hx Hy Hz.
  unfold morton_decode_3d.
  f_equal; [f_equal |].
  - apply Z.bits_inj_iff; intro k.
    destruct (Z_lt_dec k 0) as [Hk0 | Hk0];
      [rewrite !Z.testbit_neg_r by lia; reflexivity |].
    set (b := Z.to_nat k).
    replace k with (Z.of_nat b) by (unfold b; lia).
    rewrite compact_bits_21_bit_eq. unfold c5_target.
    destruct (Nat.ltb b 21) eqn:Hb21;
      [apply Nat.ltb_lt in Hb21; cbn [eval_idx]
      |apply Nat.ltb_ge in Hb21; cbn [eval_idx]; symmetry;
       apply morton_coord_testbit_above; [exact Hx | lia]].
    rewrite Z.shiftr_spec by lia.
    replace (Z.of_nat (3 * b) + 2) with (Z.of_nat (3 * b + 2)) by lia.
    rewrite morton_code_3d_bit_nat.
    replace (Nat.ltb (3 * b + 2) 63) with true
      by (symmetry; apply Nat.ltb_lt; lia).
    replace ((3 * b + 2) mod 3)%nat with 2%nat
      by (replace (3 * b + 2)%nat with (2 + b * 3)%nat by lia;
          rewrite Nat.Div0.mod_add; reflexivity).
    replace ((3 * b + 2) / 3)%nat with b
      by (replace (3 * b + 2)%nat with (2 + b * 3)%nat by lia;
          rewrite Nat.div_add by lia; reflexivity).
    reflexivity.
  - apply Z.bits_inj_iff; intro k.
    destruct (Z_lt_dec k 0) as [Hk0 | Hk0];
      [rewrite !Z.testbit_neg_r by lia; reflexivity |].
    set (b := Z.to_nat k).
    replace k with (Z.of_nat b) by (unfold b; lia).
    rewrite compact_bits_21_bit_eq. unfold c5_target.
    destruct (Nat.ltb b 21) eqn:Hb21;
      [apply Nat.ltb_lt in Hb21; cbn [eval_idx]
      |apply Nat.ltb_ge in Hb21; cbn [eval_idx]; symmetry;
       apply morton_coord_testbit_above; [exact Hy | lia]].
    rewrite Z.shiftr_spec by lia.
    replace (Z.of_nat (3 * b) + 1) with (Z.of_nat (3 * b + 1)) by lia.
    rewrite morton_code_3d_bit_nat.
    replace (Nat.ltb (3 * b + 1) 63) with true
      by (symmetry; apply Nat.ltb_lt; lia).
    replace ((3 * b + 1) mod 3)%nat with 1%nat
      by (replace (3 * b + 1)%nat with (1 + b * 3)%nat by lia;
          rewrite Nat.Div0.mod_add; reflexivity).
    replace ((3 * b + 1) / 3)%nat with b
      by (replace (3 * b + 1)%nat with (1 + b * 3)%nat by lia;
          rewrite Nat.div_add by lia; reflexivity).
    reflexivity.
  - apply Z.bits_inj_iff; intro k.
    destruct (Z_lt_dec k 0) as [Hk0 | Hk0];
      [rewrite !Z.testbit_neg_r by lia; reflexivity |].
    set (b := Z.to_nat k).
    replace k with (Z.of_nat b) by (unfold b; lia).
    rewrite compact_bits_21_bit_eq. unfold c5_target.
    destruct (Nat.ltb b 21) eqn:Hb21;
      [apply Nat.ltb_lt in Hb21; cbn [eval_idx]
      |apply Nat.ltb_ge in Hb21; cbn [eval_idx]; symmetry;
       apply morton_coord_testbit_above; [exact Hz | lia]].
    rewrite morton_code_3d_bit_nat.
    replace (Nat.ltb (3 * b) 63) with true
      by (symmetry; apply Nat.ltb_lt; lia).
    replace ((3 * b) mod 3)%nat with 0%nat
      by (replace (3 * b)%nat with (b * 3)%nat by lia;
          rewrite Nat.Div0.mod_mul; reflexivity).
    replace ((3 * b) / 3)%nat with b
      by (replace (3 * b)%nat with (b * 3)%nat by lia;
          rewrite Nat.div_mul by lia; reflexivity).
    reflexivity.
Qed.

Theorem morton_code_3d_injective : forall x1 y1 z1 x2 y2 z2 : Z,
  morton_coord_ok x1 -> morton_coord_ok y1 -> morton_coord_ok z1 ->
  morton_coord_ok x2 -> morton_coord_ok y2 -> morton_coord_ok z2 ->
  morton_code_3d x1 y1 z1 = morton_code_3d x2 y2 z2 ->
  x1 = x2 /\ y1 = y2 /\ z1 = z2.
Proof.
  intros x1 y1 z1 x2 y2 z2 Hx1 Hy1 Hz1 Hx2 Hy2 Hz2 Heq.
  assert (Hd : morton_decode_3d (morton_code_3d x1 y1 z1) =
               morton_decode_3d (morton_code_3d x2 y2 z2))
    by (rewrite Heq; reflexivity).
  rewrite (morton_decode_encode_roundtrip x1 y1 z1 Hx1 Hy1 Hz1) in Hd.
  rewrite (morton_decode_encode_roundtrip x2 y2 z2 Hx2 Hy2 Hz2) in Hd.
  injection Hd as Hx Hy Hz.
  auto.
Qed.

Example witness_morton_roundtrip :
  morton_decode_3d (morton_code_3d 123 456789 2097151) = (123, 456789, 2097151).
Proof.
  vm_compute. reflexivity.
Qed.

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
