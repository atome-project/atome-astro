(* SPDX-License-Identifier: MIT *)

(* - tov hydrostatic section                                                - *)

From Stdlib Require Import Reals Lra.
Open Scope R_scope.

Definition tov_dp_dr (g eps p m r c2 four_pi : R) : R :=
  - ((g * (eps + p / c2) * (m + (four_pi * r * r * r * p) / c2))
     / (r * (r - (2 * g * m) / c2))).

Theorem tov_dp_dr_negative :
  forall (g eps p m r c2 four_pi : R),
  0 < g -> 0 < eps -> 0 <= p -> 0 < m -> 0 < r -> 0 < c2 ->
  0 < four_pi ->
  (2 * g * m) / c2 < r ->
  tov_dp_dr g eps p m r c2 four_pi < 0.
Proof.
  intros g eps p m r c2 four_pi Hg He Hp Hm Hr Hc2 Hfp Hrs.
  unfold tov_dp_dr.
  apply Ropp_lt_gt_0_contravar.
  apply Rdiv_lt_0_compat.
  - apply Rmult_lt_0_compat.
    + apply Rmult_lt_0_compat; [exact Hg |].
      assert (0 <= p / c2).
      { unfold Rdiv; apply Rmult_le_pos;
          [exact Hp | apply Rlt_le, Rinv_0_lt_compat; exact Hc2]. }
      lra.
    + assert (0 <= (four_pi * r * r * r * p) / c2).
      { unfold Rdiv; apply Rmult_le_pos;
          [| apply Rlt_le, Rinv_0_lt_compat; exact Hc2].
        apply Rmult_le_pos; [| exact Hp].
        apply Rlt_le.
        apply Rmult_lt_0_compat; [| exact Hr].
        apply Rmult_lt_0_compat; [| exact Hr].
        apply Rmult_lt_0_compat; assumption. }
      lra.
  - apply Rmult_lt_0_compat; lra.
Qed.

Theorem tov_gr_exceeds_newtonian :
  forall (g eps p m r c2 four_pi : R),
  0 < g -> 0 < eps -> 0 < p -> 0 < m -> 0 < r -> 0 < c2 ->
  0 < four_pi ->
  (2 * g * m) / c2 < r ->
  tov_dp_dr g eps p m r c2 four_pi < - ((g * eps * m) / (r * r)).
Proof.
  intros g eps p m r c2 four_pi Hg He Hp Hm Hr Hc2 Hfp Hrs.
  unfold tov_dp_dr.
  apply Ropp_lt_contravar.
  assert (Hpc : 0 < p / c2) by (apply Rdiv_lt_0_compat; assumption).
  assert (Hrm : 0 < (four_pi * r * r * r * p) / c2).
  { apply Rdiv_lt_0_compat; [| exact Hc2].
    repeat apply Rmult_lt_0_compat; assumption. }
  assert (Hnum_newt : 0 < g * eps * m).
  { repeat apply Rmult_lt_0_compat; assumption. }
  assert (Hnum_gr :
    g * eps * m <
    g * (eps + p / c2) * (m + (four_pi * r * r * r * p) / c2)).
  { assert (Hgep : 0 < g * (eps + p / c2))
      by (apply Rmult_lt_0_compat; lra).
    apply Rlt_trans with (g * (eps + p / c2) * m).
    - apply Rmult_lt_compat_r; [exact Hm |].
      apply Rmult_lt_compat_l; lra.
    - apply Rmult_lt_compat_l; [exact Hgep | lra]. }
  assert (Hden_gr : 0 < r * (r - (2 * g * m) / c2)).
  { apply Rmult_lt_0_compat; lra. }
  assert (Hrs_pos : 0 < (2 * g * m) / c2).
  { apply Rdiv_lt_0_compat; [| exact Hc2].
    apply Rmult_lt_0_compat; [| exact Hm].
    apply Rmult_lt_0_compat; lra. }
  assert (Hden_lt : r * (r - (2 * g * m) / c2) < r * r)
    by (apply Rmult_lt_compat_l; lra).
  apply Rlt_trans with
    ((g * eps * m) / (r * (r - (2 * g * m) / c2))).
  - unfold Rdiv.
    apply Rmult_lt_compat_l; [exact Hnum_newt |].
    apply Rinv_lt_contravar; [| exact Hden_lt].
    apply Rmult_lt_0_compat;
      [exact Hden_gr | apply Rmult_lt_0_compat; exact Hr].
  - unfold Rdiv.
    apply Rmult_lt_compat_r; [apply Rinv_0_lt_compat; exact Hden_gr |].
    exact Hnum_gr.
Qed.

(* - schwarzschild redshift section                                         - *)

Theorem schwarzschild_redshift_gt_one :
  forall (comp : R),
  0 < comp -> comp < 1 ->
  1 < / sqrt (1 - comp).
Proof.
  intros comp H0 H1.
  assert (Hsq_lt : sqrt (1 - comp) < 1).
  { assert (Hsq2 : sqrt (1 - comp) * sqrt (1 - comp) = 1 - comp)
      by (apply sqrt_sqrt; lra).
    nra. }
  assert (Hsq_pos : 0 < sqrt (1 - comp)) by (apply sqrt_lt_R0; lra).
  rewrite <- Rinv_1 at 1.
  apply Rinv_lt_contravar; [rewrite Rmult_1_r; exact Hsq_pos | exact Hsq_lt].
Qed.

(* - tde fallback section                                                   - *)

Theorem tde_fallback_rate_monotone_decreasing :
  forall (t1 t2 : R),
  0 < t1 -> t1 < t2 ->
  exp (- (5 / 3) * ln t2) < exp (- (5 / 3) * ln t1).
Proof.
  intros t1 t2 Ht1 Ht12.
  apply exp_increasing.
  assert (Hln : ln t1 < ln t2) by (apply ln_increasing; assumption).
  lra.
Qed.

(* - bateman ni56 chain section                                             - *)

Theorem bateman_ni56_chain_mass_conserved :
  forall (l_ni l_co e_ni e_co : R),
  let n_ni := e_ni in
  let n_co := (l_ni / (l_ni - l_co)) * (e_co - e_ni) in
  let n_fe := 1 - n_ni - n_co in
  n_ni + n_co + n_fe = 1.
Proof.
  intros l_ni l_co e_ni e_co n_ni n_co n_fe.
  unfold n_fe.
  ring.
Qed.

(* - sobolev escape section                                                 - *)

Definition sobolev_beta (tau : R) : R :=
  (1 - exp (- tau)) / tau.

Theorem sobolev_escape_prob_unit_interval :
  forall (tau : R),
  0 < tau ->
  0 < sobolev_beta tau /\ sobolev_beta tau <= 1.
Proof.
  intros tau Ht.
  unfold sobolev_beta.
  split.
  - apply Rdiv_lt_0_compat; [| exact Ht].
    assert (Hlt : exp (- tau) < exp 0) by (apply exp_increasing; lra).
    rewrite exp_0 in Hlt.
    lra.
  - unfold Rdiv.
    apply Rmult_le_reg_r with tau; [exact Ht |].
    rewrite Rmult_assoc, Rinv_l, Rmult_1_r, Rmult_1_l; [| lra].
    assert (Hge : 1 + (- tau) <= exp (- tau)) by apply exp_ineq1_le.
    lra.
Qed.

(* - bipolar chimney section                                                - *)

Definition hermite_smooth (s : R) : R :=
  s * s * (3 - 2 * s).

Theorem bipolar_chimney_bounded :
  forall (s : R),
  0 <= s -> s <= 1 ->
  0 <= 1 - hermite_smooth s /\ 1 - hermite_smooth s <= 1.
Proof.
  intros s Hs0 Hs1.
  unfold hermite_smooth.
  split; nra.
Qed.

(* - limb darkening section                                                 - *)

Definition linear_limb_darkening (u1 mu : R) : R :=
  1 - u1 * (1 - mu).

Theorem limb_darkening_monotone_bounded :
  forall (u1 mu1 mu2 : R),
  0 <= u1 -> u1 <= 1 ->
  0 <= mu1 -> mu1 <= mu2 -> mu2 <= 1 ->
  1 - u1 <= linear_limb_darkening u1 mu1 /\
  linear_limb_darkening u1 mu1 <= linear_limb_darkening u1 mu2 /\
  linear_limb_darkening u1 mu2 <= 1.
Proof.
  intros u1 mu1 mu2 Hu0 Hu1 Hm0 Hm12 Hm1.
  unfold linear_limb_darkening.
  split; [nra | split; nra].
Qed.

(* - relativistic doppler section                                           - *)

Definition doppler_factor (gamma beta mu : R) : R :=
  / (gamma * (1 - beta * mu)).

Theorem relativistic_doppler_factor_positive :
  forall (gamma beta mu : R),
  0 < gamma -> 0 <= beta -> beta < 1 ->
  -1 <= mu -> mu <= 1 ->
  0 < doppler_factor gamma beta mu.
Proof.
  intros gamma beta mu Hg Hb0 Hb1 Hmu0 Hmu1.
  unfold doppler_factor.
  apply Rinv_0_lt_compat.
  apply Rmult_lt_0_compat; [exact Hg | nra].
Qed.
