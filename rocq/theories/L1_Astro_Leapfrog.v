(* SPDX-License-Identifier: MIT *)

(* - symplectic leapfrog section                                            - *)

From Stdlib Require Import Reals Lra.
Open Scope R_scope.

Record State1D := mkState1D {
  pos : R;
  vel : R;
}.

Definition kdk_step (accel : R -> R) (dt : R) (s : State1D) : State1D :=
  let v_half := vel s + (dt / 2) * accel (pos s) in
  let x_next := pos s + dt * v_half in
  let v_next := v_half + (dt / 2) * accel x_next in
  mkState1D x_next v_next.

Theorem kdk_time_reversible : forall (accel : R -> R) (dt : R) (s : State1D),
  kdk_step accel (- dt) (kdk_step accel dt s) = s.
Proof.
  intros accel dt [x v].
  unfold kdk_step. simpl.
  set (vh := v + dt / 2 * accel x).
  set (x1 := x + dt * vh).
  assert (Hvh : vh + dt / 2 * accel x1 + - dt / 2 * accel x1 = vh) by lra.
  rewrite Hvh.
  assert (Hx : x1 + - dt * vh = x) by (unfold x1; lra).
  rewrite Hx.
  f_equal.
  unfold vh. lra.
Qed.

(* Phase-space shear Jacobian determinant equals 1 for each sub-step. *)
Definition det2 (a b c d : R) : R := a * d - b * c.

Lemma kick_symplectic : forall (c : R), det2 1 0 c 1 = 1.
Proof. intro c. unfold det2. ring. Qed.

Lemma drift_symplectic : forall (dt : R), det2 1 dt 0 1 = 1.
Proof. intro dt. unfold det2. ring. Qed.

Theorem kdk_volume_preserving : forall (c1 c2 dt : R),
  det2 1 0 c1 1 * det2 1 dt 0 1 * det2 1 0 c2 1 = 1.
Proof.
  intros c1 c2 dt.
  rewrite !kick_symplectic, drift_symplectic.
  ring.
Qed.

(* - cfl timestep section                                                   - *)

Theorem cfl_dt_positive : forall (dt_grav c_cfl h cs vabs : R),
  0 < dt_grav ->
  0 < c_cfl ->
  0 < h ->
  0 < cs ->
  0 <= vabs ->
  0 < Rmin dt_grav (c_cfl * (h / (cs + 1.2 * vabs))).
Proof.
  intros dt_grav c_cfl h cs vabs Hg Hc Hh Hcs Hv.
  apply Rmin_glb_lt; [exact Hg |].
  apply Rmult_lt_0_compat; [exact Hc |].
  apply Rdiv_lt_0_compat; [exact Hh | lra].
Qed.
