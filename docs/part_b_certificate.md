# Part B certificate

This note is the derivation for the gain-adaptation layer. The projection in
`gaingen.adaptive.certificate` is the feasibility version of the recommendation
below. It is not frozen. The choice of approach, the rate constant, and the
integral-term rule wait for approval before any policy is trained.

## Energy

The storage used for the continuous-time argument is, in joules,

```
V = 1/2 J_m omega_m^2 + 1/2 J_L omega_L^2 + 1/2 k_s delta^2 + 1/2 (K_p K_t N eta) e^2
```

`delta = theta_m / N - theta_L` is the gearbox spring deflection (rad), and
`e = A - theta_L` is the output position error (rad). `K_p` is in A/rad.
`K_t N eta` is the output torque per ampere, so `K_p K_t N eta` is N·m/rad and
the last term is the controller's virtual spring, written in the same output
frame as the load. `plant.energy` supplies the first three terms.
`storage_energy` adds the virtual spring.

`K_d` does not appear in `V`. It appears in `Vdot`, as damping.

## What Kronander and Billard give

Kronander and Billard (IEEE Transactions on Robotics, 2016) study a torque
law `tau = -K(t) e - D(t) edot` acting at the same port as the measured
velocity. Along

```
V = 1/2 edot^T M edot + 1/2 e^T K(t) e
```

the derivative splits into a damping term and a stiffness-rate term,

```
Vdot = - edot^T D edot + 1/2 e^T Kdot e
```

(up to the usual skew-symmetric cancellation in the rigid-body Coriolis term).
`Vdot` is negative for every state only if `Kdot` is negative semidefinite:
the stiffness may decrease, and it may not increase. A stiffness increase
stores `1/2 e^T (K_new - K_old) e` instantly. No condition on `Kdot` that
ignores `e` can cancel that jump.

Their less conservative results allow a stiffness increase when a damping
margin absorbs it, or when an energy tank pays for it. The state-independent
sufficient condition remains `Kdot ≼ 0`. That is the condition this note
starts from. It is not yet a certificate for the actuator in this repo.

## Why that condition does not transfer as written

Discrete updates. Gains change only once per `decision_period` control steps
(20 samples, 50 Hz, at the 1 kHz loop) and are held in between. A continuous
`Kdot` bound becomes a bound on the jump `log K(t+) - log K(t)`.

Compliant gearbox. The plant is two inertias with a spring between them.
The storage above includes that spring. The PID does not measure the spring
deflection.

Output-side feedback. The loop closes on `theta_L`. The motor torque is
applied on the other side of `k_s`. The power port of the actuator and the
power port of the feedback are not the same port, so the cancellation that
makes `Vdot = -edot^T D edot + 1/2 e^T Kdot e` does not go through. A
passivity argument written for collocated impedance control does not apply
to this loop.

Integral term. The implemented integrator state is in amperes,
`I += K_i dt e`, and the current command uses `I` directly. Changing `K_i`
does not jump the command. Putting `I` into the storage still produces a
term in `K_i_dot`. A nonzero `K_i_dot` can raise `V` even when `K_p` and
`K_d` are fixed.

Saturation and friction. Current limits, Coulomb friction, and backlash
dissipate or clip. They do not restore the missing cancellation across the
gearbox spring. The linear spectral-radius check already drops them. An
energy certificate has to say which of them it is using.

## Three ways to certify a non-collocated loop

1. Motor-side feedback. Close the PID on `theta_m / N`. The feedback is then
   on the same side of the spring as the torque, and a collocated argument
   can be written for the motor inertia. This changes the loop Part A
   studied. Output overshoot and settling would be properties of a different
   controller. The compliance mode would sit outside the feedback.

2. Rigid-body certificate, plus a gap to the gearbox resonance. Drop `k_s`
   and certify `J_tot = J_L + J_m N^2` with the Kronander condition, then
   require the resonance to sit well above the control bandwidth. On the
   primary plant `k_s = 11000` N·m/rad, `J_m = 5.06e-5` kg·m², `N = 50`, so
   the reflected rotor inertia is about 0.127 kg·m². The compliance frequency
   `sqrt(k_s (1/J_reflected + 1/J_L))` is about 550 rad/s at `J_L = 0.05`
   and about 330 rad/s at `J_L = 0.5`. The fastest rise in the spec box is
   on the order of `1.8 / 0.05 ≈ 36` rad/s. That is about one decade at the
   nominal load and less at the heavy end of the training range. The gap is
   not uniform, so a rigid-body certificate would need a separate, checked
   margin at every load. This phase does not have that margin.

3. Frozen-time spectral radius, plus a slow-variation bound. Part A already
   computes the two spectral radii of the discrete closed loop at a frozen
   gain: the PD loop and the full loop. A classical slow-variation argument
   (Desoer and following work) says that if every frozen system is
   exponentially stable and the system matrix changes slowly enough relative
   to that decay, the time-varying system stays exponentially stable. The
   bound used here is a design choice, not a sharp constant from a theorem:

```
|log K_p(new) - log K_p| <= c * (-log R)
|log K_d(new) - log K_d| <= c * (-log R)
```

`R = min(1, max(R_PD, R_full))` is the slower of the two frozen radii.
`c = certificate.log_rate_per_neper`, set to 1 before any pilot number
existed. One neper of frozen decay per decision period buys one neper of
log-gain change. The destination gain must itself pass Part A's frozen
check. If the gain currently in use is not frozen-stable, the projection
returns it unchanged: the layer does not invent a stable gain the policy
never proposed.

## Recommendation

Use option 3 for this phase.

Option 1 changes the measured output and would not be a certificate for the
Part A loop. Option 2 needs a resonance gap that the heavy-load end of the
training range does not clearly provide. Option 3 reuses the frozen check
that already defines Part A stability, and it adds the piece that check
misses: a limit on how fast a sequence of stable gains may move. The
constant `c = 1` is the piece that most needs approval. A smaller `c` is a
stricter layer. It should not be retuned after the pilot table exists.

The projection returns the closest gain in log `K_p` and log `K_d`. Closeness
is the Euclidean distance in that plane, implemented by clipping each
coordinate to the allowed interval and, if the clipped gain is
frozen-unstable, by a bisection back toward the current gain. A proposal
that already meets the bound and the frozen check is returned unchanged.

## Integral term

Hold `K_i` fixed for the episode. Vary only `K_p` and `K_d`.

The integrator state is already in amperes, so a `K_i` change is bumpless in
the current command, but it is not free in the storage. A storage term for
the integrator introduces `K_i_dot`, and the non-collocated spring blocks the
same cancellation that blocks the proportional term. Holding `K_i` removes
that term from the rate bound. The frozen check still includes the
integrator pole, so a fixed `K_i` that destabilizes the loop is still
rejected. A later version can put the integrator into `V` once the
non-collocated question is settled. Until then the projection copies `K_i`
from the gain already in use.

## What the numerical check shows

`test_certified_schedules_do_not_increase_storage_after_a_disturbance`
builds random schedules that have been passed through the projection, starts
them at the commanded position with a load-rate disturbance, and checks that
`V` does not rise by more than `energy_tolerance` (1e-4, relative) on the
placeholder plant. The position error is zero at the start, so a `K_p`
change does not jump the virtual spring. The test is a check on dissipation
during regulation at the setpoint. It is not a proof that `V` falls for every
certified schedule.

A `K_p` increase at nonzero error raises `V` by `1/2 (K_t N eta) (K_p_new - K_p) e^2`
even when the log-rate bound holds. That jump is the virtual-spring term in
the Kronander derivative. Option 3 does not claim to remove it. The
counterexample search in `scripts/part_b/counterexample.py` looks for the
other failure: a schedule whose every frozen gain passes Part A's check, and
whose time-varying response still diverges or grows. That search has its own
declared budget in `configs/part_b/pilot.yaml`.
