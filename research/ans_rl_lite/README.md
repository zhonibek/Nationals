# ANS-RL Lite — local glial regulation of residual adaptation (spec v0)

Status 2026-11-16: the code, ten base policies and one development run exist
(sections below). The held-out final split has not been run, so there is no
verdict. This is the paper the lattice pilot's predeclared rule switches to
after its no-go (`research/neuroglial_lattice/README.md`).

## Question

When **one actuator** of a robot degrades, can local glia-like regulators — one
per actuator, each driven by its own actuator's prediction error — confine
adaptation to the faulty actuator, and recover faster with less disruption than
a single global regulator?

## Closest prior work and the gap

| Work | What it does | What it does not do |
| --- | --- | --- |
| Jayasinghe et al., *Cerebellar-Inspired Residual Control for Fault Recovery*, arXiv 2602.07227 (Feb 2026, preprint; full text read) | Frozen SAC + residual with local LMS plasticity and dual eligibility traces; **one global** gain `g` raised when a reward EMA drops; offline consolidation into the policy. MuJoCo HalfCheetah/Ant/Humanoid-v5, PandaReach | Per-actuator regulators; forward-model prediction error; single-actuator faults (actuator faults are **uniform scaling across joints**, 0.4–0.9); telemetry |
| Jayasinghe et al., *Stability-Aligned Residual Adaptation*, arXiv 2603.07775 (v2 Sep 2026, preprint; abstract read) | Frozen SAC + bounded residual + a **Stability Alignment Gate** (magnitude, directional coherence, performance-conditioned, adaptive gain). Recovery time −20…−87 % in simulation (Go1, Cassie, H1, Scout), −19.5 % on two real robots | (from the abstract) no per-actuator localization or prediction-error signal is described |
| AGMP, Dong & He, Frontiers in Neuroscience 2026 (full text read) | One slow scalar "astrocyte" per neuron gating plasticity in a spiking network, continual learning | Robots, actuators, spatial coupling |
| Rapid Motor Adaptation (Kumar et al. 2021) and damage recovery (Cully et al., Nature 2015) — *from memory, not re-read* | Adaptation to payload/friction/damage without retraining | Glial gating; per-actuator local plasticity |
| Model-reference adaptive control (classical) | Adapts a controller so the plant follows a reference model | Learned forward model of an RL closed loop; slow per-actuator gating |
| Adaptive actuator-failure compensation (Tao and co-authors, 2001–2009; from search results, not re-read) | Each actuator has an effectiveness factor in [0, 1]; direct model-reference adaptive laws compensate loss of effectiveness without knowing which actuator failed or when | An RL policy as the nominal controller; a learned reference model |
| Fault-tolerant legged RL: Adapt (arXiv 2312.17606), AcL (arXiv 2503.21401), Mixture-of-Experts RL (arXiv 2606.25965); from search results, not re-read | Policies trained to keep walking with degraded or failed joints, some with a module that identifies the failed actuator, validated on real quadrupeds | Online local plasticity on a frozen policy; they train for faults in advance |

Candidate contribution: per-actuator glial units (slow state, homeostasis,
coupling to neighbouring actuators) that set **where** and **how fast** a residual
adapter learns, from each actuator's own prediction error.

**Novelty, reassessed on 2026-11-13 after a prior-art check.** Per-actuator
adaptation toward a reference model is classical adaptive fault-tolerant
control, and fault localization already exists in legged RL. The adapters here
are therefore not a contribution. What is left is narrow: whether a slow,
coupled, homeostatic gate on local plasticity gives anything over an
instantaneous threshold rule on the same adapters (less disturbance of healthy
actuators, no drift without a fault), measured against a global gate. If the
final split shows no such gain, the honest summary is "a classical adaptive
compensator on an RL policy, with glial gating adding nothing".

## Platform

**Gymnasium MuJoCo v5 first** — `Ant-v5` (8 actuators, 4 legs: locality is
meaningful) and `HalfCheetah-v5` (6 actuators); `Humanoid-v5` optional. These are
the prior work's benchmarks, so the comparison is direct, and nothing in the
protected RoboProof motion stack changes.

The RoboProof original Simulator accepts only mass, inertia, friction, slip and
battery-resistance variation, rejects faults, and forbids policies commanding
motors past the production controller (`docs/MOTION_EPISODE_CONTRACT.md`). A
per-wheel degradation and a wheel-level residual would be a new physical
variation and a new action contract in the original engine, with their own
tests and review. That is a later physical-AI demonstration, not this paper.

## Architecture

- **Base policy** `π`: SAC trained fault-free and frozen (3 base seeds).
- **Forward model** `f`: predicts each actuated joint's next velocity from
  `(state, action)`; trained on nominal rollouts, then frozen. Per actuator `j`,
  normalized error `ê_j = (q̇_j(t+1) − f_j) / σ_j`, with `σ_j` from nominal data.
- **Residual adapter** per actuator: `a_j = π_j(s) + α_j · u_j`, `u_j = w_jᵀ φ(s)`
  on fixed random features, `|u_j| ≤ u_max`. Local update toward the reference
  model (MRAC-style): `Δw_j = η_j · (f_j − q̇_j) · φ(s)`.
- **Glial unit** per actuator, slow state `c_j`:
  `c_j ← c_j + (1/τ_g)(|ê_j| − c_j + D Σ_{k∈N(j)} (c_k − c_j))`, `τ_g ≫ 1` step,
  `N(j)` = actuators on the same or adjacent limb. It sets the plasticity
  `η_j = η_0 σ(κ (c_j − θ))` and the authority `α_j`, which grows while `c_j`
  is high and relaxes back toward 0 when the error returns to its nominal level
  (homeostasis). Optional input: an effort proxy `|a_j q̇_j|` ("telemetry").

## Hypotheses (fixed before any run)

- **H1 — localization.** Under a single-actuator fault, per-actuator glia reach
  90 % of nominal return in fewer steps than one global gate with the same
  adapters, and change the healthy actuators' commands less.
- **H2 — stability.** In fault-free episodes glia keep return within 1 % of the
  frozen policy; adapters with a fixed high learning rate do not.
- **H3 — coupling.** With a fault spanning one limb (two actuators), neighbour
  coupling `D > 0` recovers faster than `D = 0`.

## Faults

Injected mid-episode (step 200 of 1,000), persistent, unlabeled:

- one actuator's gain ×0.3 / ×0.5 / ×0.7, or an additive bias;
- one limb (two actuators) ×0.5;
- uniform scaling of all actuators ×0.6 — the prior work's setting, for comparison;
- no fault (for H2).

Development faults and a held-out final set (different actuators and
magnitudes) are fixed before tuning; the final set is used once.

## Baselines and ablations

Frozen policy · online SAC fine-tuning · adapters with a fixed learning rate ·
**global reward-EMA gate** (re-implementation of 2602.07227's meta-adaptation on
the same adapters) · **per-actuator threshold rule** `η_j ∝ |ê_j|` with no slow
state (the "renamed scheduler" control) · glia without coupling · glia without
homeostasis.

## Metrics

Recovery time (steps after injection until the 50-step moving return reaches
90 % of the same policy's nominal), post-fault return, off-fault adaptation
`Σ_{j≠fault} |α_j u_j|`, nominal return drift, effort.

## Decision rule (fixed before any run)

Go if, on the held-out final faults, per-actuator glia beat the global gate on
mean recovery time by more than one pooled standard error, beat the threshold
rule, and keep nominal drift ≤ 1 %. Otherwise the result is reported as negative.
3 base seeds × 5 adaptation seeds per condition.

**Exact reading, written on 2026-11-13 before any adaptation run** (the first
development grid had not started; `anslite.report` applies it mechanically):

- **Unit.** The base policy. Episodes are averaged within each base policy;
  means and standard errors are taken across base policies. A base policy
  counts only with at least 5 episode seeds for every final fault and every
  required condition (`glia`, `global`, `threshold`, `frozen`); at least 3 such
  policies per task, otherwise the verdict is `incomplete`.
- **Check 1.** On localized faults (gain, bias, limb), glia's mean recovery
  time is below the global gate's by more than `sqrt(se_glia² + se_global²)`.
- **Check 2.** On the same faults, glia's mean recovery time is below the
  threshold rule's (same metric as check 1, no margin).
- **Check 3.** On fault-free episodes, glia's mean return is within 1 % of the
  frozen policy's.
- **Go** needs all three checks on **both** tasks. Uniform faults (the prior
  work's setting), off-fault correction and H3's coupling comparison are
  reported but do not enter the verdict.
- **Recovery time** is the number of steps after injection whose 50-step
  moving reward is below 90 % of the base policy's nominal reward rate (751
  windows per episode); steps lost to an early ending count as below. For a
  trajectory that drops, recovers and stays recovered this is the time to
  recover. The first wording ("until the moving return reaches 90 %") would
  score 0 for a fault whose effect is delayed and for a robot that falls after
  the first window, so it was replaced before any adaptation run; that
  first-hit number is still recorded as `firstRecoverySteps`.

The development split is descriptive: the report shows the same checks there
as a preview, never as a verdict, and the rule does not change after it.

## Implementation (2026-11-13)

| Module | What it does |
| --- | --- |
| `anslite/base_policy.py`, `plan.py`, `run_base.sh` | Fault-free SAC base policies (SB3 2.9.2, gymnasium 1.4.0, MuJoCo 4.0.1), MI300X droplet only |
| `anslite/faults.py` | Gain, bias, limb and uniform faults from step 200; fixed `dev` and held-out `final` sets |
| `anslite/adapter.py` | Ridge forward model on random Fourier features (reference model); per-actuator residual adapters with features `[π_j(s), 1, rff(s)]`, normalized LMS toward the reference |
| `anslite/glia.py` | The seven conditions: `frozen`, `fixed`, `global` (reward-EMA gate), `threshold`, `glia`, `glia-nocouple`, `glia-latch` |
| `anslite/adapt.py`, `metrics.py`, `summary.py` | Paired episodes (every condition on the same episode seeds), recovery time, on/off-fault correction |
| `anslite/report.py` | `report.md`, CSVs and two figures per split; applies the decision rule to the final split and shows a labelled preview on dev |

Regulator settings, fixed before any adaptation run (`RegulatorSettings`):
`η0 = 0.02`, `τ_g = 50` steps, `D = 0.2`, `κ = 4`, `θ = 1.5` nominal s.d.;
global gate: reward EMA over 50 steps, raised while 10 % below its best
(+0.05 per step), decaying by 1 % per step. Adapter bound `u_max = 0.5`.

Known limitation: a fault on a **saturated** command cannot be compensated by
any action-space residual (a half-strength joint commanded at ±1 cannot reach its
nominal torque). SAC locomotion policies often saturate, so gain faults may be
only partly recoverable; bias faults and moderate gains are the clean cases.

Sanity check on a toy plant (unit tests, not a result): all adapting conditions
restore the faulted joint, and glia correct the healthy joints about 3–4 times
less than a fixed rate (|u| 0.0032 vs 0.0129) while starting more slowly.

## Base policies (2026-11-13)

Ten SAC policies, 5 per task (training seeds 7,100,000–7,100,009), 1,000,000
steps each, networks 256-256, commit b8c6a19, 19:30–22:31 UTC on the MI300X
droplet. They trained on the droplet's CPU cores: 20 short calibration runs
(seeds 7,080,000–7,080,019) took 29 s per 4,000 steps on CPU against 118 s on
the GPU for networks this small. The spec named 3 base seeds and the rule
needs at least 3 policies per task; 5 were trained and all 5 are used.

Fault-free evaluation, 30 episodes per policy:

| Task | Mean return per base policy | Mean | s.d. across policies | Episodes ended early |
| --- | --- | --- | --- | --- |
| Ant-v5 | 2128, 3032, 3338, 3448, 2759 | 2941 | 528 | 57 of 150 (5 to 19 of 30 per policy) |
| HalfCheetah-v5 | 10936, 11106, 10783, 11260, 10771 | 10971 | 211 | 0 of 150 |

The Ant policies are unreliable walkers: without any fault more than a third
of their episodes end early. Recovery from a fault is hard to read on a policy
that falls on its own, and the development run below shows it.

## Development run (2026-11-13, 22:31–22:34 UTC): descriptive

One forward model per base policy from 20 fault-free episodes (R² per actuator
0.40–0.92 on Ant, 0.87–0.99 on HalfCheetah), then 7 conditions × 7 development
faults × 5 episode seeds: 245 episodes per base policy, 2,450 in all, every one
completed, commit b8c6a19. Tables from `python -m anslite.report runs/adapt
--split dev`; the final split is untouched.

Localized faults (gain, bias, limb), mean ± standard error across the 5 base
policies of each task. Recovery = steps below the 90 % line out of 751; healthy
|u| = mean correction applied to actuators without a fault:

| Condition | Ant recovery | Ant healthy \|u\| | HalfCheetah recovery | HalfCheetah healthy \|u\| |
| --- | --- | --- | --- | --- |
| frozen | 327.5 ± 46.1 | 0 | 529.0 ± 13.8 | 0 |
| fixed | 250.5 ± 68.1 | 0.047 ± 0.003 | 523.0 ± 32.4 | 0.087 ± 0.007 |
| global | 239.7 ± 59.9 | 0.031 ± 0.002 | 443.1 ± 17.0 | 0.061 ± 0.005 |
| threshold | 408.0 ± 72.3 | 0.073 ± 0.008 | 621.2 ± 29.6 | 0.117 ± 0.009 |
| glia | 214.7 ± 57.4 | 0.012 ± 0.001 | 420.1 ± 17.6 | 0.049 ± 0.010 |
| glia-nocouple | 313.0 ± 64.4 | 0.033 ± 0.018 | 402.5 ± 10.6 | 0.043 ± 0.008 |
| glia-latch | 321.6 ± 71.0 | 0.021 ± 0.007 | 416.0 ± 10.1 | 0.051 ± 0.007 |

The three checks on this split, as a preview and not a verdict:

| Check | Ant-v5 | HalfCheetah-v5 |
| --- | --- | --- |
| 1. Glia faster than the global gate by more than one pooled s.e. | fail: 25.0 steps against a pooled s.e. of 82.9 | fail: 22.9 steps against 24.5 (faster in 4 of 5 policies) |
| 2. Glia faster than the threshold rule | pass: by 193.3 steps | pass: by 201.0 steps |
| 3. Fault-free return within 1 % of the frozen policy | fail: +4.17 % | pass: −0.19 % |

The preview is no-go on both tasks.

What this run says about the experiment itself. None of it changes the rule;
it says what the final split could show as designed.

1. **Ant is too noisy for check 1.** With no fault at all the frozen Ant
   policies already spend about 204 of 751 steps below the 90 % line; faults
   raise that to 277–403. The standard error across 5 base policies is 46–72
   steps against a glia–global difference of 25.
2. **The threshold rule is not a fair control.** It is worse than not adapting
   (408 against 328 steps on Ant, 621 against 529 on HalfCheetah) and lowers
   fault-free return by 17 % and 14 %. Its gain was fixed blind like every
   other setting. Passing check 2 against it says little; the "renamed
   scheduler" question needs a threshold rule tuned on the development split.
3. **Two HalfCheetah faults are at the floor.** Under the limb fault and the
   uniform fault no condition recovers (at least 746 of 751 steps below the
   line). The limb fault is one of the three kinds averaged in check 1, where
   it adds the same constant to every condition.
4. **Check 3 cannot be read at 1 % on Ant.** The frozen policies' own
   fault-free return is 3167.5 ± 226.1 across base policies (7 %), and glia's
   +4.17 % lies inside that.
5. **One signal is clear on one task.** Glia correct healthy actuators less
   than the global gate on Ant (0.012 ± 0.001 against 0.031 ± 0.002). On
   HalfCheetah the difference is not resolved (0.049 ± 0.010 against
   0.061 ± 0.005).
6. **Coupling points both ways.** With coupling glia recover in 215 steps on
   Ant against 313 without, and in 420 against 403 on HalfCheetah; neither
   difference is resolved.

Not done: the final split. Before it runs, three things have to be decided and
written here as a dated amendment made after seeing the development split,
never as a silent change: stronger Ant base policies (or more of them), a
threshold rule tuned on the development split, and the number of base policies
and episodes from a power calculation on the numbers above. The predeclared
rule stays the primary analysis; the held-out fault set does not change.

## Compute

Base SAC training (about 1–3 M environment steps per task and seed) and every
campaign run only on an approved remote server, never this laptop
(`AGENTS.md`). The base policies and the development run used the MI300X
droplet of 2026-11-13, whose credit is spent; the final split needs a new
approved allocation. Adaptation runs are cheap (the development grid took
about 3 minutes with 10 processes); base-policy training dominates (about 3 h
for 10 policies in parallel).
