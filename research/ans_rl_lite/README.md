# ANS-RL Lite — local glial regulation of residual adaptation (spec v0)

Status 2026-11-13: design only. No code, no training, no result. This is the
paper the lattice pilot's predeclared rule switches to after its no-go
(`research/neuroglial_lattice/README.md`).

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

Development run, chained on the MI300X droplet after the base policies if time
remains before 03:15 UTC on 2026-11-14: forward model per base policy (20
fault-free episodes), then 7 conditions × 7 dev faults × 5 episode seeds.
Descriptive only; the final split stays untouched.

## Compute

Base SAC training (about 1–3 M environment steps per task and seed) and every
campaign run only on an approved remote server, never this laptop
(`AGENTS.md`). The AMD credit expires on 2026-11-16 and is busy with the 7×7
lattice replication until about 00:00 UTC on 2026-11-14, so this project needs
another approved allocation. Adaptation runs are cheap (frozen networks plus
local updates); base-policy training dominates.
