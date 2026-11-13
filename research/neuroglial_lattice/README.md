# Neuroglial lattice — pilot (H1 kill test)

Research code for the paper idea in the literature review
(<https://claude.ai/artifact/3kDvPFA9sKeZCcYxMKhVL7>): a stack of 2D grids
("layers") in which every cell exchanges signals with its 26 neighbours —
up, down and sideways — while slow astrocyte-like units keep the activity in a
working range.

The pilot answers one question before any larger investment:

> Can slow astrocytic homeostasis keep an all-direction recurrent lattice stable
> at least as well as LayerNorm, and help somewhere?

If it cannot, the result is recorded as is and the project moves to the robot
paper (ANS-RL Lite), reusing this code.

## Model

| Part | Pilot implementation |
| --- | --- |
| Lattice | State `h` of shape `(batch, C, Z, H, W)`: `Z` layers of `H×W` cells, each cell a mini-column vector of `C` numbers |
| Links | One `3×3×3` convolution: every cell reads itself and its 26 neighbours. No long-range links in the pilot |
| Ticks | All cells update at once. Input is written into the bottom layer each tick, the answer is read from the top layer |
| Cell | `leaky`: `h ← (1−λ)h + λ·ReLU(g·(W∗h + input))` (unbounded, can explode). `gru`: gated 3D ConvGRU baseline |
| Regulator | `none`, `layernorm` (per cell, over channels, every tick) or `astro` |

### Astrocytes (`astro`)

The lattice is tiled into territories (default `2×4×4` cells). Each territory
has one astrocyte with a slow state `s` (one log-energy channel plus `k`
learned "calcium" channels):

```
e      = mean over the territory of h²            (activity energy)
drive  = [log e, W_s · (territory means of h, log e)]
s     ← s + (1/τ) · (drive − s + D · Δs)          (τ ≥ τ_min: slower than neurons;
                                                   Δ = 6-neighbour Laplacian between
                                                   territories: the "calcium wave")
g      = exp(−κ · (s₀ − log ρ)) · (1 + ½ tanh(W_g · s₁..k))
```

`g` multiplies the pre-activation of every cell in the territory. If the slow
energy `s₀` rises above the learned target `ρ`, the gain drops (homeostasis);
the learned channels modulate it per channel. `τ`, `D`, `κ` and `ρ` are learned
within bounds that keep the explicit update stable (`D ≤ 1/6`).

Design rules taken from the review: astrocytes are slower than neurons
(Harnack et al. 2015), territories are local, neighbouring territories are
coupled by diffusion. The learning-rate gate (H3) and myelinated long-range
links (H2) are **not** part of the pilot.

## Task: maze path

Perfect mazes of `cells×cells` rooms (default 5×5 → an 11×11 grid, padded with
walls to 12×12). Input channels: open cell, start, goal. Target: every cell on
the unique shortest path. A path of length `L` needs about `L` ticks to be
found, so the number of ticks is the "time to think".

- Training mazes: path length `L ≤ 24`; training uses `T = 32` ticks.
- Evaluation sets are shared by every run (fixed seeds):
  `in` (`L ≤ 24`) and `long` (`24 < L ≤ 48`), each read at `T`, `2T`, `4T` ticks.

Metrics per evaluation: exact-match accuracy (whole maze correct), per-cell
accuracy over open cells, mean activity energy at every tick, and divergence
(non-finite values or energy above `1e6`).

## Pilot runs (predeclared)

| Variant | Cell | Regulator | Purpose |
| --- | --- | --- | --- |
| `leaky-none` | leaky | none | Shows the instability we want to fix |
| `leaky-layernorm` | leaky | layernorm | Main baseline |
| `leaky-astro` | leaky | astro | Main candidate |
| `leaky-astro-nodiff` | leaky | astro, `D = 0` | Ablation: does the wave matter? |
| `leaky-astro-fast` | leaky | astro, `τ = 1` | Ablation: does slowness matter? |
| `gru-none` | gru (C = 13) | none | Gated-cell baseline, parameter-matched (27,417 vs 27,680 recurrent weights) |

Five seeds per variant (30 runs), identical step budget (10,000 steps, batch 64,
AdamW 1e-3, gradient clipping 1.0) for all variants. Each run stops at 3 h of
training; a run that hits that limit makes the verdict `incomplete`. (The limit
was 1 h until the 2026-11-13 smoke test measured 0.50 s per step on average and
0.92 s at most with 30 runs sharing the MI300X; the step budget did not change.)

## Decision rule (fixed before any run)

Primary numbers are means over the five seeds.

**Go to the full paper** only if all three hold:

1. `leaky-astro` diverges in no more seeds than `leaky-layernorm`.
2. On `in@T`, `leaky-astro` exact-match is at most 2 points below `leaky-layernorm`.
3. On at least one of `in@4T`, `long@2T`, `long@4T`, `leaky-astro` beats
   `leaky-layernorm` by more than one pooled standard error.

Otherwise: **no-go** — the result is written up as a negative pilot and the
project switches to ANS-RL Lite. The ablations explain the outcome but do not
change the verdict. `python -m nglattice.campaign summarize` applies this rule
mechanically.

## Pilot result (2026-11-13): no-go

All 30 runs completed 10,000 steps on one MI300X (09:44–11:54 UTC). Exact-match
accuracy, mean ± standard error over 5 seeds (`runs/pilot/report/report.md`):

| Variant | Diverged | in@T | in@2T | in@4T | long@T | long@2T | long@4T |
| --- | --- | --- | --- | --- | --- | --- | --- |
| leaky-layernorm | 0 | 1.000 ± 0.000 | 0.976 ± 0.019 | 0.924 ± 0.067 | 0.749 ± 0.077 | 0.897 ± 0.066 | 0.842 ± 0.104 |
| leaky-astro | 0 | 1.000 ± 0.000 | 0.884 ± 0.113 | 0.675 ± 0.190 | 0.754 ± 0.051 | 0.695 ± 0.178 | 0.588 ± 0.177 |
| leaky-astro-nodiff | 0 | 1.000 ± 0.000 | 0.548 ± 0.164 | 0.582 ± 0.168 | 0.712 ± 0.057 | 0.268 ± 0.183 | 0.404 ± 0.197 |
| leaky-astro-fast | 0 | 1.000 ± 0.000 | 0.738 ± 0.172 | 0.246 ± 0.157 | 0.796 ± 0.067 | 0.630 ± 0.202 | 0.215 ± 0.160 |
| gru-none | 0 | 0.737 ± 0.117 | 0.764 ± 0.123 | 0.545 ± 0.122 | 0.625 ± 0.190 | 0.552 ± 0.179 | 0.257 ± 0.186 |
| leaky-none | 4 | 0.999 ± 0.001 | 0.042 ± 0.028 | 0.004 ± 0.003 | 0.776 ± 0.039 | 0.000 | 0.000 |

Checks 1 and 2 pass (no divergence, in@T equal), check 3 fails: astrocytes are
below LayerNorm on in@4T (−0.25), long@2T (−0.20) and long@4T (−0.25), which is
1.24, 1.07 and 1.23 pooled standard errors. The verdict is **no-go**, so the
project switches to ANS-RL Lite as declared.

"Diverged" means the activity energy passed 10⁶ within 128 evaluation ticks;
every run, including those, finished its 10,000 training steps.

Audit (2026-11-13): the table was recomputed from the 30 `run.json` files with
a separate script and matches; every run has its predeclared variant and seed,
the same evaluation sets, 10,000 steps and the MI300X. `runtime.commit` reads
956b344 in 4 runs and 2232abf in 26 because the trainer read the checkout's
commit when a run ended and the droplet's checkout was fast-forwarded during
the pilot; all 30 were launched from 956b344 (`host.txt`), and no training
code differs between the two commits (only the README and the report script).
The trainers now read the commit at launch.

What the ablations show (descriptive, not part of the verdict):

- Astrocytes do stabilize the unbounded lattice: without a regulator the
  activity of 4 of 5 trained networks diverges at evaluation (median energy
  2.8·10¹¹ at 128 ticks); with astrocytes none does.
- Slowness matters: with `τ = 1` accuracy at 4T falls to 0.25 (vs 0.68) and
  median energy reaches ~100 at 128 ticks (vs 0.3–1.3).
- The slow homeostatic loop does not settle, it oscillates (corrected on
  2026-11-13 after plotting every tick; the first note read three ticks as a
  monotone lag). On `in` mazes the median energy of `leaky-astro` swings
  between 0.026 and 6.06 over ticks 16–128 with peaks about every 14 ticks
  (18, 33, 46, 60, 75), while LayerNorm stays within 0.192–0.204. Training
  reads the answer at tick 32, next to a peak; longer horizons read other
  phases. Delayed negative feedback of this kind is what Harnack et al. (2015)
  describe, and it is a plausible reason astrocytes extrapolate worse. This is
  a description of the pilot's data, not a tested claim.

## Extended replication on 7×7 mazes (predeclared 2026-11-13, before any result)

Runs after the pilot on the same MI300X droplet (the account allows one GPU
droplet), so the free credit is used before it expires. It does not change the
pilot verdict; it is a separate replication on a harder task.

- Study `neuroglial-lattice-h1-7x7`: the same six variants, originally 10 seeds each
  (see the revision below).
- Mazes of 7×7 rooms (15×15 grid padded to 16×16), training paths `L ≤ 48`,
  `T = 64` ticks; evaluation `in` (`L ≤ 48`) and `long` (`49 ≤ L ≤ 96`) at
  64, 128 and 256 ticks.
- The same decision rule, applied by `campaign summarize` to this study alone.
- At most 30 runs share the GPU: in the smoke test 60 concurrent trainers made
  42 runs fail at their first convolution with `miopenStatusUnknownError`,
  while 30 ran clean.
- **Revised before launch (2026-11-13 10:30 UTC):** 5 seeds per variant, 30 runs
  in one wave (training seeds 9,200,000–9,200,029), 12,000 steps, at most 11 h
  of training per run. Reason: 40 minutes into the pilot the astrocyte variants
  ran at 1.0–2.2 s per step against 0.15–0.9 s for the others (more small GPU
  kernels per tick while 30 processes share the GPU), and a 7×7 step costs
  2–3.6 times a 5×5 one, so two waves with 5.5 h per run would have left the
  slow variants unfinished. The earlier plan (10 seeds, two waves) never ran.
- Smoke tests (pipeline and speed only, no verdict): pilot 9,090,000–9,090,029,
  extended 9,190,000–9,190,059.

Budget: 39.51 USD of AMD Developer Cloud credit expiring 2026-11-16, at
1.99 USD per droplet-hour. A card is attached to the account, so anything above
the credit is real money: the plan keeps total droplet time well below the
credit, and each droplet is destroyed as soon as its archives are preserved.

## Execution policy

Follows `AGENTS.md` and `docs/REMOTE_TRAINING_CUSTODY.md`.

- Training runs **only** on an approved AMD Instinct MI300X. `train.py` refuses
  to start without a ROCm build of PyTorch that reports an MI300X; there is no
  CPU fallback.
- Locally: code editing and the unit tests in `tests/` only.
- Every run is predeclared in `campaign.json`; seeds are checked against
  `nglattice/consumed_seeds.json`. The pilot uses development evaluation seeds
  only; the range reserved for a future final evaluation is never touched.
- After the runs: logs, exit codes, `run.json`, metrics, models and `SHA256SUMS`
  are archived, copied to the computer and the approved private Drive folder,
  verified, and only then is the droplet destroyed.

## Running

```bash
cd research/neuroglial_lattice
python -m unittest discover -s tests -v
```

On the MI300X droplet, from a clean pinned commit, inside tmux:

```bash
research/neuroglial_lattice/run_pilot.sh --hourly-rate-usd 1.99 --approved-max-cost-usd 10
research/neuroglial_lattice/run_pilot.sh --launch --hourly-rate-usd 1.99 --approved-max-cost-usd 10
```

The first line is a dry run that prints the plan and the cost ceiling check.

## Layout

```
nglattice/model.py       lattice, regulators, astrocytes
nglattice/tasks.py       maze generator and fixed evaluation sets
nglattice/train.py       one run (MI300X only)
nglattice/campaign.py    plan, seed checks, cost ceiling, summary and decision rule
run_pilot.sh             dry run / launch on the droplet
tests/                   unit tests (task tests need only numpy)
```
