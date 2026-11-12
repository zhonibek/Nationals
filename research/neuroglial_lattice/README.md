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
AdamW 1e-3, gradient clipping 1.0) for all variants. Each run stops at 1 h of
training; a run that hits that limit makes the verdict `incomplete`.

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
