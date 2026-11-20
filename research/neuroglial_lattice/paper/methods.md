# Methods (draft 0, 2026-11-18)

Numbers in this section are taken from the code (`nglattice/`) and the run
records; the experiments section cites the records for every result.

## 3. Model

**Lattice.** The state is a tensor `h ∈ R^{C×Z×H×W}`: `Z = 6` stacked layers
of `H×W` cells, each cell a vector of `C = 32` channels (a "mini-column"). At
every tick all cells update at once from a single `3×3×3` convolution, so each
cell reads itself and its 26 neighbours above, below and beside it; there are
no long-range links. The input (three binary channels: open cell, start,
goal) is encoded by a `1×1` convolution and injected into the bottom layer at
every tick; the answer is read by a `1×1` convolution from the top layer. The
lattice starts from `h = 0`.

**Cells.** The leaky cell is

    h ← (1 − λ) h + λ · ReLU(g ⊙ (W ∗ h + u)),     λ = 0.5,

where `u` is the injected input and `g` the gain set by the regulator. It is
unbounded, so without regulation the activity can grow without limit. The
gated baseline is a 3D convolutional GRU with `C = 13`, chosen so its
parameter count (27,483) matches the leaky lattices (27,841–28,150).

**Regulators.**
- `none`: `g = 1`.
- `layernorm`: the pre-activation of each cell is normalized over its
  channels at every tick (learned scale and shift).
- `astro`: one astrocyte per territory of `2×4×4` cells. Its slow state `s`
  has one log-energy channel and `k = 4` learned channels:

      e      = mean over the territory of h²
      drive  = [log e, W_s · (territory means of h, log e)]
      s      ← s + (1/τ) (drive − s + D Δs)
      g      = exp(−κ (s₀ − log ρ)) · (1 + ½ tanh(W_g s_{1..k}))

  `Δ` is the 6-neighbour Laplacian between territories (diffusion, the
  "calcium wave"). `τ ≥ 4` ticks, `0 ≤ D ≤ 1/6`, `κ > 0` and the target `ρ`
  are learned within these bounds; `s₀` starts at `log ρ`, so `g` starts at 1.
  The gain is shared by every cell of the territory.

**Ablations and the damped variant.** `astro-nodiff` sets `D = 0`;
`astro-fast` fixes `τ = 1` (the astrocyte follows activity at once);
`astro-pd` adds a fast term to the exponent, `−κ_f (ℓ − s₀)` with `ℓ` the
current log energy and `κ_f = sigmoid(·) ∈ (0, 1)` initialised at 0.5. Because
`ℓ − s₀ = τ ṡ₀`, this term is derivative action on the slow loop; it adds one
parameter (28,150 against 28,149).

## 4. Task and protocol

**Mazes.** Perfect mazes of `n×n` rooms are carved by randomized depth-first
search on a `(2n+1)×(2n+1)` grid, padded with walls to a multiple of 4 so that
territories tile it. A start and a goal room are drawn; the target is every
cell on the unique shortest path. A path of `L` grid steps needs about `L`
ticks for information to cross it, so ticks are "time to think".

**Training.** Each step draws a fresh batch of 64 mazes from the run's own
seed with `2 ≤ L ≤ L_train`, runs `T` ticks and applies binary cross-entropy
on the top-layer read-out at tick `T`. AdamW, learning rate `10⁻³`, no weight
decay, gradient clipping at 1.0, no warm-up.

| Task | Mazes | `L_train` | `T` | Steps |
| --- | --- | --- | --- | --- |
| 5×5 (pilot, damping, progressive) | 5×5 rooms, 12×12 grid | 24 | 32 | 10,000 |
| 7×7 (replication) | 7×7 rooms, 16×16 grid | 48 | 64 | 12,000 |

The progressive add-on follows Algorithm 1 of Bansal et al. (2022): `n ~
U{0, T−1}` ticks without gradients, then `k ~ U{1, T−n}` with gradients, loss
`(1−α) L_T + α L_progressive`, `α = 0.01`, with its own random stream so the
mazes are unchanged.

**Evaluation.** Development sets (seeds 8,100,001 and 8,100,002, 512 mazes
each), shared by all runs: `in` (`L ≤ L_train`) and `long`
(`L_train < L ≤ 2 L_train`), read at `T`, `2T` and `4T`. Held-out sets
(reserved seeds 8,500,001–3 and 8,500,011–13) add 1,024-maze `same-in` and
`same-long` sets and 512 larger mazes (9×9 or 13×13) read up to `8T`. A maze
counts as solved only if every cell of the padded grid is classified
correctly. Extrapolation = mean exact-match over in@4T, long@2T and long@4T.
Divergence = mean `h²` above `10⁶` or not finite at any evaluated tick.

**Seeds.** Every training seed is listed in a ledger and refused by the
planner if reused; development, held-out and training seeds come from
disjoint ranges.

**Hardware.** Training: one AMD Instinct MI300X (ROCm PyTorch), up to 30 runs
sharing the GPU; trainers refuse any other device. Held-out evaluation: one
NVIDIA T4 on Colab, checked by the evaluation module itself. Base SAC
policies for the companion study trained on CPU cores of the same machine.

## 5. Preregistration

| Experiment | Rule fixed | Commit | Seeds |
| --- | --- | --- | --- |
| Pilot (H1) | before any run | (README, 2026-11-13) | 9,100,000–029 |
| 7×7 replication | before launch, revised before launch | 2232abf | 9,200,000–029 |
| Damping study | 16:50 UTC, before any of its runs | 89e21b5 | 9,300,000–029 |
| Progressive add-on | 17:52 UTC, descriptive | 775bd4a | 9,310,000–014 |
| Held-out evaluation | before any GPU run | 839dde8 | sets above |

Deviations, all recorded before the affected results existed: 60 concurrent
trainers failed in MIOpen during a smoke test, so campaigns ran at most 30 at
a time; the 7×7 plan was cut from 10 seeds in two waves to 5 seeds in one
wave after the pilot's speed was measured; the trainers of the first two
campaigns recorded the checkout's commit at the end of each run rather than
at launch (fixed for later campaigns; no training code changed in between).
