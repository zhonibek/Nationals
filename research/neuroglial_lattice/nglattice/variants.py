"""The six predeclared pilot variants and the later study variants. Pure Python so planners import it without PyTorch."""
from __future__ import annotations

# Leaky cells use C=32 channels: one 3x3x3 convolution, 27*32*32 + 32 = 27,680 weights.
# The gated GRU cell has two convolutions over [h, input]; C=13 gives 18,278 + 9,139 = 27,417 weights,
# so the gated baseline is parameter-matched rather than six times larger.
VARIANTS: dict[str, dict] = {
    "leaky-none": {"cell": "leaky", "regulator": "none"},
    "leaky-layernorm": {"cell": "leaky", "regulator": "layernorm"},
    "leaky-astro": {"cell": "leaky", "regulator": "astro"},
    "leaky-astro-nodiff": {"cell": "leaky", "regulator": "astro", "astro_diffusion": False},
    "leaky-astro-fast": {"cell": "leaky", "regulator": "astro", "astro_fixed_tau": 1.0},
    "gru-none": {"cell": "gru", "regulator": "none", "channels": 13},
}

CANDIDATE = "leaky-astro"
BASELINE = "leaky-layernorm"

# Damping study (2026-11-13): the slow astrocyte plus a fast, derivative-like term. One extra parameter.
STUDY_VARIANTS: dict[str, dict] = {
    "leaky-astro-pd": {"cell": "leaky", "regulator": "astro", "astro_damping": True},
}

# Reference architecture (2026-11-21): the Deep Thinking recall network of Bansal et al. (2022), nglattice/dtnet.py.
# Width 128 as they use for mazes (783,432 weights); width 20 matches the lattices (27,216 weights).
DT_VARIANTS: dict[str, dict] = {
    "dt-recall-w128": {"arch": "dt-recall", "width": 128},
    "dt-recall-w20": {"arch": "dt-recall", "width": 20},
}

# Astrocyte tuning study (predeclared 2026-11-23): the two fixed design choices of the slow astrocyte, the lower bound on
# its time constant and its territory, on a 3 x 2 grid. t4-244 is the published configuration (leaky-astro) under a
# tuning name. Territories divide every lattice used: depth 6 and padded mazes of 12 (5x5) and 20 (9x9) cells.
TUNING_TAU_MIN = (2.0, 4.0, 8.0)
TUNING_TERRITORIES = ((1, 2, 2), (2, 4, 4))
TUNING_VARIANTS: dict[str, dict] = {
    f"leaky-astro-t{int(tau)}-{''.join(map(str, territory))}": {
        "cell": "leaky", "regulator": "astro", "astro_tau_min": tau, "territory": territory}
    for tau in TUNING_TAU_MIN for territory in TUNING_TERRITORIES
}

# Study of the cause (predeclared 2026-12-25): LayerNorm with exactly one change, the pool of its mean and variance. The
# territory is the astrocyte's, 2 x 4 x 4 cells. The other arm of that study is leaky-layernorm with the progressive loss.
CAUSE_VARIANTS: dict[str, dict] = {
    "leaky-layernorm-territory": {"cell": "leaky", "regulator": "layernorm-territory"},
}

# The reverse change (predeclared 2026-12-26, nglattice/onecell.py): the original astrocyte with one change, what it sees.
# One unit per cell and no diffusion between units, so nothing reaches a cell's regulator from any other cell.
ONECELL_VARIANTS: dict[str, dict] = {
    "leaky-astro-onecell": {"cell": "leaky", "regulator": "astro", "territory": (1, 1, 1), "astro_diffusion": False},
}

# The remedies (predeclared 2026-12-27, nglattice/remedies.py): LayerNorm per cell with an input that stays loud. In the first the
# encoded input is four times as large, in the second the input is normalized apart from the recurrent signal, as in the LSTM
# equations of Ba et al. (2016). The third arm of that study is leaky-layernorm trained from used states (train.py --used-start).
REMEDY_VARIANTS: dict[str, dict] = {
    "leaky-layernorm-loud": {"cell": "leaky", "regulator": "layernorm", "input_gain": 4.0},
    "leaky-layernorm-split": {"cell": "leaky", "regulator": "layernorm-split"},
}

# The floor (predeclared 2026-12-28, nglattice/floor.py): LayerNorm per cell with a constant next to the variance, so that a cell
# with a weak drive may stay quiet although it is normalized on its own. 1 is the planned value; 2 and 4 only if a pilot asks.
FLOOR_VARIANTS: dict[str, dict] = {
    "leaky-layernorm-floor": {"cell": "leaky", "regulator": "layernorm", "norm_floor": 1.0},
    "leaky-layernorm-floor2": {"cell": "leaky", "regulator": "layernorm", "norm_floor": 2.0},
    "leaky-layernorm-floor4": {"cell": "leaky", "regulator": "layernorm", "norm_floor": 4.0},
}

# The borrowed architecture (predeclared 2026-12-29, nglattice/borrowed.py): the recall network of Bansal et al. (2022) at their width with
# one added line, a LayerNorm of the drive of every tick, per cell or over the whole map.
BORROWED_VARIANTS: dict[str, dict] = {
    "dt-recall-w128-cell": {"arch": "dt-recall", "width": 128, "norm": "cell"},
    "dt-recall-w128-map": {"arch": "dt-recall", "width": 128, "norm": "map"},
}

ALL_VARIANTS: dict[str, dict] = {**VARIANTS, **STUDY_VARIANTS, **DT_VARIANTS, **TUNING_VARIANTS, **CAUSE_VARIANTS,
                                 **ONECELL_VARIANTS, **REMEDY_VARIANTS, **FLOOR_VARIANTS, **BORROWED_VARIANTS}
