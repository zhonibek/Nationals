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

ALL_VARIANTS: dict[str, dict] = {**VARIANTS, **STUDY_VARIANTS}
