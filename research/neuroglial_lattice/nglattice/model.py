"""Neuroglial lattice: a stack of 2D grids where every cell exchanges signals with its 26 neighbours.

State `h` has shape (batch, C, Z, H, W): Z layers of H x W cells, each cell a vector of C numbers. One 3x3x3
convolution lets every cell read itself and its 26 neighbours (up, down, sideways, diagonals). The input is
written into the bottom layer every tick and the answer is read from the top layer, so information has to travel
through the lattice for as many ticks as the task needs.

Regulators keep the activity in a working range:
  none       nothing
  layernorm  per cell, over channels, every tick (the deep-learning baseline)
  layernorm-territory  the same, with the mean and variance of a whole territory of cells
  layernorm-split  per cell, but the recurrent signal and the input are normalized separately and then added
  (layernorm with a floor: per cell, with a constant next to the variance, so that a weak drive is not turned up)
  astro      slow astrocyte-like units, one per territory of cells, coupled to their neighbours by diffusion
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import torch
import torch.nn.functional as F
from torch import nn

CELLS = ("leaky", "gru")
REGULATORS = ("none", "layernorm", "astro", "layernorm-territory", "layernorm-split")
ENERGY_LIMIT = 1e6  # mean h^2 above this (or a non-finite value) counts as divergence


@dataclass(frozen=True)
class LatticeConfig:
    in_channels: int = 3
    channels: int = 32
    depth: int = 6
    cell: str = "leaky"
    regulator: str = "none"
    leak: float = 0.5
    territory: tuple = (2, 4, 4)
    astro_channels: int = 4
    astro_tau_min: float = 4.0
    astro_diffusion: bool = True
    astro_fixed_tau: float | None = None  # 1.0 for the "fast" ablation: the astrocyte follows activity instantly
    astro_damping: bool = False  # damping study: add a fast term on (current log energy - slow state)
    input_gain: float = 1.0  # the encoded input is multiplied by this at every tick, in training and in use
    norm_floor: float = 0.0  # layernorm: its square is added to the variance, so that a cell with a small drive may stay quiet

    def validate(self) -> None:
        if self.cell not in CELLS:
            raise ValueError(f"cell must be one of {CELLS}")
        if self.regulator not in REGULATORS:
            raise ValueError(f"regulator must be one of {REGULATORS}")
        if self.in_channels < 1 or self.channels < 1 or self.depth < 2:
            raise ValueError("in_channels and channels must be positive and depth at least 2")
        if not 0.0 < self.leak <= 1.0:
            raise ValueError("leak must be in (0, 1]")
        if not self.input_gain > 0.0:
            raise ValueError("input_gain must be positive")
        if self.norm_floor < 0.0 or (self.norm_floor and self.regulator != "layernorm"):
            raise ValueError("norm_floor must not be negative and needs the layernorm regulator")
        if self.regulator == "layernorm-split" and self.cell != "leaky":
            raise ValueError("layernorm-split needs the leaky cell, whose drive is a plain sum")
        if len(self.territory) != 3 or any(int(t) < 1 for t in self.territory):
            raise ValueError("territory must be three positive sizes (z, y, x)")
        if self.regulator in ("astro", "layernorm-territory") and self.depth % int(self.territory[0]):
            raise ValueError("depth must be a multiple of the territory depth")
        if self.regulator == "astro":
            if self.astro_channels < 1 or self.astro_tau_min < 1.0:
                raise ValueError("astro_channels must be positive and astro_tau_min at least 1")
            if self.astro_fixed_tau is not None and self.astro_fixed_tau < 1.0:
                raise ValueError("astro_fixed_tau must be at least 1 (one update per tick)")

    def to_dict(self) -> dict:
        record = asdict(self)
        record["territory"] = list(self.territory)
        return record


class Encoder(nn.Conv2d):
    """The 1x1 input layer with a fixed gain, so that every caller gets the input as loud as the lattice does."""

    def __init__(self, in_channels: int, channels: int, gain: float = 1.0):
        super().__init__(in_channels, channels, 1)
        self.gain = float(gain)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded = super().forward(x)
        return encoded if self.gain == 1.0 else encoded * self.gain


class ChannelLayerNorm(nn.Module):
    """LayerNorm over the channels of every cell separately."""

    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(1, keepdim=True)
        var = x.var(1, keepdim=True, unbiased=False)
        return (x - mean) * torch.rsqrt(var + self.eps) * self.weight + self.bias


class TerritoryLayerNorm(ChannelLayerNorm):
    """LayerNorm with one mean and one variance for a whole territory: all channels of as many cells as one astrocyte
    covers. Nothing else changes, so a territory of a single cell gives ChannelLayerNorm."""

    def __init__(self, channels: int, territory: Iterable[int], eps: float = 1e-5):
        super().__init__(channels, eps)
        self.territory = tuple(int(t) for t in territory)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if any(n % t for n, t in zip(x.shape[2:], self.territory)):
            raise ValueError(f"lattice {tuple(x.shape[2:])} is not a multiple of the territory {self.territory}")

        def pooled(v):
            coarse = F.avg_pool3d(v.mean(1, keepdim=True), self.territory, self.territory)
            return F.interpolate(coarse, size=x.shape[2:], mode="nearest")

        centred = x - pooled(x)
        return centred * torch.rsqrt(pooled(centred.pow(2)) + self.eps) * self.weight + self.bias


class Astrocytes(nn.Module):
    """One slow unit per territory of cells.

    State s (batch, 1 + k, Z', H', W') on the coarse territory grid: channel 0 tracks the log activity energy of
    the territory, channels 1..k are learned "calcium" signals. Each tick:

        drive = [log e, W_s (territory means of h, log e)]
        s    <- s + (1/tau) (drive - s + D * Laplacian(s))
        gain  = exp(-kappa (s_0 - log rho)) * (1 + 0.5 tanh(W_g s_1..k))

    The gain multiplies the pre-activation of every cell in the territory: activity above the target rho lowers it
    (homeostasis). tau >= tau_min keeps astrocytes slower than neurons; D <= 1/6 keeps the explicit update stable.

    With `damping`, the exponent gets a fast term, -kappa_fast * (log e - s_0). Because log e - s_0 is tau times
    the rate of change of the slow state, this is derivative action: it damps the loop "energy grows with gain,
    gain falls with the lagged energy", which otherwise rings with a period near 2 pi sqrt(tau / (b kappa)).
    kappa_fast is learned inside (0, 1): with a plant gain b (log-energy change per unit log gain) the one-tick
    delay makes the fast term itself unstable once b * kappa_fast > 2, so it is kept small.
    """

    def __init__(self, channels: int, territory: Iterable[int], astro_channels: int, tau_min: float,
                 diffusion: bool = True, fixed_tau: float | None = None, eps: float = 1e-6, damping: bool = False):
        super().__init__()
        self.damping = damping
        if damping:
            self.kappa_fast_raw = nn.Parameter(torch.tensor(0.0))  # kappa_fast = 0.5 at the start
        self.channels = channels
        self.territory = tuple(int(t) for t in territory)
        self.k = astro_channels
        self.tau_min = float(tau_min)
        self.fixed_tau = None if fixed_tau is None else float(fixed_tau)
        self.diffusion = diffusion
        self.eps = eps
        self.sense = nn.Conv3d(channels + 1, astro_channels, 1)
        self.modulate = nn.Conv3d(astro_channels, channels, 1)
        nn.init.zeros_(self.modulate.weight)  # the learned modulation starts neutral (gain factor 1)
        nn.init.zeros_(self.modulate.bias)
        self.tau_raw = nn.Parameter(torch.zeros(1 + astro_channels))
        self.diffusion_raw = nn.Parameter(torch.zeros(1 + astro_channels))
        self.kappa_raw = nn.Parameter(torch.tensor(0.0))
        self.log_rho = nn.Parameter(torch.tensor(0.0))  # target energy 1.0

    def tau(self) -> torch.Tensor:
        if self.fixed_tau is not None:
            return torch.full_like(self.tau_raw, self.fixed_tau)
        return self.tau_min + F.softplus(self.tau_raw)

    def diffusion_rate(self) -> torch.Tensor:
        if not self.diffusion:
            return torch.zeros_like(self.diffusion_raw)
        return torch.sigmoid(self.diffusion_raw) / 6.0

    def kappa(self) -> torch.Tensor:
        return F.softplus(self.kappa_raw)

    def coarse_shape(self, h: torch.Tensor) -> tuple:
        _, _, depth, height, width = h.shape
        tz, ty, tx = self.territory
        if depth % tz or height % ty or width % tx:
            raise ValueError(f"lattice {depth}x{height}x{width} is not a multiple of the territory {self.territory}")
        return depth // tz, height // ty, width // tx

    def init_state(self, h: torch.Tensor) -> torch.Tensor:
        zt, yt, xt = self.coarse_shape(h)
        batch = h.shape[0]
        energy = self.log_rho.reshape(1, 1, 1, 1, 1).expand(batch, 1, zt, yt, xt)  # start at the target: gain 1
        calcium = h.new_zeros(batch, self.k, zt, yt, xt)
        return torch.cat([energy, calcium], 1)

    def drive(self, h: torch.Tensor) -> torch.Tensor:
        energy = h.pow(2).mean(1, keepdim=True)
        pooled = F.avg_pool3d(torch.cat([h, energy], 1), self.territory, self.territory)
        log_energy = torch.log(pooled[:, -1:] + self.eps)
        means = pooled[:, :-1]
        return torch.cat([log_energy, self.sense(torch.cat([means, log_energy], 1))], 1)

    @staticmethod
    def laplacian(s: torch.Tensor) -> torch.Tensor:
        p = F.pad(s, (1, 1, 1, 1, 1, 1), mode="replicate")  # no flux through the lattice boundary
        centre = p[:, :, 1:-1, 1:-1, 1:-1]
        neighbours = (p[:, :, :-2, 1:-1, 1:-1] + p[:, :, 2:, 1:-1, 1:-1] + p[:, :, 1:-1, :-2, 1:-1]
                      + p[:, :, 1:-1, 2:, 1:-1] + p[:, :, 1:-1, 1:-1, :-2] + p[:, :, 1:-1, 1:-1, 2:])
        return neighbours - 6.0 * centre

    def kappa_fast(self) -> torch.Tensor:
        return torch.sigmoid(self.kappa_fast_raw)

    def advance(self, drive: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        rate = (1.0 / self.tau()).reshape(1, -1, 1, 1, 1)
        diffusion = self.diffusion_rate().reshape(1, -1, 1, 1, 1)
        return state + rate * (drive - state + diffusion * self.laplacian(state))

    def step(self, h: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return self.advance(self.drive(h), state)

    def gain(self, state: torch.Tensor, size: tuple, fast: torch.Tensor | None = None) -> torch.Tensor:
        exponent = -self.kappa() * (state[:, :1] - self.log_rho)
        if self.damping and fast is not None:
            exponent = exponent - self.kappa_fast() * fast
        homeostasis = torch.exp(torch.clamp(exponent, -6.0, 6.0))
        modulation = 1.0 + 0.5 * torch.tanh(self.modulate(state[:, 1:]))
        return F.interpolate(homeostasis * modulation, size=size, mode="nearest")

    def regulate(self, h: torch.Tensor, state: torch.Tensor, size: tuple):
        """One tick: update the slow state from the lattice and return (gain, new state)."""
        drive = self.drive(h)
        state = self.advance(drive, state)
        fast = drive[:, :1] - state[:, :1] if self.damping else None
        return self.gain(state, size, fast), state


class NeuroglialLattice(nn.Module):
    def __init__(self, config: LatticeConfig, out_channels: int = 1):
        super().__init__()
        config.validate()
        self.config = config
        c = config.channels
        self.encode = Encoder(config.in_channels, c, config.input_gain)
        if config.cell == "leaky":
            self.neighbours = nn.Conv3d(c, c, 3, padding=1)
        else:
            self.gates = nn.Conv3d(2 * c, 2 * c, 3, padding=1)
            self.candidate = nn.Conv3d(2 * c, c, 3, padding=1)
        self.norm = (ChannelLayerNorm(c, 1e-5 + config.norm_floor ** 2) if config.regulator in ("layernorm", "layernorm-split") else
                     TerritoryLayerNorm(c, config.territory) if config.regulator == "layernorm-territory" else None)
        self.astro = (Astrocytes(c, config.territory, config.astro_channels, config.astro_tau_min,
                                 config.astro_diffusion, config.astro_fixed_tau, damping=config.astro_damping)
                      if config.regulator == "astro" else None)
        self.readout = nn.Conv2d(c, out_channels, 1)
        self.norm_input = ChannelLayerNorm(c) if config.regulator == "layernorm-split" else None

    def heard(self, inject: torch.Tensor) -> torch.Tensor:
        """The input as it enters the sum with the recurrent signal; only the bottom layer has one."""
        if self.norm_input is None:
            return inject
        return torch.cat([self.norm_input(inject[:, :, :1]), inject[:, :, 1:]], 2)

    def drive(self, h: torch.Tensor, inject: torch.Tensor) -> tuple:
        """(recurrent signal, input), the two terms whose sum drives a leaky cell, before any gain."""
        recurrent = self.neighbours(h)
        return (self.norm(recurrent) if self.norm_input is not None else recurrent), self.heard(inject)

    def regulate(self, pre: torch.Tensor, h: torch.Tensor, state):
        if self.norm is not None:
            return self.norm(pre), state
        if self.astro is not None:
            gain, state = self.astro.regulate(h, state, pre.shape[2:])
            return pre * gain, state
        return pre, state

    def tick(self, h: torch.Tensor, inject: torch.Tensor, state):
        if self.config.cell == "leaky":
            if self.norm_input is not None:
                recurrent, heard = self.drive(h, inject)
                pre = recurrent + heard
            else:
                pre, state = self.regulate(self.neighbours(h) + inject, h, state)
            lam = self.config.leak
            return (1.0 - lam) * h + lam * F.relu(pre), state
        update, reset = torch.sigmoid(self.gates(torch.cat([h, inject], 1))).chunk(2, 1)
        pre, state = self.regulate(self.candidate(torch.cat([reset * h, inject], 1)), h, state)
        return (1.0 - update) * h + update * torch.tanh(pre), state

    def forward(self, x: torch.Tensor, ticks, record_energy: bool = False, no_grad_ticks: int = 0, start: tuple | None = None,
                keep: bool = False):
        """Run the lattice and read the top layer at each requested tick.

        `ticks` is an int or a collection of ints. Returns ({tick: logits (batch, out, H, W)}, energy) where
        energy is (batch, max tick) mean h^2 per tick when `record_energy`, else None. The first `no_grad_ticks`
        ticks run without tracking gradients, so a loss on a later tick trains only the ticks after them (the
        progressive loss of Bansal et al., 2022). `start` is a (cells, regulator) state to begin from instead of a blank one,
        and with `keep` the final state is left in `self.kept` in the same form, without gradients.
        """
        readout_at = {int(ticks)} if isinstance(ticks, int) else {int(t) for t in ticks}
        if not readout_at or min(readout_at) < 1:
            raise ValueError("ticks must be positive")
        if not 0 <= no_grad_ticks < max(readout_at):
            raise ValueError("no_grad_ticks must leave at least one tick with gradients")
        batch, _, height, width = x.shape
        c, depth = self.config.channels, self.config.depth
        encoded = self.encode(x).unsqueeze(2)
        inject = torch.cat([encoded, encoded.new_zeros(batch, c, depth - 1, height, width)], 2)  # bottom layer only
        if start is None:
            h = x.new_zeros(batch, c, depth, height, width)
            state = self.astro.init_state(h) if self.astro is not None else None
        else:
            h, state = start
        outputs, energies = {}, []
        for t in range(1, max(readout_at) + 1):
            if t <= no_grad_ticks:
                with torch.no_grad():
                    h, state = self.tick(h, inject, state)
            else:
                h, state = self.tick(h, inject, state)
            if record_energy:
                energies.append(h.detach().pow(2).mean(dim=(1, 2, 3, 4)))
            if t in readout_at:
                outputs[t] = self.readout(h[:, :, -1])
        if keep:
            self.kept = h.detach(), None if state is None else state.detach()
        return outputs, (torch.stack(energies, 1) if record_energy else None)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
