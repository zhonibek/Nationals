"""The Deep Thinking recall network of Bansal et al. (2022), as a reference architecture on our mazes.

This follows `dt_net_recall_2d` of their code (DTNet with BasicBlock, num_blocks [2], recall=True), with the
interface of the lattice so the same training and evaluation code runs it:

    projection  conv3x3(in -> w), ReLU                         (once, from the input)
    one tick    thought <- blocks(conv3x3([thought, x] -> w))  (the input is concatenated again every tick: "recall")
                blocks = 2 residual blocks: relu(conv(relu(conv(z))) + z)
    head        conv3x3(w -> 32), ReLU, conv3x3(32 -> 8), ReLU, conv3x3(8 -> out)

All convolutions are 3x3 without bias, as in their code. The one change is the output: one logit per cell trained
with binary cross-entropy, the same target and loss as the lattice, instead of two classes with cross-entropy.
Width 128 is the width they use for mazes; width 20 matches the lattices' parameter count (27,216 against
27,841-28,150 for the lattices and 27,483 for the gated baseline).

The borrowed architecture (nglattice/borrowed.py) adds one line to it: a LayerNorm of the drive, the output of the first convolution of a tick,
with one mean and variance per cell or one for the whole map.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

ARCH = "dt-recall"
NORMS = ("none", "cell", "map")


@dataclass(frozen=True)
class DTConfig:
    in_channels: int = 3
    width: int = 128
    blocks: int = 2
    norm: str = "none"  # of the drive of every tick: one mean and variance per cell, or one for the whole map

    def validate(self) -> None:
        if self.norm not in NORMS:
            raise ValueError(f"norm must be one of {NORMS}")
        if self.in_channels < 1 or self.width < 1 or self.blocks < 1:
            raise ValueError("in_channels, width and blocks must be positive")

    def to_dict(self) -> dict:
        return {"arch": ARCH, **asdict(self)}


def conv3x3(cin: int, cout: int) -> nn.Conv2d:
    return nn.Conv2d(cin, cout, kernel_size=3, stride=1, padding=1, bias=False)


class BasicBlock(nn.Module):
    """The residual block of their code without group norm: relu(conv2(relu(conv1(z))) + z)."""

    def __init__(self, width: int):
        super().__init__()
        self.conv1 = conv3x3(width, width)
        self.conv2 = conv3x3(width, width)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return F.relu(self.conv2(F.relu(self.conv1(z))) + z)


class DriveNorm(nn.Module):
    """One mean and one variance over the channels of a cell, or over the whole map; then a learned scale and shift per channel."""

    def __init__(self, width: int, pool: str, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, width, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, width, 1, 1))
        self.over, self.eps = (1,) if pool == "cell" else (1, 2, 3), eps

    def forward(self, d: torch.Tensor) -> torch.Tensor:
        centred = d - d.mean(self.over, keepdim=True)
        return centred * torch.rsqrt(centred.pow(2).mean(self.over, keepdim=True) + self.eps) * self.weight + self.bias


class DTRecall(nn.Module):
    astro = None  # no regulator state; lets the training record treat it like a lattice without astrocytes

    def __init__(self, config: DTConfig, out_channels: int = 1):
        super().__init__()
        config.validate()
        self.config = config
        w = config.width
        self.projection = nn.Sequential(conv3x3(config.in_channels, w), nn.ReLU())
        self.recur = nn.Sequential(conv3x3(w + config.in_channels, w), *[BasicBlock(w) for _ in range(config.blocks)])
        self.recur_norm = DriveNorm(w, config.norm) if config.norm != "none" else None  # "recur": trains at the rate of the recurrent layers
        self.head = nn.Sequential(conv3x3(w, 32), nn.ReLU(), conv3x3(32, 8), nn.ReLU(), conv3x3(8, out_channels))

    def step(self, thought: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """One tick: the drive from the thought and the input, its normalization if there is one, and the residual blocks."""
        if self.recur_norm is None:
            return self.recur(torch.cat([thought, x], 1))
        return self.recur[1:](self.recur_norm(self.recur[0](torch.cat([thought, x], 1))))

    def forward(self, x: torch.Tensor, ticks, record_energy: bool = False, no_grad_ticks: int = 0):
        """Same contract as NeuroglialLattice.forward: ({tick: logits (batch, out, H, W)}, energy or None).

        Energy is the mean square of the thought (batch, max tick); the first `no_grad_ticks` ticks run without
        gradients, which is how their progressive loss starts from an interim thought.
        """
        readout_at = {int(ticks)} if isinstance(ticks, int) else {int(t) for t in ticks}
        if not readout_at or min(readout_at) < 1:
            raise ValueError("ticks must be positive")
        if not 0 <= no_grad_ticks < max(readout_at):
            raise ValueError("no_grad_ticks must leave at least one tick with gradients")
        outputs, energies = {}, []
        if no_grad_ticks:
            with torch.no_grad():
                thought = self.projection(x)
        else:
            thought = self.projection(x)
        for t in range(1, max(readout_at) + 1):
            if t <= no_grad_ticks:
                with torch.no_grad():
                    thought = self.step(thought, x)
            else:
                thought = self.step(thought, x)
            if record_energy:
                energies.append(thought.detach().pow(2).mean(dim=(1, 2, 3)))
            if t in readout_at:
                outputs[t] = self.head(thought)
        return outputs, (torch.stack(energies, 1) if record_energy else None)


def config_from_dict(settings: dict):
    """A LatticeConfig or DTConfig from a run record's or checkpoint's "config"."""
    from .model import LatticeConfig

    settings = dict(settings)
    if settings.pop("arch", None) == ARCH:
        return DTConfig(**settings)
    settings["territory"] = tuple(settings["territory"])
    return LatticeConfig(**settings)


def build_model(config):
    from .model import NeuroglialLattice

    return DTRecall(config) if isinstance(config, DTConfig) else NeuroglialLattice(config)
