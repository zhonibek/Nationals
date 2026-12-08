"""Territory lattice: the 3D recurrent lattice of the first paper, but every territory owns its synapses.

State h (batch, C, Z, H, W). Each tick every cell reads itself and its 26 neighbours through a 3x3x3 kernel, as in
the first paper, except that the kernel belongs to the cell's territory (2x4x4 cells; 27 territories on a 6x12x12
lattice) instead of being shared by the whole lattice. The input encoder (into the bottom layer) and the read-out
(from the top layer) also belong to the territories they sit in, so every trainable parameter has exactly one
owning territory and a territory's plasticity can be switched off without touching any other.

    pre = W_t(cell) * h + b_t(cell) + inject        (the territory's own kernel)
    h  <- (1 - lam) h + lam ReLU(LayerNorm(pre))      (LayerNorm over channels, no affine parameters)

The arithmetic per tick equals that of one shared 3x3x3 convolution; with all kernels equal it computes exactly
that convolution (tested). LayerNorm keeps the activity bounded, the best regulator of the first paper.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

OFFSETS = [(dz, dy, dx) for dz in range(3) for dy in range(3) for dx in range(3)]


@dataclass(frozen=True)
class TerritoryConfig:
    in_channels: int = 3
    channels: int = 32
    depth: int = 6
    size: int = 12
    territory: tuple = (2, 4, 4)
    leak: float = 0.5
    out_channels: int = 1

    def grid(self) -> tuple:
        tz, ty, tx = self.territory
        if self.depth % tz or self.size % ty or self.size % tx:
            raise ValueError("the lattice must be a whole number of territories")
        return self.depth // tz, self.size // ty, self.size // tx

    def to_dict(self) -> dict:
        record = asdict(self)
        record["territory"] = list(self.territory)
        return record


def uniform_(tensor: torch.Tensor, fan_in: int) -> torch.Tensor:
    """PyTorch's default initialisation of convolutions: U(-1/sqrt(fan_in), 1/sqrt(fan_in))."""
    bound = 1.0 / math.sqrt(fan_in)
    with torch.no_grad():
        return tensor.uniform_(-bound, bound)


class TerritoryLattice(nn.Module):
    def __init__(self, config: TerritoryConfig):
        super().__init__()
        self.config = config
        gz, gy, gx = config.grid()
        self.territories = gz * gy * gx
        self.per_slab = gy * gx  # territories in one horizontal slab (bottom: encoder owners, top: read-out owners)
        c, k = config.channels, config.channels * 27
        self.kernel = nn.Parameter(uniform_(torch.empty(self.territories, c, k), k))
        self.bias = nn.Parameter(uniform_(torch.empty(self.territories, c), k))
        self.enc_weight = nn.Parameter(uniform_(torch.empty(self.per_slab, c, config.in_channels), config.in_channels))
        self.enc_bias = nn.Parameter(uniform_(torch.empty(self.per_slab, c), config.in_channels))
        self.read_weight = nn.Parameter(uniform_(torch.empty(self.per_slab, config.out_channels, c), c))
        self.read_bias = nn.Parameter(uniform_(torch.empty(self.per_slab, config.out_channels), c))

    # ------------------------------------------------------------------------------------- territory bookkeeping

    def owners(self) -> dict:
        """For every parameter, the owning territory of each index along its first dimension."""
        everyone = torch.arange(self.territories)
        bottom = torch.arange(self.per_slab)
        top = torch.arange(self.territories - self.per_slab, self.territories)
        return {"kernel": everyone, "bias": everyone, "enc_weight": bottom, "enc_bias": bottom,
                "read_weight": top, "read_bias": top}

    def territory_cells(self, index: int) -> torch.Tensor:
        """A (Z, H, W) float mask that is 1 on the cells of territory `index`."""
        gz, gy, gx = self.config.grid()
        tz, ty, tx = self.config.territory
        iz, rest = divmod(index, gy * gx)
        iy, ix = divmod(rest, gx)
        mask = torch.zeros(self.config.depth, self.config.size, self.config.size)
        mask[iz * tz:(iz + 1) * tz, iy * ty:(iy + 1) * ty, ix * tx:(ix + 1) * tx] = 1.0
        return mask

    # ------------------------------------------------------------------------------------------------- layout

    def to_territories(self, x: torch.Tensor) -> torch.Tensor:
        """(B, K, Z, H, W) -> (B, T, K, n), n cells per territory."""
        b, k = x.shape[:2]
        gz, gy, gx = self.config.grid()
        tz, ty, tx = self.config.territory
        x = x.reshape(b, k, gz, tz, gy, ty, gx, tx).permute(0, 2, 4, 6, 1, 3, 5, 7)
        return x.reshape(b, gz * gy * gx, k, tz * ty * tx)

    def from_territories(self, y: torch.Tensor) -> torch.Tensor:
        """(B, T, C, n) -> (B, C, Z, H, W)."""
        b, _, c, _ = y.shape
        gz, gy, gx = self.config.grid()
        tz, ty, tx = self.config.territory
        y = y.reshape(b, gz, gy, gx, c, tz, ty, tx).permute(0, 4, 1, 5, 2, 6, 3, 7)
        return y.reshape(b, c, self.config.depth, self.config.size, self.config.size)

    def to_columns(self, x: torch.Tensor) -> torch.Tensor:
        """(B, K, H, W) -> (B, gy*gx, K, ty*tx): the 2D layer split by territory column."""
        b, k = x.shape[:2]
        _, gy, gx = self.config.grid()
        _, ty, tx = self.config.territory
        x = x.reshape(b, k, gy, ty, gx, tx).permute(0, 2, 4, 1, 3, 5)
        return x.reshape(b, gy * gx, k, ty * tx)

    def from_columns(self, y: torch.Tensor) -> torch.Tensor:
        b, _, k, _ = y.shape
        _, gy, gx = self.config.grid()
        _, ty, tx = self.config.territory
        y = y.reshape(b, gy, gx, k, ty, tx).permute(0, 3, 1, 4, 2, 5)
        return y.reshape(b, k, self.config.size, self.config.size)

    # ------------------------------------------------------------------------------------------------ dynamics

    def neighbours(self, h: torch.Tensor) -> torch.Tensor:
        b, c, z, height, width = h.shape
        p = F.pad(h, (1, 1, 1, 1, 1, 1))
        cols = torch.stack([p[:, :, dz:dz + z, dy:dy + height, dx:dx + width] for dz, dy, dx in OFFSETS], 2)
        cols = self.to_territories(cols.reshape(b, c * 27, z, height, width))
        out = torch.einsum("btkn,tok->bton", cols, self.kernel) + self.bias[None, :, :, None]
        return self.from_territories(out)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        cols = self.to_columns(x)
        out = torch.einsum("btkn,tok->bton", cols, self.enc_weight) + self.enc_bias[None, :, :, None]
        return self.from_columns(out)

    def readout(self, top: torch.Tensor) -> torch.Tensor:
        cols = self.to_columns(top)
        out = torch.einsum("btkn,tok->bton", cols, self.read_weight) + self.read_bias[None, :, :, None]
        return self.from_columns(out)

    def forward(self, x: torch.Tensor, ticks, silence: torch.Tensor | None = None):
        """Run the lattice; returns {tick: logits (B, out, H, W)} and the mean h^2 at the last tick.

        `silence`, a (Z, H, W) mask, multiplies the state after every tick (0 = a silenced cell), for knock-outs.
        """
        readout_at = {int(ticks)} if isinstance(ticks, int) else {int(t) for t in ticks}
        if not readout_at or min(readout_at) < 1:
            raise ValueError("ticks must be positive")
        b = x.shape[0]
        c, depth, size = self.config.channels, self.config.depth, self.config.size
        encoded = self.encode(x).unsqueeze(2)
        inject = torch.cat([encoded, encoded.new_zeros(b, c, depth - 1, size, size)], 2)  # bottom layer only
        h = x.new_zeros(b, c, depth, size, size)
        lam = self.config.leak
        outputs = {}
        for t in range(1, max(readout_at) + 1):
            pre = F.layer_norm((self.neighbours(h) + inject).transpose(1, 4), (c,)).transpose(1, 4)
            h = (1.0 - lam) * h + lam * F.relu(pre)
            if silence is not None:
                h = h * silence
            if t in readout_at:
                outputs[t] = self.readout(h[:, :, -1])
        return outputs, float(h.detach().pow(2).mean())


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ------------------------------------------------------------------------------- per-territory gradient helpers

def scale_gradients(model: TerritoryLattice, plastic: torch.Tensor) -> None:
    """Multiply every parameter's gradient by `plastic` (T,) of its owning territory (0 = frozen)."""
    owners = model.owners()
    for name, param in model.named_parameters():
        if param.grad is not None:
            factor = plastic.to(param.grad)[owners[name].to(param.grad.device)]
            param.grad.mul_(factor.view(-1, *([1] * (param.grad.dim() - 1))))


def per_territory_sum(model: TerritoryLattice, tensors: dict) -> torch.Tensor:
    """Sum each named tensor over all but its first dimension, then add it into the owning territory: (T,)."""
    owners = model.owners()
    total = None
    for name, value in tensors.items():
        part = value.reshape(value.shape[0], -1).sum(1).double()
        if total is None:
            total = torch.zeros(model.territories, dtype=torch.float64, device=part.device)
        total.index_add_(0, owners[name].to(part.device), part)
    return total
