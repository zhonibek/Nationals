"""The Tiny Recursive Model and the Hierarchical Reasoning Model, for inference only, written from their public code.

HRM: Wang et al. (2025), github.com/sapientinc/HRM. TRM: Jolicoeur-Martineau (2025), github.com/SamsungSAILMontreal/TinyRecursiveModels.
Both keep two latent states per token, z_H and z_L. One supervised step runs H_cycles times: L_cycles updates of z_L from
z_L + z_H + input, then one update of z_H from z_H + z_L. Every sub-layer is followed by an RMS normalization of each token on its own
(in the TRM variant with a token-mixing MLP, that sub-layer is normalized over the tokens, each feature on its own). Their usual start is a
fixed vector for every token, and one puzzle gets 16 supervised steps. The names of the weights are those of the public checkpoints.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

STEPS = 16  # supervised steps per puzzle in both papers


def rms_norm(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    y = x.float()
    return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)).to(x.dtype)


def swiglu(x, gate_up, down):
    gate, up = F.linear(x, gate_up).chunk(2, -1)
    return F.linear(F.silu(gate) * up, down)


def rotate(x, cos, sin):  # x: (batch, heads, tokens, width)
    a, b = x.chunk(2, -1)
    return (x.float() * cos + torch.cat([-b, a], -1).float() * sin).to(x.dtype)


@dataclass(frozen=True)
class Shape:
    """What a checkpoint does not say about itself."""
    h_cycles: int
    l_cycles: int
    heads: int = 8
    theta: float = 10000.0


class Recursive:
    """One checkpoint. `state` is (z_H, z_L), each (puzzles, tokens, width)."""

    def __init__(self, weights: dict, shape: Shape, tokens: int, device, dtype=torch.float32):
        def clean(name):
            return name.removeprefix("_orig_mod.").removeprefix("model.").removeprefix("inner.")

        w = {clean(k): v.to(device=device, dtype=torch.float32) for k, v in weights.items()}
        self.shape, self.device, self.dtype = shape, device, dtype
        self.h_init, self.l_init = w["H_init"].to(dtype), w["L_init"].to(dtype)
        self.width = self.h_init.shape[-1]
        self.scale = self.width ** 0.5
        self.embedding = w["embed_tokens.embedding_weight"] * self.scale  # as it enters the sum
        self.head = w["lm_head.weight"].to(dtype)
        puzzle = w["puzzle_emb.weights"][0]
        self.modules = {}
        for level in ("H_level", "L_level"):
            count = len({k.split(".")[2] for k in w if k.startswith(level + ".")})
            self.modules[level] = [{k.split(".", 3)[3].removesuffix(".weight"): v.to(dtype) for k, v in w.items() if k.startswith(f"{level}.layers.{i}.")} for i in range(count)]
        self.modules["H_level"] = self.modules["H_level"] or self.modules["L_level"]  # TRM has one network for both
        mixing = "mlp_t.gate_up_proj" in self.modules["L_level"][0]
        # The puzzle embedding fills the first tokens: one in HRM, 16 in TRM, where the rest of them is zero.
        self.prefix = self.modules["L_level"][0]["mlp_t.gate_up_proj"].shape[1] - tokens if mixing else (1 if len(self.modules["H_level"]) == 4 else 16)
        self.front = F.pad(puzzle, (0, self.prefix * self.width - puzzle.numel())).view(self.prefix, self.width) * self.scale
        self.tokens = tokens
        self.used = sum(v.numel() for v in w.values())
        head_width = self.width // shape.heads
        freqs = 1.0 / (shape.theta ** (torch.arange(0, head_width, 2, dtype=torch.float32, device=device) / head_width))
        angles = torch.outer(torch.arange(tokens + self.prefix, dtype=torch.float32, device=device), freqs)
        self.cos, self.sin = (torch.cat([f(angles)] * 2, -1) for f in (torch.cos, torch.sin))

    def embed(self, puzzles: torch.Tensor) -> torch.Tensor:
        """(puzzles, tokens) of token numbers to the input that is added at every update of z_L."""
        body = F.embedding(puzzles, self.embedding)
        return torch.cat([self.front.expand(len(puzzles), -1, -1), body], 1).to(self.dtype)

    def blank(self, count: int) -> tuple:
        size = (count, self.tokens + self.prefix, self.width)
        return self.h_init.expand(size), self.l_init.expand(size)

    def attention(self, x, layer):
        b, n, _ = x.shape
        q, k, v = F.linear(x, layer["self_attn.qkv_proj"]).view(b, n, 3 * self.shape.heads, -1).transpose(1, 2).split(self.shape.heads, 1)
        y = F.scaled_dot_product_attention(rotate(q, self.cos, self.sin), rotate(k, self.cos, self.sin), v)
        return F.linear(y.transpose(1, 2).reshape(b, n, -1), layer["self_attn.o_proj"])

    def level(self, name, x):
        for layer in self.modules[name]:
            if "mlp_t.gate_up_proj" in layer:
                x = x.transpose(1, 2)
                x = rms_norm(x + swiglu(x, layer["mlp_t.gate_up_proj"], layer["mlp_t.down_proj"])).transpose(1, 2)
            else:
                x = rms_norm(x + self.attention(x, layer))
            x = rms_norm(x + swiglu(x, layer["mlp.gate_up_proj"], layer["mlp.down_proj"]))
        return x

    def step(self, state: tuple, sound: torch.Tensor, listen=None) -> tuple:
        """One supervised step. `listen` is called with (z_L + z_H + input) before every update of z_L."""
        z_h, z_l = state
        for _ in range(self.shape.h_cycles):
            for _ in range(self.shape.l_cycles):
                total = z_l + z_h + sound
                if listen is not None:
                    listen(total[:, self.prefix:])
                z_l = self.level("L_level", total)
            z_h = self.level("H_level", z_h + z_l)
        return z_h, z_l

    def answer(self, state: tuple) -> torch.Tensor:
        return F.linear(state[0], self.head)[:, self.prefix:].argmax(-1)
