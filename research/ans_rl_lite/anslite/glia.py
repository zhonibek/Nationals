"""Plasticity regulators: per-actuator glial units and the comparison rules. Pure numpy.

Every regulator turns the normalized per-actuator prediction errors e (and the step reward) into per-actuator
learning rates eta for the residual adapters. Settings are fixed before any adaptation run; nothing is tuned on
the final fault set.

  frozen        eta = 0 (the base policy alone)
  fixed         eta = eta0 everywhere, always
  global        one gain g for all actuators, raised while a reward EMA is below its best (as the global
                performance-driven meta-adaptation of Jayasinghe et al. 2026), decaying otherwise
  threshold     eta_j = eta0 * clip((|e_j| - theta) / theta, 0, 1): instantaneous, no slow state
  glia          slow state c_j <- c_j + (|e_j| - c_j + D * sum_{k in N(j)} (c_k - c_j)) / tau,
                eta_j = eta0 * sigmoid(kappa * (c_j - theta)); returns to baseline when errors return
  glia-nocouple the same with D = 0
  glia-latch    the same, but eta_j never falls once raised (no homeostasis)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CONDITIONS = ("frozen", "fixed", "global", "threshold", "glia", "glia-nocouple", "glia-latch")


@dataclass(frozen=True)
class RegulatorSettings:
    eta0: float = 0.02
    tau: float = 50.0          # glial time constant in environment steps (the actuators act every step)
    coupling: float = 0.2      # D, limb neighbours
    kappa: float = 4.0
    theta: float = 1.5         # in units of the nominal error s.d.; E|z| = 0.8 for a standard normal
    reward_tau: float = 50.0   # global gate: reward EMA time constant
    reward_drop: float = 0.1   # global gate: relative drop below the best EMA that raises g
    gain_up: float = 0.05
    gain_decay: float = 0.01


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class Regulator:
    def __init__(self, condition: str, n: int, neighbours, settings: RegulatorSettings = RegulatorSettings()):
        if condition not in CONDITIONS:
            raise ValueError(f"condition must be one of {CONDITIONS}")
        if len(neighbours) != n:
            raise ValueError("one neighbour list per actuator is required")
        self.condition, self.n, self.s = condition, n, settings
        self.neighbours = [list(k) for k in neighbours]
        self.c = np.full(n, 0.8)          # start at the nominal mean |z|
        self.latched = np.zeros(n)
        self.reward_ema, self.best = None, None
        self.g = 0.0

    def coupling_term(self) -> np.ndarray:
        if self.condition == "glia-nocouple":
            return np.zeros(self.n)
        return np.array([sum(self.c[k] - self.c[j] for k in self.neighbours[j]) for j in range(self.n)])

    def update(self, errors, reward: float) -> np.ndarray:
        e = np.abs(np.asarray(errors, dtype=float))
        if e.shape != (self.n,) or not np.all(np.isfinite(e)):
            raise ValueError("errors must be n finite numbers")
        s = self.s
        if self.condition == "frozen":
            return np.zeros(self.n)
        if self.condition == "fixed":
            return np.full(self.n, s.eta0)
        if self.condition == "threshold":
            return s.eta0 * np.clip((e - s.theta) / s.theta, 0.0, 1.0)
        if self.condition == "global":
            self.reward_ema = reward if self.reward_ema is None else self.reward_ema + (reward - self.reward_ema) / s.reward_tau
            self.best = self.reward_ema if self.best is None else max(self.best, self.reward_ema)
            if self.reward_ema < self.best - s.reward_drop * abs(self.best):
                self.g = min(1.0, self.g + s.gain_up)
            else:
                self.g *= 1.0 - s.gain_decay
            return np.full(self.n, s.eta0 * self.g)
        diffusion = 0.0 if self.condition == "glia-nocouple" else s.coupling
        self.c = self.c + (e - self.c + diffusion * self.coupling_term()) / s.tau
        gate = sigmoid(s.kappa * (self.c - s.theta))
        if self.condition == "glia-latch":
            self.latched = np.maximum(self.latched, gate)
            gate = self.latched
        return s.eta0 * gate
