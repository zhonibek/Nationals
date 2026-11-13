"""Actuator faults injected mid-episode, and the fixed development / held-out final fault sets. Pure numpy.

A fault rescales and shifts the commanded action from `inject_step` on: executed = clip(gain * command + bias).
It is persistent and unlabeled: nothing downstream is told that, when or where it happened.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Actuator order follows the Gymnasium v5 MuJoCo models.
ACTUATORS = {
    "Ant-v5": ("hip_4", "ankle_4", "hip_1", "ankle_1", "hip_2", "ankle_2", "hip_3", "ankle_3"),
    "HalfCheetah-v5": ("bthigh", "bshin", "bfoot", "fthigh", "fshin", "ffoot"),
}
LIMBS = {
    "Ant-v5": ((0, 1), (2, 3), (4, 5), (6, 7)),
    "HalfCheetah-v5": ((0, 1, 2), (3, 4, 5)),
}
INJECT_STEP = 200


@dataclass(frozen=True)
class Fault:
    name: str
    gains: tuple
    biases: tuple
    affected: tuple            # actuator indices the fault touches (empty for none, all for uniform)
    inject_step: int = INJECT_STEP

    def apply(self, command: np.ndarray, step: int) -> np.ndarray:
        if step < self.inject_step:
            return command
        return np.clip(np.asarray(self.gains) * command + np.asarray(self.biases), -1.0, 1.0)


def make_fault(task: str, kind: str, actuators=(), value: float = 1.0) -> Fault:
    n = len(ACTUATORS[task])
    gains, biases = [1.0] * n, [0.0] * n
    if kind == "none":
        affected = ()
    elif kind == "uniform":
        gains, affected = [value] * n, tuple(range(n))
    elif kind in ("gain", "limb"):
        for j in actuators:
            gains[j] = value
        affected = tuple(actuators)
    elif kind == "bias":
        for j in actuators:
            biases[j] = value
        affected = tuple(actuators)
    else:
        raise ValueError(f"unknown fault kind {kind!r}")
    if any(not 0 <= j < n for j in affected):
        raise ValueError("actuator index out of range")
    label = kind if not actuators else f"{kind}-{'+'.join(ACTUATORS[task][j] for j in actuators)}"
    name = label if kind == "none" else f"{label}-{value:+g}" if kind == "bias" else f"{label}-x{value:g}"
    return Fault(name, tuple(gains), tuple(biases), affected)


def fault_set(task: str, split: str) -> list:
    """Fixed before any adaptation run. `final` uses other actuators and magnitudes and is used once."""
    if task == "Ant-v5":
        dev = [("gain", (1,), 0.5), ("gain", (2,), 0.3), ("gain", (5,), 0.7), ("bias", (3,), 0.3),
               ("limb", (4, 5), 0.5), ("uniform", (), 0.6), ("none", (), 1.0)]
        final = [("gain", (6,), 0.4), ("gain", (0,), 0.6), ("bias", (7,), -0.3), ("limb", (0, 1), 0.4),
                 ("uniform", (), 0.5), ("none", (), 1.0)]
    elif task == "HalfCheetah-v5":
        dev = [("gain", (1,), 0.5), ("gain", (4,), 0.3), ("gain", (2,), 0.7), ("bias", (3,), 0.3),
               ("limb", (3, 4), 0.5), ("uniform", (), 0.6), ("none", (), 1.0)]
        final = [("gain", (5,), 0.4), ("gain", (0,), 0.6), ("bias", (2,), -0.3), ("limb", (0, 1), 0.4),
                 ("uniform", (), 0.5), ("none", (), 1.0)]
    else:
        raise ValueError(f"unknown task {task!r}")
    chosen = {"dev": dev, "final": final}[split]
    return [make_fault(task, kind, actuators, value) for kind, actuators, value in chosen]


def neighbours(task: str) -> list:
    """For each actuator, the other actuators on the same limb."""
    result = [[] for _ in ACTUATORS[task]]
    for limb in LIMBS[task]:
        for j in limb:
            result[j] = [k for k in limb if k != j]
    return result
