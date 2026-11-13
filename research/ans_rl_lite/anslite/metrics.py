"""Per-episode adaptation metrics. Pure numpy."""
from __future__ import annotations

import numpy as np


def recovery_steps(rewards, inject: int, nominal_rate: float, window: int = 50, fraction: float = 0.9):
    """Steps after `inject` until the `window`-step moving reward first reaches `fraction` of the nominal rate.

    Returns (steps, recovered). An episode that never recovers, or ends early, is censored at its remaining length
    after injection (recovered = False). A non-positive nominal rate cannot define recovery: (None, False), so one
    weak base policy is reported as such instead of stopping the run.
    """
    if not nominal_rate > 0:
        return None, False
    r = np.asarray(rewards, float)
    post = r[inject:]
    if len(post) < window:
        return max(len(post), 0), False
    moving = np.convolve(post, np.ones(window) / window, mode="valid")
    hits = np.nonzero(moving >= fraction * nominal_rate)[0]
    if len(hits):
        return int(hits[0]), True
    return len(post), False


def episode_summary(rewards, corrections, etas, affected, inject: int, nominal_rate: float, horizon: int) -> dict:
    r = np.asarray(rewards, float)
    u = np.abs(np.asarray(corrections, float))
    eta = np.asarray(etas, float)
    n = u.shape[1] if u.ndim == 2 and u.size else 0
    on = sorted(affected) if len(affected) < n else list(range(n))
    off = [j for j in range(n) if j not in set(affected)]
    post = slice(inject, None)
    steps, recovered = recovery_steps(r, inject, nominal_rate)
    def mean(block, cols):
        return float(block[post][:, cols].mean()) if cols and len(block[post]) else 0.0
    return {
        "steps": int(len(r)),
        "terminatedEarly": bool(len(r) < horizon),
        "returnPreFault": float(r[:inject].sum()),
        "returnPostFault": float(r[inject:].sum()),
        "recoverySteps": steps,
        "recovered": recovered,
        "recoveryDefined": steps is not None,
        "onFaultCorrection": mean(u, on),
        "offFaultCorrection": mean(u, off),
        "onFaultEta": mean(eta, on),
        "offFaultEta": mean(eta, off),
    }
