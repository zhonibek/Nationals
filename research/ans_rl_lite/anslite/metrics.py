"""Per-episode adaptation metrics. Pure numpy."""
from __future__ import annotations

import numpy as np


def recovery_steps(rewards, inject: int, nominal_rate: float, horizon: int, window: int = 50, fraction: float = 0.9):
    """Steps after injection spent below `fraction` of the nominal reward rate, on the `window`-step moving reward.

    Every window start from `inject` to `horizon - window` is counted; windows the episode never reached (early
    termination) count as below. For a trajectory that drops, recovers and stays recovered this equals the time to
    recover; unlike "first time the threshold is reached" it also counts a fault whose effect is delayed, and an
    episode that ends early cannot look recovered.

    Returns (steps, recovered, first_hit). `recovered`: the episode ran to the horizon and its last window is at or
    above the threshold. `first_hit`: steps until the moving reward first reaches the threshold (None if never),
    kept for comparison. A non-positive nominal rate cannot define recovery: (None, False, None).
    """
    if not nominal_rate > 0:
        return None, False, None
    total = horizon - window - inject + 1
    post = np.asarray(rewards, float)[inject:]
    if len(post) < window:
        return total, False, None
    sums = np.concatenate([[0.0], np.cumsum(post)])
    moving = ((sums[window:] - sums[:-window]) / window)[:total]
    threshold = fraction * nominal_rate
    ok = moving >= threshold - 1e-9 * abs(threshold)  # a window exactly at the threshold counts as recovered
    below = int(np.count_nonzero(~ok)) + (total - len(moving))
    hits = np.nonzero(ok)[0]
    recovered = bool(len(moving) == total and ok[-1])
    return below, recovered, (int(hits[0]) if len(hits) else None)


def episode_summary(rewards, corrections, etas, affected, inject: int, nominal_rate: float, horizon: int) -> dict:
    r = np.asarray(rewards, float)
    u = np.abs(np.asarray(corrections, float))
    eta = np.asarray(etas, float)
    n = u.shape[1] if u.ndim == 2 and u.size else 0
    on = sorted(affected) if len(affected) < n else list(range(n))
    off = [j for j in range(n) if j not in set(affected)]
    post = slice(inject, None)
    steps, recovered, first_hit = recovery_steps(r, inject, nominal_rate, horizon)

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
        "firstRecoverySteps": first_hit,
        "onFaultCorrection": mean(u, on),
        "offFaultCorrection": mean(u, off),
        "onFaultEta": mean(eta, on),
        "offFaultEta": mean(eta, off),
    }
