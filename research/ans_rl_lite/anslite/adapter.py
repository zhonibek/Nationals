"""Per-actuator residual adapters and the nominal forward model. Pure numpy.

Forward model: ridge regression on [normalized state, action, 1, random Fourier features] predicting each actuated
joint's velocity after one environment step, fitted on fault-free rollouts of the frozen base policy. It is the
reference model: it says how a joint should respond to the *base* action.

Adapter for actuator j: u_j = clip(w_j . phi_j, -u_max, u_max) with phi_j = [pi_j(s), 1, rff(s)], so a gain loss
(u = pi (1/g - 1)) and a bias are exactly representable. Normalized LMS toward the reference model
(model-reference adaptive control): w_j += eta_j * e_j * phi_j / (1 + |phi_j|^2), e_j = (f_j - qdot_j) / sigma_j,
with a small leak proportional to eta_j. When eta_j = 0 the adapter is frozen.
"""
from __future__ import annotations

import numpy as np


def rff(x: np.ndarray, weights: np.ndarray, phases: np.ndarray) -> np.ndarray:
    return np.sqrt(2.0 / len(phases)) * np.cos(x @ weights.T + phases)


class ForwardModel:
    def __init__(self, obs_mean, obs_std, weights, phases, coef, sigma, r2, nominal_reward_rate):
        self.obs_mean, self.obs_std = np.asarray(obs_mean), np.asarray(obs_std)
        self.weights, self.phases, self.coef = np.asarray(weights), np.asarray(phases), np.asarray(coef)
        self.sigma, self.r2 = np.asarray(sigma), np.asarray(r2)
        self.nominal_reward_rate = float(nominal_reward_rate)

    @staticmethod
    def design(obs_n, act, weights, phases):
        x = np.concatenate([obs_n, act], axis=-1)
        ones = np.ones(x.shape[:-1] + (1,))
        return np.concatenate([x, ones, rff(x, weights, phases)], axis=-1)

    @classmethod
    def fit(cls, obs, act, qdot_next, rewards, features=512, ridge=1e-3, seed=0, validation=0.2):
        obs, act, y = np.asarray(obs, float), np.asarray(act, float), np.asarray(qdot_next, float)
        if not (len(obs) == len(act) == len(y)) or len(obs) < 100:
            raise ValueError("need at least 100 aligned transitions")
        mean, std = obs.mean(0), obs.std(0) + 1e-6
        rng = np.random.default_rng(seed)
        dim = obs.shape[1] + act.shape[1]
        weights = rng.normal(0.0, 1.0 / np.sqrt(dim), (features, dim))
        phases = rng.uniform(0.0, 2 * np.pi, features)
        split = int(len(obs) * (1 - validation))
        order = rng.permutation(len(obs))
        train, held = order[:split], order[split:]
        phi = cls.design((obs - mean) / std, act, weights, phases)
        a = phi[train].T @ phi[train] + ridge * len(train) * np.eye(phi.shape[1])
        coef = np.linalg.solve(a, phi[train].T @ y[train])
        residual = y[held] - phi[held] @ coef
        sigma = residual.std(0) + 1e-6
        r2 = 1.0 - residual.var(0) / (y[held].var(0) + 1e-12)
        return cls(mean, std, weights, phases, coef, sigma, r2, float(np.mean(rewards)))

    def predict(self, obs, act) -> np.ndarray:
        obs_n = (np.asarray(obs, float) - self.obs_mean) / self.obs_std
        return self.design(obs_n, np.asarray(act, float), self.weights, self.phases) @ self.coef

    def normalized_error(self, obs, base_action, qdot_next) -> np.ndarray:
        return (self.predict(obs, base_action) - np.asarray(qdot_next, float)) / self.sigma

    def save(self, path) -> None:
        np.savez(path, obs_mean=self.obs_mean, obs_std=self.obs_std, weights=self.weights, phases=self.phases,
                 coef=self.coef, sigma=self.sigma, r2=self.r2, nominal_reward_rate=self.nominal_reward_rate)

    @classmethod
    def load(cls, path) -> "ForwardModel":
        d = np.load(path)
        return cls(d["obs_mean"], d["obs_std"], d["weights"], d["phases"], d["coef"], d["sigma"], d["r2"],
                   float(d["nominal_reward_rate"]))


class ResidualAdapters:
    def __init__(self, n_actuators: int, obs_mean, obs_std, features: int = 128, u_max: float = 0.5,
                 leak: float = 0.01, seed: int = 0):
        self.n, self.u_max, self.leak = n_actuators, u_max, leak
        self.obs_mean, self.obs_std = np.asarray(obs_mean, float), np.asarray(obs_std, float)
        rng = np.random.default_rng(seed)
        self.weights = rng.normal(0.0, 1.0 / np.sqrt(len(self.obs_mean)), (features, len(self.obs_mean)))
        self.phases = rng.uniform(0.0, 2 * np.pi, features)
        self.w = np.zeros((n_actuators, features + 2))
        self._phi = None

    def features(self, obs, base_action) -> np.ndarray:
        shared = rff((np.asarray(obs, float) - self.obs_mean) / self.obs_std, self.weights, self.phases)
        base = np.asarray(base_action, float).reshape(self.n, 1)
        return np.concatenate([base, np.ones((self.n, 1)), np.tile(shared, (self.n, 1))], axis=1)

    def output(self, obs, base_action) -> np.ndarray:
        self._phi = self.features(obs, base_action)
        return np.clip(np.sum(self.w * self._phi, axis=1), -self.u_max, self.u_max)

    def update(self, errors, eta) -> None:
        if self._phi is None:
            raise RuntimeError("call output() before update()")
        e, eta = np.asarray(errors, float), np.asarray(eta, float)
        norm = 1.0 + np.sum(self._phi ** 2, axis=1)
        self.w += (eta * e / norm)[:, None] * self._phi
        self.w *= (1.0 - eta * self.leak)[:, None]
