"""Fit the nominal forward model of a base policy, then run fault-adaptation episodes. Approved MI300X droplet only.

    python -m anslite.adapt fit --approved-amd-mi300x --base runs/base/run-00 --output runs/adapt/run-00
    python -m anslite.adapt run --approved-amd-mi300x --base runs/base/run-00 --output runs/adapt/run-00 --split dev

`fit` rolls the frozen base policy out fault-free and fits the forward model (forward.npz, forward.json).
`run` plays every condition x fault x seed on the same episode seeds (a paired design) and writes one line per
episode to results-<split>.jsonl, plus run-<split>.json with provenance and hashes. The `final` split uses the
reserved held-out seeds and faults and is meant to be run once, after the development results are reviewed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .adapter import ForwardModel, ResidualAdapters
from .base_policy import git_commit
from .faults import ACTUATORS, INJECT_STEP, fault_set, neighbours
from .glia import CONDITIONS, Regulator, RegulatorSettings
from .metrics import episode_summary
from .seeds import FINAL_RESERVED_SEEDS

FIT_SEED_BASE = 7_300_000
ADAPT_SEED_BASE = {"dev": 7_200_000, "final": FINAL_RESERVED_SEEDS[0]}
FEATURE_SEED_BASE = 7_400_000
HORIZON = 1000
ERROR_CLIP = 10.0


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require_host() -> str:
    import torch
    if torch.version.hip is None or not torch.cuda.is_available():
        raise SystemExit("Runs only on the approved ROCm MI300X droplet; refusing to run anywhere else.")
    name = torch.cuda.get_device_properties(0).name
    if "MI300X" not in name.upper():
        raise SystemExit(f"Expected an AMD Instinct MI300X host, found {name!r}; refusing to run.")
    return name


def load_base(base_dir: Path):
    from stable_baselines3 import SAC
    record = json.loads((base_dir / "run.json").read_text(encoding="utf-8"))
    path = base_dir / "model-final.zip"
    if sha256(path) != record["files"]["model-final.zip"]:
        raise SystemExit(f"{path} does not match the hash in its run.json")
    return record, SAC.load(path, device="cpu")


def actuated_dofs(env, task: str):
    """Velocity index of the joint each actuator drives, checked by joint name (Ant-v5's motors are unnamed)."""
    model = env.unwrapped.model
    joints = [int(model.actuator_trnid[i, 0]) for i in range(model.nu)]
    names = tuple(model.joint(j).name for j in joints)
    if names != ACTUATORS[task]:
        raise SystemExit(f"actuated joints {names} differ from the declared {ACTUATORS[task]}")
    return [int(model.jnt_dofadr[j]) for j in joints]


def fit_command(args) -> int:
    import gymnasium
    gpu = require_host()
    record, policy = load_base(args.base)
    task = record["env"]
    env = gymnasium.make(task)
    dofs = actuated_dofs(env, task)
    obs_rows, act_rows, qd_rows, rewards = [], [], [], []
    for index in range(args.episodes):
        obs, _ = env.reset(seed=FIT_SEED_BASE + record["seed"] % 1000 * 100 + index)
        for _ in range(HORIZON):
            action, _ = policy.predict(obs, deterministic=True)
            nxt, reward, terminated, truncated, _ = env.step(action)
            obs_rows.append(obs)
            act_rows.append(action)
            qd_rows.append(env.unwrapped.data.qvel[dofs].copy())
            rewards.append(reward)
            obs = nxt
            if terminated or truncated:
                break
    env.close()
    model = ForwardModel.fit(obs_rows, act_rows, qd_rows, rewards, seed=FIT_SEED_BASE + record["seed"] % 1000)
    args.output.mkdir(parents=True, exist_ok=True)
    model.save(args.output / "forward.npz")
    report = {"task": task, "baseSeed": record["seed"], "transitions": len(obs_rows), "episodes": args.episodes,
              "r2": model.r2.tolist(), "sigma": model.sigma.tolist(), "nominalRewardRate": model.nominal_reward_rate,
              "actuators": list(ACTUATORS[task]), "hostGpu": gpu, "forwardSha256": sha256(args.output / "forward.npz")}
    (args.output / "forward.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("task", "baseSeed", "transitions", "nominalRewardRate")}
                     | {"minR2": float(model.r2.min())}))
    return 0


def run_episode(env, task, dofs, policy, model, condition, fault, seed_index, split, settings):
    n = len(dofs)
    adapters = ResidualAdapters(n, model.obs_mean, model.obs_std, seed=FEATURE_SEED_BASE + seed_index)
    regulator = Regulator(condition, n, neighbours(task), settings)
    obs, _ = env.reset(seed=ADAPT_SEED_BASE[split] + seed_index)
    rewards, corrections, etas = [], [], []
    for step in range(HORIZON):
        base, _ = policy.predict(obs, deterministic=True)
        correction = adapters.output(obs, base) if condition != "frozen" else np.zeros(n)
        command = np.clip(base + correction, -1.0, 1.0)
        nxt, reward, terminated, truncated, _ = env.step(fault.apply(command, step))
        error = np.clip(model.normalized_error(obs, base, env.unwrapped.data.qvel[dofs]), -ERROR_CLIP, ERROR_CLIP)
        eta = regulator.update(error, float(reward))
        if condition != "frozen":
            adapters.update(error, eta)
        rewards.append(float(reward))
        corrections.append(command - np.clip(base, -1.0, 1.0))
        etas.append(eta)
        obs = nxt
        if terminated or truncated:
            break
    return episode_summary(rewards, corrections, etas, fault.affected, INJECT_STEP, model.nominal_reward_rate, HORIZON)


def run_command(args) -> int:
    import gymnasium
    gpu = require_host()
    record, policy = load_base(args.base)
    task = record["env"]
    model_path = args.output / "forward.npz"
    model = ForwardModel.load(model_path)
    env = gymnasium.make(task)
    dofs = actuated_dofs(env, task)
    faults = fault_set(task, args.split)
    conditions = args.conditions or list(CONDITIONS)
    settings = RegulatorSettings()
    out = args.output / f"results-{args.split}.jsonl"
    if out.exists():
        raise SystemExit(f"{out} exists; results are never overwritten")
    started, clock = datetime.now(timezone.utc), time.monotonic()
    commit = git_commit()  # read at launch
    jobs = [(s, f, c) for s in range(args.seeds) for f in faults for c in conditions]  # seed-major: early seeds finish whole
    status = "completed"
    with out.open("w", encoding="utf-8") as handle:
        for seed_index, fault, condition in jobs:
            if time.monotonic() - clock > args.max_seconds:
                status = "time_limit"
                break
            row = run_episode(env, task, dofs, policy, model, condition, fault, seed_index, args.split, settings)
            row.update({"task": task, "baseSeed": record["seed"], "condition": condition, "fault": fault.name,
                        "affected": list(fault.affected), "seedIndex": seed_index, "split": args.split})
            handle.write(json.dumps(row) + "\n")
            handle.flush()
    env.close()
    import gymnasium as gym_module, mujoco, stable_baselines3
    meta = {"task": task, "base": str(args.base), "baseSeed": record["seed"], "split": args.split, "status": status,
            "episodesPlanned": len(jobs),
            "conditions": conditions, "faults": [f.name for f in faults], "seeds": args.seeds,
            "settings": settings.__dict__, "horizon": HORIZON, "injectStep": INJECT_STEP,
            "started": started.isoformat(), "finished": datetime.now(timezone.utc).isoformat(),
            "seconds": round(time.monotonic() - clock, 1),
            "runtime": {"hostGpu": gpu, "commit": commit, "python": platform.python_version(), "numpy": np.__version__,
                        "gymnasium": gym_module.__version__, "mujoco": mujoco.__version__,
                        "stableBaselines3": stable_baselines3.__version__},
            "files": {out.name: sha256(out), "forward.npz": sha256(model_path)}}
    (args.output / f"run-{args.split}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({"task": task, "baseSeed": record["seed"], "split": args.split, "seconds": meta["seconds"]}))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("fit", "run"):
        p = sub.add_parser(name)
        p.add_argument("--approved-amd-mi300x", action="store_true")
        p.add_argument("--base", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
    sub.choices["fit"].add_argument("--episodes", type=int, default=20)
    run = sub.choices["run"]
    run.add_argument("--split", choices=("dev", "final"), default="dev")
    run.add_argument("--seeds", type=int, default=5)
    run.add_argument("--conditions", nargs="+", choices=CONDITIONS)
    run.add_argument("--max-seconds", type=int, default=3600)
    args = parser.parse_args(argv)
    if not args.approved_amd_mi300x:
        parser.error("--approved-amd-mi300x is required: these runs happen only on the approved MI300X droplet")
    if args.command == "run" and not 1 <= args.seeds <= 50:
        parser.error("seeds must be 1..50")
    return fit_command(args) if args.command == "fit" else run_command(args)


if __name__ == "__main__":
    sys.exit(main())
