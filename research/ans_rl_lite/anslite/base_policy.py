"""Train one fault-free base policy (SAC, Stable-Baselines3) on an approved AMD Instinct MI300X.

    python -m anslite.base_policy --approved-amd-mi300x --env Ant-v5 --seed 7100000 --output runs/base/run-00

There is no CPU or other-device fallback. Writes into --output: metrics.jsonl (training progress and every
fault-free evaluation), model-latest.zip at each evaluation, model-final.zip and run.json (configuration,
library versions, runtime provenance, status, final evaluation and file hashes). These policies are the frozen
base for later fault experiments; nothing here injects a fault.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .seeds import FINAL_RESERVED_SEEDS, NOMINAL_EVAL_EPISODES_MAX, NOMINAL_EVAL_SEED_BASE, TASKS

# Stable-Baselines3 / RL Zoo defaults for SAC on MuJoCo locomotion.
SAC_SETTINGS = {"learning_rate": 3e-4, "buffer_size": 1_000_000, "learning_starts": 10_000, "batch_size": 256,
                "tau": 0.005, "gamma": 0.99, "train_freq": 1, "gradient_steps": 1}
NET_ARCH = [256, 256]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def check_seed(seed: int) -> None:
    low, high = FINAL_RESERVED_SEEDS
    if low <= seed <= high or NOMINAL_EVAL_SEED_BASE <= seed < NOMINAL_EVAL_SEED_BASE + NOMINAL_EVAL_EPISODES_MAX:
        raise ValueError("the seed belongs to the nominal evaluation episodes or the reserved final range")


def evaluate(model, env_id: str, episodes: int) -> dict:
    """Deterministic fault-free returns on the shared evaluation episodes."""
    import gymnasium

    env = gymnasium.make(env_id)
    returns, lengths = [], []
    try:
        for index in range(episodes):
            obs, _ = env.reset(seed=NOMINAL_EVAL_SEED_BASE + index)
            total, steps, done = 0.0, 0, False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = env.step(action)
                total += float(reward)
                steps += 1
                done = terminated or truncated
            returns.append(total)
            lengths.append(steps)
    finally:
        env.close()
    mean = sum(returns) / len(returns)
    sd = math.sqrt(sum((r - mean) ** 2 for r in returns) / (len(returns) - 1)) if len(returns) > 1 else 0.0
    return {"episodes": episodes, "meanReturn": mean, "sdReturn": sd, "returns": returns, "lengths": lengths}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--approved-amd-mi300x", action="store_true", help="required: run only on the approved MI300X")
    parser.add_argument("--env", choices=TASKS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--max-seconds", type=int, default=14_400)
    parser.add_argument("--eval-every", type=int, default=50_000)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--final-episodes", type=int, default=30)
    parser.add_argument("--learning-starts", type=int, default=SAC_SETTINGS["learning_starts"])
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda",
                        help="where the SAC networks train; the host must still be the approved MI300X droplet")
    args = parser.parse_args(argv)
    if not args.approved_amd_mi300x:
        parser.error("--approved-amd-mi300x is required: training runs only on the approved MI300X")
    try:
        check_seed(args.seed)
    except ValueError as error:
        parser.error(str(error))
    if not 1 <= args.final_episodes <= NOMINAL_EVAL_EPISODES_MAX or not 1 <= args.eval_episodes <= args.final_episodes:
        parser.error("evaluation episode counts must satisfy 1 <= eval <= final <= 100")

    import torch
    if torch.version.hip is None or not torch.cuda.is_available():
        raise SystemExit("A ROCm build of PyTorch with a visible GPU is required; refusing to train anywhere else.")
    gpu = torch.cuda.get_device_properties(0).name
    if "MI300X" not in gpu.upper():
        raise SystemExit(f"Expected an AMD Instinct MI300X, found {gpu!r}; refusing to train.")
    import gymnasium
    import mujoco
    import stable_baselines3
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback

    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    started, clock = datetime.now(timezone.utc), time.monotonic()
    commit = git_commit()  # read at launch: the checkout may move on while a long run is still going
    log = (args.output / "metrics.jsonl").open("w", encoding="utf-8")

    def write(record):
        log.write(json.dumps(record) + "\n")
        log.flush()

    settings = dict(SAC_SETTINGS, learning_starts=args.learning_starts)
    env = gymnasium.make(args.env)
    model = SAC("MlpPolicy", env, seed=args.seed, device=args.device, verbose=0,
                policy_kwargs={"net_arch": NET_ARCH}, **settings)

    class Progress(BaseCallback):
        def __init__(self):
            super().__init__()
            self.stopped_for_time = False

        def _on_step(self) -> bool:
            steps = self.num_timesteps
            if steps % 10_000 == 0:
                write({"kind": "train", "step": steps, "seconds": round(time.monotonic() - clock, 1)})
            if steps % args.eval_every == 0:
                result = evaluate(self.model, args.env, args.eval_episodes)
                write({"kind": "eval", "step": steps, "seconds": round(time.monotonic() - clock, 1), **result})
                self.model.save(args.output / "model-latest.zip")
            if time.monotonic() - clock > args.max_seconds:
                self.stopped_for_time = True
                return False
            return True

    progress = Progress()
    status = "completed"
    try:
        model.learn(total_timesteps=args.steps, callback=progress)
        if progress.stopped_for_time:
            status = "time_limit"
    except Exception as error:  # recorded, never silently retried
        status = "failed"
        write({"kind": "error", "message": repr(error)})
    final = evaluate(model, args.env, args.final_episodes) if status != "failed" else None
    write({"kind": "final", "step": int(model.num_timesteps), "evaluation": final})
    log.close()
    model_path = args.output / "model-final.zip"
    model.save(model_path)
    record = {
        "env": args.env, "seed": args.seed, "status": status, "stepsCompleted": int(model.num_timesteps),
        "stepsPlanned": args.steps, "seconds": round(time.monotonic() - clock, 1), "started": started.isoformat(),
        "finished": datetime.now(timezone.utc).isoformat(), "algorithm": "SAC", "settings": settings,
        "netArch": NET_ARCH, "nominalEvalSeedBase": NOMINAL_EVAL_SEED_BASE, "final": final,
        "args": {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()},
        "runtime": {"trainingDevice": args.device, "hostGpu": gpu, "torch": torch.__version__, "hip": torch.version.hip,
                    "stableBaselines3": stable_baselines3.__version__, "gymnasium": gymnasium.__version__,
                    "mujoco": mujoco.__version__, "python": platform.python_version(), "commit": commit,
                    "argv": sys.argv},
        "files": {"model-final.zip": sha256(model_path), "metrics.jsonl": sha256(args.output / "metrics.jsonl")},
    }
    (args.output / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps({"env": args.env, "seed": args.seed, "status": status, "steps": record["stepsCompleted"],
                      "meanReturn": None if final is None else final["meanReturn"]}))
    return 0 if status != "failed" else 1


if __name__ == "__main__":
    sys.exit(main())
