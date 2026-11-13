"""Seed ranges for ANS-RL Lite. Pure Python."""
from __future__ import annotations

TASKS = ("Ant-v5", "HalfCheetah-v5")
NOMINAL_EVAL_SEED_BASE = 7_900_000          # fault-free evaluation episodes of base policies, shared by all runs
NOMINAL_EVAL_EPISODES_MAX = 100
FINAL_RESERVED_SEEDS = (7_950_000, 7_999_999)  # held-out final fault evaluation; never used before it
