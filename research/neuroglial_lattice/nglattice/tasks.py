"""Maze-path task: a perfect maze, a start and a goal; the target is every cell on the unique shortest path.

A maze of `cells x cells` rooms is a (2*cells+1)^2 grid of open cells and walls, padded with walls to a multiple of
4 so astrocyte territories tile it. Path length L counts grid steps (room to room is 2 steps). Information needs
about L ticks to cross the path, so the number of lattice ticks is the "time to think".

Seeds: every run's training data comes from its own run seed. The evaluation sets are fixed and shared by every
run. FINAL_RESERVED_SEEDS is kept for a future independent final evaluation and is never used by the pilot.
"""
from __future__ import annotations

from collections import deque

import numpy as np

IN_CHANNELS = 3  # open cell, start, goal
EVAL_SEEDS = {"in": 8_100_001, "long": 8_100_002}
FINAL_RESERVED_SEEDS = (8_500_000, 8_599_999)
STEPS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def grid_size(cells: int) -> int:
    return 2 * cells + 1


def padded_size(cells: int, multiple: int = 4) -> int:
    size = grid_size(cells)
    return -(-size // multiple) * multiple


def carve_maze(rng: np.random.Generator, cells: int) -> np.ndarray:
    """Randomized depth-first search: a spanning tree over the rooms, so every pair has exactly one path."""
    if cells < 2:
        raise ValueError("a maze needs at least 2x2 rooms")
    size = grid_size(cells)
    open_cells = np.zeros((size, size), dtype=bool)
    visited = np.zeros((cells, cells), dtype=bool)
    first = (int(rng.integers(cells)), int(rng.integers(cells)))
    visited[first] = True
    open_cells[2 * first[0] + 1, 2 * first[1] + 1] = True
    stack = [first]
    while stack:
        r, c = stack[-1]
        choices = [(r + dr, c + dc) for dr, dc in STEPS
                   if 0 <= r + dr < cells and 0 <= c + dc < cells and not visited[r + dr, c + dc]]
        if not choices:
            stack.pop()
            continue
        nr, nc = choices[int(rng.integers(len(choices)))]
        visited[nr, nc] = True
        open_cells[2 * nr + 1, 2 * nc + 1] = True
        open_cells[r + nr + 1, c + nc + 1] = True  # the wall between the two rooms
        stack.append((nr, nc))
    return open_cells


def distances(open_cells: np.ndarray, source: tuple) -> tuple[np.ndarray, dict]:
    """Breadth-first search over open cells: step distances (-1 = unreachable) and parents."""
    dist = np.full(open_cells.shape, -1, dtype=np.int64)
    parent = {source: None}
    dist[source] = 0
    queue = deque([source])
    rows, cols = open_cells.shape
    while queue:
        r, c = queue.popleft()
        for dr, dc in STEPS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and open_cells[nr, nc] and dist[nr, nc] < 0:
                dist[nr, nc] = dist[r, c] + 1
                parent[(nr, nc)] = (r, c)
                queue.append((nr, nc))
    return dist, parent


def sample_maze(rng: np.random.Generator, cells: int, min_len: int, max_len: int, max_tries: int = 200):
    """A maze, start and goal rooms whose path length is in [min_len, max_len], and that path (start first)."""
    if not 2 <= min_len <= max_len:
        raise ValueError("need 2 <= min_len <= max_len")
    rooms = [(2 * r + 1, 2 * c + 1) for r in range(cells) for c in range(cells)]
    for _ in range(max_tries):
        open_cells = carve_maze(rng, cells)
        start = rooms[int(rng.integers(len(rooms)))]
        dist, parent = distances(open_cells, start)
        goals = [room for room in rooms if min_len <= dist[room] <= max_len]
        if not goals:
            continue
        goal = goals[int(rng.integers(len(goals)))]
        path = [goal]
        while parent[path[-1]] is not None:
            path.append(parent[path[-1]])
        path.reverse()
        return open_cells, start, goal, path
    raise RuntimeError(f"no {cells}x{cells} maze with a path length in [{min_len}, {max_len}] after {max_tries} tries")


def encode(open_cells: np.ndarray, start: tuple, goal: tuple, path: list, size: int):
    x = np.zeros((IN_CHANNELS, size, size), dtype=np.float32)
    rows, cols = open_cells.shape
    x[0, :rows, :cols] = open_cells
    x[1][start] = 1.0
    x[2][goal] = 1.0
    y = np.zeros((size, size), dtype=np.float32)
    for cell in path:
        y[cell] = 1.0
    return x, y


def make_batch(rng: np.random.Generator, batch: int, cells: int, min_len: int, max_len: int):
    """x (batch, 3, S, S), y (batch, S, S) and path lengths (batch,) as numpy arrays."""
    size = padded_size(cells)
    xs = np.zeros((batch, IN_CHANNELS, size, size), dtype=np.float32)
    ys = np.zeros((batch, size, size), dtype=np.float32)
    lengths = np.zeros(batch, dtype=np.int64)
    for i in range(batch):
        open_cells, start, goal, path = sample_maze(rng, cells, min_len, max_len)
        xs[i], ys[i] = encode(open_cells, start, goal, path, size)
        lengths[i] = len(path) - 1
    return xs, ys, lengths


def split_lengths(split: str, train_max_len: int) -> tuple[int, int]:
    if split == "in":
        return 2, train_max_len
    if split == "long":
        return train_max_len + 1, 2 * train_max_len
    raise ValueError(f"unknown split {split!r}")


def eval_set(split: str, cells: int, count: int, train_max_len: int):
    """The fixed evaluation set every run shares."""
    min_len, max_len = split_lengths(split, train_max_len)
    return make_batch(np.random.default_rng(EVAL_SEEDS[split]), count, cells, min_len, max_len)
