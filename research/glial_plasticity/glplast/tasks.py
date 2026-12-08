"""Two grid tasks on the same input format, learned one after the other.

maze   (task 1) the maze-path task of the first paper: a perfect 5x5-room maze, a start and a goal; the target is
       every cell on the unique shortest path. The maze functions are copied unchanged from
       ../neuroglial_lattice/nglattice/tasks.py (tests check that they agree when that package is importable).
flood  (task 2) flood fill: a random obstacle field with border walls and a seed cell; the target is every open cell
       connected to the seed. There is no goal marker, so the task can be read from the input.

Both use 3 input channels (open cell, start or seed, goal) on an 11x11 grid padded with walls to 12x12, and both
need about as many lattice ticks as the longest distance they must cover (at most 24 here, read at tick 32).

Seeds: each run draws its training data from its own seed. The evaluation sets come from EVAL_SEEDS, which no
training run may use.
"""
from __future__ import annotations

from collections import deque

import numpy as np

IN_CHANNELS = 3
TASKS = ("maze", "flood")
CELLS = 5                    # rooms per side of a maze; the grid is 2 * CELLS + 1 = 11 cells
MAX_LEN = 24                 # longest maze path or flood distance in training and evaluation
WALL_DENSITY = 0.40          # flood: chance that an inner cell is an obstacle
MIN_COMPONENT = 8            # flood: smallest connected region accepted
EVAL_SEEDS = {"maze": 8_700_001, "flood": 8_700_002}
STEPS = ((1, 0), (-1, 0), (0, 1), (0, -1))


# ---------------------------------------------------------------- copied from nglattice/tasks.py (do not change)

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


# ------------------------------------------------------------------------------------------------------ new here

def sample_flood(rng: np.random.Generator, size: int, wall_density: float = WALL_DENSITY,
                 max_dist: int = MAX_LEN, min_component: int = MIN_COMPONENT, max_tries: int = 200):
    """An obstacle field (border walls, inner cells open with probability 1 - wall_density), a seed cell and the
    open cells connected to it. Fields whose region is smaller than min_component or reaches farther than max_dist
    steps from the seed are drawn again."""
    for _ in range(max_tries):
        open_cells = np.zeros((size, size), dtype=bool)
        open_cells[1:-1, 1:-1] = rng.random((size - 2, size - 2)) >= wall_density
        candidates = np.argwhere(open_cells)
        if len(candidates) == 0:
            continue
        seed = tuple(int(v) for v in candidates[int(rng.integers(len(candidates)))])
        dist, _ = distances(open_cells, seed)
        region = dist >= 0
        if int(region.sum()) >= min_component and int(dist.max()) <= max_dist:
            return open_cells, seed, region
    raise RuntimeError(f"no flood field after {max_tries} tries")


def make_batch(task: str, rng: np.random.Generator, batch: int):
    """x (batch, 3, 12, 12) and y (batch, 12, 12) float32 arrays for one task."""
    size = padded_size(CELLS)
    xs = np.zeros((batch, IN_CHANNELS, size, size), dtype=np.float32)
    ys = np.zeros((batch, size, size), dtype=np.float32)
    grid = grid_size(CELLS)
    for i in range(batch):
        if task == "maze":
            open_cells, start, goal, path = sample_maze(rng, CELLS, 2, MAX_LEN)
            xs[i, 0, :grid, :grid] = open_cells
            xs[i, 1][start] = 1.0
            xs[i, 2][goal] = 1.0
            for cell in path:
                ys[i][cell] = 1.0
        elif task == "flood":
            open_cells, seed, region = sample_flood(rng, grid)
            xs[i, 0, :grid, :grid] = open_cells
            xs[i, 1][seed] = 1.0
            ys[i, :grid, :grid] = region
        else:
            raise ValueError(f"unknown task {task!r}")
    return xs, ys


def eval_set(task: str, count: int):
    """The fixed evaluation set of a task, shared by every run."""
    return make_batch(task, np.random.default_rng(EVAL_SEEDS[task]), count)
