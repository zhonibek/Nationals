import unittest

import numpy as np

from nglattice import tasks


class MazeTests(unittest.TestCase):
    def test_maze_is_a_spanning_tree_over_the_rooms(self):
        rng = np.random.default_rng(1)
        for cells in (2, 5, 7):
            open_cells = tasks.carve_maze(rng, cells)
            rooms = [(2 * r + 1, 2 * c + 1) for r in range(cells) for c in range(cells)]
            dist, _ = tasks.distances(open_cells, rooms[0])
            self.assertTrue(all(dist[room] >= 0 for room in rooms), "every room is reachable")
            # A tree over n rooms has n - 1 passages: open cells = rooms + passages.
            self.assertEqual(int(open_cells.sum()), 2 * cells * cells - 1)
            self.assertFalse(open_cells[0].any() or open_cells[-1].any() or open_cells[:, 0].any())

    def test_sampled_path_is_the_shortest_valid_path_within_bounds(self):
        rng = np.random.default_rng(2)
        for min_len, max_len in ((2, 24), (25, 48)):
            for _ in range(20):
                open_cells, start, goal, path = tasks.sample_maze(rng, 5, min_len, max_len)
                self.assertEqual(path[0], start)
                self.assertEqual(path[-1], goal)
                self.assertTrue(all(open_cells[cell] for cell in path))
                for (r1, c1), (r2, c2) in zip(path, path[1:]):
                    self.assertEqual(abs(r1 - r2) + abs(c1 - c2), 1)
                dist, _ = tasks.distances(open_cells, start)
                self.assertEqual(dist[goal], len(path) - 1)
                self.assertTrue(min_len <= len(path) - 1 <= max_len)

    def test_batches_are_padded_deterministic_and_consistent(self):
        x1, y1, l1 = tasks.make_batch(np.random.default_rng(3), 8, 5, 2, 24)
        x2, y2, l2 = tasks.make_batch(np.random.default_rng(3), 8, 5, 2, 24)
        self.assertEqual(x1.shape, (8, tasks.IN_CHANNELS, 12, 12))
        self.assertEqual(y1.shape, (8, 12, 12))
        np.testing.assert_array_equal(x1, x2)
        np.testing.assert_array_equal(y1, y2)
        np.testing.assert_array_equal(l1, l2)
        self.assertFalse(x1[:, 0, 11, :].any() or x1[:, 0, :, 11].any(), "padding is wall")
        self.assertTrue(((y1 > 0) <= (x1[:, 0] > 0)).all(), "the path only uses open cells")
        np.testing.assert_array_equal(y1.reshape(8, -1).sum(1), l1 + 1)
        self.assertTrue((x1[:, 1].reshape(8, -1).sum(1) == 1).all() and (x1[:, 2].reshape(8, -1).sum(1) == 1).all())

    def test_padded_size_is_a_multiple_of_four(self):
        self.assertEqual(tasks.padded_size(5), 12)
        self.assertEqual(tasks.padded_size(7), 16)
        self.assertEqual(tasks.padded_size(15), 32)

    def test_evaluation_sets_are_fixed_and_respect_their_splits(self):
        for split, (low, high) in (("in", (2, 24)), ("long", (25, 48))):
            x1, _, lengths = tasks.eval_set(split, 5, 64, 24)
            x2, _, _ = tasks.eval_set(split, 5, 64, 24)
            np.testing.assert_array_equal(x1, x2)
            self.assertTrue(((lengths >= low) & (lengths <= high)).all())
        low, high = tasks.FINAL_RESERVED_SEEDS
        self.assertFalse(any(low <= seed <= high for seed in tasks.EVAL_SEEDS.values()))


if __name__ == "__main__":
    unittest.main()
